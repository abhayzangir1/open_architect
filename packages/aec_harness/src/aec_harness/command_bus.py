"""CommandBus: CAS Optimistic Concurrency, Human Pin Locks, Monotonic Do-No-Harm & Idempotency."""
from __future__ import annotations

import contextlib
import hashlib
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import zstandard as zstd
from aec_core.ir.arrangement_dcel import enforce_lock_guard
from aec_core.ir.scene_dag import InMemorySceneDAG, compute_rev_sha256
from aec_core.ir.schema import AuditEventRecord, RealizedBIM, SiteSpec, ToolRecoveryError
from aec_core.storage.cas_blobs import CasBlobStore
from aec_core.storage.sqlite_actor import SqliteDbActor
from aec_verifiers import (
    verify_airflow_and_acoustics,
    verify_clearance_raycast,
    verify_mep_and_fire_tier1,
    verify_spatial_and_code,
    verify_structural_tier1,
    verify_vastu_and_daylight,
)

from aec_harness.otel_rlvr import CostBudgetTracker, RLVRDatasetLogger, RLVRStepRecord


@dataclass(slots=True)
class CommandResult:
    ok: bool
    rev_sha256: str
    bim: RealizedBIM
    blocking_errors: list[ToolRecoveryError] = field(default_factory=list)
    score_tuple: list[float] = field(default_factory=list)
    decision: str = "committed"
    deduplicated: bool = False


def _score_bim(
    bim: RealizedBIM,
    site: SiteSpec | None = None,
) -> tuple[list[float], list[ToolRecoveryError]]:
    """Weighted multi-discipline Do-No-Harm score across 6 Tier-1 engineering verifiers."""
    has_walls = bool(bim.walls)
    checks = [
        (10.0, True, verify_spatial_and_code(bim, site=site)),
        (10.0, True, verify_clearance_raycast(bim)),
        (10.0, True, verify_structural_tier1(bim)),
        (8.0, True, verify_mep_and_fire_tier1(bim)),
        # Fenestration/daylight/airflow blocking rules require WallSegments to host windows;
        # wall-less conceptual massing fixtures still contribute warnings & quality metrics.
        (6.0, has_walls, verify_airflow_and_acoustics(bim)),
        (4.0, has_walls, verify_vastu_and_daylight(bim, site=site)),
    ]

    weighted_blocking = 0.0
    weighted_warnings = 0.0
    blocking: list[ToolRecoveryError] = []
    for weight, enforce_blocking, rep in checks:
        rep_blocking = [e for e in rep.errors if e.blocking]
        if enforce_blocking:
            weighted_blocking += weight * len(rep_blocking)
            blocking.extend(rep_blocking)
        else:
            weighted_warnings += (weight * 0.25) * len(rep_blocking)
        weighted_warnings += weight * 0.25 * max(0, rep.warning_count)

    # Monotonic tuple: (-weighted_blocking, -weighted_warnings, space_count)
    return [
        round(-weighted_blocking, 3),
        round(-weighted_warnings, 3),
        float(len(bim.spaces)),
    ], blocking


class CommandBus:
    """Single mutation gateway enforcing CAS, human locks, Do-No-Harm, RLVR & Ed25519 audit."""

    def __init__(
        self,
        db: SqliteDbActor,
        cas: CasBlobStore,
        *,
        tenant_id: str = "local",
        project_id: str = "default",
        site: SiteSpec | None = None,
        budget_tracker: CostBudgetTracker | None = None,
        rlvr_logger: RLVRDatasetLogger | None = None,
        workspace_dir: Path | None = None,
        scene_dag: InMemorySceneDAG | None = None,
    ) -> None:
        self.db = db
        self.cas = cas
        self.tenant_id = tenant_id
        self.project_id = project_id
        self.site = site
        self.budget_tracker = budget_tracker or CostBudgetTracker()
        if rlvr_logger is not None:
            self.rlvr_logger = rlvr_logger
        else:
            ws = workspace_dir or db.db_path.parent
            self.rlvr_logger = RLVRDatasetLogger(ws / "rlvr_traces.jsonl")
        self.scene_dag = scene_dag
        self._idempotency: dict[str, CommandResult] = {}
        self._zcomp = zstd.ZstdCompressor(level=3)
        self._zdec = zstd.ZstdDecompressor()

    async def execute(
        self,
        *,
        branch_id: str,
        expected_rev_sha256: str,
        tool_name: str,
        args: dict[str, Any],
        mutator: Callable[[RealizedBIM], RealizedBIM],
        target_element_ids: list[str] | None = None,
        mutation_category: str = "geometry",
        actor_type: str = "agent",
        actor_sub: str = "mcp-agent",
        agent_model_id: str = "",
        request_id: str | None = None,
        allow_regression: bool = False,
        tokens_used: int = 0,
        usd_cost: float = 0.0,
    ) -> CommandResult:
        t0 = time.perf_counter()
        if request_id and request_id in self._idempotency:
            prev = self._idempotency[request_id]
            return CommandResult(
                ok=prev.ok,
                rev_sha256=prev.rev_sha256,
                bim=prev.bim,
                blocking_errors=prev.blocking_errors,
                score_tuple=prev.score_tuple,
                decision=prev.decision,
                deduplicated=True,
            )

        if tokens_used > 0 or usd_cost > 0.0:
            self.budget_tracker.record_usage(tokens_used, usd_cost)

        bstate = await self.db.get_branch_state(self.tenant_id, self.project_id, branch_id)
        head_rev = bstate.head_rev_sha256
        if head_rev != expected_rev_sha256:
            raise ValueError(
                f"CAS_CONFLICT: expected rev {expected_rev_sha256[:12]}, head is {head_rev[:12]}"
            )

        payload_zstd = await self.db.get_commit_payload(head_rev)
        if payload_zstd is None:
            raise ValueError(f"Missing commit payload for {head_rev}")
        raw_json = self._zdec.decompress(payload_zstd)
        current_bim = RealizedBIM.model_validate_json(raw_json.decode("utf-8"))

        # 1. Hard Human Pin Lock Check
        for eid in target_element_ids or []:
            lock = None
            if eid in current_bim.spaces:
                lock = current_bim.spaces[eid].lock
            elif eid in current_bim.walls:
                lock = current_bim.walls[eid].lock
            elif eid in current_bim.openings:
                lock = current_bim.openings[eid].lock
            elif eid in current_bim.columns:
                lock = current_bim.columns[eid].lock
            if lock is not None:
                err = enforce_lock_guard(lock, eid, mutation_category, actor_type=actor_type)
                if err is not None:
                    res = CommandResult(
                        ok=False,
                        rev_sha256=head_rev,
                        bim=current_bim,
                        blocking_errors=[err],
                        decision="pin_conflict",
                    )
                    if request_id:
                        self._idempotency[request_id] = res
                    return res

        # 2. Apply mutation & evaluate Monotonic Do-No-Harm across all 6 disciplines
        base_score, _ = _score_bim(current_bim, site=self.site)
        next_bim = mutator(current_bim.model_copy(deep=True))
        next_score, next_blocking = _score_bim(next_bim, site=self.site)

        args_sha = hashlib.sha256(
            json.dumps(args, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()

        if not allow_regression and next_score[0] < base_score[0]:
            res = CommandResult(
                ok=False,
                rev_sha256=head_rev,
                bim=current_bim,
                blocking_errors=next_blocking,
                score_tuple=next_score,
                decision="rejected_dnh",
            )
            if request_id:
                self._idempotency[request_id] = res
            self._log_rlvr(args_sha, head_rev, tool_name, args, next_score, -1.0, t0)
            return res

        # 3. Persist CAS blob & commit revision + Ed25519 audit
        snap_bytes = next_bim.model_dump_json().encode("utf-8")
        self.cas.put_bytes(snap_bytes)
        new_zstd = self._zcomp.compress(snap_bytes)
        new_rev = compute_rev_sha256(next_bim)
        audit = AuditEventRecord(
            event_id=uuid.uuid4().hex,
            tenant_id=self.tenant_id,
            project_id=self.project_id,
            branch_id=branch_id,
            rev_sha256=new_rev,
            parent_rev_sha256=head_rev,
            actor_type=actor_type,  # type: ignore[arg-type]
            actor_sub=actor_sub,
            agent_model_id=agent_model_id,
            tool_name=tool_name,
            args_sha256=args_sha,
            diff_sha256=new_rev,
            verifier_score_tuple=next_score,
            decision="committed",
            ts_utc=datetime.now(UTC).isoformat(),
        )
        await self.db.commit_branch_cas(
            tenant_id=self.tenant_id,
            project_id=self.project_id,
            branch_id=branch_id,
            expected_rev_sha256=head_rev,
            new_rev_sha256=new_rev,
            is_keyframe=True,
            payload_zstd=new_zstd,
            audit_record=audit,
            allow_protected=(actor_type == "human"),
        )
        next_bim.rev_sha256 = new_rev
        if self.scene_dag is not None and branch_id in self.scene_dag.branches:
            with contextlib.suppress(Exception):
                self.scene_dag.commit(branch_id, next_bim)

        reward = 1.0 if next_score[0] >= base_score[0] else 0.0
        self._log_rlvr(args_sha, new_rev, tool_name, args, next_score, reward, t0)

        res = CommandResult(
            ok=True,
            rev_sha256=new_rev,
            bim=next_bim,
            blocking_errors=next_blocking,
            score_tuple=next_score,
            decision="committed",
        )
        if request_id:
            self._idempotency[request_id] = res
        return res

    def _log_rlvr(
        self,
        args_sha: str,
        rev_sha: str,
        tool_name: str,
        args: dict[str, Any],
        score_tuple: list[float],
        reward: float,
        t0: float,
    ) -> None:
        if self.rlvr_logger is None:
            return
        with contextlib.suppress(Exception):
            tid, sid, _ = self.rlvr_logger.new_traceparent()
            safe_args = {str(k): str(v)[:160] for k, v in list(args.items())[:12]}
            self.rlvr_logger.append(
                RLVRStepRecord(
                    trace_id=tid,
                    span_id=sid,
                    prompt_sha256=args_sha,
                    state_rev_sha256=rev_sha,
                    action_name=tool_name,
                    action_args=safe_args,
                    verifier_score_tuple=score_tuple,
                    reward=reward,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )
