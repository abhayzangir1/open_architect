"""W3C TraceContext Telemetry, Per-Session Cost Caps & Day-1 RLVR Trajectory Logger."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class CostBudgetTracker:
    max_tokens: int = 500_000
    max_usd: float = 5.0
    used_tokens: int = 0
    used_usd: float = 0.0

    def record_usage(self, tokens: int, usd: float) -> None:
        self.used_tokens += max(0, int(tokens))
        self.used_usd += max(0.0, float(usd))
        if self.used_tokens > self.max_tokens or self.used_usd > self.max_usd:
            raise RuntimeError(
                f"COST_CAP_EXCEEDED: tokens={self.used_tokens}/{self.max_tokens}, "
                f"usd=${self.used_usd:.3f}/${self.max_usd:.2f}"
            )


@dataclass(slots=True)
class RLVRStepRecord:
    trace_id: str
    span_id: str
    prompt_sha256: str
    state_rev_sha256: str
    action_name: str
    action_args: dict[str, Any]
    verifier_score_tuple: list[float]
    reward: float
    elapsed_ms: float
    ts_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


class RLVRDatasetLogger:
    """Append-only Day-1 RLVR JSONL trajectory writer with W3C traceparent generation."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_traceparent() -> tuple[str, str, str]:
        trace_id = uuid.uuid4().hex
        span_id = uuid.uuid4().hex[:16]
        return trace_id, span_id, f"00-{trace_id}-{span_id}-01"

    def append(self, rec: RLVRStepRecord) -> None:
        row = {
            "trace_id": rec.trace_id,
            "span_id": rec.span_id,
            "prompt_sha256": rec.prompt_sha256,
            "state_rev_sha256": rec.state_rev_sha256,
            "action_name": rec.action_name,
            "action_args": rec.action_args,
            "verifier_score_tuple": rec.verifier_score_tuple,
            "reward": rec.reward,
            "elapsed_ms": round(rec.elapsed_ms, 2),
            "ts_utc": rec.ts_utc,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
