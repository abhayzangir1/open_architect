"""Shared VerifierResult & ToolRecoveryError contracts for Tier-1 and Tier-1.5 verifiers."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from aec_core.ir.schema import DCELVertex, RealizedBIM, ToolRecoveryError, WallSegment


def get_wall_endpoints(bim: RealizedBIM, w: WallSegment) -> tuple[DCELVertex | None, DCELVertex | None]:
    """Resolve wall start/end DCELVertex from level-keyed RealizedBIM.vertices."""
    lvl_verts = bim.vertices.get(w.level_id, {})
    va = lvl_verts.get(w.v_start)
    vb = lvl_verts.get(w.v_end)
    if va is None or vb is None:
        for vmap in bim.vertices.values():
            va = va or vmap.get(w.v_start)
            vb = vb or vmap.get(w.v_end)
    return va, vb


@dataclass(slots=True)
class VerifierReport:
    verifier_name: str
    passed: bool
    elapsed_ms: float
    blocking_count: int = 0
    warning_count: int = 0
    metrics: dict[str, Any] = field(default_factory=dict)
    errors: list[ToolRecoveryError] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "verifier_name": self.verifier_name,
            "passed": self.passed,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "blocking_count": self.blocking_count,
            "warning_count": self.warning_count,
            "metrics": self.metrics,
            "errors": [e.model_dump() for e in self.errors],
        }


def make_recovery_error(
    code: str,
    *,
    blocking: bool,
    element_id: str | None = None,
    conflict_ids: list[str] | None = None,
    recovery_hint: str,
    measured_value: float | None = None,
    required_value: float | None = None,
    overlap_mm: int = 0,
) -> ToolRecoveryError:
    return ToolRecoveryError(
        code=code,
        blocking=blocking,
        element_id=element_id or "building",
        conflict_ids=conflict_ids or ([element_id] if element_id else ["building"]),
        overlap_mm=overlap_mm,
        recovery_hint=recovery_hint,
        measured_value=measured_value,
        required_value=required_value,
    )
