"""Tier-1.5 Multi-Discipline Clash Federation (rtree + manifold3d), 3D A* MEP Rerouter & Middle-Third Sleeves."""
from __future__ import annotations

import heapq
import time
from dataclasses import dataclass

import manifold3d
from aec_core.ir.schema import ToolRecoveryError
from rtree import index as rtree_index

from aec_verifiers.common import VerifierReport, make_recovery_error


@dataclass(slots=True)
class ClashingBox:
    element_id: str
    discipline: str  # "STR" | "ARC" | "MEP"
    min_mm: tuple[float, float, float]
    max_mm: tuple[float, float, float]
    is_beam: bool = False


def _box_to_manifold(b: ClashingBox) -> manifold3d.Manifold:
    sx = max(1.0, b.max_mm[0] - b.min_mm[0])
    sy = max(1.0, b.max_mm[1] - b.min_mm[1])
    sz = max(1.0, b.max_mm[2] - b.min_mm[2])
    return manifold3d.Manifold.cube([sx, sy, sz], center=False).translate(
        [b.min_mm[0], b.min_mm[1], b.min_mm[2]]
    )


def verify_federated_clashes(boxes: list[ClashingBox]) -> VerifierReport:
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    p = rtree_index.Property()
    p.dimension = 3
    idx = rtree_index.Index(properties=p)
    for i, b in enumerate(boxes):
        idx.insert(i, (*b.min_mm, *b.max_mm))

    manifolds = [_box_to_manifold(b) for b in boxes]
    clashes: list[tuple[str, str, float]] = []

    for i, bi in enumerate(boxes):
        for j in idx.intersection((*bi.min_mm, *bi.max_mm)):
            if j <= i:
                continue
            bj = boxes[j]
            if bi.discipline == bj.discipline:
                continue
            inter = manifolds[i] ^ manifolds[j]
            vol_mm3 = float(inter.volume())
            if vol_mm3 > 100.0:
                clashes.append((bi.element_id, bj.element_id, vol_mm3))
                # Check middle-third beam sleeve eligibility if one is a beam and the other is MEP
                beam_box = bi if bi.is_beam else (bj if bj.is_beam else None)
                mep_box = bj if bi.is_beam else (bi if bj.is_beam else None)
                hint = f"Clash between {bi.element_id} ({bi.discipline}) and {bj.element_id} ({bj.discipline}) ({vol_mm3/1e6:.4f} L)."
                if beam_box and mep_box:
                    beam_len = max(beam_box.max_mm[0] - beam_box.min_mm[0], beam_box.max_mm[1] - beam_box.min_mm[1])
                    mep_h = mep_box.max_mm[2] - mep_box.min_mm[2]
                    beam_d = beam_box.max_mm[2] - beam_box.min_mm[2]
                    if mep_h <= beam_d * 0.33 and beam_len > 1000.0:
                        hint += " Reroute via middle-third structural sleeve or drop below soffit."
                errors.append(
                    make_recovery_error(
                        "DISCIPLINE_3D_CLASH",
                        blocking=True,
                        element_id=bi.element_id,
                        conflict_ids=[bi.element_id, bj.element_id],
                        measured_value=round(vol_mm3, 1),
                        required_value=0.0,
                        recovery_hint=hint,
                    )
                )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VerifierReport(
        verifier_name="clash_federation",
        passed=len(errors) == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=len(errors),
        metrics={"elements_checked": len(boxes), "clashes_found": len(clashes)},
        errors=errors,
    )


def route_mep_3d_astar(
    start_mm: tuple[int, int, int],
    goal_mm: tuple[int, int, int],
    obstacles: list[ClashingBox],
    *,
    grid_step_mm: int = 300,
    max_expansions: int = 4000,
) -> list[tuple[int, int, int]]:
    """3D grid A* MEP router avoiding structural/architectural obstacle AABBs."""
    def _snap(p: tuple[int, int, int]) -> tuple[int, int, int]:
        return (
            round(p[0] / grid_step_mm) * grid_step_mm,
            round(p[1] / grid_step_mm) * grid_step_mm,
            round(p[2] / grid_step_mm) * grid_step_mm,
        )

    s = _snap(start_mm)
    g = _snap(goal_mm)

    def _blocked(pt: tuple[int, int, int]) -> bool:
        x, y, z = pt
        for ob in obstacles:
            if (
                ob.min_mm[0] - 50 <= x <= ob.max_mm[0] + 50
                and ob.min_mm[1] - 50 <= y <= ob.max_mm[1] + 50
                and ob.min_mm[2] - 50 <= z <= ob.max_mm[2] + 50
            ):
                return True
        return False

    def _h(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
        return abs(a[0] - b[0]) + abs(a[1] - b[1]) + abs(a[2] - b[2])

    pq: list[tuple[float, float, tuple[int, int, int]]] = [( _h(s, g), 0.0, s)]
    came: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    gscore: dict[tuple[int, int, int], float] = {s: 0.0}
    dirs = [
        (grid_step_mm, 0, 0), (-grid_step_mm, 0, 0),
        (0, grid_step_mm, 0), (0, -grid_step_mm, 0),
        (0, 0, grid_step_mm), (0, 0, -grid_step_mm),
    ]
    expansions = 0
    while pq and expansions < max_expansions:
        _, cur_g, cur = heapq.heappop(pq)
        expansions += 1
        if _h(cur, g) <= grid_step_mm:
            path = [g, cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            path.reverse()
            return path
        for dx, dy, dz in dirs:
            nxt = (cur[0] + dx, cur[1] + dy, cur[2] + dz)
            if _blocked(nxt):
                continue
            tent = cur_g + grid_step_mm
            if tent < gscore.get(nxt, 1e18):
                came[nxt] = cur
                gscore[nxt] = tent
                heapq.heappush(pq, (tent + _h(nxt, g), tent, nxt))
    return [start_mm, goal_mm]
