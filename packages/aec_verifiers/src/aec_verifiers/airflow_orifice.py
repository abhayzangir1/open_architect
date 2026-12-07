"""Tier-1 Multi-Zone Orifice Airflow (ACH), Cross-Ventilation & Sabine Acoustics (pyroomacoustics)."""
from __future__ import annotations

import math
import time

import pyroomacoustics as pra
from aec_core.ir.schema import RealizedBIM, ToolRecoveryError
from shapely.geometry import Polygon

from aec_verifiers.common import VerifierReport, get_wall_endpoints, make_recovery_error

_HABITABLE_TYPES = {"living", "master_bedroom", "bedroom", "study", "dining"}
_WET_EXHAUST_TYPES = {"bathroom", "wc", "utility"}


def verify_airflow_and_acoustics(
    bim: RealizedBIM,
    *,
    wind_speed_ms: float = 3.2,
) -> VerifierReport:
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    if not bim.spaces:
        return VerifierReport(
            verifier_name="airflow_acoustics",
            passed=True,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    ots_ids = {sid for sid, sp in bim.spaces.items() if sp.room_type == "ots"}

    # Precompute window/ventilator areas & outward wall normals per space, plus door/open_bay adjacency
    win_area_by_space: dict[str, float] = {sid: 0.0 for sid in bim.spaces}
    win_normals_by_space: dict[str, list[tuple[float, float]]] = {sid: [] for sid in bim.spaces}
    ots_linked_spaces: set[str] = set()
    adj_spaces: dict[str, set[str]] = {sid: set() for sid in bim.spaces}

    space_centroids: dict[str, tuple[float, float]] = {}
    for sid, sp in bim.spaces.items():
        if len(sp.polygon_mm) >= 3:
            c = Polygon(sp.polygon_mm).centroid
            space_centroids[sid] = (float(c.x), float(c.y))
        else:
            space_centroids[sid] = (0.0, 0.0)

    for w in bim.walls.values():
        if w.wall_type == "open_bay" and w.left_space_id and w.right_space_id:
            if w.left_space_id in adj_spaces and w.right_space_id in adj_spaces:
                adj_spaces[w.left_space_id].add(w.right_space_id)
                adj_spaces[w.right_space_id].add(w.left_space_id)
            other_sid: str | None = None
            if w.left_space_id in ots_ids and w.right_space_id not in ots_ids:
                other_sid = w.right_space_id
            elif w.right_space_id in ots_ids and w.left_space_id not in ots_ids:
                other_sid = w.left_space_id
            if other_sid and other_sid in win_area_by_space:
                ots_linked_spaces.add(other_sid)
                eff_h_m = min(2.4, max(1.8, (w.z_max_mm - w.z_min_mm) / 1000.0))
                eff_w_m = max(0.6, w.length_mm / 1000.0)
                win_area_by_space[other_sid] += 0.5 * eff_w_m * eff_h_m
                va, vb = get_wall_endpoints(bim, w)
                if va and vb:
                    dx = float(vb.x_mm - va.x_mm)
                    dy = float(vb.y_mm - va.y_mm)
                    elen = max(1.0, math.hypot(dx, dy))
                    nx, ny = -dy / elen, dx / elen
                    mx, my = (va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5
                    scx, scy = space_centroids.get(other_sid, (0.0, 0.0))
                    if (mx - scx) * nx + (my - scy) * ny < 0:
                        nx, ny = -nx, -ny
                    win_normals_by_space[other_sid].append((nx, ny))

    for op in bim.openings.values():
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        if "door" in op.opening_type:
            if w.left_space_id and w.right_space_id:
                if w.left_space_id in adj_spaces and w.right_space_id in adj_spaces:
                    adj_spaces[w.left_space_id].add(w.right_space_id)
                    adj_spaces[w.right_space_id].add(w.left_space_id)
                if w.left_space_id in ots_ids and w.right_space_id not in ots_ids:
                    ots_linked_spaces.add(w.right_space_id)
                elif w.right_space_id in ots_ids and w.left_space_id not in ots_ids:
                    ots_linked_spaces.add(w.left_space_id)
            elif len(op.connects_spaces) >= 2:
                sa, sb = op.connects_spaces[0], op.connects_spaces[1]
                if sa in adj_spaces and sb in adj_spaces:
                    adj_spaces[sa].add(sb)
                    adj_spaces[sb].add(sa)
                if sa in ots_ids and sb not in ots_ids:
                    ots_linked_spaces.add(sb)
                elif sb in ots_ids and sa not in ots_ids:
                    ots_linked_spaces.add(sa)

        is_operable_vent = op.opening_type in {"window", "ventilator"}
        if op.opening_type == "sliding_door":
            is_ext_or_ots = (
                w.left_space_id is None
                or w.right_space_id is None
                or (w.left_space_id in ots_ids)
                or (w.right_space_id in ots_ids)
                or any(
                    adj in bim.spaces and bim.spaces[adj].room_type == "balcony"
                    for adj in (w.left_space_id, w.right_space_id)
                    if adj
                )
            )
            is_operable_vent = is_ext_or_ots
        if not is_operable_vent:
            continue

        area_m2 = (op.width_mm * op.height_mm) / 1_000_000.0
        if op.opening_type == "sliding_door":
            area_m2 *= 0.67

        va, vb = get_wall_endpoints(bim, w)
        owners = [sid for sid in (w.left_space_id, w.right_space_id) if sid and sid not in ots_ids]
        if not owners:
            owners = [sid for sid in op.connects_spaces if sid in win_area_by_space and sid not in ots_ids]

        touches_ots = (w.left_space_id in ots_ids) or (w.right_space_id in ots_ids)
        for sid in owners:
            if sid not in win_area_by_space:
                continue
            win_area_by_space[sid] += area_m2
            if touches_ots:
                ots_linked_spaces.add(sid)
            if va and vb:
                dx = float(vb.x_mm - va.x_mm)
                dy = float(vb.y_mm - va.y_mm)
                elen = max(1.0, math.hypot(dx, dy))
                nx, ny = -dy / elen, dx / elen
                mx, my = (va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5
                scx, scy = space_centroids.get(sid, (0.0, 0.0))
                if (mx - scx) * nx + (my - scy) * ny < 0:
                    nx, ny = -nx, -ny
                win_normals_by_space[sid].append((nx, ny))

    eval_spaces = [
        sp
        for sp in bim.spaces.values()
        if sp.room_type in (_HABITABLE_TYPES | {"kitchen"} | _WET_EXHAUST_TYPES)
    ]
    total_ach_samples: list[float] = []
    rt60_samples: list[float] = []
    cross_vent_count = 0
    dual_aspect_count = 0
    single_aspect_count = 0
    low_ach_count = 0
    habitable_or_kitchen_count = 0

    for sp in eval_spaces:
        sid = sp.space_id
        rt = sp.room_type
        win_area = win_area_by_space.get(sid, 0.0)
        vol_m3 = max(10.0, sp.area_sqm * max(2.4, (sp.z_max_mm - sp.z_min_mm) / 1000.0))

        # Orifice airflow Q = Cd * A_eff * sqrt(2 * dP / rho)
        a_eff = 0.5 * win_area
        dp = 0.5 * 1.2 * ((0.4 * wind_speed_ms) ** 2)
        q_m3s = 0.62 * a_eff * math.sqrt(2.0 * dp / 1.2)
        ach = (q_m3s * 3600.0) / vol_m3

        if rt in (_HABITABLE_TYPES | {"kitchen"}):
            habitable_or_kitchen_count += 1
            total_ach_samples.append(ach)

        # 1. Zero-window checks
        if win_area <= 0.01:
            if rt in _HABITABLE_TYPES:
                errors.append(
                    make_recovery_error(
                        "WINDOWLESS_HABITABLE_SPACE",
                        blocking=True,
                        element_id=sid,
                        measured_value=0.0,
                        required_value=1.0,
                        recovery_hint=f"Habitable {rt} '{sid}' has zero exterior/OTS windows; add operable window or OTS shaft.",
                    )
                )
            elif rt == "kitchen":
                has_vent_neighbor = any(win_area_by_space.get(nb, 0.0) > 0.01 for nb in adj_spaces.get(sid, set()))
                if has_vent_neighbor:
                    errors.append(
                        make_recovery_error(
                            "MECHANICAL_EXHAUST_REQUIRED",
                            blocking=False,
                            element_id=sid,
                            recovery_hint=f"Kitchen '{sid}' has no exterior window; provide >= 12 ACH ducted hood/exhaust via adjacent ventilated room.",
                        )
                    )
                else:
                    errors.append(
                        make_recovery_error(
                            "WINDOWLESS_HABITABLE_SPACE",
                            blocking=True,
                            element_id=sid,
                            measured_value=0.0,
                            required_value=1.0,
                            recovery_hint=f"Isolated kitchen '{sid}' has zero ventilation path; add exterior/OTS window or connect to ventilated space.",
                        )
                    )
            elif rt in _WET_EXHAUST_TYPES:
                errors.append(
                    make_recovery_error(
                        "MECHANICAL_EXHAUST_REQUIRED",
                        blocking=False,
                        element_id=sid,
                        recovery_hint=f"Wet room '{sid}' has no window/ventilator; provide mechanical exhaust fan to shaft/exterior.",
                    )
                )
        elif rt in (_HABITABLE_TYPES | {"kitchen"}):
            if ach < 1.5:
                low_ach_count += 1
                errors.append(
                    make_recovery_error(
                        "LOW_NATURAL_VENTILATION_ACH",
                        blocking=False,
                        element_id=sid,
                        measured_value=round(ach, 2),
                        required_value=1.5,
                        recovery_hint=f"Increase openable window area in '{sid}' (ACH={ach:.2f} < 1.5).",
                    )
                )

            # 2. Cross-ventilation check: |dot(n1, n2)| < 0.7 across >=2 windows, OR OTS/door flow path
            normals = win_normals_by_space.get(sid, [])
            has_multi_angle = any(
                abs(normals[i][0] * normals[j][0] + normals[i][1] * normals[j][1]) < 0.7
                for i in range(len(normals))
                for j in range(i + 1, len(normals))
            )
            has_door_flow = any(
                (win_area_by_space.get(nb, 0.0) > 0.01 or nb in ots_ids)
                for nb in adj_spaces.get(sid, set())
            )
            if has_multi_angle:
                dual_aspect_count += 1
            has_cross = has_multi_angle or (sid in ots_linked_spaces) or has_door_flow
            if has_cross:
                cross_vent_count += 1
            else:
                single_aspect_count += 1
                errors.append(
                    make_recovery_error(
                        "SINGLE_ASPECT_VENTILATION",
                        blocking=False,
                        element_id=sid,
                        recovery_hint=f"Space '{sid}' has single-aspect ventilation; add cross-orientation window, OTS, or opposite door flow.",
                    )
                )

        # 3. Real room aspect ratios in pyroomacoustics ShoeBox (preserving area_sqm)
        if rt in (_HABITABLE_TYPES | {"kitchen"}):
            h_m = max(2.5, (sp.z_max_mm - sp.z_min_mm) / 1000.0)
            if len(sp.polygon_mm) >= 3:
                b = Polygon(sp.polygon_mm).bounds
                bw = max(1.2, (b[2] - b[0]) / 1000.0)
                bd = max(1.2, (b[3] - b[1]) / 1000.0)
                scale = math.sqrt(max(1.0, sp.area_sqm) / max(1.0, bw * bd))
                lx_m = max(1.5, bw * scale)
                ly_m = max(1.5, bd * scale)
            else:
                side = math.sqrt(max(4.0, sp.area_sqm))
                lx_m, ly_m = side, side
            room = pra.ShoeBox(
                [lx_m, ly_m, h_m],
                fs=16000,
                materials=pra.Material(0.18),
                max_order=2,
            )
            rt60 = float(room.rt60_theory(formula="sabine"))
            rt60_samples.append(rt60)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="airflow_acoustics",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        warning_count=len(errors) - blocking,
        metrics={
            "mean_ach": round(sum(total_ach_samples) / max(1, len(total_ach_samples)), 2),
            "mean_rt60_s": round(sum(rt60_samples) / max(1, len(rt60_samples)), 2),
            "spaces_evaluated": habitable_or_kitchen_count,
            "cross_ventilated_rooms": cross_vent_count,
            "cross_ventilation_pct": round((cross_vent_count / max(1, habitable_or_kitchen_count)) * 100.0, 1),
            "dual_aspect_rooms": dual_aspect_count,
            "ots_linked_rooms": len(ots_linked_spaces),
            "single_aspect_rooms": single_aspect_count,
            "low_ach_rooms": low_ach_count,
        },
        errors=errors,
    )
