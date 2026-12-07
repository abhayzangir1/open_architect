"""Tier-1 Read-Only Vastu Shastra (9-Zone Mandala & 32 Padas), Orientation/OTS Daylight (sDA) & Lux Verifier (<15ms)."""
from __future__ import annotations

import math
import time

from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.schema import RealizedBIM, SiteSpec, ToolRecoveryError
from aec_core.packs_loader import load_vastu_pack
from shapely.geometry import Polygon

from aec_verifiers.common import VerifierReport, get_wall_endpoints, make_recovery_error


def _cardinal_sector(
    dx: float,
    dy: float,
    north_deg: float,
    *,
    center_tol_mm: float = 1200.0,
) -> str:
    if math.hypot(dx, dy) < center_tol_mm:
        return "CENTER"
    ang = (math.degrees(math.atan2(dy, dx)) + north_deg) % 360.0
    if 67.5 <= ang < 112.5:
        return "N"
    if 22.5 <= ang < 67.5:
        return "NE"
    if ang < 22.5 or ang >= 337.5:
        return "E"
    if 292.5 <= ang < 337.5:
        return "SE"
    if 247.5 <= ang < 292.5:
        return "S"
    if 202.5 <= ang < 247.5:
        return "SW"
    if 157.5 <= ang < 202.5:
        return "W"
    return "NW"


def _effective_north_deg(site: SiteSpec | None) -> float:
    if site is None:
        return 0.0
    north_deg = float(site.north_angle_deg)
    coords = list(site.plot_polygon_mm)
    plot_axis_deg = 0.0
    if len(coords) >= 3:
        fi = max(0, min(len(coords) - 1, site.frontage_edge_index))
        p0, p1 = coords[fi], coords[(fi + 1) % len(coords)]
        plot_axis_deg = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    if site.diagonal_vastu_policy == "align_plot":
        snapped = round((plot_axis_deg + north_deg) / 90.0) * 90.0
        return snapped - plot_axis_deg
    return north_deg


def verify_vastu_and_daylight(
    bim: RealizedBIM,
    *,
    site: SiteSpec | None = None,
) -> VerifierReport:
    """Pure read-only audit of 9-zone Vastu Mandala, 32 entrance padas, orientation/OTS daylight (sDA %), WWR & lux."""
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    if not bim.spaces:
        return VerifierReport(
            verifier_name="vastu_daylight",
            passed=True,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    vastu = load_vastu_pack()
    eff_north_deg = _effective_north_deg(site)
    vastu_mode = site.vastu_mode if site else "advisory"
    policy = site.diagonal_vastu_policy if site else "align_plot"

    pts = [p for sp in bim.spaces.values() for p in sp.polygon_mm]
    min_x = min(p[0] for p in pts)
    max_x = max(p[0] for p in pts)
    min_y = min(p[1] for p in pts)
    max_y = max(p[1] for p in pts)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    footprint_w = max(1000.0, float(max_x - min_x))
    footprint_d = max(1000.0, float(max_y - min_y))
    center_tol_mm = max(1200.0, 0.14 * min(footprint_w, footprint_d))

    # Scope guard for strict Vastu on narrow sites
    effective_mode = vastu_mode
    min_strict_w_m = float(vastu.scope_guard.get("strict_min_buildable_width_m", 6.0))
    check_w_m = min(footprint_w, footprint_d) / 1000.0
    if site and len(site.plot_polygon_mm) >= 3:
        pb = Polygon(site.plot_polygon_mm).bounds
        plot_min_m = min(pb[2] - pb[0], pb[3] - pb[1]) / 1000.0
        check_w_m = min(check_w_m, plot_min_m) if check_w_m > 0 else plot_min_m
    if vastu_mode == "strict" and check_w_m < min_strict_w_m:
        effective_mode = "advisory"
        errors.append(
            make_recovery_error(
                "VASTU_SCOPE_GUARD",
                blocking=False,
                measured_value=round(check_w_m, 2),
                required_value=min_strict_w_m,
                recovery_hint=(
                    f"Width {check_w_m:.2f}m < {min_strict_w_m:.1f}m; strict Vastu auto-downgraded to advisory."
                ),
            )
        )

    # Exterior walls & OTS areas
    ots_area_by_id: dict[str, float] = {
        sid: max(1.0, sp.area_sqm) for sid, sp in bim.spaces.items() if sp.room_type == "ots"
    }
    ext_wall_by_space: dict[str, float] = {}
    for w in bim.walls.values():
        if w.wall_type == "open_bay":
            continue
        if w.left_space_id and w.right_space_id is None:
            ext_wall_by_space[w.left_space_id] = ext_wall_by_space.get(w.left_space_id, 0.0) + (w.length_mm / 1000.0) * 3.0
        elif w.right_space_id and w.left_space_id is None:
            ext_wall_by_space[w.right_space_id] = ext_wall_by_space.get(w.right_space_id, 0.0) + (w.length_mm / 1000.0) * 3.0

    # Window areas + orientation & OTS daylight weighting
    win_by_space: dict[str, float] = {}
    weighted_win_by_space: dict[str, float] = {}
    chajja_mm = float(bim.exterior_spec.sunshade_chajja_mm) if bim.exterior_spec else 450.0
    shading_factor = max(0.75, 1.0 - 0.15 * (chajja_mm / 1000.0))

    for op in bim.openings.values():
        if op.opening_type not in {"window", "ventilator", "sliding_door"}:
            continue
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        is_ext = w.left_space_id is None or w.right_space_id is None
        adj_ots_id = None
        if w.left_space_id in ots_area_by_id:
            adj_ots_id = w.left_space_id
        elif w.right_space_id in ots_area_by_id:
            adj_ots_id = w.right_space_id
        if op.opening_type == "sliding_door" and not is_ext and adj_ots_id is None:
            continue

        a_m2 = (op.width_mm * op.height_mm) / 1_000_000.0
        if op.opening_type == "sliding_door":
            a_m2 *= 0.67

        va, vb = get_wall_endpoints(bim, w)
        for sid in (w.left_space_id, w.right_space_id):
            if not sid or sid in ots_area_by_id:
                continue
            win_by_space[sid] = win_by_space.get(sid, 0.0) + a_m2

            orient_mult = 1.0
            if va and vb and sid in bim.spaces and len(bim.spaces[sid].polygon_mm) >= 3:
                sp_c = Polygon(bim.spaces[sid].polygon_mm).centroid
                dx_w, dy_w = float(vb.x_mm - va.x_mm), float(vb.y_mm - va.y_mm)
                elen = max(1.0, math.hypot(dx_w, dy_w))
                nx, ny = -dy_w / elen, dx_w / elen
                mx, my = (va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5
                if (mx - sp_c.x) * nx + (my - sp_c.y) * ny < 0:
                    nx, ny = -nx, -ny
                ang = (math.degrees(math.atan2(ny, nx)) + eff_north_deg) % 360.0
                if 22.5 <= ang <= 157.5 or ang >= 337.5:  # N / NE / E diffuse daylight bonus
                    orient_mult = 1.10
                elif 157.5 < ang < 247.5:  # W / SW glare penalty
                    orient_mult = 0.90

            ots_mult = 1.0
            if adj_ots_id is not None:
                ots_mult = min(1.0, max(0.55, ots_area_by_id[adj_ots_id] / 4.0))

            weighted_win_by_space[sid] = weighted_win_by_space.get(sid, 0.0) + a_m2 * orient_mult * ots_mult * shading_factor

    vastu_hits = 0.0
    vastu_checks = 0
    sda_scores: list[float] = []
    space_sectors: dict[str, str] = {}

    lumens_by_space: dict[str, float] = {}
    for lt in bim.lighting.values():
        lumens_by_space[lt.space_id] = lumens_by_space.get(lt.space_id, 0.0) + lt.lumens

    for sid, sp in bim.spaces.items():
        if sp.room_type == "ots" or len(sp.polygon_mm) < 3:
            continue
        poly = Polygon(sp.polygon_mm)
        sx, sy = poly.centroid.x, poly.centroid.y
        sec = _cardinal_sector(sx - cx, sy - cy, eff_north_deg, center_tol_mm=center_tol_mm)
        space_sectors[sid] = sec

        # Read-only Vastu evaluation against packs/rates/vastu_rules.json
        rt = sp.room_type.lower()
        weights = vastu.room_zone_weights.get(rt)
        if vastu_mode != "off" and weights is not None:
            w_val = weights.get(sec, 0)
            vastu_checks += 1
            if w_val >= 0:
                vastu_hits += 1.0 if w_val >= 4 else 0.75
            else:
                preferred = sorted((z for z, wt in weights.items() if wt >= 6), key=lambda z: -weights[z])
                pref_txt = "/".join(preferred) if preferred else "N/E/NE"
                errors.append(
                    make_recovery_error(
                        "VASTU_QUADRANT_ADVISORY",
                        blocking=(effective_mode == "strict" and w_val <= -6),
                        element_id=sid,
                        measured_value=float(w_val),
                        recovery_hint=f"{sp.label} ({rt}) sits in {sec} (weight {w_val}); ideal Vastu sector is {pref_txt}.",
                    )
                )

            if sec == "CENTER" and rt in {"bathroom", "wc", "staircase"}:
                errors.append(
                    make_recovery_error(
                        "VASTU_BRAHMASTHAN_VIOLATION",
                        blocking=(effective_mode == "strict"),
                        element_id=sid,
                        recovery_hint=f"Avoid {rt} '{sid}' inside the central Brahmasthan zone (tol={center_tol_mm:.0f}mm).",
                    )
                )

        # Orientation & OTS-aware Daylight autonomy (sDA %)
        if rt in {"living", "dining", "master_bedroom", "bedroom", "study", "office", "cafe", "conference"}:
            w_m2 = win_by_space.get(sid, 0.0)
            w_eff = weighted_win_by_space.get(sid, 0.0)
            wfr_eff = w_eff / max(1.0, sp.area_sqm)
            sda = min(98.0, wfr_eff * 520.0)
            sda_scores.append(sda)
            if w_m2 <= 0.01 and sid in ext_wall_by_space:
                errors.append(
                    make_recovery_error(
                        "EXTERIOR_DAYLIGHT_MISSING",
                        blocking=True,
                        element_id=sid,
                        recovery_hint=f"Habitable space '{sid}' touches exterior wall without any daylight window.",
                    )
                )

        if bim.lighting:
            lux = lumens_by_space.get(sid, 0.0) / max(1.0, sp.area_sqm)
            if lux < 80.0:
                errors.append(
                    make_recovery_error(
                        "LOW_ARTIFICIAL_LUX",
                        blocking=False,
                        element_id=sid,
                        measured_value=round(lux, 1),
                        required_value=120.0,
                        recovery_hint=f"Space '{sid}' lighting {lux:.0f} lm/m² < 120 lm/m²; add ceiling downlights.",
                    )
                )

    # 32 Entrance Padas check for main_door openings
    main_door_padas: list[str] = []
    rad_n = math.radians(eff_north_deg)
    cos_n, sin_n = math.cos(rad_n), math.sin(rad_n)
    half_fw = max(500.0, footprint_w * 0.5)
    half_fd = max(500.0, footprint_d * 0.5)
    for oid, op in bim.openings.items():
        if op.opening_type != "main_door":
            continue
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        va, vb = get_wall_endpoints(bim, w)
        if not va or not vb:
            continue
        pts_w = discretize_wall_curve((va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm), kind=w.kind)
        dc, _tan, _norm = eval_curve_at_u(pts_w, op.u_pos)
        dx_d, dy_d = dc[0] - cx, dc[1] - cy
        rx_d = dx_d * cos_n - dy_d * sin_n
        ry_d = dx_d * sin_n + dy_d * cos_n
        ang = math.degrees(math.atan2(ry_d, rx_d)) % 360.0
        if 45.0 <= ang < 135.0:
            face = "N"
            t = (rx_d + half_fw) / (2.0 * half_fw)
        elif ang < 45.0 or ang >= 315.0:
            face = "E"
            t = (half_fd - ry_d) / (2.0 * half_fd)
        elif 225.0 <= ang < 315.0:
            face = "S"
            t = (half_fw - rx_d) / (2.0 * half_fw)
        else:
            face = "W"
            t = (ry_d + half_fd) / (2.0 * half_fd)
        pada_idx = max(0, min(7, int(max(0.0, min(0.999, t)) * 8)))
        padas = vastu.entrance_32_padas.get(face, [])
        if padas:
            pada_label = padas[pada_idx]
            main_door_padas.append(pada_label)
            if vastu_mode != "off" and "Avoid" in pada_label:
                errors.append(
                    make_recovery_error(
                        "VASTU_ENTRANCE_PADA_ADVISORY",
                        blocking=(effective_mode == "strict"),
                        element_id=oid,
                        recovery_hint=f"Main door '{oid}' falls in entrance pada {pada_label}; shift along {face} facade to an Auspicious pada.",
                    )
                )

    tot_win = sum(win_by_space.values())
    tot_ext = max(1.0, sum(ext_wall_by_space.values()))
    wwr_pct = round(min(90.0, (tot_win / tot_ext) * 100.0), 1)
    vastu_pct = round((vastu_hits / max(1, vastu_checks)) * 100.0, 1) if vastu_checks else 100.0
    mean_sda = round(sum(sda_scores) / max(1, len(sda_scores)), 1)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="vastu_daylight",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        warning_count=len(errors) - blocking,
        metrics={
            "vastu_mode": vastu_mode,
            "effective_vastu_mode": effective_mode,
            "diagonal_vastu_policy": policy,
            "effective_north_deg": round(eff_north_deg, 1),
            "center_tolerance_mm": round(center_tol_mm, 1),
            "vastu_score_pct": vastu_pct,
            "mean_sda_pct": mean_sda,
            "wwr_pct": wwr_pct,
            "lighting_fixtures": len(bim.lighting),
            "space_sectors": space_sectors,
            "main_door_padas": main_door_padas,
        },
        errors=errors,
    )
