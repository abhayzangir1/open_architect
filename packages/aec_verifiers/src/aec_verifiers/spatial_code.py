"""Tier-1 Spatial & Regulatory Code Verifier (<15ms).

Uses unified packs_loader (resolve_packs_dir + resolve_site_regulations), honors
site.custom_bylaws, plot_tiers, road_width_far_caps, geometric footprint-vs-setback
containment, staircase riser/tread/flight-width/headroom validation, egress travel
distance via rustworkx shortest path, and FAR / ground coverage.
"""
from __future__ import annotations

import math
import time
from typing import Any

import rustworkx as rx
from aec_core.ir.arrangement_dcel import (
    verify_level_connectivity,
    verify_multifloor_stair_connectivity,
)
from aec_core.ir.schema import RealizedBIM, SiteSpec, ToolRecoveryError
from aec_core.packs_loader import (
    ResolvedRegulationParams,
    load_code_pack_dict,
    resolve_site_regulations,
)
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from aec_verifiers.common import VerifierReport, make_recovery_error


def load_code_pack(code_id: str) -> dict[str, Any]:
    """Load unified building code pack dict using resolve_packs_dir()."""
    return load_code_pack_dict(code_id)


def _compute_setback_polygon_mm(site: SiteSpec, regs: ResolvedRegulationParams) -> Polygon:
    """Compute geometric buildable setback polygon from plot_polygon_mm + tiered regulations."""
    raw_coords = list(site.plot_polygon_mm)
    if len(raw_coords) < 3:
        return Polygon()
    plot_poly = Polygon(raw_coords)
    if not plot_poly.is_valid:
        plot_poly = plot_poly.buffer(0)
    if plot_poly.is_empty or plot_poly.area <= 0:
        return Polygon()
    plot_poly = orient(plot_poly, sign=1.0)
    coords = list(plot_poly.exterior.coords)[:-1]
    n = len(coords)

    rf_idx = max(0, min(len(raw_coords) - 1, site.frontage_edge_index))
    rp0, rp1 = raw_coords[rf_idx], raw_coords[(rf_idx + 1) % len(raw_coords)]
    req_mid = ((rp0[0] + rp1[0]) * 0.5, (rp0[1] + rp1[1]) * 0.5)

    def _closest_edge(mid_pt: tuple[float, float]) -> int:
        return min(
            range(n),
            key=lambda i: math.hypot(
                (coords[i][0] + coords[(i + 1) % n][0]) * 0.5 - mid_pt[0],
                (coords[i][1] + coords[(i + 1) % n][1]) * 0.5 - mid_pt[1],
            ),
        )

    f_idx = _closest_edge(req_mid)
    add_idxs: set[int] = set()
    for a_idx in site.additional_road_edges:
        ai = max(0, min(len(raw_coords) - 1, int(a_idx)))
        if ai != rf_idx:
            ap0, ap1 = raw_coords[ai], raw_coords[(ai + 1) % len(raw_coords)]
            add_idxs.add(_closest_edge(((ap0[0] + ap1[0]) * 0.5, (ap0[1] + ap1[1]) * 0.5)))
    add_idxs.discard(f_idx)

    # Local frame aligned to frontage edge so left/right/front/rear map deterministically
    p0, p1 = coords[f_idx], coords[(f_idx + 1) % n]
    axis_rad = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
    ca, sa = math.cos(-axis_rad), math.sin(-axis_rad)

    def _to_local(pt: tuple[float, float]) -> tuple[float, float]:
        dx, dy = pt[0] - p0[0], pt[1] - p0[1]
        return dx * ca - dy * sa, dx * sa + dy * ca

    lpts = [_to_local(pt) for pt in coords]
    lpoly = orient(Polygon(lpts), sign=1.0)
    _, min_ly, _, max_ly = lpoly.bounds
    if abs(min_ly) > abs(max_ly) and min_ly < -100:
        axis_rad += math.pi
        ca, sa = math.cos(-axis_rad), math.sin(-axis_rad)
        lpts = [_to_local(pt) for pt in coords]
        lpoly = orient(Polygon(lpts), sign=1.0)
    lcoords = list(lpoly.exterior.coords)[:-1]
    ln = len(lcoords)
    lf_idx = min(
        range(ln),
        key=lambda i: math.hypot(
            (lcoords[i][0] + lcoords[(i + 1) % ln][0]) * 0.5 - _to_local(req_mid)[0],
            (lcoords[i][1] + lcoords[(i + 1) % ln][1]) * 0.5 - _to_local(req_mid)[1],
        ),
    )

    sb_front = round(regs.front_setback_m * 1000)
    sb_rear = round(regs.rear_setback_m * 1000)
    sb_left = round(regs.left_setback_m * 1000)
    sb_right = round(regs.right_setback_m * 1000)
    sb_sec = round(regs.secondary_road_setback_m * 1000)

    is_convex = abs(lpoly.convex_hull.area - lpoly.area) <= max(10_000.0, lpoly.area * 0.002)
    min_side = min(sb_front, sb_rear, sb_left, sb_right)
    buildable_local = lpoly if is_convex else (lpoly.buffer(-min_side, join_style=2) if min_side > 0 else lpoly)

    def _inward_hp(a: tuple[float, float], b: tuple[float, float], inset_mm: float) -> Polygon | None:
        dx, dy = b[0] - a[0], b[1] - a[1]
        elen = math.hypot(dx, dy)
        if elen < 1.0:
            return None
        tx, ty = dx / elen, dy / elen
        inx, iny = -ty, tx
        bx, by = a[0] + inx * inset_mm, a[1] + iny * inset_mm
        span = 2_000_000.0
        return Polygon(
            [
                (bx - tx * span, by - ty * span),
                (bx + tx * span, by + ty * span),
                (bx + tx * span + inx * span, by + ty * span + iny * span),
                (bx - tx * span + inx * span, by - ty * span + iny * span),
            ]
        )

    for i in range(ln):
        ea, eb = lcoords[i], lcoords[(i + 1) % ln]
        dx, dy = eb[0] - ea[0], eb[1] - ea[1]
        elen = math.hypot(dx, dy)
        if elen < 1.0:
            continue
        tx, ty = dx / elen, dy / elen
        inx, iny = -ty, tx
        if i == lf_idx:
            sb_mm = sb_front
        else:
            sx = sb_left if inx >= 0 else sb_right
            sy = sb_front if iny >= 0 else sb_rear
            base_sb = round(math.hypot(inx * sx, iny * sy))
            sb_mm = max(base_sb, sb_sec) if i in add_idxs else base_sb
        if sb_mm <= 0:
            continue
        if is_convex:
            hp = _inward_hp(ea, eb, float(sb_mm))
            if hp is not None:
                buildable_local = buildable_local.intersection(hp)
        elif sb_mm > min_side or i in add_idxs or i == lf_idx:
            strip = LineString([ea, eb]).buffer(float(sb_mm), cap_style=2, join_style=2)
            buildable_local = buildable_local.difference(strip)

    if buildable_local.is_empty:
        return Polygon()
    if buildable_local.geom_type == "MultiPolygon":
        buildable_local = max(buildable_local.geoms, key=lambda g: g.area)

    # Transform back to world coordinates
    cb, sb_ang = math.cos(axis_rad), math.sin(axis_rad)
    world_pts = [
        (p0[0] + lx * cb - ly * sb_ang, p0[1] + lx * sb_ang + ly * cb)
        for lx, ly in list(buildable_local.exterior.coords)[:-1]
    ]
    return Polygon(world_pts)


def verify_spatial_and_code(
    bim: RealizedBIM,
    *,
    site: SiteSpec | None = None,
    code_id: str | None = None,
) -> VerifierReport:
    t0 = time.perf_counter()
    eff_code = code_id or (site.dcr_pack_id if site else "NBC_INDIA_2016")
    cfg = load_code_pack(eff_code)
    errors: list[ToolRecoveryError] = []

    plot_poly = Polygon()
    plot_area_sqm = 200.0
    if site and site.plot_polygon_mm and len(site.plot_polygon_mm) >= 3:
        plot_poly = Polygon(site.plot_polygon_mm)
        if not plot_poly.is_valid:
            plot_poly = plot_poly.buffer(0)
        if plot_poly.is_valid and plot_poly.area > 0:
            plot_area_sqm = plot_poly.area / 1_000_000.0

    regs: ResolvedRegulationParams | None = None
    if site is not None:
        site_for_regs = site if code_id is None else site.model_copy(update={"dcr_pack_id": code_id})
        regs = resolve_site_regulations(site_for_regs, plot_area_sqm)

    # 1. Room areas & minimum inscribed widths (honoring tiered room_minimums when site is provided)
    hab_req = cfg["habitable_room"]
    kit_req = cfg["kitchen"]
    bath_req = cfg["bathroom"]
    corr_req = cfg["corridor"]

    for sid, sp in bim.spaces.items():
        if sp.room_type in {"ots", "parking"}:
            continue
        rt = sp.room_type
        tier_min = regs.room_minimums.get(rt) if regs else None
        if tier_min is not None:
            min_area = float(tier_min.min_area_sqm)
            min_w_mm = round(tier_min.min_width_m * 1000)
            if rt == "staircase" and any(c.stair_kind == "straight" for c in bim.cores.values()):
                min_w_mm = round(regs.nbc_rules.stair_min_flight_width_m * 1000) + 100
        elif rt in {"living", "master_bedroom", "bedroom", "study", "dining"}:
            min_area = float(hab_req["min_area_sqm"])
            min_w_mm = int(hab_req["min_width_mm"])
        elif rt == "kitchen":
            min_area = float(kit_req["min_area_sqm"])
            min_w_mm = int(kit_req["min_width_mm"])
        elif rt in {"bathroom", "wc"}:
            min_area = float(bath_req["min_area_sqm"]) if rt == "bathroom" else 1.1
            min_w_mm = int(bath_req["min_width_mm"]) if rt == "bathroom" else 900
        elif rt in {"corridor", "foyer"}:
            min_area = 0.0
            min_w_mm = int(corr_req["min_width_mm"])
        else:
            continue

        if min_area > 0 and sp.area_sqm + 0.01 < min_area:
            err_code = "MIN_KITCHEN_AREA" if rt == "kitchen" else ("MIN_BATH_AREA" if rt == "bathroom" else "MIN_ROOM_AREA")
            errors.append(
                make_recovery_error(
                    err_code,
                    blocking=True,
                    element_id=sid,
                    measured_value=sp.area_sqm,
                    required_value=min_area,
                    recovery_hint=f"Expand {rt} '{sid}' to >= {min_area:.1f} sqm.",
                )
            )
        if min_w_mm > 0 and sp.min_inscribed_width_mm and sp.min_inscribed_width_mm < min_w_mm:
            err_code = "MIN_CORRIDOR_WIDTH" if rt in {"corridor", "foyer"} else "MIN_ROOM_WIDTH"
            errors.append(
                make_recovery_error(
                    err_code,
                    blocking=True,
                    element_id=sid,
                    measured_value=float(sp.min_inscribed_width_mm),
                    required_value=float(min_w_mm),
                    recovery_hint=f"Widen '{sid}' so minimum clear width >= {min_w_mm} mm.",
                )
            )
        if rt in {"living", "dining", "master_bedroom", "bedroom", "study", "kitchen"} and len(sp.polygon_mm) >= 3:
            sp_poly = Polygon(sp.polygon_mm)
            if not sp_poly.is_valid:
                sp_poly = sp_poly.buffer(0)
            if not sp_poly.is_empty:
                mrr = sp_poly.minimum_rotated_rectangle
                mcoords = list(mrr.exterior.coords)[:-1] if hasattr(mrr, "exterior") and not mrr.is_empty else []
                if len(mcoords) >= 4:
                    e1 = math.hypot(mcoords[1][0] - mcoords[0][0], mcoords[1][1] - mcoords[0][1])
                    e2 = math.hypot(mcoords[2][0] - mcoords[1][0], mcoords[2][1] - mcoords[1][1])
                    max_span_mm = max(e1, e2)
                    fallback_min_w = min(e1, e2)
                else:
                    sb_b = sp_poly.bounds
                    max_span_mm = max(sb_b[2] - sb_b[0], sb_b[3] - sb_b[1])
                    fallback_min_w = min(sb_b[2] - sb_b[0], sb_b[3] - sb_b[1])
                eff_min_w = float(sp.min_inscribed_width_mm) if sp.min_inscribed_width_mm > 0 else fallback_min_w
                aspect_ratio = max_span_mm / max(1.0, eff_min_w)
                if aspect_ratio > 3.5:
                    extreme_sliver = aspect_ratio > 4.0
                    errors.append(
                        make_recovery_error(
                            "HABITABLE_ROOM_PROPORTION_SKEWED",
                            blocking=extreme_sliver,
                            element_id=sid,
                            measured_value=round(aspect_ratio, 2),
                            required_value=3.5,
                            recovery_hint=(
                                f"Re-proportion {rt} '{sid}' (aspect ratio {aspect_ratio:.2f} > "
                                f"{'4.0' if extreme_sliver else '3.5'}); widen narrow dimension."
                            ),
                        )
                    )

    # 2. Door widths & window ventilation ratios
    egress_cfg = cfg["egress"]
    win_area_by_space: dict[str, float] = {sid: 0.0 for sid in bim.spaces}
    for oid, op in bim.openings.items():
        if op.opening_type == "main_door" and op.width_mm < int(egress_cfg["min_main_door_width_mm"]):
            errors.append(
                make_recovery_error(
                    "MIN_MAIN_DOOR_WIDTH",
                    blocking=True,
                    element_id=oid,
                    measured_value=float(op.width_mm),
                    required_value=float(egress_cfg["min_main_door_width_mm"]),
                    recovery_hint=f"Increase main door '{oid}' width to >= {egress_cfg['min_main_door_width_mm']} mm.",
                )
            )
        elif op.opening_type == "room_door" and op.width_mm < int(egress_cfg["min_habitable_door_width_mm"]):
            errors.append(
                make_recovery_error(
                    "MIN_DOOR_WIDTH",
                    blocking=True,
                    element_id=oid,
                    measured_value=float(op.width_mm),
                    required_value=float(egress_cfg["min_habitable_door_width_mm"]),
                    recovery_hint=f"Increase door '{oid}' width to >= {egress_cfg['min_habitable_door_width_mm']} mm.",
                )
            )
        elif op.opening_type == "bath_door" and op.width_mm < int(egress_cfg["min_bath_door_width_mm"]):
            errors.append(
                make_recovery_error(
                    "MIN_BATH_DOOR_WIDTH",
                    blocking=True,
                    element_id=oid,
                    measured_value=float(op.width_mm),
                    required_value=float(egress_cfg["min_bath_door_width_mm"]),
                    recovery_hint=f"Increase bathroom door '{oid}' width to >= {egress_cfg['min_bath_door_width_mm']} mm.",
                )
            )
        elif op.opening_type in {"window", "ventilator", "sliding_door"}:
            w = bim.walls.get(op.wall_id)
            if op.opening_type in {"window", "ventilator"} and w is not None:
                is_ext_or_ots = (
                    w.left_space_id is None
                    or w.right_space_id is None
                    or (w.left_space_id in bim.spaces and bim.spaces[w.left_space_id].room_type == "ots")
                    or (w.right_space_id in bim.spaces and bim.spaces[w.right_space_id].room_type == "ots")
                )
                if not is_ext_or_ots:
                    errors.append(
                        make_recovery_error(
                            "INTERIOR_WALL_WINDOW",
                            blocking=True,
                            element_id=oid,
                            conflict_ids=[oid, w.wall_id],
                            recovery_hint=f"Window '{oid}' is placed on internal partition '{w.wall_id}'; relocate to an exterior or OTS wall.",
                        )
                    )
            area_sqm = (op.width_mm * op.height_mm) / 1_000_000.0
            if op.opening_type == "sliding_door":
                # Only count exterior/balcony/OTS sliding doors as 67% openable glazing
                is_ext_slider = w is None or w.left_space_id is None or w.right_space_id is None
                if not is_ext_slider and w is not None:
                    for adj in (w.left_space_id, w.right_space_id):
                        if adj and adj in bim.spaces and bim.spaces[adj].room_type in {"ots", "balcony"}:
                            is_ext_slider = True
                if not is_ext_slider:
                    continue
                area_sqm *= 0.67
            if w:
                for sid in (w.left_space_id, w.right_space_id):
                    if sid and sid in win_area_by_space:
                        win_area_by_space[sid] += area_sqm

    min_wfr = (
        float(regs.nbc_rules.min_openable_window_ratio_pct) / 100.0
        if regs is not None
        else float(cfg["ventilation"]["min_window_to_floor_ratio"])
    )
    for sid, sp in bim.spaces.items():
        if sp.room_type in {"living", "master_bedroom", "bedroom", "study", "kitchen"} and sp.area_sqm > 0:
            ratio = win_area_by_space.get(sid, 0.0) / sp.area_sqm
            if ratio < min_wfr:
                errors.append(
                    make_recovery_error(
                        "DAYLIGHT_VENTILATION_RATIO",
                        blocking=False,
                        element_id=sid,
                        measured_value=round(ratio, 3),
                        required_value=min_wfr,
                        recovery_hint=(
                            f"Add or widen windows on exterior walls of '{sid}' "
                            f"(current WFR={ratio:.2f} < {min_wfr:.2f})."
                        ),
                    )
                )

    # 3. Connectivity & egress travel distance via rustworkx
    max_travel_m = float(egress_cfg["max_travel_distance_m"])
    for lv_id in bim.levels:
        lv_spaces = {sid: sp for sid, sp in bim.spaces.items() if sp.level_id == lv_id}
        lv_walls = {wid: w for wid, w in bim.walls.items() if w.level_id == lv_id}
        lv_ops = {oid: op for oid, op in bim.openings.items() if op.wall_id in lv_walls}
        ok_conn, unreached = verify_level_connectivity(
            lv_spaces,
            lv_walls,
            lv_ops,
            cores=bim.cores or None,
        )
        if not ok_conn:
            errors.append(
                make_recovery_error(
                    "DISCONNECTED_SPACE",
                    blocking=True,
                    element_id=unreached[0],
                    conflict_ids=unreached,
                    recovery_hint=f"Add door or open_bay connecting unreachable spaces {unreached} on {lv_id}.",
                )
            )

        if lv_spaces:
            g = rx.PyGraph()
            idx_map = {sid: g.add_node(sid) for sid in lv_spaces}
            centroids: dict[str, tuple[float, float]] = {}
            for sid, sp in lv_spaces.items():
                poly = Polygon(sp.polygon_mm)
                c = poly.centroid
                centroids[sid] = (float(c.x), float(c.y))

            def _add_edge(
                sa: str,
                sb: str,
                *,
                graph: rx.PyGraph = g,
                imap: dict[str, int] = idx_map,
                cmap: dict[str, tuple[float, float]] = centroids,
            ) -> None:
                if sa in imap and sb in imap and sa != sb:
                    ca, cb = cmap[sa], cmap[sb]
                    dist_m = ((ca[0] - cb[0]) ** 2 + (ca[1] - cb[1]) ** 2) ** 0.5 / 1000.0
                    graph.add_edge(imap[sa], imap[sb], max(0.5, dist_m))

            for op in lv_ops.values():
                if "door" in op.opening_type:
                    w = lv_walls.get(op.wall_id)
                    if w and w.left_space_id and w.right_space_id:
                        _add_edge(w.left_space_id, w.right_space_id)
            for w in lv_walls.values():
                if w.wall_type == "open_bay" and w.left_space_id and w.right_space_id:
                    _add_edge(w.left_space_id, w.right_space_id)

            exits = [
                sid
                for sid, sp in lv_spaces.items()
                if sp.room_type in {"foyer", "staircase", "corridor"}
            ] or [next(iter(lv_spaces))]
            exit_idx = idx_map[exits[0]]
            dists = rx.dijkstra_shortest_path_lengths(g, exit_idx, lambda w: float(w))
            for sid, nidx in idx_map.items():
                if nidx in dists and dists[nidx] > max_travel_m:
                    errors.append(
                        make_recovery_error(
                            "EGRESS_TRAVEL_EXCEEDED",
                            blocking=True,
                            element_id=sid,
                            measured_value=round(dists[nidx], 2),
                            required_value=max_travel_m,
                            recovery_hint=f"Relocate '{sid}' or add secondary exit so travel <= {max_travel_m} m.",
                        )
                    )

    # 4. Staircase riser / tread / flight width / headroom validation against pack rules
    stair_cfg = cfg.get("staircase", {})
    max_riser_mm = regs.nbc_rules.stair_max_riser_mm if regs else int(stair_cfg.get("max_riser_mm", 190))
    min_tread_mm = regs.nbc_rules.stair_min_tread_mm if regs else int(stair_cfg.get("min_tread_mm", 250))
    min_flight_w_mm = (
        round(regs.nbc_rules.stair_min_flight_width_m * 1000)
        if regs
        else int(stair_cfg.get("min_width_mm", 1000))
    )
    min_headroom_mm = (
        round(regs.nbc_rules.stair_min_headroom_m * 1000)
        if regs
        else int(stair_cfg.get("min_headroom_mm", 2100))
    )
    stair_void_polys = [
        (sv.level_id, Polygon(sv.polygon_mm))
        for sv in bim.slab_voids.values()
        if sv.reason == "stairwell" and len(sv.polygon_mm) >= 3
    ]

    for cid, core in bim.cores.items():
        if core.kind not in {"stair", "combined_core"}:
            continue
        if core.riser_mm > max_riser_mm:
            errors.append(
                make_recovery_error(
                    "STAIR_RISER_EXCEEDED",
                    blocking=True,
                    element_id=cid,
                    measured_value=float(core.riser_mm),
                    required_value=float(max_riser_mm),
                    recovery_hint=f"Stair '{cid}' riser {core.riser_mm}mm > max {max_riser_mm}mm; add risers.",
                )
            )
        if core.tread_mm < min_tread_mm:
            errors.append(
                make_recovery_error(
                    "STAIR_TREAD_TOO_NARROW",
                    blocking=True,
                    element_id=cid,
                    measured_value=float(core.tread_mm),
                    required_value=float(min_tread_mm),
                    recovery_hint=f"Stair '{cid}' tread {core.tread_mm}mm < min {min_tread_mm}mm.",
                )
            )
        if core.stair_kind in {"dog_legged", "bifurcated", "scissor_interlocked"}:
            across_mm = min(core.width_mm, core.length_mm) if core.width_mm > core.length_mm else core.width_mm
            eff_flight_w = (across_mm - 100) / 2.0 if across_mm > 1200 else across_mm / 2.0
        elif core.stair_kind in {"l_shaped", "quarter_turn"}:
            across_mm = min(core.width_mm, core.length_mm)
            eff_flight_w = (across_mm - 100) / 2.0 if across_mm > 1200 else across_mm / 2.0
        else:
            across_mm = min(core.width_mm, core.length_mm)
            eff_flight_w = float(across_mm - 100) if across_mm > min_flight_w_mm + 50 else float(across_mm)
        if eff_flight_w + 25.0 < min_flight_w_mm:
            errors.append(
                make_recovery_error(
                    "STAIR_FLIGHT_WIDTH_NARROW",
                    blocking=True,
                    element_id=cid,
                    measured_value=round(eff_flight_w, 1),
                    required_value=float(min_flight_w_mm),
                    recovery_hint=f"Stair '{cid}' flight width {eff_flight_w:.0f}mm < min {min_flight_w_mm}mm.",
                )
            )

        # Clear floor-to-soffit headroom check
        for lv in bim.levels.values():
            if core.floors and lv.floor_index not in core.floors:
                continue
            clear_h_mm = (lv.z_top_mm - lv.z_base_mm) - lv.slab_thickness_mm
            if clear_h_mm < min_headroom_mm:
                errors.append(
                    make_recovery_error(
                        "STAIR_HEADROOM_VIOLATION",
                        blocking=True,
                        element_id=cid,
                        measured_value=float(clear_h_mm),
                        required_value=float(min_headroom_mm),
                        recovery_hint=f"Level {lv.level_id} clear height {clear_h_mm}mm < stair headroom {min_headroom_mm}mm.",
                    )
                )
                break

    if len(bim.levels) >= 2 and bim.cores:
        _ = stair_void_polys
        errors.extend(verify_multifloor_stair_connectivity(bim))

    # 5. Building height, geometric plot/setback containment, FAR & ground coverage
    max_height_m = regs.max_height_m if regs else float(cfg.get("fire", {}).get("sprinkler_threshold_height_m", 15.0))
    if site and site.has_stilt_parking and site.dcr_pack_id.lower() in {"in_delhi_ubbl_res", "ubbl_delhi", "ubbl_delhi_2016"}:
        max_height_m = max(max_height_m, 17.5)
    if bim.levels:
        total_h_m = max(lv.z_top_mm for lv in bim.levels.values()) / 1000.0
        if total_h_m > max_height_m + 0.05:
            errors.append(
                make_recovery_error(
                    "MAX_HEIGHT_EXCEEDED",
                    blocking=True,
                    measured_value=round(total_h_m, 2),
                    required_value=max_height_m,
                    recovery_hint=f"Building height {total_h_m:.2f}m exceeds code limit {max_height_m:.2f}m.",
                )
            )

    setback_breach_mm = 0.0
    if plot_poly.is_valid and plot_poly.area > 0 and bim.spaces:
        stilt_exempt_sqm = 0.0
        ground_lv = min(bim.levels.values(), key=lambda lv: lv.z_base_mm, default=None)
        if site and site.has_stilt_parking and ground_lv is not None:
            stilt_exempt_sqm = sum(
                sp.area_sqm
                for sp in bim.spaces.values()
                if sp.level_id == ground_lv.level_id and sp.room_type == "parking"
            )
        total_floor_sqm = sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots")
        far_bua_sqm = max(0.0, total_floor_sqm - stilt_exempt_sqm)
        ground_sqm = (
            sum(
                sp.area_sqm
                for sp in bim.spaces.values()
                if ground_lv and sp.level_id == ground_lv.level_id and sp.room_type != "ots"
            )
            if ground_lv
            else total_floor_sqm
        )
        far = far_bua_sqm / plot_area_sqm
        cov = ground_sqm / plot_area_sqm
        max_far = regs.max_far if regs else float(cfg["setbacks_mm"].get("max_far_residential", 3.0))
        max_cov = (regs.max_ground_coverage_pct / 100.0) if regs else float(cfg["setbacks_mm"].get("max_ground_coverage", 0.75))

        if far > max_far + 0.02:
            errors.append(
                make_recovery_error(
                    "FAR_EXCEEDED",
                    blocking=True,
                    measured_value=round(far, 2),
                    required_value=max_far,
                    recovery_hint=f"Reduce total built-up area (FAR {far:.2f} > {max_far:.2f}).",
                )
            )
        if cov > max_cov + 0.005:
            errors.append(
                make_recovery_error(
                    "GROUND_COVERAGE_EXCEEDED",
                    blocking=True,
                    measured_value=round(cov, 2),
                    required_value=max_cov,
                    recovery_hint=f"Shrink ground footprint (coverage {cov:.2f} > {max_cov:.2f}).",
                )
            )

        # Geometric plot boundary & setback polygon containment per floor
        setback_poly = _compute_setback_polygon_mm(site, regs) if (site and regs) else Polygon()
        has_ext_openings = any(
            op.opening_type in {"window", "ventilator", "main_door"} for op in bim.openings.values()
        )
        is_raw_unsited_dcel = (
            len(bim.spaces) <= 2
            and not bim.buildable_envelope_mm
            and not bim.columns
            and not bim.cores
            and (site is None or site.custom_bylaws is None)
            and not has_ext_openings
        )

        all_level_ids = sorted({sp.level_id for sp in bim.spaces.values()})
        for lv_id in all_level_ids:
            lv_polys = [
                Polygon(sp.polygon_mm)
                for sp in bim.spaces.values()
                if sp.level_id == lv_id and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
            ]
            if not lv_polys:
                continue
            fp_union = unary_union(lv_polys)
            if not plot_poly.buffer(50.0).covers(fp_union):
                outside = fp_union.difference(plot_poly)
                errors.append(
                    make_recovery_error(
                        "PLOT_BOUNDARY_EXCEEDED",
                        blocking=True,
                        element_id=lv_id,
                        measured_value=round(outside.area / 1_000_000.0, 2),
                        required_value=0.0,
                        recovery_hint=f"Floor {lv_id} footprint extends outside plot boundary.",
                    )
                )
            elif setback_poly.is_valid and setback_poly.area > 0 and not setback_poly.buffer(80.0).covers(fp_union):
                breach_geom = fp_union.difference(setback_poly)
                if breach_geom.area > 10_000.0:
                    # Estimate max encroachment depth outside setback polygon
                    bpts = []
                    geoms = list(breach_geom.geoms) if hasattr(breach_geom, "geoms") else [breach_geom]
                    for g in geoms:
                        if hasattr(g, "exterior"):
                            bpts.extend(list(g.exterior.coords))
                    max_enc = max((setback_poly.exterior.distance(Point(pt)) for pt in bpts), default=0.0)
                    if max_enc > 80.0:
                        setback_breach_mm = max(setback_breach_mm, max_enc)
                        errors.append(
                            make_recovery_error(
                                "SETBACK_VIOLATION",
                                blocking=not is_raw_unsited_dcel,
                                element_id=lv_id,
                                measured_value=round(max_enc, 1),
                                required_value=0.0,
                                overlap_mm=round(max_enc),
                                recovery_hint=(
                                    f"Floor {lv_id} breaches required setback envelope by {max_enc:.0f}mm; "
                                    "inset building footprint within permitted setback polygon."
                                ),
                            )
                        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="spatial_code",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        warning_count=len(errors) - blocking,
        metrics={
            "code_id": cfg["code_id"],
            "pack_id": regs.pack_id if regs else eff_code,
            "space_count": len(bim.spaces),
            "opening_count": len(bim.openings),
            "setback_breach_mm": round(setback_breach_mm, 1),
            "effective_far_limit": round(regs.max_far, 2) if regs else None,
        },
        errors=errors,
    )
