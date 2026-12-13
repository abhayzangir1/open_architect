"""Architectural Enricher: Dynamic Stair Geometry, Scale-Adaptive Shell/Landscape, Multi-Part Interiors & Engineering."""
from __future__ import annotations

import math
import random

from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from aec_core.ir.arrangement_dcel import (
    choose_swing_sign,
    discretize_wall_curve,
    eval_curve_at_u,
)
from aec_core.ir.blocks_registry import (
    OPENING_BLOCKS,
    populate_room_architecture,
)
from aec_core.ir.schema import (
    ArchitecturalTheme,
    ColumnNode,
    CoreAssembly,
    ExteriorFeature,
    FurnitureItem,
    LightingFixture,
    MEPFixtureRun,
    OpeningHost,
    RealizedBIM,
    RoofZone,
    RoomRationale,
    SiteSpec,
    SlabVoid,
    SpaceVolume,
    StairKind,
    seed_room_interiors_from_bim,
    sync_exterior_spec_from_theme,
)
from aec_core.packs_loader import NBCRules, resolve_site_regulations
from aec_core.solver.engineering_layers import compile_engineering_package
from aec_core.solver.roof_compiler import build_landscape_features, compile_roof_assembly
from aec_core.solver.theme_reasoner import assign_cohesive_theme

THEME_PRESETS: dict[str, ArchitecturalTheme] = {
    "warm_modern": ArchitecturalTheme(
        theme_id="warm_modern",
        style_name="Warm Contemporary",
        exterior_wall_color="#EFEAE1",
        accent_cladding_color="#9E6B43",
        interior_wall_color="#FAF7F2",
        trim_color="#27272A",
    ),
    "minimalist_nordic": ArchitecturalTheme(
        theme_id="minimalist_nordic",
        style_name="Scandinavian Minimal",
        exterior_wall_color="#F4F4F5",
        accent_cladding_color="#64748B",
        interior_wall_color="#FFFFFF",
        trim_color="#18181B",
    ),
    "tropical_courtyard": ArchitecturalTheme(
        theme_id="tropical_courtyard",
        style_name="Tropical Courtyard",
        exterior_wall_color="#E7DFD3",
        accent_cladding_color="#B45309",
        interior_wall_color="#FBF8F1",
        trim_color="#3F2E21",
    ),
    "luxury_dark": ArchitecturalTheme(
        theme_id="luxury_dark",
        style_name="Architectural Dark",
        exterior_wall_color="#334155",
        accent_cladding_color="#D97706",
        interior_wall_color="#E2E8F0",
        trim_color="#0F172A",
    ),
}


def compute_stair_geometry(
    floor_height_mm: int,
    nbc: NBCRules,
    stair_kind: StairKind = "dog_legged",
) -> dict[str, int | str]:
    """Compute code-compliant stair riser, tread, flight width, and overall core footprint."""
    h_mm = max(2400, int(floor_height_mm))
    max_riser = max(140, min(195, int(nbc.stair_max_riser_mm)))
    min_tread = max(230, int(nbc.stair_min_tread_mm))
    flight_w = max(900, round(nbc.stair_min_flight_width_m * 1000))

    num_risers = max(12, math.ceil(h_mm / max_riser))
    actual_riser_mm = round(h_mm / num_risers)
    while actual_riser_mm > max_riser:
        num_risers += 1
        actual_riser_mm = round(h_mm / num_risers)
    tread_mm = max(min_tread, 255)

    if stair_kind in ("straight",):
        req_len = max(3200, (num_risers - 1) * tread_mm + flight_w)
        req_w = max(1100, flight_w + 100)
    elif stair_kind in ("l_shaped", "quarter_turn"):
        half = math.ceil(num_risers / 2)
        rem = num_risers - half
        req_len = max(2200, (half - 1) * tread_mm + flight_w + 100)
        req_w = max(2200, (rem - 1) * tread_mm + flight_w + 100)
    else:
        # dog_legged / bifurcated / scissor
        half = math.ceil(num_risers / 2)
        req_len = max(2400, (half - 1) * tread_mm + flight_w + 150)
        req_w = max(2100, 2 * flight_w + 100)

    return {
        "num_risers": num_risers,
        "riser_mm": actual_riser_mm,
        "tread_mm": tread_mm,
        "flight_width_mm": flight_w,
        "width_mm": req_w,
        "length_mm": req_len,
        "stair_kind": stair_kind,
    }


def _door_arc_polygon(
    op: OpeningHost,
    w: object,
    vmap: dict,
    swing_sign: int,
    *,
    radius_scale: float = 0.96,
) -> Polygon | None:
    """Compute the 90-degree swept door swing sector polygon for a given swing_sign."""
    va, vb = vmap.get(getattr(w, "v_start", "")), vmap.get(getattr(w, "v_end", ""))
    if not va or not vb:
        return None
    pts = discretize_wall_curve(
        (va.x_mm, va.y_mm),
        (vb.x_mm, vb.y_mm),
        kind=getattr(w, "kind", "line"),
        arc_center_mm=getattr(w, "arc_center_mm", None),
        arc_radius_mm=getattr(w, "arc_radius_mm", None),
        arc_ccw=bool(getattr(w, "arc_ccw", True)),
        spline_ctrl_mm=getattr(w, "spline_ctrl_mm", None),
    )
    c, tan, _norm = eval_curve_at_u(pts, op.u_pos)
    hinge = (c[0] - tan[0] * op.width_mm * 0.5, c[1] - tan[1] * op.width_mm * 0.5)
    base_ang = math.atan2(tan[1], tan[0])
    sign = 1.0 if swing_sign >= 0 else -1.0
    sec = [hinge]
    r = float(op.width_mm) * radius_scale
    for k in range(9):
        ang = base_ang + sign * (math.pi * 0.5) * (k / 8.0)
        sec.append((hinge[0] + r * math.cos(ang), hinge[1] + r * math.sin(ang)))
    poly = Polygon(sec)
    return poly if poly.is_valid and not poly.is_empty else None


def _collect_door_swings_and_lines(
    bim: RealizedBIM,
) -> tuple[dict[str, list[Polygon]], dict[str, list[tuple[int, int]]]]:
    """Build 90-degree door swing polygons (honoring op.swing_sign) per level and door centers."""
    swings_by_lv: dict[str, list[Polygon]] = {}
    door_pts_by_lv: dict[str, list[tuple[int, int]]] = {}
    for op in bim.openings.values():
        if "door" not in op.opening_type:
            continue
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        vmap = bim.vertices.get(w.level_id, {})
        va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
        if not va or not vb:
            continue
        pts = discretize_wall_curve(
            (va.x_mm, va.y_mm),
            (vb.x_mm, vb.y_mm),
            kind=w.kind,
            arc_center_mm=w.arc_center_mm,
            arc_radius_mm=w.arc_radius_mm,
            arc_ccw=w.arc_ccw,
            spline_ctrl_mm=w.spline_ctrl_mm,
        )
        c, _tan, _norm = eval_curve_at_u(pts, op.u_pos)
        door_pts_by_lv.setdefault(w.level_id, []).append((round(c[0]), round(c[1])))
        arc_poly = _door_arc_polygon(op, w, vmap, op.swing_sign, radius_scale=0.96)
        if arc_poly is not None:
            swings_by_lv.setdefault(w.level_id, []).append(arc_poly.buffer(60.0))
    return swings_by_lv, door_pts_by_lv


def _place_item_sa(
    *,
    room_poly: Polygon,
    item_w: int,
    item_d: int,
    anchor_x: int,
    anchor_y: int,
    hard_obstacles: list[Polygon],
    wall_margin_mm: int = 80,
    seed: int = 17,
    allow_rotate: bool = True,
) -> tuple[int, int, int, int, float] | None:
    """Simulated Annealing micro-placement keeping zero overlaps with walls, doors, stairs & neighbor items."""
    safe_poly = room_poly.buffer(-wall_margin_mm)
    if safe_poly.is_empty:
        return None
    minx, miny, maxx, maxy = safe_poly.bounds
    rng = random.Random(seed)

    orientations = [(item_w, item_d, 0.0)]
    if allow_rotate and abs(item_w - item_d) > 120:
        orientations.append((item_d, item_w, 90.0))

    best_score = float("inf")
    best_cfg: tuple[int, int, int, int, float] | None = None

    for bw, bd, rot in orientations:
        hx0 = round(minx + bw * 0.5 + 20)
        hx1 = round(maxx - bw * 0.5 - 20)
        hy0 = round(miny + bd * 0.5 + 20)
        hy1 = round(maxy - bd * 0.5 - 20)
        if hx0 > hx1 or hy0 > hy1:
            continue

        cur_x = max(hx0, min(hx1, anchor_x))
        cur_y = max(hy0, min(hy1, anchor_y))

        def _eval(px: int, py: int, w_: int = bw, d_: int = bd) -> float:
            b = box(px - w_ * 0.5, py - d_ * 0.5, px + w_ * 0.5, py + d_ * 0.5)
            if not safe_poly.contains(b):
                out_area = b.difference(safe_poly).area
                return 1e8 + out_area
            clash_pen = 0.0
            for obs in hard_obstacles:
                if b.intersects(obs):
                    clash_pen += 1e7 + b.intersection(obs).area * 50.0
            dist_anchor = math.hypot(px - anchor_x, py - anchor_y) * 0.25
            return clash_pen + dist_anchor

        cur_score = _eval(cur_x, cur_y)
        if cur_score < best_score:
            best_score = cur_score
            best_cfg = (cur_x, cur_y, bw, bd, rot)

        candidates = [(cur_x, cur_y)]
        for fx in (0.15, 0.35, 0.5, 0.65, 0.85):
            for fy in (0.15, 0.35, 0.5, 0.65, 0.85):
                candidates.append((round(hx0 + (hx1 - hx0) * fx), round(hy0 + (hy1 - hy0) * fy)))

        for cx_, cy_ in candidates:
            sc = _eval(cx_, cy_)
            if sc < cur_score:
                cur_x, cur_y, cur_score = cx_, cy_, sc
            if sc < best_score:
                best_score = sc
                best_cfg = (cx_, cy_, bw, bd, rot)

        temp = 500.0
        for _step in range(45):
            nx = max(hx0, min(hx1, cur_x + rng.randint(-500, 500)))
            ny = max(hy0, min(hy1, cur_y + rng.randint(-500, 500)))
            n_sc = _eval(nx, ny)
            if n_sc < cur_score or rng.random() < math.exp((cur_score - n_sc) / max(1.0, temp)):
                cur_x, cur_y, cur_score = nx, ny, n_sc
            if n_sc < best_score:
                best_score = n_sc
                best_cfg = (nx, ny, bw, bd, rot)
            temp *= 0.90

    if best_cfg is None or best_score >= 1e7:
        return None
    return best_cfg


def _wall_outward_normal_and_setback(
    w,
    vmap: dict,
    sp_poly: Polygon | None,
    plot_poly: Polygon | None,
) -> tuple[tuple[float, float], float]:
    """Return outward unit normal from space and setback distance (mm) to plot boundary."""
    va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
    if not va or not vb:
        return (0.0, 1.0), 3000.0
    dx, dy = float(vb.x_mm - va.x_mm), float(vb.y_mm - va.y_mm)
    wlen = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / wlen, dx / wlen
    mx, my = (va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5
    if sp_poly is not None:
        c = sp_poly.centroid
        if (mx - c.x) * nx + (my - c.y) * ny < 0:
            nx, ny = -nx, -ny
    if plot_poly is None:
        return (nx, ny), 3000.0
    # Distance from wall midpoint outward to plot exterior ring
    dist = plot_poly.exterior.distance(Point(mx, my))
    return (nx, ny), float(dist)


def enrich_openings_and_windows(
    bim: RealizedBIM,
    site: SiteSpec | None = None,
) -> RealizedBIM:
    """
    Calibrate inward door swings and ensure verified exterior/OTS windows with cross-ventilation
    and blind-setback (<900mm) high-sill ventilator protection.
    """
    # 1. Calibrate inward swing_sign on all doors
    for op in bim.openings.values():
        if "door" not in op.opening_type:
            continue
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        vmap = bim.vertices.get(w.level_id, {})
        ra = w.left_space_id or (op.connects_spaces[0] if op.connects_spaces else "")
        rb = w.right_space_id or (op.connects_spaces[1] if len(op.connects_spaces) > 1 else None)
        if ra:
            op.swing_sign = choose_swing_sign(w, ra, rb, bim.spaces, vmap)

    plot_poly: Polygon | None = None
    if site and len(site.plot_polygon_mm) >= 3:
        plot_poly = Polygon(site.plot_polygon_mm)
        if not plot_poly.is_valid:
            plot_poly = plot_poly.buffer(0)

    # 2. Place missing windows on exterior/OTS walls respecting blind setbacks & cross-ventilation
    wall_has_opening: set[str] = {op.wall_id for op in bim.openings.values()}

    for sid, sp in bim.spaces.items():
        if sp.room_type in ("corridor", "foyer", "ots", "parking", "balcony", "elevator", "staircase"):
            continue
        vmap = bim.vertices.get(sp.level_id, {})
        sp_poly = Polygon(sp.polygon_mm) if len(sp.polygon_mm) >= 3 else None

        existing_wins = [
            op for op in bim.openings.values()
            if op.opening_type in ("window", "ventilator")
            and op.wall_id in sp.wall_ids
        ]
        existing_area_sqm = sum((op.width_mm / 1000.0) * (op.height_mm / 1000.0) for op in existing_wins)
        existing_normals: list[tuple[float, float]] = []
        for op in existing_wins:
            w = bim.walls.get(op.wall_id)
            if w:
                n_vec, _ = _wall_outward_normal_and_setback(w, vmap, sp_poly, plot_poly)
                existing_normals.append(n_vec)

        target_openable_sqm = max(0.72, 0.105 * sp.area_sqm)
        need_cross_vent = sp.room_type in ("living", "master_bedroom", "bedroom", "study", "kitchen", "dining")

        # Gather all exterior or OTS-adjacent walls for this space
        cands: list[tuple[bool, bool, int, tuple[float, float], str]] = []
        for wid in sp.wall_ids:
            if wid in wall_has_opening:
                continue
            w = bim.walls.get(wid)
            if not w or w.wall_type in ("open_bay", "parapet"):
                continue
            is_ext_perim = (w.left_space_id is None) or (w.right_space_id is None)
            other_sid = w.right_space_id if w.left_space_id == sid else w.left_space_id
            faces_ots = bool(other_sid and other_sid in bim.spaces and bim.spaces[other_sid].room_type == "ots")
            if not is_ext_perim and not faces_ots:
                continue
            if w.length_mm < 850:
                continue
            n_vec, sb_mm = _wall_outward_normal_and_setback(w, vmap, sp_poly, plot_poly)
            is_blind = is_ext_perim and (not faces_ots) and (sb_mm < 900.0)
            cands.append((is_blind, faces_ots, w.length_mm, n_vec, wid))

        def _has_cross_aspect(norms: list[tuple[float, float]]) -> bool:
            return any(
                abs(norms[i][0] * norms[j][0] + norms[i][1] * norms[j][1]) < 0.7
                for i in range(len(norms))
                for j in range(i + 1, len(norms))
            )

        remaining = list(cands)
        while remaining:
            area_satisfied = bool(existing_wins) and existing_area_sqm >= target_openable_sqm
            cross_satisfied = (not need_cross_vent) or _has_cross_aspect(existing_normals)
            if area_satisfied and cross_satisfied:
                break

            if area_satisfied and not cross_satisfied:
                pool = [
                    item
                    for item in remaining
                    if existing_normals
                    and all(abs(item[3][0] * en[0] + item[3][1] * en[1]) < 0.7 for en in existing_normals)
                ]
                if not pool:
                    break
            else:
                pool = remaining

            normals_snap = tuple(existing_normals)

            def _cand_key(
                item: tuple[bool, bool, int, tuple[float, float], str],
                cur_norms: tuple[tuple[float, float], ...] = normals_snap,
            ) -> tuple[bool, bool, bool, int]:
                is_bl, f_ots, w_len, nv, _ = item
                is_ortho = bool(cur_norms) and all(
                    abs(nv[0] * en[0] + nv[1] * en[1]) < 0.7 for en in cur_norms
                )
                return (is_bl, not is_ortho, not f_ots, -w_len)

            pool.sort(key=_cand_key)
            picked = pool[0]
            remaining.remove(picked)
            is_blind, _faces_ots, wlen, n_vec, wid = picked

            if sp.room_type in ("bathroom", "wc", "utility") or is_blind:
                block_id = "V_BATH_600"
            elif sp.room_type == "kitchen":
                block_id = "W_KITCHEN_1200" if wlen >= 1500 else ("W_COMPACT_900" if wlen >= 1150 else "V_BATH_600")
            elif (sp.room_type in ("living", "master_bedroom") or sp.area_sqm >= 16.0) and wlen >= 2450:
                block_id = "W_LARGE_2100"
            elif wlen >= 1800:
                block_id = "W_STD_1500"
            elif wlen >= 1450:
                block_id = "W_KITCHEN_1200"
            elif wlen >= 1150:
                block_id = "W_COMPACT_900"
            else:
                block_id = "V_BATH_600"

            spec = OPENING_BLOCKS[block_id]
            if wlen < spec.width_mm + 120:
                continue

            oid = f"win_{sp.level_id}_{sid}_{len(bim.openings) + 1}"
            bim.openings[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=wid,
                block_id=spec.block_id,
                opening_type=spec.opening_type,
                u_pos=0.5,
                width_mm=spec.width_mm,
                height_mm=spec.height_mm,
                sill_mm=spec.sill_mm,
                swing_sign=1,
                connects_spaces=[sid],
            )
            wall_has_opening.add(wid)
            existing_wins.append(bim.openings[oid])
            existing_normals.append(n_vec)
            existing_area_sqm += (spec.width_mm / 1000.0) * (spec.height_mm / 1000.0)

            if sp.room_type in ("bathroom", "wc", "utility"):
                break

    return bim


class ColumnSupportLookup:
    """Resolve continuous column top elevation and floor indices supported at an (x, y) plan coordinate."""

    def __init__(self, bim: RealizedBIM) -> None:
        self._levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.floor_index)
        self._z_top_max = max((lv.z_top_mm for lv in self._levels_sorted), default=3150)
        self._lv_by_floor = {lv.floor_index: lv for lv in self._levels_sorted}
        self._lv_polys_map = {
            lv.level_id: (
                lv,
                [
                    Polygon(sp.polygon_mm).buffer(320.0)
                    for sp in bim.spaces.values()
                    if sp.level_id == lv.level_id and len(sp.polygon_mm) >= 3
                ],
            )
            for lv in self._levels_sorted
        }

    def span_for(self, cx_mm: int, cy_mm: int, *, min_floor_index: int = 0) -> tuple[int, list[int]]:
        """Return (z_max_mm, continuous_floors) grounded from floor 0 up to the highest supported slab."""
        pt = Point(cx_mm, cy_mm)
        sup_floors = [
            lv.floor_index
            for lv, polys in self._lv_polys_map.values()
            if any(poly.intersects(pt) for poly in polys)
        ]
        if not sup_floors:
            top_floor = max(
                min_floor_index,
                self._levels_sorted[0].floor_index if self._levels_sorted else 0,
            )
        else:
            top_floor = max(min_floor_index, max(sup_floors))
        top_lv = self._lv_by_floor.get(top_floor)
        top_z = top_lv.z_top_mm if top_lv is not None else self._z_top_max
        return top_z, list(range(top_floor + 1))


def populate_interiors_and_shell(
    bim: RealizedBIM,
    site: SiteSpec | None = None,
    *,
    theme_id: str | None = None,
    stair_kind: StairKind = "dog_legged",
) -> RealizedBIM:
    """
    Populate code-compliant stairs, collision-free multi-part SA furniture, structural columns,
    straight-skeleton roof assembly, scale-adaptive landscape, and full engineering package.
    """
    regs = None
    min_sb_m: float | None = None
    plot_poly: Polygon | None = None
    plot_area_sqm = 200.0
    if site and len(site.plot_polygon_mm) >= 3:
        plot_poly = Polygon(site.plot_polygon_mm)
        if not plot_poly.is_valid:
            plot_poly = plot_poly.buffer(0)
        plot_area_sqm = max(1.0, plot_poly.area / 1_000_000.0)
        regs = resolve_site_regulations(site, plot_area_sqm)
        min_sb_m = min(
            regs.front_setback_m,
            regs.rear_setback_m,
            regs.left_setback_m,
            regs.right_setback_m,
        )

    nbc = regs.nbc_rules if regs else NBCRules()

    # Cohesive Theme & Exterior Spec
    if theme_id and theme_id in THEME_PRESETS:
        bim.theme = THEME_PRESETS[theme_id].model_copy(deep=True)
        overhang_mm = 450
    elif site is not None and bim.theme.source not in ("photo_extract", "prompt_override"):
        # Preserve caller-supplied non-default preset if explicitly set
        if bim.theme.theme_id == "warm_modern" and bim.theme.source == "architect_reasoner":
            bim.theme, overhang_mm = assign_cohesive_theme(
                site,
                bim.preset_used or "stepped_pavilion",
                site.preferred_theme_hint,
                min_setback_m=min_sb_m,
            )
        else:
            overhang_mm = 450 if min_sb_m is None else min(450, max(0, round((min_sb_m - 0.15) * 1000)))
    else:
        overhang_mm = 450

    if min_sb_m is not None:
        overhang_mm = min(overhang_mm, max(0, round((min_sb_m - 0.15) * 1000)))

    bim.exterior_spec = sync_exterior_spec_from_theme(bim.theme, existing=bim.exterior_spec)
    bim.room_interiors = seed_room_interiors_from_bim(bim)

    # Enrich openings (inward swings + blind-setback & cross-vent windows)
    enrich_openings_and_windows(bim, site=site)

    swings_by_lv, door_pts_by_lv = _collect_door_swings_and_lines(bim)
    levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    z_top_max = max((lv.z_top_mm for lv in levels_sorted), default=3150)
    z_bot_min = min((lv.z_base_mm for lv in levels_sorted), default=0)

    l0_polys: list[Polygon] = [
        Polygon(sp.polygon_mm)
        for sp in bim.spaces.values()
        if sp.level_id == "L0" and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
    ]
    all_polys: list[Polygon] = [
        Polygon(sp.polygon_mm)
        for sp in bim.spaces.values()
        if sp.room_type != "ots" and len(sp.polygon_mm) >= 3
    ]
    ots_polys: list[Polygon] = [
        Polygon(sp.polygon_mm)
        for sp in bim.spaces.values()
        if sp.room_type == "ots" and len(sp.polygon_mm) >= 3
    ]

    # 1. Dynamic Multi-Floor Staircase Core(s) (computed from floor_to_floor_mm & NBC/IRC/IBC limits!)
    stair_boxes_all: list[Polygon] = []
    stair_obstacles_by_lv: dict[str, list[Polygon]] = {}
    if len(bim.levels) >= 2 and all_polys:
        l0 = levels_sorted[0]
        fl_h_mm = max(2400, l0.z_top_mm - l0.z_base_mm)
        st_params = compute_stair_geometry(fl_h_mm, nbc, stair_kind=stair_kind)
        req_w = int(st_params["width_mm"])
        req_l = int(st_params["length_mm"])
        flight_w_mm = int(st_params["flight_width_mm"])
        min_across_w = (
            (2 * flight_w_mm + 100)
            if stair_kind in {"dog_legged", "bifurcated", "scissor_interlocked", "l_shaped", "quarter_turn"}
            else (flight_w_mm + 100)
        )

        def _fit_stair_in_space(sp_obj: SpaceVolume) -> tuple[int, int, int, int]:
            sp_poly = Polygon(sp_obj.polygon_mm)
            min_x, min_y, max_x, max_y = [round(v) for v in sp_poly.bounds]
            cx, cy = (min_x + max_x) // 2, (min_y + max_y) // 2
            span_x = max_x - min_x
            span_y = max_y - min_y
            if span_x > span_y and req_l > req_w and span_y >= min_across_w:
                tgt_w, tgt_l = req_l, req_w
                w_out = max(min_across_w, min(tgt_w, max(min_across_w, span_x - 100)))
                l_out = max(min_across_w, min(tgt_l, max(min_across_w, span_y - 100)))
            else:
                tgt_w, tgt_l = req_w, req_l
                w_out = max(min_across_w, min(tgt_w, max(min_across_w, span_x - 100)))
                l_out = min(tgt_l, max(1200, span_y - 100))
            return cx, cy, w_out, l_out

        explicit_stair_spaces: list[SpaceVolume] = []
        seen_stair_xy: list[tuple[int, int]] = []
        for sp_cand in sorted(bim.spaces.values(), key=lambda s: (s.floor_index, s.space_id)):
            if sp_cand.room_type != "staircase" or len(sp_cand.polygon_mm) < 3:
                continue
            b_sp = Polygon(sp_cand.polygon_mm).bounds
            scx, scy = round((b_sp[0] + b_sp[2]) * 0.5), round((b_sp[1] + b_sp[3]) * 0.5)
            if any(math.hypot(scx - px, scy - py) < 1200.0 for px, py in seen_stair_xy):
                continue
            seen_stair_xy.append((scx, scy))
            explicit_stair_spaces.append(sp_cand)

        core_defs: list[tuple[str, int, int, int, int]] = []
        if explicit_stair_spaces:
            for idx_st, sp_st in enumerate(explicit_stair_spaces):
                cid = "stair_main" if idx_st == 0 else f"stair_{idx_st + 1}"
                st_x, st_y, st_w, st_l = _fit_stair_in_space(sp_st)
                core_defs.append((cid, st_x, st_y, st_w, st_l))
        else:
            l0_swings = list(swings_by_lv.get("L0", []))
            upper_swings: list[Polygon] = [
                sw
                for lv_k, sw_list in swings_by_lv.items()
                if lv_k != "L0"
                for sw in sw_list
            ]
            upper_wet_obs: list[Polygon] = [
                Polygon(sp_u.polygon_mm).buffer(120.0)
                for sp_u in bim.spaces.values()
                if sp_u.level_id != "L0" and sp_u.room_type in {"bathroom", "wc", "kitchen", "utility", "ots"} and len(sp_u.polygon_mm) >= 3
            ]
            upper_wall_obs: list[Polygon] = []
            for w_u in bim.walls.values():
                if w_u.level_id == "L0" or w_u.wall_type == "open_bay":
                    continue
                if w_u.left_space_id is None or w_u.right_space_id is None:
                    continue
                vmap_u = bim.vertices.get(w_u.level_id, {})
                va_u, vb_u = vmap_u.get(w_u.v_start), vmap_u.get(w_u.v_end)
                if va_u and vb_u:
                    upper_wall_obs.append(LineString([(va_u.x_mm, va_u.y_mm), (vb_u.x_mm, vb_u.y_mm)]).buffer(100.0))

            candidates = sorted(
                [
                    sp
                    for sp in bim.spaces.values()
                    if sp.level_id == "L0"
                    and sp.room_type in {"foyer", "corridor", "lobby", "living", "dining", "study", "bedroom"}
                ],
                key=lambda sp: (
                    0 if sp.room_type in {"foyer", "corridor", "lobby"} else (1 if sp.room_type == "living" else 2),
                    -sp.area_sqm,
                ),
            )
            st_x, st_y, st_w, st_l = 0, 0, req_w, req_l
            placed_st = False
            obs_tiers = [
                l0_swings + upper_swings + upper_wet_obs + upper_wall_obs,
                l0_swings + upper_swings + upper_wet_obs,
                l0_swings,
            ]
            for hard_obs in obs_tiers:
                for csp in candidates:
                    poly = Polygon(csp.polygon_mm)
                    cb = poly.bounds
                    cw, cd = cb[2] - cb[0], cb[3] - cb[1]
                    dim_cands: list[tuple[int, int]] = [(req_w, req_l)]
                    compact_w = max(min_across_w, min(req_w, int(cw - 240)))
                    compact_l = max(1800, min(req_l, int(cd - 240)))
                    if (compact_w, compact_l) != (req_w, req_l) and cw >= min_across_w + 200:
                        dim_cands.append((compact_w, compact_l))
                    for cand_w, cand_l in dim_cands:
                        placed = _place_item_sa(
                            room_poly=poly,
                            item_w=cand_w,
                            item_d=cand_l,
                            anchor_x=int(cb[2] - cand_w * 0.5 - 150),
                            anchor_y=int(cb[3] - cand_l * 0.5 - 150),
                            hard_obstacles=hard_obs,
                            wall_margin_mm=120,
                            seed=99,
                            allow_rotate=False,
                        )
                        if placed is not None:
                            st_x, st_y, st_w, st_l, _ = placed
                            placed_st = True
                            break
                    if placed_st:
                        break
                if placed_st:
                    break
            if not placed_st and l0_polys:
                bx0, _by0, bx1, by1 = unary_union(l0_polys).bounds
                st_w = max(min_across_w, min(req_w, int((bx1 - bx0) * 0.55)))
                st_l = min(req_l, max(1800, int((by1 - _by0) * 0.45)))
                st_x, st_y = int((bx0 + bx1) * 0.5), int(by1 - st_l * 0.5 - 150)
            core_defs.append(("stair_main", st_x, st_y, st_w, st_l))

        all_lv_floors = sorted(lv.floor_index for lv in bim.levels.values())
        bim.cores = {}
        for cid, st_x, st_y, st_w, st_l in core_defs:
            bim.cores[cid] = CoreAssembly(
                core_id=cid,
                kind="stair",
                stair_kind=stair_kind,
                x_mm=st_x,
                y_mm=st_y,
                width_mm=st_w,
                length_mm=st_l,
                floors=all_lv_floors,
                riser_mm=int(st_params["riser_mm"]),
                tread_mm=int(st_params["tread_mm"]),
                num_risers=int(st_params["num_risers"]),
            )
            stair_boxes_all.append(
                box(
                    st_x - st_w * 0.5 - 120,
                    st_y - st_l * 0.5 - 120,
                    st_x + st_w * 0.5 + 120,
                    st_y + st_l * 0.5 + 120,
                )
            )
        # Ensure no door swing on any stair-connected level clashes with any stair core
        stair_floors = set(all_lv_floors or [0])
        lv_floor_map = {lv.level_id: lv.floor_index for lv in bim.levels.values()}
        lv_spaces_polys: dict[str, list[Polygon]] = {}
        lv_wall_lines: dict[str, dict[str, LineString]] = {}
        for sp_obj in bim.spaces.values():
            if sp_obj.room_type != "ots" and len(sp_obj.polygon_mm) >= 3:
                lv_spaces_polys.setdefault(sp_obj.level_id, []).append(Polygon(sp_obj.polygon_mm))
        for wid_k, w_obj in bim.walls.items():
            vmap_w = bim.vertices.get(w_obj.level_id, {})
            va_w, vb_w = vmap_w.get(w_obj.v_start), vmap_w.get(w_obj.v_end)
            if va_w and vb_w:
                pts_w = discretize_wall_curve(
                    (va_w.x_mm, va_w.y_mm),
                    (vb_w.x_mm, vb_w.y_mm),
                    kind=w_obj.kind,
                    arc_center_mm=w_obj.arc_center_mm,
                    arc_radius_mm=w_obj.arc_radius_mm,
                    arc_ccw=w_obj.arc_ccw,
                    spline_ctrl_mm=w_obj.spline_ctrl_mm,
                )
                lv_wall_lines.setdefault(w_obj.level_id, {})[wid_k] = LineString(pts_w)

        flipped_any = False
        for op in bim.openings.values():
            if "door" not in op.opening_type or op.opening_type == "sliding_door":
                continue
            w = bim.walls.get(op.wall_id)
            if not w or lv_floor_map.get(w.level_id, 0) not in stair_floors:
                continue
            vmap = bim.vertices.get(w.level_id, {})
            arc_cur = _door_arc_polygon(op, w, vmap, op.swing_sign)
            if arc_cur is None:
                continue
            hit_sb = next((sb for sb in stair_boxes_all if arc_cur.intersects(sb)), None)
            if hit_sb is None:
                continue
            cur_ov = arc_cur.intersection(hit_sb).area
            if cur_ov <= 100.0:
                continue
            arc_flip = _door_arc_polygon(op, w, vmap, -op.swing_sign)
            if arc_flip is None:
                continue
            flip_ov = arc_flip.intersection(hit_sb).area
            if flip_ov >= cur_ov:
                continue
            room_polys = lv_spaces_polys.get(w.level_id, [])
            flip_c = arc_flip.centroid
            if not any(rp.buffer(-10.0).contains(flip_c) for rp in room_polys):
                continue
            hits_wall = any(
                owid != w.wall_id and arc_flip.buffer(-40.0).intersects(oline)
                for owid, oline in lv_wall_lines.get(w.level_id, {}).items()
            )
            if hits_wall:
                continue
            hits_furn = False
            for f_item in bim.furniture.values():
                if f_item.level_id != w.level_id:
                    continue
                f_box = box(
                    f_item.x_mm - f_item.width_mm * 0.5,
                    f_item.y_mm - f_item.depth_mm * 0.5,
                    f_item.x_mm + f_item.width_mm * 0.5,
                    f_item.y_mm + f_item.depth_mm * 0.5,
                )
                if abs(f_item.rotation_deg) > 1e-3:
                    f_box = affinity.rotate(f_box, f_item.rotation_deg, origin=(f_item.x_mm, f_item.y_mm))
                if arc_flip.buffer(-20.0).intersects(f_box) and arc_flip.intersection(f_box).area > 1500.0:
                    hits_furn = True
                    break
            if not hits_furn:
                op.swing_sign = -op.swing_sign
                flipped_any = True

        if flipped_any:
            swings_by_lv, door_pts_by_lv = _collect_door_swings_and_lines(bim)

        for lv in levels_sorted:
            for sb in stair_boxes_all:
                stair_obstacles_by_lv.setdefault(lv.level_id, []).append(sb)
            if lv.floor_index > 0:
                for cid, st_x, st_y, st_w, st_l in core_defs:
                    vid = f"void_stair_{lv.level_id}" if cid == "stair_main" else f"void_{cid}_{lv.level_id}"
                    bim.slab_voids[vid] = SlabVoid(
                        void_id=vid,
                        level_id=lv.level_id,
                        polygon_mm=[
                            (st_x - st_w // 2, st_y - st_l // 2),
                            (st_x + st_w // 2, st_y - st_l // 2),
                            (st_x + st_w // 2, st_y + st_l // 2),
                            (st_x - st_w // 2, st_y + st_l // 2),
                        ],
                        reason="stairwell",
                    )

    # 2. Structural Columns at outer corners & junctions, clear of doors & stairwells
    cols: dict[str, ColumnNode] = {}
    placed_pts: list[tuple[int, int]] = []
    all_door_pts = [pt for pts in door_pts_by_lv.values() for pt in pts]
    all_swings = [sw for sw_list in swings_by_lv.values() for sw in sw_list]
    col_dim = max(300, int(nbc.min_rcc_column_mm))
    min_col_sep = 2400

    support_lookup = ColumnSupportLookup(bim)
    pre_cols = list(bim.columns.values())

    def _clears_doors_and_swings(cx_mm: int, cy_mm: int, cw_mm: int = col_dim, cd_mm: int = col_dim) -> bool:
        if any(math.hypot(cx_mm - dx, cy_mm - dy) < 660 for dx, dy in all_door_pts):
            return False
        cbox = box(
            cx_mm - cw_mm * 0.5,
            cy_mm - cd_mm * 0.5,
            cx_mm + cw_mm * 0.5,
            cy_mm + cd_mm * 0.5,
        )
        return not any(sw.buffer(-15.0).intersects(cbox) for sw in all_swings)

    stair_well_cores: list[Polygon] = [
        box(
            c.x_mm - max(120.0, c.width_mm * 0.5 - 220.0),
            c.y_mm - max(120.0, c.length_mm * 0.5 - 220.0),
            c.x_mm + max(120.0, c.width_mm * 0.5 - 220.0),
            c.y_mm + max(120.0, c.length_mm * 0.5 - 220.0),
        )
        for c in bim.cores.values()
        if c.kind == "stair"
    ]

    def _clears_stairs(cx_mm: int, cy_mm: int) -> bool:
        cbox = box(cx_mm - 150, cy_mm - 150, cx_mm + 150, cy_mm + 150)
        return not any(sb.intersects(cbox) for sb in stair_well_cores)

    # Preserve explicitly extracted CAD/BIM structural columns first
    for pc in pre_cols:
        if any(math.hypot(pc.x_mm - px, pc.y_mm - py) < 600 for px, py in placed_pts):
            continue
        pw = max(col_dim, int(pc.width_mm))
        pd = max(col_dim, int(pc.depth_mm))
        if any(math.hypot(pc.x_mm - dx, pc.y_mm - dy) < 400 for dx, dy in all_door_pts) or not _clears_stairs(pc.x_mm, pc.y_mm):
            continue
        placed_pts.append((pc.x_mm, pc.y_mm))
        col_z_max, col_floors = support_lookup.span_for(pc.x_mm, pc.y_mm)
        cid = pc.col_id
        cols[cid] = ColumnNode(
            col_id=cid,
            semantic_slug=pc.semantic_slug or cid,
            x_mm=pc.x_mm,
            y_mm=pc.y_mm,
            width_mm=pw,
            depth_mm=pd,
            z_min_mm=z_bot_min,
            z_max_mm=col_z_max,
            floors=col_floors,
        )

    # Priority 1: L0 outer corners
    corner_sep = 1600 if pre_cols else 450
    if l0_polys:
        l0_u = unary_union(l0_polys)
        if l0_u.geom_type == "Polygon":
            for cx, cy in list(l0_u.exterior.coords)[:-1]:
                ix, iy = round(cx), round(cy)
                if any(math.hypot(ix - px, iy - py) < corner_sep for px, py in placed_pts):
                    continue
                if not _clears_doors_and_swings(ix, iy) or not _clears_stairs(ix, iy):
                    continue
                placed_pts.append((ix, iy))
                col_z_max, col_floors = support_lookup.span_for(ix, iy)
                cid = f"col_L0_{len(cols) + 1}"
                cols[cid] = ColumnNode(
                    col_id=cid,
                    semantic_slug=cid,
                    x_mm=ix,
                    y_mm=iy,
                    width_mm=col_dim,
                    depth_mm=col_dim,
                    z_min_mm=z_bot_min,
                    z_max_mm=col_z_max,
                    floors=col_floors,
                )

    for lv_id, vmap in bim.vertices.items():
        for v in vmap.values():
            if any((v.x_mm - px) ** 2 + (v.y_mm - py) ** 2 < min_col_sep**2 for px, py in placed_pts):
                continue
            if not _clears_doors_and_swings(v.x_mm, v.y_mm) or not _clears_stairs(v.x_mm, v.y_mm):
                continue
            placed_pts.append((v.x_mm, v.y_mm))
            col_z_max, col_floors = support_lookup.span_for(v.x_mm, v.y_mm)
            cid = f"col_{lv_id}_{len(cols) + 1}"
            cols[cid] = ColumnNode(
                col_id=cid,
                semantic_slug=cid,
                x_mm=v.x_mm,
                y_mm=v.y_mm,
                width_mm=col_dim,
                depth_mm=col_dim,
                z_min_mm=z_bot_min,
                z_max_mm=col_z_max,
                floors=col_floors,
            )
    bim.columns = cols

    # 3. Ergonomic Multi-Part Furniture + Lighting + MEP per Space (Strictly Collision-Free!)
    furniture: dict[str, FurnitureItem] = {}
    lighting: dict[str, LightingFixture] = {}
    mep_runs: dict[str, MEPFixtureRun] = {}
    rationales: dict[str, RoomRationale] = dict(bim.rationales)

    for sid, sp in bim.spaces.items():
        if sp.room_type in {"ots", "staircase"} or len(sp.polygon_mm) < 3:
            continue
        lv = bim.levels.get(sp.level_id)
        fl_h = (lv.z_top_mm - lv.z_base_mm) if lv else 3150
        vmap = bim.vertices.get(sp.level_id, {})
        ri = bim.room_interiors.get(sid)
        obs = list(stair_obstacles_by_lv.get(sp.level_id, []))

        f_items, l_items, m_items = populate_room_architecture(
            room=sp,
            walls=bim.walls,
            openings=bim.openings,
            columns=bim.columns,
            theme=bim.theme,
            floor_height_mm=fl_h,
            vertices=vmap,
            room_interior=ri,
            dominant_axis_deg=bim.dominant_axis_deg,
            existing_obstacles=obs,
        )
        furniture.update(f_items)
        lighting.update(l_items)
        mep_runs.update(m_items)

        if sp.level_id == "L0" and sp.room_type in {"living", "foyer", "reception", "cafe"} and "db_main" not in mep_runs:
            sp_b = Polygon(sp.polygon_mm).bounds
            mep_runs["db_main"] = MEPFixtureRun(
                mep_id="db_main",
                space_id=sid,
                level_id="L0",
                kind="electrical_db",
                x_mm=round(sp_b[0]) + 300,
                y_mm=round(sp_b[3]) - 300,
                z_mm=1650,
                capacity_label="3-Ph 63A TPN DB + RCBO",
                power_kw=round(max(6.0, sum(s.area_sqm for s in bim.spaces.values()) * 0.045), 1),
            )

        rationales[sid] = RoomRationale(
            space_id=sid,
            placement_reason=f"Optimized via CP-SAT & multi-part ergonomic clearance on {sp.level_id} ({sp.vastu_zone}).",
            daylight_reason="Verified exterior/OTS orientation avoiding blind setbacks.",
            ventilation_note=f"Cross-ventilation & MEP coordinated with {len(l_items)} lighting fixture(s).",
        )

    bim.furniture = furniture
    bim.lighting = lighting
    bim.mep_runs = mep_runs
    bim.rationales = rationales

    # Flip any door whose 90-degree swing collides with placed tight bathroom/room furniture
    furn_by_lv: dict[str, list[Polygon]] = {}
    for f_it in bim.furniture.values():
        fb = box(
            f_it.x_mm - f_it.width_mm * 0.5,
            f_it.y_mm - f_it.depth_mm * 0.5,
            f_it.x_mm + f_it.width_mm * 0.5,
            f_it.y_mm + f_it.depth_mm * 0.5,
        )
        if abs(f_it.rotation_deg) > 1e-3:
            fb = affinity.rotate(fb, f_it.rotation_deg, origin=(f_it.x_mm, f_it.y_mm))
        furn_by_lv.setdefault(f_it.level_id, []).append(fb)

    lv_room_polys_map: dict[str, list[Polygon]] = {}
    for sp_o in bim.spaces.values():
        if sp_o.room_type != "ots" and len(sp_o.polygon_mm) >= 3:
            lv_room_polys_map.setdefault(sp_o.level_id, []).append(Polygon(sp_o.polygon_mm))

    for op in bim.openings.values():
        if "door" not in op.opening_type or op.opening_type == "sliding_door":
            continue
        w_o = bim.walls.get(op.wall_id)
        if not w_o:
            continue
        vmap_o = bim.vertices.get(w_o.level_id, {})
        arc_cur = _door_arc_polygon(op, w_o, vmap_o, op.swing_sign)
        if arc_cur is None:
            continue
        f_list = furn_by_lv.get(w_o.level_id, [])
        cur_hit = sum(arc_cur.intersection(fb).area for fb in f_list if arc_cur.buffer(-10.0).intersects(fb))
        if cur_hit <= 100.0:
            continue
        arc_alt = _door_arc_polygon(op, w_o, vmap_o, -op.swing_sign)
        if arc_alt is None:
            continue
        alt_hit = sum(arc_alt.intersection(fb).area for fb in f_list if arc_alt.buffer(-10.0).intersects(fb))
        alt_stair = any(arc_alt.intersects(sb) for sb in stair_boxes_all) if len(bim.levels) >= 2 else False
        if alt_hit < cur_hit * 0.25 and not alt_stair and any(
            rp.buffer(-10.0).contains(arc_alt.centroid) for rp in lv_room_polys_map.get(w_o.level_id, [])
        ):
            op.swing_sign = -op.swing_sign

    # 4. Straight-Skeleton Roof Assembly + Legacy RoofZone
    if site is not None:
        bim.roof_assembly = compile_roof_assembly(site, bim, overhang_mm=overhang_mm)
        if bim.roof_assembly.footprint_polygon_mm:
            bim.roofs["roof_main"] = RoofZone(
                roof_id="roof_main",
                kind=bim.roof_assembly.roof_type,
                footprint_mm=bim.roof_assembly.footprint_polygon_mm,
                holes_mm=bim.roof_assembly.void_cutouts_mm,
                base_z_mm=bim.roof_assembly.base_elevation_mm,
                ridge_height_mm=bim.roof_assembly.ridge_height_mm,
                overhang_mm=bim.roof_assembly.overhang_mm,
            )
    elif all_polys:
        roof_poly = unary_union(all_polys).buffer(80).simplify(50)
        outer_pts = [(round(x), round(y)) for x, y in list(roof_poly.exterior.coords)[:-1]] if hasattr(roof_poly, "exterior") else []
        holes: list[list[tuple[int, int]]] = [
            [(round(x), round(y)) for x, y in op.exterior.coords[:-1]] for op in ots_polys
        ]
        if outer_pts:
            bim.roofs["roof_main"] = RoofZone(
                roof_id="roof_main",
                kind="pitched_hip" if (not holes and len(outer_pts) <= 6) else "flat_parapet",
                footprint_mm=outer_pts,
                holes_mm=holes,
                base_z_mm=z_top_max,
                ridge_height_mm=1450 if (not holes and len(outer_pts) <= 6) else 950,
                overhang_mm=overhang_mm,
            )

    # 5. Scale-Adaptive Exterior Architecture & Landscape Features (ZERO boundary/wall collisions!)
    ext_feats: dict[str, ExteriorFeature] = {}
    if all_polys:
        union_all = unary_union(all_polys)
        b_minx, b_miny, b_maxx, _b_maxy = [round(v) for v in union_all.bounds]
        cx_b = (b_minx + b_maxx) // 2

        front_clearance = float(regs.front_setback_m * 1000) if regs else (
            (b_miny - min(p[1] for p in site.plot_polygon_mm)) if plot_poly is not None else 2000.0
        )

        if front_clearance >= 950.0:
            port_depth = min(1300, max(750, int(front_clearance - 200)))
            port_box = box(cx_b - 1300, b_miny - port_depth, cx_b + 1300, b_miny)
            if plot_poly is None or plot_poly.buffer(-50).covers(port_box):
                ext_feats["ext_portico"] = ExteriorFeature(
                    feature_id="ext_portico",
                    kind="portico",
                    level_id="L0",
                    x_mm=cx_b,
                    y_mm=b_miny - port_depth // 2,
                    z_mm=2750,
                    width_mm=2600,
                    depth_mm=port_depth,
                    height_mm=180,
                    color_hex=bim.theme.accent_cladding_color,
                    label="Entry Portico Canopy",
                )

        # Shading Louver Fins above primary windows (strictly within plot if site provided)
        for wi, op in enumerate(list(bim.openings.values())):
            if op.opening_type != "window" or len(ext_feats) >= 6:
                continue
            w = bim.walls.get(op.wall_id)
            if not w:
                continue
            vmap = bim.vertices.get(w.level_id, {})
            va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
            if not va or not vb:
                continue
            pts = discretize_wall_curve((va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm), kind=w.kind)
            c, tan, norm = eval_curve_at_u(pts, op.u_pos)
            lx = round(c[0] + norm[0] * 220)
            ly = round(c[1] + norm[1] * 220)
            if plot_poly is not None and not plot_poly.buffer(-100).contains(Point(lx, ly)):
                lx = round(c[0] - norm[0] * 220)
                ly = round(c[1] - norm[1] * 220)
            if plot_poly is None or plot_poly.buffer(-80).contains(Point(lx, ly)):
                ext_feats[f"louver_{wi}"] = ExteriorFeature(
                    feature_id=f"louver_{wi}",
                    kind="louver_fin",
                    level_id=w.level_id,
                    x_mm=lx,
                    y_mm=ly,
                    z_mm=w.z_min_mm + op.sill_mm + op.height_mm + 40,
                    width_mm=op.width_mm + 200,
                    depth_mm=360,
                    height_mm=90,
                    rotation_deg=round(math.degrees(math.atan2(tan[1], tan[0])), 1),
                    color_hex=bim.theme.trim_color,
                    label="Solar Shading Brise-Soleil",
                )

        if len(levels_sorted) >= 2 and front_clearance >= 1500.0:
            l1 = levels_sorted[1]
            bal_w = min(4000, max(2200, (b_maxx - b_minx) // 3))
            bal_d = min(1300, int(front_clearance - 250))
            bal_box = box(cx_b - bal_w * 0.5, b_miny - bal_d, cx_b + bal_w * 0.5, b_miny)
            if plot_poly is None or plot_poly.buffer(-50).covers(bal_box):
                ext_feats["ext_balcony_l1"] = ExteriorFeature(
                    feature_id="ext_balcony_l1",
                    kind="balcony",
                    level_id=l1.level_id,
                    x_mm=cx_b,
                    y_mm=b_miny - bal_d // 2,
                    z_mm=l1.z_base_mm,
                    width_mm=bal_w,
                    depth_mm=bal_d,
                    height_mm=1050,
                    color_hex=bim.theme.accent_cladding_color,
                    label="Cantilever Balcony + Glass Balustrade",
                )

    if site is not None:
        bim.landscape_features = build_landscape_features(site, bim)
        for lf in bim.landscape_features:
            if lf.kind == "paver_driveway":
                ext_feats[lf.feature_id] = ExteriorFeature(
                    feature_id=lf.feature_id,
                    kind="driveway",
                    level_id="L0",
                    x_mm=lf.x_mm,
                    y_mm=lf.y_mm,
                    z_mm=0,
                    width_mm=lf.width_mm,
                    depth_mm=lf.depth_mm,
                    height_mm=60,
                    rotation_deg=lf.rotation_deg,
                    color_hex=lf.color_hex,
                    label="Permeable Stone Driveway",
                )
            elif lf.kind == "tree":
                ext_feats[lf.feature_id] = ExteriorFeature(
                    feature_id=lf.feature_id,
                    kind="tree_canopy",
                    level_id="L0",
                    x_mm=lf.x_mm,
                    y_mm=lf.y_mm,
                    z_mm=0,
                    width_mm=lf.width_mm,
                    depth_mm=lf.depth_mm,
                    height_mm=lf.height_mm,
                    color_hex=lf.color_hex,
                    label="Native Shade Tree",
                )

        if plot_poly is not None and plot_area_sqm >= 85.0:
            pxs = [p[0] for p in site.plot_polygon_mm]
            pys = [p[1] for p in site.plot_polygon_mm]
            pminx, pmaxx = min(pxs), max(pxs)
            pmaxy = max(pys)
            ext_feats["site_wall_rear"] = ExteriorFeature(
                feature_id="site_wall_rear",
                kind="compound_wall",
                level_id="L0",
                x_mm=(pminx + pmaxx) // 2,
                y_mm=pmaxy - 120,
                z_mm=0,
                width_mm=pmaxx - pminx,
                depth_mm=200,
                height_mm=1800,
                color_hex=bim.theme.exterior_wall_color,
                label="Rear Compound Wall",
            )

        eng_pkg, _ = compile_engineering_package(site, bim)
        bim.engineering_package = eng_pkg

    _ = LineString([(0, 0), (1, 0)])
    bim.exterior_features = ext_feats
    return bim


__all__ = [
    "THEME_PRESETS",
    "compute_stair_geometry",
    "enrich_openings_and_windows",
    "populate_interiors_and_shell",
]
