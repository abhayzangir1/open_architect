"""Stage-A Deterministic OR-Tools CP-SAT Scale-Adaptive Zoning Solver & BIM Compiler."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ortools.sat.python import cp_model
from shapely import set_precision
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from aec_core.ir.arrangement_dcel import (
    compile_arrangement_level,
    discretize_wall_curve,
    punch_double_height_slab_voids,
    verify_level_connectivity,
)
from aec_core.ir.blocks_registry import OPENING_BLOCKS
from aec_core.ir.schema import (
    IntentGraph,
    LevelBand,
    OpeningHost,
    RealizedBIM,
    RoomIntent,
    SiteSpec,
    SlabVoid,
)
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.packs_loader import (
    DCRPack,
    ResolvedRegulationParams,
    load_vastu_pack,
    resolve_site_regulations,
)

GRID_MM = 100


class ZoningInfeasibleError(Exception):
    def __init__(self, message: str, conflicting_groups: list[str], suggestions: list[str]) -> None:
        super().__init__(message)
        self.message = message
        self.conflicting_groups = conflicting_groups
        self.suggestions = suggestions


@dataclass
class EnvelopeResult:
    buildable_world_mm: list[tuple[int, int]]
    axis_deg: float
    origin_world_mm: tuple[float, float]
    core_rect_local_mm: tuple[int, int, int, int]
    residual_bays_world_mm: list[list[tuple[int, int]]]
    regs: ResolvedRegulationParams
    additional_road_dirs_world: tuple[tuple[float, float], ...] = ()
    frontage_dir_world: tuple[float, float] = (0.0, -1.0)
    site_notch_voids_local_u: tuple[tuple[int, int, int, int], ...] = ()
    max_coverage_u2: int | None = None
    has_multi_wing: bool = False
    buildable_area_sqm: float = 0.0
    plot_area_sqm: float = 0.0


def _local_to_world(
    x_mm: float,
    y_mm: float,
    origin: tuple[float, float],
    axis_deg: float,
) -> tuple[int, int]:
    rad = math.radians(axis_deg)
    wx = origin[0] + x_mm * math.cos(rad) - y_mm * math.sin(rad)
    wy = origin[1] + x_mm * math.sin(rad) + y_mm * math.cos(rad)
    return round(wx), round(wy)


def _world_to_local(
    wx: float,
    wy: float,
    origin: tuple[float, float],
    axis_deg: float,
) -> tuple[float, float]:
    rad = math.radians(-axis_deg)
    dx = wx - origin[0]
    dy = wy - origin[1]
    lx = dx * math.cos(rad) - dy * math.sin(rad)
    ly = dx * math.sin(rad) + dy * math.cos(rad)
    return lx, ly


def _resolve_regs(
    site: SiteSpec,
    plot_area_sqm: float,
    pack: DCRPack | ResolvedRegulationParams | None = None,
) -> ResolvedRegulationParams:
    if isinstance(pack, ResolvedRegulationParams):
        return pack
    if isinstance(pack, DCRPack):
        selected_tier = pack.plot_tiers[-1]
        for tier in pack.plot_tiers:
            if plot_area_sqm <= tier.max_plot_area_sqm:
                selected_tier = tier
                break
        road_cap_far = pack.road_width_far_caps[-1].max_far
        for cap in pack.road_width_far_caps:
            if site.road_width_m <= cap.max_road_width_m:
                road_cap_far = cap.max_far
                break
        sb = selected_tier.setbacks_m
        return ResolvedRegulationParams(
            pack_id=pack.pack_id,
            pack_name=pack.name,
            jurisdiction=pack.jurisdiction,
            advisory_note=pack.advisory_note,
            plot_area_sqm=plot_area_sqm,
            max_ground_coverage_pct=selected_tier.max_ground_coverage_pct,
            max_far=min(selected_tier.base_far, road_cap_far),
            max_height_m=pack.max_height_m,
            front_setback_m=sb.front,
            rear_setback_m=sb.rear,
            left_setback_m=sb.left,
            right_setback_m=sb.right,
            secondary_road_setback_m=sb.secondary_road,
            room_minimums=pack.room_minimums,
            nbc_rules=pack.nbc_rules,
        )
    return resolve_site_regulations(site, plot_area_sqm)


def _extract_site_notch_voids_u(
    poly: Polygon, gx0: int, gy0: int, gx1: int, gy1: int
) -> list[tuple[int, int, int, int]]:
    """Decompose exterior setback/L/U notches inside [gx0..gx1, gy0..gy1] into clean integer GRID_MM obstacles."""
    xs = sorted(
        {gx0, gx1}
        | {
            round(px / GRID_MM) * GRID_MM
            for px, _ in poly.exterior.coords
            if gx0 < round(px / GRID_MM) * GRID_MM < gx1
        }
    )
    ys = sorted(
        {gy0, gy1}
        | {
            round(py / GRID_MM) * GRID_MM
            for _, py in poly.exterior.coords
            if gy0 < round(py / GRID_MM) * GRID_MM < gy1
        }
    )
    if len(xs) > 14 or len(ys) > 14:
        xs = sorted({gx0, gx1} | {round(x / 500) * 500 for x in xs[1:-1] if gx0 < x < gx1})
        ys = sorted({gy0, gy1} | {round(y / 500) * 500 for y in ys[1:-1] if gy0 < y < gy1})

    void_flags: dict[tuple[int, int], bool] = {}
    for ix in range(len(xs) - 1):
        for iy in range(len(ys) - 1):
            x0, x1 = xs[ix], xs[ix + 1]
            y0, y1 = ys[iy], ys[iy + 1]
            if x1 - x0 < GRID_MM or y1 - y0 < GRID_MM:
                continue
            cell = box(x0 + 20.0, y0 + 20.0, x1 - 20.0, y1 - 20.0)
            void_flags[(ix, iy)] = not poly.buffer(35.0).covers(cell)

    raw_notches: list[tuple[int, int, int, int]] = []
    visited: set[tuple[int, int]] = set()
    for iy in range(len(ys) - 1):
        for ix in range(len(xs) - 1):
            if (ix, iy) in visited or not void_flags.get((ix, iy), False):
                continue
            ix2 = ix
            while ix2 + 1 < len(xs) - 1 and void_flags.get((ix2 + 1, iy), False) and (ix2 + 1, iy) not in visited:
                ix2 += 1
            iy2 = iy
            can_grow = True
            while can_grow and iy2 + 1 < len(ys) - 1:
                if all(void_flags.get((cx, iy2 + 1), False) and (cx, iy2 + 1) not in visited for cx in range(ix, ix2 + 1)):
                    iy2 += 1
                else:
                    can_grow = False
            for r_y in range(iy, iy2 + 1):
                for r_x in range(ix, ix2 + 1):
                    visited.add((r_x, r_y))
            vx_u = (xs[ix] - gx0) // GRID_MM
            vy_u = (ys[iy] - gy0) // GRID_MM
            vw_u = (xs[ix2 + 1] - xs[ix]) // GRID_MM
            vh_u = (ys[iy2 + 1] - ys[iy]) // GRID_MM
            if vw_u > 0 and vh_u > 0:
                raw_notches.append((vx_u, vy_u, vw_u, vh_u))
    return raw_notches


def _find_inscribed_rect(
    poly: Polygon, minx: float, miny: float, maxx: float, maxy: float
) -> tuple[int, int, int, int]:
    full = box(minx, miny, maxx, maxy)
    if poly.contains(full.buffer(-5)):
        return (
            math.ceil(minx / GRID_MM) * GRID_MM,
            math.ceil(miny / GRID_MM) * GRID_MM,
            math.floor(maxx / GRID_MM) * GRID_MM,
            math.floor(maxy / GRID_MM) * GRID_MM,
        )

    best_area = 0.0
    best = (round(minx), round(miny), round(maxx), round(maxy))
    steps = 12
    for ix0 in range(steps // 2):
        for ix1 in range(steps, steps // 2, -1):
            x0 = minx + (maxx - minx) * (ix0 / steps)
            x1 = minx + (maxx - minx) * (ix1 / steps)
            for iy0 in range(steps // 2):
                for iy1 in range(steps, steps // 2, -1):
                    y0 = miny + (maxy - miny) * (iy0 / steps)
                    y1 = miny + (maxy - miny) * (iy1 / steps)
                    cand = box(x0, y0, x1, y1)
                    if cand.area > best_area and poly.buffer(20).contains(cand):
                        best_area = cand.area
                        best = (
                            math.ceil(x0 / GRID_MM) * GRID_MM,
                            math.ceil(y0 / GRID_MM) * GRID_MM,
                            math.floor(x1 / GRID_MM) * GRID_MM,
                            math.floor(y1 / GRID_MM) * GRID_MM,
                        )
    if best_area > 0:
        return best
    cx = (minx + maxx) * 0.5
    cy = (miny + maxy) * 0.5
    w = (maxx - minx) * 0.7
    h = (maxy - miny) * 0.7
    return (
        math.ceil((cx - w * 0.5) / GRID_MM) * GRID_MM,
        math.ceil((cy - h * 0.5) / GRID_MM) * GRID_MM,
        math.floor((cx + w * 0.5) / GRID_MM) * GRID_MM,
        math.floor((cy + h * 0.5) / GRID_MM) * GRID_MM,
    )


def compute_site_envelope(
    site: SiteSpec,
    pack: DCRPack | ResolvedRegulationParams | None = None,
) -> EnvelopeResult:
    """Compute strict per-edge setback-compliant buildable envelope (NEVER inflates past setbacks)."""
    raw_coords = list(site.plot_polygon_mm)
    if len(raw_coords) < 3:
        raise ZoningInfeasibleError(
            message="Plot polygon must have at least 3 vertices.",
            conflicting_groups=["Plot Geometry"],
            suggestions=["Provide a valid closed plot polygon with >= 3 vertices."],
        )

    raw_n = len(raw_coords)
    rf_idx = max(0, min(raw_n - 1, site.frontage_edge_index))
    rp0, rp1 = raw_coords[rf_idx], raw_coords[(rf_idx + 1) % raw_n]
    req_mid = ((rp0[0] + rp1[0]) * 0.5, (rp0[1] + rp1[1]) * 0.5)
    add_raw_mids: list[tuple[float, float]] = []
    for a_idx in site.additional_road_edges:
        ai = max(0, min(raw_n - 1, int(a_idx)))
        if ai != rf_idx:
            ap0, ap1 = raw_coords[ai], raw_coords[(ai + 1) % raw_n]
            add_raw_mids.append(((ap0[0] + ap1[0]) * 0.5, (ap0[1] + ap1[1]) * 0.5))

    plot_poly_mm = Polygon(raw_coords)
    if not plot_poly_mm.is_valid:
        plot_poly_mm = plot_poly_mm.buffer(0)
    if plot_poly_mm.is_empty or plot_poly_mm.area < 1_000_000:
        raise ZoningInfeasibleError(
            message="Plot polygon area is degenerate (< 1.0 m²).",
            conflicting_groups=["Plot Size"],
            suggestions=["Increase plot dimensions."],
        )

    plot_poly_mm = orient(plot_poly_mm, sign=1.0)
    plot_poly_mm = set_precision(plot_poly_mm, 1.0)
    plot_poly_mm = orient(plot_poly_mm, sign=1.0)
    plot_area_sqm = max(1.0, plot_poly_mm.area / 1_000_000.0)
    regs = _resolve_regs(site, plot_area_sqm, pack)

    coords = list(plot_poly_mm.exterior.coords)[:-1]
    n = len(coords)
    f_idx = min(
        range(n),
        key=lambda i: math.hypot(
            (coords[i][0] + coords[(i + 1) % n][0]) * 0.5 - req_mid[0],
            (coords[i][1] + coords[(i + 1) % n][1]) * 0.5 - req_mid[1],
        ),
    )
    p0 = coords[f_idx]
    p1 = coords[(f_idx + 1) % n]
    axis_deg = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    origin = (float(p0[0]), float(p0[1]))

    local_pts = [_world_to_local(x, y, origin, axis_deg) for (x, y) in coords]
    local_poly = Polygon(local_pts)
    if not local_poly.is_valid:
        local_poly = local_poly.buffer(0)
    local_poly = orient(local_poly, sign=1.0)

    _, min_ly, _, max_ly = local_poly.bounds
    if abs(min_ly) > abs(max_ly) and min_ly < -100:
        axis_deg = (axis_deg + 180.0) % 360.0
        local_pts = [_world_to_local(x, y, origin, axis_deg) for (x, y) in coords]
        local_poly = orient(Polygon(local_pts), sign=1.0)

    local_coords = list(local_poly.exterior.coords)[:-1]
    ln = len(local_coords)

    def _closest_local_edge(world_mid: tuple[float, float]) -> int:
        lmx, lmy = _world_to_local(world_mid[0], world_mid[1], origin, axis_deg)
        return min(
            range(ln),
            key=lambda i: math.hypot(
                (local_coords[i][0] + local_coords[(i + 1) % ln][0]) * 0.5 - lmx,
                (local_coords[i][1] + local_coords[(i + 1) % ln][1]) * 0.5 - lmy,
            ),
        )

    local_f_idx = _closest_local_edge(req_mid)
    local_add_idxs = {_closest_local_edge(am) for am in add_raw_mids} - {local_f_idx}

    sb_front = round(regs.front_setback_m * 1000)
    sb_rear = round(regs.rear_setback_m * 1000)
    sb_left = round(regs.left_setback_m * 1000)
    sb_right = round(regs.right_setback_m * 1000)
    sb_secondary = round(regs.secondary_road_setback_m * 1000)

    def _edge_inward_halfplane(a: tuple[float, float], b: tuple[float, float], inset_mm: float) -> Polygon | None:
        dx, dy = b[0] - a[0], b[1] - a[1]
        elen = math.hypot(dx, dy)
        if elen < 1.0:
            return None
        tx, ty = dx / elen, dy / elen
        in_x, in_y = -ty, tx
        bx, by = a[0] + in_x * inset_mm, a[1] + in_y * inset_mm
        span = 1_000_000.0
        return Polygon([
            (bx - tx * span, by - ty * span),
            (bx + tx * span, by + ty * span),
            (bx + tx * span + in_x * span, by + ty * span + in_y * span),
            (bx - tx * span + in_x * span, by - ty * span + in_y * span),
        ])

    def _edge_setback_mm(i: int, in_x: float, in_y: float) -> int:
        if i == local_f_idx:
            return sb_front
        sx = sb_left if in_x >= 0 else sb_right
        sy = sb_front if in_y >= 0 else sb_rear
        base_sb = round(math.hypot(in_x * sx, in_y * sy))
        if i in local_add_idxs:
            return max(base_sb, sb_secondary)
        return base_sb

    min_side = min(sb_front, sb_rear, sb_left, sb_right)
    is_convex = abs(local_poly.convex_hull.area - local_poly.area) <= max(10_000.0, local_poly.area * 0.002)
    buildable_local = local_poly if is_convex else (local_poly.buffer(-min_side, join_style=2) if min_side > 0 else local_poly)

    rad_ax = math.radians(axis_deg)
    ca_r, sa_r = math.cos(rad_ax), math.sin(rad_ax)
    frontage_dir_world = (sa_r, -ca_r)
    add_dirs_world: list[tuple[float, float]] = []

    for i in range(ln):
        ea, eb = local_coords[i], local_coords[(i + 1) % ln]
        dx, dy = eb[0] - ea[0], eb[1] - ea[1]
        elen = math.hypot(dx, dy)
        if elen < 1.0:
            continue
        tx, ty = dx / elen, dy / elen
        in_x, in_y = -ty, tx
        out_x, out_y = dy / elen, -dx / elen
        if i == local_f_idx:
            frontage_dir_world = (out_x * ca_r - out_y * sa_r, out_x * sa_r + out_y * ca_r)
        elif i in local_add_idxs:
            add_dirs_world.append((out_x * ca_r - out_y * sa_r, out_x * sa_r + out_y * ca_r))

        sb_mm = _edge_setback_mm(i, in_x, in_y)
        if sb_mm <= 0:
            continue
        if is_convex:
            hp = _edge_inward_halfplane(ea, eb, float(sb_mm))
            if hp is not None:
                buildable_local = buildable_local.intersection(hp)
        elif sb_mm > min_side or i in local_add_idxs or i == local_f_idx:
            pa = local_coords[(i - 1) % ln]
            nb = local_coords[(i + 2) % ln]
            cross_a = (ea[0] - pa[0]) * dy - (ea[1] - pa[1]) * dx
            cross_b = dx * (nb[1] - eb[1]) - dy * (nb[0] - eb[0])
            len_prev = math.hypot(ea[0] - pa[0], ea[1] - pa[1])
            len_next = math.hypot(nb[0] - eb[0], nb[1] - eb[1])
            dot_a = ((ea[0] - pa[0]) * tx + (ea[1] - pa[1]) * ty) / max(1.0, len_prev)
            dot_b = (tx * (nb[0] - eb[0]) + ty * (nb[1] - eb[1])) / max(1.0, len_next)
            ext_a = min(float(sb_mm), len_prev * 0.45) if (cross_a > 1e-3 and dot_a < -1e-3) else 0.0
            ext_b = min(float(sb_mm), len_next * 0.45) if (cross_b > 1e-3 and dot_b < -1e-3) else 0.0
            sa = (ea[0] - tx * ext_a, ea[1] - ty * ext_a)
            sb_pt = (eb[0] + tx * ext_b, eb[1] + ty * ext_b)
            strip = LineString([sa, sb_pt]).buffer(float(sb_mm) + 2.0, cap_style=2, join_style=2)
            buildable_local = buildable_local.difference(strip)

    if buildable_local.is_empty or buildable_local.area < 4_000_000:
        raise ZoningInfeasibleError(
            message=(
                f"Plot ({plot_area_sqm:.1f} m²) leaves insufficient buildable area after "
                f"municipal setbacks (F={sb_front/1000:.1f}m, R={sb_rear/1000:.1f}m, "
                f"L={sb_left/1000:.1f}m, R={sb_right/1000:.1f}m)."
            ),
            conflicting_groups=["Municipal Setbacks", "Plot Size"],
            suggestions=[
                "Increase plot dimensions or use Custom Bylaws to adjust local setback rules",
                "Check if smaller plot tier (<60 sqm) applies locally",
            ],
        )

    if buildable_local.geom_type == "MultiPolygon":
        buildable_local = max(buildable_local.geoms, key=lambda g: g.area)

    buildable_local = set_precision(buildable_local, 1.0)
    bminx, bminy, bmaxx, bmaxy = buildable_local.bounds
    best_rect = _find_inscribed_rect(buildable_local, bminx, bminy, bmaxx, bmaxy)

    max_cov_area_mm2 = (regs.max_ground_coverage_pct / 100.0) * plot_poly_mm.area
    rx0, ry0, rx1, ry1 = best_rect
    rect_area = (rx1 - rx0) * (ry1 - ry0)

    site_notch_voids_u: tuple[tuple[int, int, int, int], ...] = ()
    has_multi_wing = False
    max_cov_u2 = max(100, math.floor(max_cov_area_mm2 / (GRID_MM * GRID_MM)))
    if not is_convex and rect_area > 0 and buildable_local.area > rect_area * 1.15:
        gx0 = math.floor(bminx / GRID_MM) * GRID_MM
        gy0 = math.floor(bminy / GRID_MM) * GRID_MM
        gx1 = math.ceil(bmaxx / GRID_MM) * GRID_MM
        gy1 = math.ceil(bmaxy / GRID_MM) * GRID_MM
        notches = _extract_site_notch_voids_u(buildable_local, gx0, gy0, gx1, gy1)
        if notches:
            rx0, ry0, rx1, ry1 = gx0, gy0, gx1, gy1
            site_notch_voids_u = tuple(notches)
            has_multi_wing = True

    if not has_multi_wing and rect_area > max_cov_area_mm2 and rect_area > 0:
        scale = math.sqrt(max_cov_area_mm2 / rect_area)
        new_d = max(2400, int(((ry1 - ry0) * scale) // GRID_MM * GRID_MM))
        ry1 = ry0 + min(ry1 - ry0, new_d)
        if (rx1 - rx0) * (ry1 - ry0) > max_cov_area_mm2:
            new_w = max(2400, int((max_cov_area_mm2 / max(1, ry1 - ry0)) // GRID_MM * GRID_MM))
            rx1 = rx0 + min(rx1 - rx0, new_w)

    if (rx1 - rx0) < 2200 or (ry1 - ry0) < 2200:
        raise ZoningInfeasibleError(
            message=(
                f"Buildable bay ({(rx1 - rx0) / 1000:.1f}m × {(ry1 - ry0) / 1000:.1f}m) "
                "after setbacks is too narrow for habitable rooms."
            ),
            conflicting_groups=["Municipal Setbacks", "Minimum Room Widths"],
            suggestions=["Increase plot dimensions or configure Custom Bylaws setbacks"],
        )

    core_box = box(rx0, ry0, rx1, ry1).intersection(buildable_local) if has_multi_wing else box(rx0, ry0, rx1, ry1)
    residual = buildable_local.difference(core_box)
    residual_bays_world: list[list[tuple[int, int]]] = []
    if not residual.is_empty:
        geoms = list(residual.geoms) if residual.geom_type == "MultiPolygon" else [residual]
        for g in geoms:
            if g.geom_type == "Polygon" and g.area >= 800_000:
                residual_bays_world.append(
                    [_local_to_world(x, y, origin, axis_deg) for x, y in g.exterior.coords[:-1]]
                )

    buildable_world = [
        _local_to_world(x, y, origin, axis_deg)
        for x, y in buildable_local.exterior.coords[:-1]
    ]

    return EnvelopeResult(
        buildable_world_mm=buildable_world,
        axis_deg=axis_deg,
        origin_world_mm=origin,
        core_rect_local_mm=(rx0, ry0, rx1, ry1),
        residual_bays_world_mm=residual_bays_world,
        regs=regs,
        additional_road_dirs_world=tuple(add_dirs_world),
        frontage_dir_world=frontage_dir_world,
        site_notch_voids_local_u=site_notch_voids_u,
        max_coverage_u2=max_cov_u2,
        has_multi_wing=has_multi_wing,
        buildable_area_sqm=round(buildable_local.area / 1_000_000.0, 2),
        plot_area_sqm=round(plot_area_sqm, 2),
    )


def _valid_wh_pairs(
    min_w_u: int,
    max_w_u: int,
    min_h_u: int,
    max_h_u: int,
    min_area_u2: int,
    max_area_u2: int,
    max_aspect_ratio: float = 2.4,
) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for w in range(min_w_u, max_w_u + 1):
        for h in range(min_h_u, max_h_u + 1):
            area = w * h
            if area < min_area_u2 or area > max_area_u2:
                continue
            ratio = max(w / h, h / w)
            if ratio <= max_aspect_ratio:
                pairs.append((w, h))
    if not pairs:
        for w in range(min_w_u, max_w_u + 1):
            for h in range(min_h_u, max_h_u + 1):
                if min_area_u2 <= w * h <= max_area_u2 * 1.15:
                    pairs.append((w, h))
    return pairs


def _build_default_doors(
    rooms: list[RoomIntent],
    open_links: set[tuple[str, str]] | None = None,
) -> list[tuple[str, str, str]]:
    """Construct logical residential/commercial circulation graph without trapping rooms."""
    by_id = {r.room_id: r for r in rooms}
    doors: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str]] = set()
    canon_open = {(min(a, b), max(a, b)) for (a, b) in (open_links or set())}

    def add(a: str, b: str, dtype: str = "room_door") -> None:
        if a == b or a not in by_id or b not in by_id:
            return
        k = (min(a, b), max(a, b))
        if k not in seen:
            seen.add(k)
            doors.append((a, b, dtype))

    for r in rooms:
        for adj in r.adjacent_room_ids:
            if adj in by_id:
                is_bath = r.room_type in ("bathroom", "wc") or by_id[adj].room_type in ("bathroom", "wc")
                add(r.room_id, adj, "bath_door" if is_bath else "room_door")
        for ol in r.open_link_ids:
            if ol in by_id:
                canon_open.add((min(r.room_id, ol), max(r.room_id, ol)))

    for a, b in canon_open:
        if a in by_id and b in by_id:
            add(a, b, "sliding_door")

    corridors = [r for r in rooms if r.room_type == "corridor"]
    livings = [r for r in rooms if r.room_type in ("living", "cafe", "lobby", "workspace", "office")]
    foyers = [r for r in rooms if r.room_type in ("foyer", "reception")]
    dinings = [r for r in rooms if r.room_type == "dining"]
    kitchens = [r for r in rooms if r.room_type == "kitchen"]
    stairs = [r for r in rooms if r.room_type == "staircase"]
    elevators = [r for r in rooms if r.room_type == "elevator"]
    masters = [r for r in rooms if r.room_type == "master_bedroom"]
    beds = [r for r in rooms if r.room_type in ("bedroom", "study", "conference")]
    baths = [r for r in rooms if r.room_type in ("bathroom", "wc")]
    poojas = [r for r in rooms if r.room_type == "pooja"]
    utilities = [r for r in rooms if r.room_type == "utility"]
    balconies = [r for r in rooms if r.room_type == "balcony"]
    parkings = [r for r in rooms if r.room_type == "parking"]

    hub = corridors[0] if corridors else (livings[0] if livings else (foyers[0] if foyers else rooms[0]))
    alt_open_hub = (
        dinings[0]
        if (
            not corridors
            and livings
            and dinings
            and (min(livings[0].room_id, dinings[0].room_id), max(livings[0].room_id, dinings[0].room_id)) in canon_open
        )
        else hub
    )
    if foyers and livings:
        add(foyers[0].room_id, livings[0].room_id, "room_door")
    if corridors and livings:
        add(livings[0].room_id, corridors[0].room_id, "room_door")
    if dinings and livings:
        add(livings[0].room_id, dinings[0].room_id, "sliding_door")
    if kitchens:
        k_anchor = dinings[0] if dinings else (livings[0] if livings else hub)
        add(kitchens[0].room_id, k_anchor.room_id, "room_door")
    if utilities and kitchens:
        add(utilities[0].room_id, kitchens[0].room_id, "room_door")
    if poojas:
        p_anchor = livings[0] if livings else hub
        add(poojas[0].room_id, p_anchor.room_id, "room_door")
    for pk in parkings:
        pk_anchor = foyers[0] if foyers else (livings[0] if livings else hub)
        add(pk.room_id, pk_anchor.room_id, "room_door")
    for bal in balconies:
        b_anchor = livings[0] if livings else (corridors[0] if corridors else hub)
        add(bal.room_id, b_anchor.room_id, "sliding_door")
    for st in stairs:
        add(st.room_id, alt_open_hub.room_id, "room_door")
    for el in elevators:
        add(el.room_id, hub.room_id, "sliding_door")
    for m in masters:
        add(m.room_id, hub.room_id, "room_door")
    for idx_b, b in enumerate(beds):
        add(b.room_id, (alt_open_hub if idx_b % 2 == 1 else hub).room_id, "room_door")
    for idx, bt in enumerate(baths):
        if idx == 0 and masters:
            add(bt.room_id, masters[0].room_id, "bath_door")
        else:
            add(bt.room_id, (alt_open_hub if not corridors else hub).room_id, "bath_door")

    return doors


def _compute_empty_void_rects(
    occupied_rects_u: list[tuple[int, int, int, int]],
    bay_w_u: int,
    bay_h_u: int,
    cantilever_u: int = 0,
    site_notches_u: tuple[tuple[int, int, int, int], ...] = (),
) -> list[tuple[int, int, int, int]]:
    """Compute exact pairwise-disjoint rectangular obstacle voids not covered by Floor[i-1]."""
    if not occupied_rects_u:
        return list(site_notches_u)
    occ_boxes = [box(rx, ry, rx + rw, ry + rh) for rx, ry, rw, rh in occupied_rects_u]
    support_geom = unary_union(occ_boxes)
    if cantilever_u > 0:
        support_geom = support_geom.buffer(cantilever_u, join_style=2).intersection(box(0, 0, bay_w_u, bay_h_u))
    if site_notches_u:
        notch_union = unary_union([box(vx, vy, vx + vw, vy + vh) for vx, vy, vw, vh in site_notches_u])
        support_geom = support_geom.difference(notch_union)

    if support_geom.geom_type == "Polygon":
        coords_all = list(support_geom.exterior.coords)
        for inter in support_geom.interiors:
            coords_all.extend(inter.coords)
    else:
        coords_all = []
        for g in getattr(support_geom, "geoms", [support_geom]):
            if not g.is_empty:
                coords_all.extend(g.exterior.coords)
    xs = sorted({0, bay_w_u} | {round(px) for px, _ in coords_all if 0 <= round(px) <= bay_w_u})
    ys = sorted({0, bay_h_u} | {round(py) for _, py in coords_all if 0 <= round(py) <= bay_h_u})

    voids: list[tuple[int, int, int, int]] = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            x0, x1 = xs[i], xs[i + 1]
            y0, y1 = ys[j], ys[j + 1]
            if x1 <= x0 or y1 <= y0:
                continue
            cell = box(x0 + 0.05, y0 + 0.05, x1 - 0.05, y1 - 0.05)
            if not support_geom.covers(cell):
                voids.append((x0, y0, x1 - x0, y1 - y0))
    return voids


def _zone_target_xy(zone: str, bay_w_u: int, bay_h_u: int, rad_north: float) -> tuple[int, int]:
    dir_map = {
        "N": (0.0, 0.8),
        "NE": (0.8, 0.8),
        "E": (0.8, 0.0),
        "SE": (0.8, -0.8),
        "S": (0.0, -0.8),
        "SW": (-0.8, -0.8),
        "W": (-0.8, 0.0),
        "NW": (-0.8, 0.8),
        "CENTER": (0.0, 0.0),
    }
    nx_dir, ny_dir = dir_map.get(zone, (0.0, 0.0))
    lx = nx_dir * math.cos(-rad_north) - ny_dir * math.sin(-rad_north)
    ly = nx_dir * math.sin(-rad_north) + ny_dir * math.cos(-rad_north)
    tx = round((0.5 + 0.42 * lx) * bay_w_u)
    ty = round((0.5 + 0.42 * ly) * bay_h_u)
    return max(0, min(bay_w_u, tx)), max(0, min(bay_h_u, ty))


def _solve_single_floor(
    floor_index: int,
    rooms: list[RoomIntent],
    doors: list[tuple[str, str, str]],
    bay_w_u: int,
    bay_h_u: int,
    origin_local_mm: tuple[int, int],
    env: EnvelopeResult,
    site: SiteSpec,
    preset: str,
    locked_stair: tuple[str, int, int, int, int] | None = None,
    locked_elevator: tuple[str, int, int, int, int] | None = None,
    wet_anchor_xy_u: tuple[int, int] | None = None,
    disable_groups: set[str] | None = None,
    support_void_obstacles_u: list[tuple[int, int, int, int]] | None = None,
    pinned_rects_u: dict[str, tuple[int, int, int, int]] | None = None,
    floor_height_mm: int | None = None,
    extra_daylight_voids_u: list[tuple[int, int, int, int]] | None = None,
    archetype: str = "stepped_pavilion",
    max_det_time_s: float = 2.0,
    stair_preference: str = "dog_legged",
) -> tuple[
    list[dict],
    tuple[str, int, int, int, int] | None,
    tuple[str, int, int, int, int] | None,
    tuple[int, int] | None,
    list[tuple[int, int, int, int]],
]:
    """Pack a single floor cleanly via CP-SAT with strict doorway, wing-void, stair/lift core & scale caps."""
    disabled = disable_groups or set()
    is_stilt_f0 = site.has_stilt_parking and floor_index == 0
    eff_fl_h_mm = floor_height_mm or site.floor_heights_mm.get(floor_index, site.floor_to_floor_mm)
    vastu_pack = load_vastu_pack()
    regs = env.regs
    ox, oy = origin_local_mm
    pinned_map = pinned_rects_u or {}

    if bay_w_u < 22 or bay_h_u < 22:
        raise ZoningInfeasibleError(
            message=f"Buildable planning bay ({bay_w_u * GRID_MM / 1000:.1f}m × {bay_h_u * GRID_MM / 1000:.1f}m) is too small.",
            conflicting_groups=["Plot Setbacks", "Minimum Room Widths"],
            suggestions=["Reduce setbacks or choose a larger plot"],
        )

    model = cp_model.CpModel()
    g_code = model.NewBoolVar("grp_code_mins")
    g_stair = model.NewBoolVar("grp_stair_core")
    g_light = model.NewBoolVar("grp_daylight")
    g_vastu = model.NewBoolVar("grp_vastu_strict")
    g_doors = model.NewBoolVar("grp_door_adj")

    x_v, y_v, w_v, h_v, endx_v, endy_v, area_v = {}, {}, {}, {}, {}, {}, {}
    ix_v, iy_v = {}, {}

    min_flight_w_mm = max(900, round(regs.nbc_rules.stair_min_flight_width_m * 1000))
    req_risers = max(12, math.ceil(eff_fl_h_mm / max(150, regs.nbc_rules.stair_max_riser_mm)))
    half_risers = math.ceil(req_risers / 2)
    if stair_preference == "straight":
        req_stair_w_u = math.ceil((min_flight_w_mm + 100) / GRID_MM)
        req_stair_len_u = math.ceil(
            max(3000, (req_risers - 1) * regs.nbc_rules.stair_min_tread_mm + min_flight_w_mm) / GRID_MM
        )
    else:
        code_min_dog_w_u = math.ceil((2 * min_flight_w_mm + 100) / GRID_MM)
        req_stair_len_u = math.ceil(
            max(2100, (half_risers - 1) * regs.nbc_rules.stair_min_tread_mm + min_flight_w_mm) / GRID_MM
        )
        if bay_w_u >= 55 and bay_h_u >= 55:
            req_stair_w_u = max(code_min_dog_w_u, math.ceil(2260 / GRID_MM))
        else:
            req_stair_w_u = code_min_dog_w_u

    non_ots_rooms = [rm for rm in rooms if rm.room_type != "ots"]
    total_target_u2 = sum(
        max(100, round((rm.target_area_sqm * 1_000_000) / (GRID_MM * GRID_MM)))
        for rm in non_ots_rooms
    )
    bay_area_u2 = bay_w_u * bay_h_u
    eff_area_factor = 0.80
    if total_target_u2 > 0.80 * bay_area_u2 and len(non_ots_rooms) >= 3 and total_target_u2 <= 1.25 * bay_area_u2:
        eff_area_factor = max(0.60, min(0.80, (0.74 * bay_area_u2) / max(1, total_target_u2)))

    for r in rooms:
        rid = r.room_id
        exact_rect = (
            r.preferred_rect_u
            if (rid not in pinned_map and r.exact_pin_rect and r.preferred_rect_u is not None)
            else None
        )
        if rid in pinned_map or exact_rect is not None:
            px, py, pw, ph = pinned_map.get(rid, exact_rect)  # type: ignore[assignment]
            pw = min(bay_w_u, max(6, pw))
            ph = min(bay_h_u, max(6, ph))
            px = max(0, min(bay_w_u - pw, px))
            py = max(0, min(bay_h_u - ph, py))
            x_v[rid] = model.NewIntVar(px, px, f"x_{rid}")
            y_v[rid] = model.NewIntVar(py, py, f"y_{rid}")
            w_v[rid] = model.NewIntVar(pw, pw, f"w_{rid}")
            h_v[rid] = model.NewIntVar(ph, ph, f"h_{rid}")
            endx_v[rid] = model.NewIntVar(px + pw, px + pw, f"ex_{rid}")
            endy_v[rid] = model.NewIntVar(py + ph, py + ph, f"ey_{rid}")
            area_v[rid] = model.NewIntVar(pw * ph, pw * ph, f"ar_{rid}")
        elif locked_stair and r.room_type == "staircase":
            _, sx, sy, sw, sh = locked_stair
            sx = min(sx, max(0, bay_w_u - sw))
            sy = min(sy, max(0, bay_h_u - sh))
            x_v[rid] = model.NewIntVar(0, max(0, bay_w_u - sw), f"x_{rid}")
            y_v[rid] = model.NewIntVar(0, max(0, bay_h_u - sh), f"y_{rid}")
            w_v[rid] = model.NewIntVar(sw, sw, f"w_{rid}")
            h_v[rid] = model.NewIntVar(sh, sh, f"h_{rid}")
            endx_v[rid] = model.NewIntVar(sw, bay_w_u, f"ex_{rid}")
            endy_v[rid] = model.NewIntVar(sh, bay_h_u, f"ey_{rid}")
            area_v[rid] = model.NewIntVar(sw * sh, sw * sh, f"ar_{rid}")
            model.Add(x_v[rid] == sx).OnlyEnforceIf(g_stair)
            model.Add(y_v[rid] == sy).OnlyEnforceIf(g_stair)
        elif locked_elevator and r.room_type == "elevator":
            _, ex_l, ey_l, ew_l, eh_l = locked_elevator
            ex_l = min(ex_l, max(0, bay_w_u - ew_l))
            ey_l = min(ey_l, max(0, bay_h_u - eh_l))
            x_v[rid] = model.NewIntVar(0, max(0, bay_w_u - ew_l), f"x_{rid}")
            y_v[rid] = model.NewIntVar(0, max(0, bay_h_u - eh_l), f"y_{rid}")
            w_v[rid] = model.NewIntVar(ew_l, ew_l, f"w_{rid}")
            h_v[rid] = model.NewIntVar(eh_l, eh_l, f"h_{rid}")
            endx_v[rid] = model.NewIntVar(ew_l, bay_w_u, f"ex_{rid}")
            endy_v[rid] = model.NewIntVar(eh_l, bay_h_u, f"ey_{rid}")
            area_v[rid] = model.NewIntVar(ew_l * eh_l, ew_l * eh_l, f"ar_{rid}")
            model.Add(x_v[rid] == ex_l).OnlyEnforceIf(g_stair)
            model.Add(y_v[rid] == ey_l).OnlyEnforceIf(g_stair)
        else:
            code_req = regs.room_minimums.get(r.room_type)
            has_code_req = code_req is not None and "code" not in disabled
            code_min_w_m = code_req.min_width_m if has_code_req else min(1.0, r.min_width_m)
            min_area_m2 = code_req.min_area_sqm if has_code_req else max(1.2, r.target_area_sqm * 0.50)
            code_min_w_u = max(9, math.ceil((code_min_w_m * 1000) / GRID_MM))
            r_min_u = max(code_min_w_u, math.ceil((r.min_width_m * 1000) / GRID_MM)) if "code" not in disabled else code_min_w_u
            if code_min_w_u > bay_w_u or code_min_w_u > bay_h_u:
                raise ZoningInfeasibleError(
                    message=f"Room '{r.label}' minimum width ({code_min_w_m:.1f}m) exceeds buildable bay ({bay_w_u/10:.1f}m x {bay_h_u/10:.1f}m).",
                    conflicting_groups=["Code Room Minimums", "Plot Setbacks"],
                    suggestions=["Reduce setbacks or adjust building footprint"],
                )
            if "relax_min_w" in disabled:
                eff_min_u = max(code_min_w_u, min(r_min_u, int(min(bay_w_u, bay_h_u) * 0.45)))
            elif len(rooms) >= 3 and min(bay_w_u, bay_h_u) - r_min_u < 12:
                eff_min_u = max(code_min_w_u, min(r_min_u, int(min(bay_w_u, bay_h_u) * 0.72)))
            else:
                eff_min_u = r_min_u
                if eff_min_u > bay_w_u or eff_min_u > bay_h_u:
                    raise ZoningInfeasibleError(
                        message=f"Room '{r.label}' minimum width ({r.min_width_m:.1f}m) exceeds buildable bay ({bay_w_u/10:.1f}m x {bay_h_u/10:.1f}m).",
                        conflicting_groups=["Code Room Minimums", "Plot Setbacks"],
                        suggestions=["Reduce setbacks or adjust building footprint"],
                    )
            min_w_u = eff_min_u
            min_h_u = eff_min_u

            code_min_area_u2 = math.ceil((min_area_m2 * 1_000_000) / (GRID_MM * GRID_MM))
            target_u2 = max(round((r.target_area_sqm * 1_000_000) / (GRID_MM * GRID_MM)), code_min_area_u2)
            if r.room_type == "corridor":
                min_w_u = min(12, bay_w_u)
                min_h_u = min(12, bay_h_u)
                max_w_u = min(bay_w_u, max(min_w_u + 20, math.ceil(math.sqrt(target_u2 * 4.5))))
                max_h_u = min(bay_h_u, max(min_h_u + 20, math.ceil(math.sqrt(target_u2 * 4.5))))
                min_a_u2 = min_w_u * min_h_u
                max_a_u2 = min(bay_w_u * bay_h_u, max(min_a_u2 + 200, int(target_u2 * 2.2)))
            elif r.room_type == "elevator":
                min_w_u = min(bay_w_u, 15)
                min_h_u = min(bay_h_u, 15)
                max_w_u = min(bay_w_u, 19)
                max_h_u = min(bay_h_u, 19)
                min_a_u2 = min_w_u * min_h_u
                max_a_u2 = max_w_u * max_h_u
            elif r.room_type == "parking":
                min_w_u = min(bay_w_u, 24)
                min_h_u = min(bay_h_u, 24)
                max_w_u = bay_w_u if is_stilt_f0 else min(bay_w_u, max(min_w_u + 18, math.ceil(math.sqrt(target_u2 * 2.5))))
                max_h_u = bay_h_u if is_stilt_f0 else min(bay_h_u, max(min_h_u + 24, math.ceil(math.sqrt(target_u2 * 2.8))))
                min_a_u2 = min(bay_w_u * bay_h_u, max(1200, int(target_u2 * (0.55 if is_stilt_f0 else 0.72))))
                max_a_u2 = (bay_w_u * bay_h_u) if is_stilt_f0 else max(min_a_u2 + 200, int(target_u2 * 1.9))
            elif is_stilt_f0 and r.room_type == "foyer":
                min_w_u = min(bay_w_u, 15)
                min_h_u = min(bay_h_u, 15)
                max_w_u = bay_w_u
                max_h_u = bay_h_u
                min_a_u2 = max(360, int(target_u2 * 0.45))
                max_a_u2 = bay_w_u * bay_h_u
            elif r.room_type == "staircase":
                is_compact_bay = bay_w_u < 55 or bay_h_u < 55 or env.plot_area_sqm < 70.0
                if stair_preference == "straight":
                    min_w_u = min(bay_w_u, req_stair_w_u)
                    min_h_u = min(bay_h_u, req_stair_w_u)
                    max_w_u = min(bay_w_u, max(min_w_u + 12, req_stair_len_u + 6))
                    max_h_u = min(bay_h_u, max(min_h_u + 12, req_stair_len_u + 6))
                    min_a_u2 = min(max_w_u * max_h_u, max(code_min_area_u2, req_stair_w_u * min(req_stair_len_u, max(max_w_u, max_h_u))))
                    max_a_u2 = max(min_a_u2 + 120, req_stair_len_u * (req_stair_w_u + 6), int(target_u2 * 1.45))
                else:
                    min_w_u = min(bay_w_u, max(min_w_u, req_stair_w_u))
                    min_h_u = min(bay_h_u, max(min_h_u, 18 if is_compact_bay else 20))
                    max_w_u = min(bay_w_u, max(min_w_u + 12, req_stair_len_u + 4, math.ceil(math.sqrt(target_u2 * 2.0))))
                    max_h_u = min(bay_h_u, max(min_h_u + 12, req_stair_len_u + 4, math.ceil(math.sqrt(target_u2 * 2.0))))
                    area_mult = min(eff_area_factor, 0.72) if is_compact_bay else eff_area_factor
                    min_a_u2 = max(int(target_u2 * area_mult), code_min_area_u2)
                    req_core_u2 = min(max_w_u, req_stair_w_u) * min(max_h_u, req_stair_len_u)
                    max_a_u2 = max(min_a_u2 + 120, req_core_u2 + 160, int(target_u2 * 1.45))
            else:
                # Strict realistic aspect (<= 2.4) & area cap (<= 2.2 * target_area) so estate rooms never stretch to 40m!
                area_cap_mult = 1.35 if (archetype == "open_zero_waste" and r.room_type == "living") else 1.85
                area_cap_mult = min(2.2, area_cap_mult)
                min_a_u2 = max(int(target_u2 * eff_area_factor), code_min_area_u2) if "code" not in disabled else int(target_u2 * min(0.75, eff_area_factor))
                max_a_u2 = min(bay_w_u * bay_h_u, max(min_a_u2 + 20, int(target_u2 * area_cap_mult)))
                max_span = math.ceil(math.sqrt(max_a_u2 * 2.4)) + 4
                max_w_u = min(bay_w_u, max(min_w_u + 8, max_span))
                max_h_u = min(bay_h_u, max(min_h_u + 8, max_span))

            dom_min_w = min(min_w_u, 9) if r.room_type not in ("corridor", "parking", "foyer", "elevator") else min_w_u
            dom_min_h = min(min_h_u, 9) if r.room_type not in ("corridor", "parking", "foyer", "elevator") else min_h_u
            x_v[rid] = model.NewIntVar(0, max(0, bay_w_u - dom_min_w), f"x_{rid}")
            y_v[rid] = model.NewIntVar(0, max(0, bay_h_u - dom_min_h), f"y_{rid}")
            w_v[rid] = model.NewIntVar(dom_min_w, max_w_u, f"w_{rid}")
            h_v[rid] = model.NewIntVar(dom_min_h, max_h_u, f"h_{rid}")
            endx_v[rid] = model.NewIntVar(dom_min_w, bay_w_u, f"ex_{rid}")
            endy_v[rid] = model.NewIntVar(dom_min_h, bay_h_u, f"ey_{rid}")
            area_v[rid] = model.NewIntVar(dom_min_w * dom_min_h, max_w_u * max_h_u, f"ar_{rid}")
            model.AddMultiplicationEquality(area_v[rid], [w_v[rid], h_v[rid]])

            if r.room_type != "corridor":
                if r.room_type == "staircase":
                    max_ratio = 5.2 if stair_preference == "straight" else 2.6
                elif is_stilt_f0 and r.room_type in ("parking", "foyer"):
                    max_ratio = 4.5
                elif r.room_type == "balcony":
                    max_ratio = 3.2
                else:
                    max_ratio = 2.4
                pairs = _valid_wh_pairs(
                    min_w_u, max_w_u, min_h_u, max_h_u, min_a_u2, max_a_u2, max_aspect_ratio=max_ratio
                )
                if r.room_type == "parking" and (bay_w_u >= 46 or bay_h_u >= 46):
                    car_pairs = [(w, h) for (w, h) in pairs if (w >= 24 and h >= 46) or (w >= 46 and h >= 24)]
                    if car_pairs:
                        pairs = car_pairs
                if not pairs:
                    raise ZoningInfeasibleError(
                        message=f"Room '{r.label}' ({min_area_m2:.1f} m²) cannot fit inside buildable bay.",
                        conflicting_groups=["Code Room Minimums", "Requested Program"],
                        suggestions=["Increase plot size, move rooms to upper floors, or lower room areas"],
                    )
                model.AddAllowedAssignments([w_v[rid], h_v[rid]], pairs)
                if "code" not in disabled:
                    model.Add(w_v[rid] >= min_w_u).OnlyEnforceIf(g_code)
                    model.Add(h_v[rid] >= min_h_u).OnlyEnforceIf(g_code)
                    model.Add(area_v[rid] >= min_a_u2).OnlyEnforceIf(g_code)
                if (
                    r.room_type == "staircase"
                    and bay_w_u >= req_stair_w_u
                    and bay_h_u >= req_stair_w_u
                    and (req_stair_len_u <= max_w_u or req_stair_len_u <= max_h_u)
                ):
                    st_ok_w = model.NewBoolVar(f"st_w_{rid}")
                    st_ok_h = model.NewBoolVar(f"st_h_{rid}")
                    model.Add(w_v[rid] >= min(req_stair_len_u, max_w_u)).OnlyEnforceIf(st_ok_w)
                    model.Add(h_v[rid] >= min(req_stair_w_u, max_h_u)).OnlyEnforceIf(st_ok_w)
                    model.Add(h_v[rid] >= min(req_stair_len_u, max_h_u)).OnlyEnforceIf(st_ok_h)
                    model.Add(w_v[rid] >= min(req_stair_w_u, max_w_u)).OnlyEnforceIf(st_ok_h)
                    model.AddBoolOr([st_ok_w, st_ok_h]).OnlyEnforceIf(g_stair)

            if r.room_type == "parking" and floor_index == 0 and rid not in pinned_map:
                model.Add(y_v[rid] == 0)

        ix_v[rid] = model.NewIntervalVar(x_v[rid], w_v[rid], endx_v[rid], f"ix_{rid}")
        iy_v[rid] = model.NewIntervalVar(y_v[rid], h_v[rid], endy_v[rid], f"iy_{rid}")

    ots_boxes = [
        box(
            r.preferred_rect_u[0],
            r.preferred_rect_u[1],
            r.preferred_rect_u[0] + r.preferred_rect_u[2],
            r.preferred_rect_u[1] + r.preferred_rect_u[3],
        )
        for r in rooms
        if r.room_type == "ots" and r.exact_pin_rect and r.preferred_rect_u is not None
    ]
    ots_union = unary_union(ots_boxes) if ots_boxes else None
    raw_voids = (
        support_void_obstacles_u
        if support_void_obstacles_u is not None
        else list(env.site_notch_voids_local_u)
    )
    active_voids: list[tuple[int, int, int, int]] = []
    for vx, vy, vw, vh in raw_voids:
        if ots_union is None:
            active_voids.append((vx, vy, vw, vh))
            continue
        vbox = box(vx, vy, vx + vw, vy + vh)
        rem = vbox.difference(ots_union)
        if rem.is_empty or rem.area < 0.5:
            continue
        if rem.equals(vbox):
            active_voids.append((vx, vy, vw, vh))
        else:
            rxs = sorted({vx, vx + vw} | {round(px) for ob in ots_boxes for px in (ob.bounds[0], ob.bounds[2]) if vx < px < vx + vw})
            rys = sorted({vy, vy + vh} | {round(py) for ob in ots_boxes for py in (ob.bounds[1], ob.bounds[3]) if vy < py < vy + vh})
            for i in range(len(rxs) - 1):
                for j in range(len(rys) - 1):
                    cx0, cx1, cy0, cy1 = rxs[i], rxs[i + 1], rys[j], rys[j + 1]
                    if cx1 > cx0 and cy1 > cy0 and not ots_union.contains(box(cx0 + 0.05, cy0 + 0.05, cx1 - 0.05, cy1 - 0.05)):
                        active_voids.append((cx0, cy0, cx1 - cx0, cy1 - cy0))

    obs_x = [model.NewFixedSizeIntervalVar(vx, vw, f"voidx_{o_idx}") for o_idx, (vx, _vy, vw, _vh) in enumerate(active_voids)]
    obs_y = [model.NewFixedSizeIntervalVar(vy, vh, f"voidy_{o_idx}") for o_idx, (_vx, vy, _vw, vh) in enumerate(active_voids)]
    model.AddNoOverlap2D(list(ix_v.values()) + obs_x, list(iy_v.values()) + obs_y)

    if env.has_multi_wing and env.max_coverage_u2 and floor_index == 0 and "code" not in disabled:
        model.Add(sum(area_v.values()) <= env.max_coverage_u2).OnlyEnforceIf(g_code)

    # Doorway shared-wall overlap constraints (hard when "doors" enabled, high-weight soft when "doors_soft" enabled)
    soft_door_terms: list[Any] = []
    if "doors" not in disabled:
        use_soft_doors = "doors_soft" in disabled
        for idx, (ra, rb, dtype) in enumerate(doors):
            if ra not in x_v or rb not in x_v:
                continue
            door_u = 12 if dtype in ("room_door", "main_door", "sliding_door") else 10
            b_lr = model.NewBoolVar(f"d_lr_{idx}")
            b_rl = model.NewBoolVar(f"d_rl_{idx}")
            b_tb = model.NewBoolVar(f"d_tb_{idx}")
            b_bt = model.NewBoolVar(f"d_bt_{idx}")

            model.Add(endx_v[ra] == x_v[rb]).OnlyEnforceIf(b_lr)
            model.Add(endx_v[rb] == x_v[ra]).OnlyEnforceIf(b_rl)
            model.Add(endy_v[ra] == y_v[rb]).OnlyEnforceIf(b_tb)
            model.Add(endy_v[rb] == y_v[ra]).OnlyEnforceIf(b_bt)

            ov_y_min = model.NewIntVar(0, bay_h_u, f"ovymin_{idx}")
            ov_y_max = model.NewIntVar(0, bay_h_u, f"ovymax_{idx}")
            model.AddMaxEquality(ov_y_min, [y_v[ra], y_v[rb]])
            model.AddMinEquality(ov_y_max, [endy_v[ra], endy_v[rb]])
            model.Add(ov_y_max - ov_y_min >= door_u).OnlyEnforceIf(b_lr)
            model.Add(ov_y_max - ov_y_min >= door_u).OnlyEnforceIf(b_rl)

            ov_x_min = model.NewIntVar(0, bay_w_u, f"ovxmin_{idx}")
            ov_x_max = model.NewIntVar(0, bay_w_u, f"ovxmax_{idx}")
            model.AddMaxEquality(ov_x_min, [x_v[ra], x_v[rb]])
            model.AddMinEquality(ov_x_max, [endx_v[ra], endx_v[rb]])
            model.Add(ov_x_max - ov_x_min >= door_u).OnlyEnforceIf(b_tb)
            model.Add(ov_x_max - ov_x_min >= door_u).OnlyEnforceIf(b_bt)

            if use_soft_doors:
                d_ok = model.NewBoolVar(f"d_ok_{idx}")
                model.Add(b_lr + b_rl + b_tb + b_bt >= 1).OnlyEnforceIf(d_ok)
                soft_door_terms.append((1 - d_ok) * 5000)
            else:
                model.AddBoolOr([b_lr, b_rl, b_tb, b_bt]).OnlyEnforceIf(g_doors)

    # Exterior perimeter & courtyard/OTS daylight access (prevents windowless habitable rooms)
    if "daylight" not in disabled:
        for r in rooms:
            needs_foyer_ext = site.has_stilt_parking and floor_index == 0 and r.room_type == "foyer"
            if (
                not r.requires_exterior_light
                or r.room_type in ("corridor", "foyer", "bathroom", "wc", "staircase", "elevator", "pooja", "parking", "ots")
            ) and not needs_foyer_ext:
                continue
            rid = r.room_id
            on_l = model.NewBoolVar(f"ext_l_{rid}")
            on_r = model.NewBoolVar(f"ext_r_{rid}")
            on_b = model.NewBoolVar(f"ext_b_{rid}")
            on_t = model.NewBoolVar(f"ext_t_{rid}")
            model.Add(x_v[rid] == 0).OnlyEnforceIf(on_l)
            model.Add(endx_v[rid] == bay_w_u).OnlyEnforceIf(on_r)
            model.Add(y_v[rid] == 0).OnlyEnforceIf(on_b)
            model.Add(endy_v[rid] == bay_h_u).OnlyEnforceIf(on_t)
            light_bools = [on_l, on_r, on_b, on_t]

            for n_i, (vx, vy, vw, vh) in enumerate(
                list(env.site_notch_voids_local_u) + list(extra_daylight_voids_u or [])
            ):
                if vx > 0:
                    nb = model.NewBoolVar(f"n_l_{rid}_{n_i}")
                    model.Add(endx_v[rid] == vx).OnlyEnforceIf(nb)
                    model.Add(endy_v[rid] >= vy + 6).OnlyEnforceIf(nb)
                    model.Add(y_v[rid] <= vy + vh - 6).OnlyEnforceIf(nb)
                    light_bools.append(nb)
                if vx + vw < bay_w_u:
                    nb = model.NewBoolVar(f"n_r_{rid}_{n_i}")
                    model.Add(x_v[rid] == vx + vw).OnlyEnforceIf(nb)
                    model.Add(endy_v[rid] >= vy + 6).OnlyEnforceIf(nb)
                    model.Add(y_v[rid] <= vy + vh - 6).OnlyEnforceIf(nb)
                    light_bools.append(nb)
                if vy > 0:
                    nb = model.NewBoolVar(f"n_b_{rid}_{n_i}")
                    model.Add(endy_v[rid] == vy).OnlyEnforceIf(nb)
                    model.Add(endx_v[rid] >= vx + 6).OnlyEnforceIf(nb)
                    model.Add(x_v[rid] <= vx + vw - 6).OnlyEnforceIf(nb)
                    light_bools.append(nb)
                if vy + vh < bay_h_u:
                    nb = model.NewBoolVar(f"n_t_{rid}_{n_i}")
                    model.Add(y_v[rid] == vy + vh).OnlyEnforceIf(nb)
                    model.Add(endx_v[rid] >= vx + 6).OnlyEnforceIf(nb)
                    model.Add(x_v[rid] <= vx + vw - 6).OnlyEnforceIf(nb)
                    light_bools.append(nb)

            model.AddBoolOr(light_bools).OnlyEnforceIf(g_light)

        # Wrap interior OTS sky-courts cleanly
        for oidx, ob in enumerate(ots_boxes):
            ox_b, oy_b = round(ob.bounds[0]), round(ob.bounds[1])
            ow_b = round(ob.bounds[2] - ob.bounds[0])
            oh_b = round(ob.bounds[3] - ob.bounds[1])
            if ox_b >= 14 and oy_b >= 14 and ox_b + ow_b <= bay_w_u - 14 and oy_b + oh_b <= bay_h_u - 14:
                ring_pts = [
                    (ox_b + 2, oy_b - 1),
                    (ox_b + ow_b // 2, oy_b - 1),
                    (ox_b + ow_b - 3, oy_b - 1),
                    (ox_b + 2, oy_b + oh_b),
                    (ox_b + ow_b // 2, oy_b + oh_b),
                    (ox_b + ow_b - 3, oy_b + oh_b),
                    (ox_b - 1, oy_b + 2),
                    (ox_b - 1, oy_b + oh_b // 2),
                    (ox_b - 1, oy_b + oh_b - 3),
                    (ox_b + ow_b, oy_b + 2),
                    (ox_b + ow_b, oy_b + oh_b // 2),
                    (ox_b + ow_b, oy_b + oh_b - 3),
                ]
                for p_i, (px, py) in enumerate(ring_pts):
                    hit_vars: list[cp_model.IntVar] = []
                    for rm_c in rooms:
                        if rm_c.room_type == "ots":
                            continue
                        crid = rm_c.room_id
                        hv = model.NewBoolVar(f"otswrap_{oidx}_{p_i}_{crid}")
                        model.Add(x_v[crid] <= px).OnlyEnforceIf(hv)
                        model.Add(endx_v[crid] >= px + 1).OnlyEnforceIf(hv)
                        model.Add(y_v[crid] <= py).OnlyEnforceIf(hv)
                        model.Add(endy_v[crid] >= py + 1).OnlyEnforceIf(hv)
                        hit_vars.append(hv)
                    if hit_vars:
                        model.AddBoolOr(hit_vars).OnlyEnforceIf(g_light)

    obj_terms: list[Any] = []
    if site.diagonal_vastu_policy == "align_plot":
        total_vastu_deg = round((env.axis_deg + site.north_angle_deg) / 90.0) * 90.0
    else:
        total_vastu_deg = env.axis_deg + site.north_angle_deg
    rad_north = math.radians(total_vastu_deg)

    for r in rooms:
        rid = r.room_id
        if r.room_type == "corridor":
            obj_terms.append((w_v[rid] + h_v[rid]) * 3)
        elif is_stilt_f0 and r.room_type in ("parking", "foyer") and rid not in pinned_map:
            pass
        elif rid not in pinned_map:
            target_w_u = max(12, round(math.sqrt(r.target_area_sqm * 100)))
            w_diff = model.NewIntVar(0, bay_w_u, f"wd_{rid}")
            h_diff = model.NewIntVar(0, bay_h_u, f"hd_{rid}")
            model.AddAbsEquality(w_diff, w_v[rid] - target_w_u)
            model.AddAbsEquality(h_diff, h_v[rid] - target_w_u)
            obj_terms.append((w_diff + h_diff) * 4)

        if site.has_stilt_parking and floor_index == 0 and rid not in pinned_map:
            if r.room_type == "parking":
                obj_terms.append(-(w_v[rid] + h_v[rid]) * 24)
            elif r.room_type == "foyer":
                obj_terms.append(-(w_v[rid] + h_v[rid]) * 18)
        if r.room_type == "balcony" and rid not in pinned_map:
            obj_terms.append(y_v[rid] * 6)

        if site.vastu_mode != "off" and "vastu" not in disabled and rid not in pinned_map:
            weights = vastu_pack.room_zone_weights.get(r.room_type, {})
            if weights:
                best_zone = r.preferred_zone or max(weights.items(), key=lambda kv: kv[1])[0]
                zx, zy = _zone_target_xy(best_zone, bay_w_u, bay_h_u, rad_north)
                dx_v = model.NewIntVar(0, bay_w_u * 2, f"vdx_{rid}")
                dy_v = model.NewIntVar(0, bay_h_u * 2, f"vdy_{rid}")
                cx2 = model.NewIntVar(0, bay_w_u * 2, f"cx2_{rid}")
                cy2 = model.NewIntVar(0, bay_h_u * 2, f"cy2_{rid}")
                model.Add(cx2 == x_v[rid] + endx_v[rid])
                model.Add(cy2 == y_v[rid] + endy_v[rid])
                model.AddAbsEquality(dx_v, cx2 - zx * 2)
                model.AddAbsEquality(dy_v, cy2 - zy * 2)
                vastu_weight = 14 if preset in ("vastu_optimal", "stepped_pavilion") else 6
                if site.vastu_mode == "strict":
                    vastu_weight += 8
                obj_terms.append((dx_v + dy_v) * vastu_weight)
                if site.vastu_mode == "strict" and r.room_type in ("bathroom", "wc") and bay_w_u >= 60 and bay_h_u >= 60:
                    zx_ne, zy_ne = _zone_target_xy("NE", bay_w_u, bay_h_u, rad_north)
                    ne_dx = model.NewIntVar(0, bay_w_u * 2, f"nedx_{rid}")
                    ne_dy = model.NewIntVar(0, bay_h_u * 2, f"nedy_{rid}")
                    model.AddAbsEquality(ne_dx, (x_v[rid] + endx_v[rid]) - zx_ne * 2)
                    model.AddAbsEquality(ne_dy, (y_v[rid] + endy_v[rid]) - zy_ne * 2)
                    model.Add(ne_dx + ne_dy >= max(bay_w_u, bay_h_u) // 2).OnlyEnforceIf(g_vastu)

        if wet_anchor_xy_u and r.room_type in ("bathroom", "wc", "kitchen") and rid not in pinned_map:
            awx, awy = wet_anchor_xy_u
            wdx = model.NewIntVar(0, bay_w_u, f"wetx_{rid}")
            wdy = model.NewIntVar(0, bay_h_u, f"wety_{rid}")
            model.AddAbsEquality(wdx, x_v[rid] - awx)
            model.AddAbsEquality(wdy, y_v[rid] - awy)
            obj_terms.append((wdx + wdy) * 5)

        if r.avoid_adjacent_room_ids and rid not in pinned_map:
            for avoid_id in r.avoid_adjacent_room_ids:
                if avoid_id in x_v and avoid_id != rid:
                    adx = model.NewIntVar(0, bay_w_u * 2, f"avdx_{rid}_{avoid_id}")
                    ady = model.NewIntVar(0, bay_h_u * 2, f"avdy_{rid}_{avoid_id}")
                    model.AddAbsEquality(adx, (x_v[rid] + endx_v[rid]) - (x_v[avoid_id] + endx_v[avoid_id]))
                    model.AddAbsEquality(ady, (y_v[rid] + endy_v[rid]) - (y_v[avoid_id] + endy_v[avoid_id]))
                    obj_terms.append(-(adx + ady) * 2)

        if r.quiet_side and rid not in pinned_map:
            obj_terms.append((bay_h_u - endy_v[rid]) * 4)

    used_max_x = model.NewIntVar(0, bay_w_u, "used_max_x")
    used_max_y = model.NewIntVar(0, bay_h_u, "used_max_y")
    model.AddMaxEquality(used_max_x, list(endx_v.values()))
    model.AddMaxEquality(used_max_y, list(endy_v.values()))
    if not (site.has_stilt_parking and floor_index == 0):
        compact_w = 25 if preset == "compact_core" else 12
        obj_terms.append((used_max_x + used_max_y) * compact_w)

    if preset in ("courtyard_daylight", "courtyard_atrium"):
        for r in rooms:
            if r.room_type == "living":
                obj_terms.append(y_v[r.room_id] * 10)

    obj_terms.extend(soft_door_terms)
    model.Minimize(sum(obj_terms))
    model.AddAssumptions([g_code, g_stair, g_light, g_vastu, g_doors])

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 42
    solver.parameters.relative_gap_limit = 0.05
    solver.parameters.max_deterministic_time = max(1.0, float(max_det_time_s))
    solver.parameters.max_time_in_seconds = max(8.0, float(max_det_time_s) * 5.0)
    status = solver.Solve(model)

    if status == cp_model.UNKNOWN:
        solver.parameters.max_deterministic_time = max(3.5, float(max_det_time_s) * 2.2)
        solver.parameters.max_time_in_seconds = max(16.0, float(max_det_time_s) * 8.0)
        status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        conflicts: list[str] = []
        suggestions: list[str] = []
        bad_assumps = set(solver.SufficientAssumptionsForInfeasibility()) if status == cp_model.INFEASIBLE else set()
        if g_doors.Index() in bad_assumps:
            conflicts.append("Room Doorway Adjacencies")
            suggestions.append("Adjust room arrangement or reduce simultaneous required adjacencies")
        if g_light.Index() in bad_assumps:
            conflicts.append("Exterior Daylight Constraints")
            suggestions.append("Move secondary spaces inward or add an OTS courtyard shaft")
        if g_code.Index() in bad_assumps:
            conflicts.append("Code Room Minimums & Ground Coverage")
            suggestions.append("Relax room target areas by 10-15% or move rooms to upper floors")
        if g_stair.Index() in bad_assumps:
            conflicts.append("Aligned Stair / Elevator Core & Ergonomics")
            suggestions.append("Adjust plot setbacks or widen buildable bay")
        if g_vastu.Index() in bad_assumps:
            conflicts.append("Strict Vastu Quadrants")
            suggestions.append("Switch Vastu from Strict to Advisory")
        if pinned_map:
            conflicts.append("Pinned Room Locations")
            suggestions.append("Unpin locked rooms before re-solving")

        raise ZoningInfeasibleError(
            message=(
                f"Floor {floor_index} rooms ({len(rooms)} spaces) cannot pack inside buildable bay "
                f"({bay_w_u * GRID_MM / 1000:.1f}m × {bay_h_u * GRID_MM / 1000:.1f}m) within setbacks."
            ),
            conflicting_groups=conflicts or ["Plot Capacity", "Room Areas"],
            suggestions=suggestions or [
                "Move bedrooms to upper floors (G+1 / G+2)",
                "Reduce target room areas or adjust municipal setbacks",
            ],
        )

    realized_specs: list[dict] = []
    occupied_rects_u: list[tuple[int, int, int, int]] = []
    stair_out = locked_stair
    elev_out = locked_elevator
    wet_out = wet_anchor_xy_u

    for r in rooms:
        rid = r.room_id
        rx = solver.Value(x_v[rid])
        ry = solver.Value(y_v[rid])
        rw = solver.Value(w_v[rid])
        rh = solver.Value(h_v[rid])
        occupied_rects_u.append((rx, ry, rw, rh))

        lx0 = ox + rx * GRID_MM
        ly0 = oy + ry * GRID_MM
        lx1 = ox + (rx + rw) * GRID_MM
        ly1 = oy + (ry + rh) * GRID_MM

        poly_world = [
            _local_to_world(lx0, ly0, env.origin_world_mm, env.axis_deg),
            _local_to_world(lx1, ly0, env.origin_world_mm, env.axis_deg),
            _local_to_world(lx1, ly1, env.origin_world_mm, env.axis_deg),
            _local_to_world(lx0, ly1, env.origin_world_mm, env.axis_deg),
        ]
        realized_specs.append(
            {
                "space_id": rid,
                "room_type": r.room_type,
                "label": r.label,
                "z_span_levels": r.z_span_levels,
                "preferred_zone": r.preferred_zone,
                "polygon_mm": poly_world,
                "pinned": r.pinned or (rid in pinned_map),
            }
        )
        if r.room_type == "staircase" and stair_out is None:
            stair_out = (rid, rx, ry, rw, rh)
        if r.room_type == "elevator" and elev_out is None:
            elev_out = (rid, rx, ry, rw, rh)
        if r.room_type in ("bathroom", "wc", "kitchen") and wet_out is None:
            wet_out = (rx, ry)

    return realized_specs, stair_out, elev_out, wet_out, occupied_rects_u


def _extract_pinned_rects_local(
    previous_bim: RealizedBIM | None,
    floor_index: int,
    intent_rooms: list[RoomIntent],
    origin_local_mm: tuple[int, int],
    env: EnvelopeResult,
) -> dict[str, tuple[int, int, int, int]]:
    ox, oy = origin_local_mm
    pinned_rects: dict[str, tuple[int, int, int, int]] = {}

    # 1. Explicit preferred_rect_u on pinned RoomIntents
    explicit_boxes: list[Polygon] = []
    for r in intent_rooms:
        if r.pinned and r.preferred_rect_u is not None:
            px, py, pw, ph = r.preferred_rect_u
            pinned_rects[r.room_id] = (px, py, pw, ph)
            explicit_boxes.append(box(px, py, px + pw, py + ph))

    # 2. Extract pinned_by_user SpaceVolumes from previous_bim (skipping any that conflict with explicit pins)
    if previous_bim is None:
        return pinned_rects
    pinned_ids = {r.room_id for r in intent_rooms if r.pinned}
    prev_spaces = {
        sp.space_id: sp for sp in previous_bim.spaces.values() if sp.floor_index == floor_index
    }
    for sid, sp in prev_spaces.items():
        if sp.pinned_by_user or sp.lock.lock_owner == "human":
            pinned_ids.add(sid)

    for rid in pinned_ids:
        if rid in pinned_rects:
            continue
        sp = prev_spaces.get(rid)
        if sp is None or len(sp.polygon_mm) < 3:
            continue
        local_pts = [_world_to_local(x, y, env.origin_world_mm, env.axis_deg) for x, y in sp.polygon_mm]
        lxs = [p[0] for p in local_pts]
        lys = [p[1] for p in local_pts]
        rx = round((min(lxs) - ox) / GRID_MM)
        ry = round((min(lys) - oy) / GRID_MM)
        rw = max(9, round((max(lxs) - min(lxs)) / GRID_MM))
        rh = max(9, round((max(lys) - min(lys)) / GRID_MM))
        cand_b = box(rx, ry, rx + rw, ry + rh)
        if any(cand_b.intersection(eb).area > 0.1 for eb in explicit_boxes):
            continue
        pinned_rects[rid] = (rx, ry, rw, rh)
    return pinned_rects


def _rebalance_program_across_floors(
    floors_rooms: dict[int, list[RoomIntent]],
    plate_cap_sqm: float,
    env: EnvelopeResult,
    site: SiteSpec,
    stair_preference: str = "dog_legged",
) -> dict[int, list[RoomIntent]]:
    """Rebalance overflow rooms onto permitted upper floors (1..max_floors) if ground plate is tight."""
    max_h_mm = int(env.regs.max_height_m * 1000)
    fl_h = max(2400, site.floor_to_floor_mm)
    max_floors = max(1, min(6, max_h_mm // fl_h))
    rx0, ry0, rx1, ry1 = env.core_rect_local_mm
    buildable_w_mm = rx1 - rx0
    buildable_d_mm = ry1 - ry0
    bay_area_sqm = (buildable_w_mm * buildable_d_mm) / 1_000_000.0
    eff_plate_cap = plate_cap_sqm if env.has_multi_wing else min(plate_cap_sqm, bay_area_sqm)
    is_constrained = (
        (env.plot_area_sqm < 70.0)
        or (buildable_w_mm < 5500)
        or (buildable_d_mm < 5500)
        or (eff_plate_cap < 60.0)
    )
    is_narrow_plate = (min(buildable_w_mm, buildable_d_mm) < 5500) or (eff_plate_cap <= 40.0)
    stair_dem = (3.6 if stair_preference == "straight" else 4.5) if is_constrained else 4.68
    cap_ratio = 0.76 if is_constrained else 0.85

    def _room_demand(r: RoomIntent) -> float:
        creq = env.regs.room_minimums.get(r.room_type)
        c_min = creq.min_area_sqm if creq else 1.5
        return max(c_min, r.target_area_sqm * 0.72)

    def _floor_demand(f_list: list[RoomIntent], *, is_multi: bool) -> float:
        tot = sum(_room_demand(r) for r in f_list)
        if is_multi and f_list and not any(r.room_type == "staircase" for r in f_list):
            tot += stair_dem
        if is_narrow_plate and len(f_list) >= 3:
            tot += 0.6 * (len(f_list) - 2)
        return tot

    # Push movable private rooms up first; then secondary service/office rooms while keeping primary public anchor on L0
    primary_movable_types = ("bedroom", "master_bedroom", "study", "bathroom", "wc", "balcony")
    secondary_movable_types = ("office", "conference", "kitchen", "dining")
    public_anchor_types = {"living", "cafe", "lobby", "reception", "workspace"}

    # Respect explicit 1-floor request before spilling to Floor 1: drop optional foyer and compact soft target areas toward code minimums
    if site.num_floors == 1 and not any(v for k, v in floors_rooms.items() if k > 0):
        f0 = floors_rooms.setdefault(0, [])
        if _floor_demand(f0, is_multi=False) > eff_plate_cap * cap_ratio:
            anchor = next((r for r in f0 if r.room_type in public_anchor_types), None)
            if anchor is not None:
                dropped_foyers = {r.room_id for r in f0 if r.room_type == "foyer" and not r.pinned}
                if dropped_foyers:
                    f0[:] = [r for r in f0 if r.room_id not in dropped_foyers]
                    for r in f0:
                        if any(aid in dropped_foyers for aid in r.adjacent_to):
                            new_adj = [anchor.room_id if aid in dropped_foyers else aid for aid in r.adjacent_to]
                            r.adjacent_to = list(dict.fromkeys(a for a in new_adj if a != r.room_id))

        if _floor_demand(f0, is_multi=False) > eff_plate_cap * cap_ratio:
            max_bay_w = max(1.2, min(buildable_w_mm, buildable_d_mm) / 1000.0 - 0.1)
            for r in f0:
                if r.pinned:
                    continue
                creq = env.regs.room_minimums.get(r.room_type)
                c_w = creq.min_width_m if creq else 1.5
                if r.min_width_m > max_bay_w:
                    r.min_width_m = round(max(c_w, max_bay_w), 2)

            cur_dem = _floor_demand(f0, is_multi=False)
            target_dem = eff_plate_cap * cap_ratio
            if cur_dem > target_dem:
                room_floors: dict[str, tuple[float, float]] = {}
                total_reducible = 0.0
                for r in f0:
                    if r.pinned:
                        continue
                    creq = env.regs.room_minimums.get(r.room_type)
                    c_min = creq.min_area_sqm if creq else (2.4 if r.room_type in {"bathroom", "wc"} else 4.0)
                    floor_area = min(r.target_area_sqm, max(c_min, 2.2 if r.room_type not in {"bathroom", "wc"} else c_min))
                    floor_dem = max(c_min, floor_area * 0.72)
                    cur_r_dem = _room_demand(r)
                    reducible = max(0.0, cur_r_dem - floor_dem)
                    room_floors[r.room_id] = (floor_area, reducible)
                    total_reducible += reducible
                if total_reducible > 1e-6:
                    keep_frac = max(0.0, 1.0 - (cur_dem - target_dem) / total_reducible)
                    for r in f0:
                        if r.room_id in room_floors:
                            floor_area, _ = room_floors[r.room_id]
                            r.target_area_sqm = round(floor_area + (r.target_area_sqm - floor_area) * keep_frac, 2)

    for f_idx in range(max_floors):
        f_list = floors_rooms.setdefault(f_idx, [])
        while f_idx + 1 < max_floors:
            is_multi = site.num_floors > 1 or sum(1 for v in floors_rooms.values() if v) > 1
            if _floor_demand(f_list, is_multi=is_multi) <= eff_plate_cap * cap_ratio:
                break
            next_list = floors_rooms.setdefault(f_idx + 1, [])
            # Account for stair demand on next_list too once multi-floor becomes active
            next_dem = _floor_demand(next_list, is_multi=True)
            movables = [
                r
                for r in f_list
                if r.room_type in primary_movable_types
                and not r.pinned
                and r.z_span_levels == 1
                and next_dem + _room_demand(r) <= eff_plate_cap * 0.94
            ]
            if not movables:
                has_public_anchor = (f_idx > 0) or any(
                    r.room_type in public_anchor_types for r in f_list
                )
                if has_public_anchor:
                    movables = [
                        r
                        for r in f_list
                        if r.room_type in secondary_movable_types
                        and not r.pinned
                        and r.z_span_levels == 1
                        and (
                            len([x for x in f_list if x.room_type in public_anchor_types and x is not r]) >= 1
                            if r.room_type in public_anchor_types
                            else True
                        )
                        and next_dem + _room_demand(r) <= eff_plate_cap * 0.94
                    ]
            if not movables:
                break
            if f_idx >= 1:
                pick = max(
                    movables,
                    key=lambda r: (
                        1 if r.room_type in ("bedroom", "study") else 0,
                        r.target_area_sqm,
                    ),
                )
            else:
                pick = max(movables, key=lambda r: r.target_area_sqm)
            f_list.remove(pick)
            pick.floor_index = f_idx + 1
            next_list.append(pick)

    # On constrained lots with requested upper floors, balance bedrooms across empty upper floors
    # instead of cramming 2+ movable rooms onto one crowded upper floor.
    if is_constrained:
        habitable_stay_types = {"living", "master_bedroom", "bedroom", "study", "office", "cafe", "dining"}
        upper_cap = min(max_floors, max(1, site.num_floors))
        for f_idx in range(1, upper_cap - 1):
            f_list = floors_rooms.setdefault(f_idx, [])
            next_list = floors_rooms.setdefault(f_idx + 1, [])
            if len(next_list) > 0:
                continue
            next_dem = _floor_demand(next_list, is_multi=True)
            movables = [
                r
                for r in f_list
                if r.room_type in primary_movable_types
                and not r.pinned
                and r.z_span_levels == 1
                and next_dem + _room_demand(r) <= eff_plate_cap * 0.94
            ]
            hab_cands = [r for r in movables if r.room_type in ("bedroom", "master_bedroom", "study")]
            if len(movables) >= 2 and hab_cands:
                pick = max(
                    hab_cands,
                    key=lambda r: (1 if r.room_type != "master_bedroom" else 0, r.target_area_sqm),
                )
                remaining_hab = sum(1 for r in f_list if r is not pick and r.room_type in habitable_stay_types)
                if remaining_hab >= 1:
                    f_list.remove(pick)
                    pick.floor_index = f_idx + 1
                    next_list.append(pick)

    # Ensure stairs exist if multiple active floors exist
    active_floors = [k for k, v in floors_rooms.items() if v]
    if len(active_floors) > 1:
        min_fl_w_m = max(0.9, env.regs.nbc_rules.stair_min_flight_width_m)
        req_st_w_m = round(min_fl_w_m + 0.1, 2) if stair_preference == "straight" else round(2.0 * min_fl_w_m + 0.1, 2)
        req_st_area_sqm = round(max(5.4 if is_constrained else 6.5, req_st_w_m * max(2.4, req_st_w_m + 0.5)), 2)
        for f_idx in range(max(active_floors) + 1):
            fl_list = floors_rooms.setdefault(f_idx, [])
            if not any(r.room_type == "staircase" for r in fl_list):
                fl_list.append(
                    RoomIntent(
                        room_id=f"stair_f{f_idx}",
                        label="Staircase Core",
                        room_type="staircase",
                        floor_index=f_idx,
                        target_area_sqm=req_st_area_sqm,
                        min_width_m=req_st_w_m if is_constrained else max(1.8, req_st_w_m),
                        preferred_zone="SW" if site.vastu_mode != "off" else None,
                        requires_exterior_light=False,
                    )
                )

    final_multi = site.num_floors > 1 or len([k for k, v in floors_rooms.items() if v]) > 1
    for f_idx, f_list in floors_rooms.items():
        if not f_list:
            continue
        dem = _floor_demand(f_list, is_multi=final_multi)
        if dem > eff_plate_cap * 1.04:
            raise ZoningInfeasibleError(
                message=(
                    f"Floor {f_idx} minimum program demand (~{dem:.1f} m²) exceeds net buildable "
                    f"plate capacity ({eff_plate_cap:.1f} m²) across {max_floors} permitted floor(s)."
                ),
                conflicting_groups=["Plot Capacity", "Code Room Minimums", "Requested Program"],
                suggestions=[
                    "Move bedrooms/study onto upper floors (G+1 / G+2)",
                    "Reduce target room areas or adjust Custom Bylaws setbacks",
                ],
            )
    return floors_rooms


def solve_zoning_envelopes(
    site: SiteSpec,
    intent: IntentGraph,
    levels: list[LevelBand],
    *,
    max_det_time_s: float = 2.0,
    preset: str = "stepped_pavilion",
) -> dict[str, list[dict]]:
    """Solve deterministic non-overlapping zoning boxes inside strict setback-compliant envelope."""
    env = compute_site_envelope(site)
    rx0, ry0, rx1, ry1 = env.core_rect_local_mm
    bay_w_u = (rx1 - rx0) // GRID_MM
    bay_h_u = (ry1 - ry0) // GRID_MM

    by_floor: dict[int, list[RoomIntent]] = {}
    for rm in sorted(intent.rooms.values(), key=lambda r: r.room_id):
        by_floor.setdefault(rm.floor_index, []).append(rm)

    locked_stair: tuple[str, int, int, int, int] | None = None
    locked_elev: tuple[str, int, int, int, int] | None = None
    wet_anchor: tuple[int, int] | None = None
    prev_support: list[tuple[int, int, int, int]] | None = None
    out: dict[str, list[dict]] = {}

    for lv in sorted(levels, key=lambda item: item.floor_index):
        rooms = by_floor.get(lv.floor_index, [])
        if not rooms:
            out[lv.level_id] = []
            continue

        # Estate-scale active planning window anchored toward frontage_edge_index setback band (y = ry0)
        win_w_u, win_h_u = bay_w_u, bay_h_u
        win_ox, win_oy = rx0, ry0
        demand_sqm = sum(max(2.0, r.target_area_sqm) for r in rooms)
        if env.plot_area_sqm >= 1000.0 or bay_w_u > 260 or bay_h_u > 260:
            side_u = max(140, math.ceil(math.sqrt(demand_sqm * 100 * 1.85)))
            win_w_u = min(bay_w_u, side_u)
            win_h_u = min(bay_h_u, side_u)
            off_x_u = max(0, (bay_w_u - win_w_u) // 2)
            win_ox = rx0 + off_x_u * GRID_MM
            win_oy = ry0

        doors = [
            (r.room_id, t, "room_door")
            for r in rooms
            for t in r.adjacent_to
            if any(o.room_id == t for o in rooms) and r.room_id < t
        ]
        pinned_rects = _extract_pinned_rects_local(None, lv.floor_index, rooms, (win_ox, win_oy), env)

        attempts: list[tuple[set[str], list[tuple[int, int, int, int]] | None]] = []
        base_voids = (
            _compute_empty_void_rects(prev_support, win_w_u, win_h_u, cantilever_u=6, site_notches_u=env.site_notch_voids_local_u)
            if prev_support and win_w_u == bay_w_u and win_h_u == bay_h_u
            else (list(env.site_notch_voids_local_u) if env.site_notch_voids_local_u else None)
        )
        attempts.append((set(), base_voids))
        attempts.append(({"daylight"}, base_voids))
        if doors:
            attempts.append(({"daylight", "doors"}, base_voids))

        solved = None
        last_err: ZoningInfeasibleError | None = None
        for dis, voids in attempts:
            try:
                solved = _solve_single_floor(
                    lv.floor_index,
                    rooms,
                    doors,
                    win_w_u,
                    win_h_u,
                    (win_ox, win_oy),
                    env,
                    site,
                    preset,
                    locked_stair=locked_stair,
                    locked_elevator=locked_elev,
                    wet_anchor_xy_u=wet_anchor,
                    disable_groups=dis,
                    support_void_obstacles_u=voids,
                    pinned_rects_u=pinned_rects,
                    floor_height_mm=lv.z_top_mm - lv.z_base_mm,
                    max_det_time_s=max_det_time_s,
                    stair_preference=intent.stair_preference,
                )
                break
            except ZoningInfeasibleError as exc:
                last_err = exc

        if solved is None:
            assert last_err is not None
            raise last_err

        specs, next_stair, next_elev, next_wet, occ_rects = solved
        locked_stair = next_stair
        locked_elev = next_elev
        wet_anchor = next_wet
        prev_support = occ_rects
        out[lv.level_id] = specs

    return out


def _attach_curved_bay_edge(
    cand_specs: list[dict],
    frontage_dir: tuple[float, float],
) -> None:
    """Attach circular_arc curved_edges strictly to an unshared exterior edge >= 2000mm facing frontage."""
    target_sp = next((sp for sp in cand_specs if sp.get("room_type") in {"living", "cafe", "lobby"}), None)
    if target_sp is None:
        return
    poly = list(target_sp.get("polygon_mm") or [])
    if len(poly) < 3:
        return
    p_chk = Polygon(poly)
    if p_chk.is_valid and not p_chk.exterior.is_ccw:
        poly = list(reversed(poly))
        target_sp["polygon_mm"] = poly

    union_polys = [Polygon(s["polygon_mm"]) for s in cand_specs if len(s.get("polygon_mm", [])) >= 3]
    union_geom = unary_union(union_polys).buffer(0) if union_polys else p_chk

    sid = str(target_sp["space_id"])
    n = len(poly)
    cx_sp = sum(p[0] for p in poly) / n
    cy_sp = sum(p[1] for p in poly) / n

    def _edge_is_unshared(p1: tuple[int, int], p2: tuple[int, int], tol_mm: float = 8.0) -> bool:
        dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
        elen = math.hypot(dx, dy)
        if elen < 1.0:
            return False
        for other in cand_specs:
            if str(other.get("space_id")) == sid:
                continue
            opoly = other.get("polygon_mm") or []
            on = len(opoly)
            for j in range(on):
                q1, q2 = opoly[j], opoly[(j + 1) % on]
                d1 = abs(dx * (q1[1] - p1[1]) - dy * (q1[0] - p1[0])) / elen
                d2 = abs(dx * (q2[1] - p1[1]) - dy * (q2[0] - p1[0])) / elen
                if d1 <= tol_mm and d2 <= tol_mm:
                    tq1 = ((q1[0] - p1[0]) * dx + (q1[1] - p1[1]) * dy) / elen
                    tq2 = ((q2[0] - p1[0]) * dx + (q2[1] - p1[1]) * dy) / elen
                    ov = min(elen, max(tq1, tq2)) - max(0.0, min(tq1, tq2))
                    if ov > tol_mm:
                        return False
        return True

    best_cand: tuple[int, float, float, int, tuple[int, int], tuple[int, int], tuple[float, float]] | None = None
    for i in range(n):
        p1, p2 = poly[i], poly[(i + 1) % n]
        dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
        elen = math.hypot(dx, dy)
        if elen < 2000.0 or not _edge_is_unshared(p1, p2):
            continue
        mid_x = (p1[0] + p2[0]) * 0.5
        mid_y = (p1[1] + p2[1]) * 0.5
        nx, ny = -dy / elen, dx / elen
        if (mid_x - cx_sp) * nx + (mid_y - cy_sp) * ny < 0:
            nx, ny = -nx, -ny
        if union_geom.contains(Point(mid_x + nx * 50.0, mid_y + ny * 50.0)):
            continue
        if union_geom.geom_type == "Polygon":
            on_outer = 1 if union_geom.exterior.distance(Point(mid_x, mid_y)) <= 10.0 else 0
        else:
            on_outer = 1 if union_geom.boundary.distance(Point(mid_x, mid_y)) <= 10.0 else 0
        dot_front = nx * frontage_dir[0] + ny * frontage_dir[1]
        key = (on_outer, round(dot_front, 5), elen)
        if best_cand is None or key > (best_cand[0], best_cand[1], best_cand[2]):
            best_cand = (on_outer, round(dot_front, 5), elen, i, p1, p2, (nx, ny))

    if best_cand is None:
        return

    _, _, elen, edge_idx, p1, p2, (nx, ny) = best_cand
    mid_x = (p1[0] + p2[0]) * 0.5
    mid_y = (p1[1] + p2[1]) * 0.5
    arc_center = (round(mid_x), round(mid_y))
    arc_radius = max(1200, round(elen / 2.0))
    ca, cb = (p1, p2) if p1 <= p2 else (p2, p1)
    pts_ccw = discretize_wall_curve(
        ca,
        cb,
        kind="circular_arc",
        arc_center_mm=arc_center,
        arc_radius_mm=arc_radius,
        arc_ccw=True,
    )
    arc_mid = pts_ccw[len(pts_ccw) // 2]
    bulges_outward = ((arc_mid[0] - mid_x) * nx + (arc_mid[1] - mid_y) * ny) > 0.0
    target_sp["curved_edges"] = {
        edge_idx: {
            "kind": "circular_arc",
            "arc_center_mm": arc_center,
            "arc_radius_mm": arc_radius,
            "arc_ccw": bool(bulges_outward),
        }
    }


def _solve_floor_attempts(
    *,
    f_idx: int,
    lv: LevelBand,
    cur_rooms: list[RoomIntent],
    cur_doors: list[tuple[str, str, str]],
    cur_attempts: list[tuple[set[str], list[tuple[int, int, int, int]] | None]],
    cur_dl: list[tuple[int, int, int, int]],
    win_w_u: int,
    win_h_u: int,
    win_ox: int,
    win_oy: int,
    env: EnvelopeResult,
    site: SiteSpec,
    preset: str,
    archetype: str,
    stair_preference: str,
    locked_stair: tuple[str, int, int, int, int] | None,
    locked_elev: tuple[str, int, int, int, int] | None,
    wet_anchor: tuple[int, int] | None,
    pinned_rects: dict[str, tuple[int, int, int, int]],
    f_open: set[tuple[str, str]] | None,
    reg: SemanticSlugRegistry,
    frontage_dir: tuple[float, float],
    add_road_dirs: list[tuple[float, float]],
    curved_bay: bool,
) -> tuple[tuple[Any, ...] | None, ZoningInfeasibleError | None]:
    err_last: ZoningInfeasibleError | None = None
    for dis, voids in cur_attempts:
        try:
            cand_specs, next_stair, next_elev, next_wet, occ_rects = _solve_single_floor(
                f_idx,
                cur_rooms,
                cur_doors,
                win_w_u,
                win_h_u,
                (win_ox, win_oy),
                env,
                site,
                preset,
                locked_stair=locked_stair,
                locked_elevator=locked_elev,
                wet_anchor_xy_u=wet_anchor,
                disable_groups=dis,
                support_void_obstacles_u=voids,
                pinned_rects_u=pinned_rects,
                floor_height_mm=lv.z_top_mm - lv.z_base_mm,
                extra_daylight_voids_u=cur_dl,
                archetype=archetype,
                stair_preference=stair_preference,
            )
        except ZoningInfeasibleError as exc:
            err_last = exc
            continue

        if curved_bay and f_idx == 0:
            _attach_curved_bay_edge(cand_specs, frontage_dir)

        sp_l, v_l, w_l, op_l = compile_arrangement_level(
            level=lv,
            space_specs=cand_specs,
            door_pairs=cur_doors,
            registry=reg,
            open_links=f_open,
            frontage_dir_vec=frontage_dir,
            additional_road_dirs=add_road_dirs,
        )

        # Main entry door on Ground Floor exterior frontage
        if f_idx == 0:
            entry_cands = [
                sid
                for sid, sp in sp_l.items()
                if sp.room_type in {"foyer", "living", "reception", "cafe", "lobby"}
            ]
            if not entry_cands:
                entry_cands = [sid for sid, sp in sp_l.items() if sp.room_type != "ots"]
            placed_main = False
            for c_sid in entry_cands:
                ext_ws = [
                    w_l[wid]
                    for wid in sp_l[c_sid].wall_ids
                    if (w_l[wid].left_space_id is None or w_l[wid].right_space_id is None)
                    and w_l[wid].wall_type not in ("open_bay", "parapet")
                    and w_l[wid].length_mm >= 1150
                ]
                if ext_ws:
                    def _front_score(w: Any, vm: dict = v_l) -> float:
                        vs, ve = vm[w.v_start], vm[w.v_end]
                        mx = (vs.x_mm + ve.x_mm) * 0.5
                        my = (vs.y_mm + ve.y_mm) * 0.5
                        return (mx * frontage_dir[0] + my * frontage_dir[1]) + w.length_mm * 0.1

                    fw = max(ext_ws, key=_front_score)
                    spec_m = OPENING_BLOCKS["D_MAIN_1050"] if fw.length_mm >= 1200 else OPENING_BLOCKS["D_ROOM_900"]
                    oid = f"main_door_{lv.level_id}"
                    op_l[oid] = OpeningHost(
                        opening_id=oid,
                        semantic_slug=oid,
                        wall_id=fw.wall_id,
                        block_id=spec_m.block_id,
                        opening_type="main_door",
                        u_pos=0.5,
                        width_mm=spec_m.width_mm,
                        height_mm=spec_m.height_mm,
                        sill_mm=0,
                        connects_spaces=[c_sid],
                    )
                    placed_main = True
                    break
            if not placed_main:
                for fw in sorted(w_l.values(), key=lambda x: x.length_mm, reverse=True):
                    owner = (
                        fw.left_space_id
                        if fw.right_space_id is None
                        else (fw.right_space_id if fw.left_space_id is None else None)
                    )
                    if owner and fw.wall_type not in ("open_bay", "parapet") and fw.length_mm >= 1150:
                        spec_m = OPENING_BLOCKS["D_MAIN_1050"] if fw.length_mm >= 1200 else OPENING_BLOCKS["D_ROOM_900"]
                        oid = f"main_door_{lv.level_id}"
                        op_l[oid] = OpeningHost(
                            opening_id=oid,
                            semantic_slug=oid,
                            wall_id=fw.wall_id,
                            block_id=spec_m.block_id,
                            opening_type="main_door",
                            u_pos=0.5,
                            width_mm=spec_m.width_mm,
                            height_mm=spec_m.height_mm,
                            sill_mm=0,
                            connects_spaces=[owner],
                        )
                        break

        # Bridge any remaining disconnected spaces on shared walls
        root_sp = next(
            (sid for sid, sp in sp_l.items() if sp.room_type in {"foyer", "living", "staircase", "cafe", "lobby"}),
            None,
        )
        ok_conn, bad_sp = verify_level_connectivity(sp_l, w_l, op_l, root_space_id=root_sp)
        if not ok_conn:
            for _pass in range(len(sp_l)):
                ok_conn, bad_sp = verify_level_connectivity(sp_l, w_l, op_l, root_space_id=root_sp)
                if ok_conn:
                    break
                bridged = False
                for w in sorted(w_l.values(), key=lambda x: x.length_mm, reverse=True):
                    if w.left_space_id and w.right_space_id and w.length_mm >= 850 and w.wall_type != "open_bay":
                        a, b = w.left_space_id, w.right_space_id
                        if (a in bad_sp) != (b in bad_sp):
                            is_bath = sp_l[a].room_type in ("bathroom", "wc") or sp_l[b].room_type in ("bathroom", "wc")
                            blk = "D_BATH_750" if is_bath or w.length_mm < 1000 else "D_ROOM_900"
                            spec_b = OPENING_BLOCKS[blk]
                            oid = f"door_{lv.level_id}_{a}_{b}"
                            op_l[oid] = OpeningHost(
                                opening_id=oid,
                                semantic_slug=oid,
                                wall_id=w.wall_id,
                                block_id=spec_b.block_id,
                                opening_type="bath_door" if is_bath else "room_door",
                                u_pos=0.5,
                                width_mm=spec_b.width_mm,
                                height_mm=spec_b.height_mm,
                                sill_mm=0,
                                connects_spaces=[a, b],
                            )
                            bridged = True
                            break
                if not bridged:
                    break
            ok_conn, bad_sp = verify_level_connectivity(sp_l, w_l, op_l, root_space_id=root_sp)

        if ok_conn:
            return (cand_specs, sp_l, v_l, w_l, op_l, next_stair, next_elev, next_wet, occ_rects), None
        err_last = ZoningInfeasibleError(
            message=f"Circulation check failed for spaces {bad_sp} on floor {f_idx}.",
            conflicting_groups=["Doorway Connectivity", "Room Packing"],
            suggestions=["Adjust room sizes or floor distribution to restore hallway circulation"],
        )
    return None, err_last


def compile_intent_to_bim(
    intent: IntentGraph,
    site: SiteSpec,
    *,
    theme_id: str = "warm_modern",
    curved_bay: bool = False,
    preset: str = "stepped_pavilion",
    previous_bim: RealizedBIM | None = None,
) -> RealizedBIM:
    """
    Solve universal IntentGraph via strict setback-compliant CP-SAT, compile multi-floor DCEL,
    inward doors, blind-setback-aware cross-ventilation windows, SlabVoids, dynamic stairs,
    straight-skeleton roof, scale-adaptive landscape, and engineering layers.
    """
    from aec_core.ir.architectural_enricher import populate_interiors_and_shell

    env = compute_site_envelope(site)
    rx0, ry0, rx1, ry1 = env.core_rect_local_mm
    bay_w_u = (rx1 - rx0) // GRID_MM
    bay_h_u = (ry1 - ry0) // GRID_MM
    plate_cap_sqm = max(4.0, env.buildable_area_sqm or (((rx1 - rx0) * (ry1 - ry0)) / 1_000_000.0))

    work_intent = intent.model_copy(deep=True)

    # Auto-create upper floor suite if site.num_floors >= 2 and no upper rooms exist yet
    has_upper_rooms = any(r.floor_index > 0 for r in work_intent.rooms.values())
    if not has_upper_rooms and site.num_floors >= 2:
        work_intent.rooms["L1_lounge"] = RoomIntent(
            room_id="L1_lounge",
            label="Upper Family Lounge",
            room_type="living",
            floor_index=1,
            target_area_sqm=14.0 if plate_cap_sqm < 60 else 16.0,
            min_width_m=2.6 if plate_cap_sqm < 60 else 3.2,
            adjacent_to=["L1_suite"],
        )
        work_intent.rooms["L1_suite"] = RoomIntent(
            room_id="L1_suite",
            label="Upper Terrace Suite",
            room_type="bedroom",
            floor_index=1,
            target_area_sqm=14.0 if plate_cap_sqm < 60 else 18.0,
            min_width_m=2.6 if plate_cap_sqm < 60 else 3.2,
            adjacent_to=["L1_lounge"],
        )

    floors_rooms: dict[int, list[RoomIntent]] = {f: [] for f in range(max(1, site.num_floors))}
    for r in work_intent.rooms.values():
        floors_rooms.setdefault(r.floor_index, []).append(r)

    # Rebalance rooms across permitted floors if a floor exceeds buildable capacity
    floors_rooms = _rebalance_program_across_floors(
        floors_rooms,
        plate_cap_sqm,
        env,
        site,
        stair_preference=intent.stair_preference,
    )

    active_indices = sorted(k for k, v in floors_rooms.items() if v)
    max_fl_idx = max(active_indices, default=0)
    f_indices = list(range(max(max_fl_idx + 1, site.num_floors)))

    is_constrained_lot = (
        (env.plot_area_sqm < 70.0)
        or ((rx1 - rx0) < 5500)
        or (plate_cap_sqm < 60.0)
    )
    if len(f_indices) > 1:
        min_fl_w_m = max(0.9, env.regs.nbc_rules.stair_min_flight_width_m)
        req_st_w_m = (
            round(min_fl_w_m + 0.1, 2)
            if intent.stair_preference == "straight"
            else round(2.0 * min_fl_w_m + 0.1, 2)
        )
        req_st_area_sqm = round(max(5.4 if is_constrained_lot else 7.2, req_st_w_m * max(2.4, req_st_w_m + 0.5)), 2)
        for f_idx in f_indices:
            if not any(r.room_type == "staircase" for r in floors_rooms.get(f_idx, [])):
                floors_rooms.setdefault(f_idx, []).append(
                    RoomIntent(
                        room_id=f"stair_f{f_idx}",
                        label="Staircase Core",
                        room_type="staircase",
                        floor_index=f_idx,
                        target_area_sqm=req_st_area_sqm,
                        min_width_m=req_st_w_m if is_constrained_lot else max(2.0, req_st_w_m),
                        preferred_zone="SW" if site.vastu_mode != "off" else None,
                        requires_exterior_light=False,
                    )
                )

    levels: list[LevelBand] = []
    z_cursor = 0
    for f in f_indices:
        if f in site.floor_heights_mm:
            h_mm = site.floor_heights_mm[f]
        elif site.has_stilt_parking and f == 0:
            h_mm = 2500
        else:
            h_mm = site.floor_to_floor_mm
        levels.append(
            LevelBand(
                level_id=f"L{f}",
                floor_index=f,
                label="Stilt Parking Level" if (f == 0 and site.has_stilt_parking) else ("Ground Floor" if f == 0 else f"Level {f}"),
                z_base_mm=z_cursor,
                z_top_mm=z_cursor + h_mm,
            )
        )
        z_cursor += h_mm

    archetype = (
        "open_zero_waste"
        if preset == "compact_core"
        else ("courtyard_atrium" if preset in ("courtyard_atrium", "courtyard_daylight") else "stepped_pavilion")
    )

    # Estate-scale active planning window anchored toward frontage_edge_index setback band (y = ry0)
    max_demand_sqm = max(
        (sum(r.target_area_sqm for r in fl_l) for fl_l in floors_rooms.values() if fl_l),
        default=0.0,
    )
    win_w_u, win_h_u = bay_w_u, bay_h_u
    win_ox, win_oy = rx0, ry0
    if env.plot_area_sqm >= 1000.0 or bay_w_u > 260 or bay_h_u > 260:
        side_u = max(140, math.ceil(math.sqrt(max_demand_sqm * 100 * 2.0)))
        if archetype == "courtyard_atrium":
            side_u = max(side_u, 180)
        win_w_u = min(bay_w_u, side_u)
        win_h_u = min(bay_h_u, side_u)
        off_x_u = max(0, (bay_w_u - win_w_u) // 2)
        win_ox = rx0 + off_x_u * GRID_MM
        win_oy = ry0

    floor_open_links: dict[int, set[tuple[str, str]]] = {}
    floor_extra_notches: dict[int, list[tuple[int, int, int, int]]] = {}
    floor_extra_daylight: dict[int, list[tuple[int, int, int, int]]] = {}

    for f_idx, f_list in floors_rooms.items():
        if not f_list:
            continue
        for rm in f_list:
            for ol in rm.open_link_ids:
                floor_open_links.setdefault(f_idx, set()).add((min(rm.room_id, ol), max(rm.room_id, ol)))
        if archetype == "open_zero_waste":
            liv = next((r for r in f_list if r.room_type == "living"), None)
            din = next((r for r in f_list if r.room_type == "dining"), None)
            if liv and din:
                floor_open_links.setdefault(f_idx, set()).add((min(liv.room_id, din.room_id), max(liv.room_id, din.room_id)))

    # Courtyard Atrium OTS sky-court carving
    if (
        archetype == "courtyard_atrium"
        and previous_bim is None
        and not site.has_stilt_parking
        and not env.site_notch_voids_local_u
    ):
        has_user_ots = any(r.room_type == "ots" for r in work_intent.rooms.values())
        if not has_user_ots and win_w_u >= 82 and win_h_u >= 82 and (max_demand_sqm + 4.8 <= plate_cap_sqm * 0.85):
            ots_w_u = 28 if win_w_u >= 150 else 18
            ots_h_u = 28 if win_h_u >= 150 else 18
            ox_u = max(24, (win_w_u - ots_w_u) // 2)
            oy_u = max(24, (win_h_u - ots_h_u) // 2)
            ots_rect = (ox_u, oy_u, ots_w_u, ots_h_u)
            for f_idx, f_list in floors_rooms.items():
                if not f_list:
                    continue
                f_list.append(
                    RoomIntent(
                        room_id=f"ots_sky_f{f_idx}",
                        label="Sky Courtyard (OTS)",
                        room_type="ots",
                        floor_index=f_idx,
                        target_area_sqm=round((ots_w_u * GRID_MM / 1000.0) * (ots_h_u * GRID_MM / 1000.0), 2),
                        min_width_m=1.8,
                        preferred_zone="CENTER",
                        preferred_rect_u=ots_rect,
                        exact_pin_rect=True,
                        requires_exterior_light=False,
                    )
                )
                floor_extra_daylight.setdefault(f_idx, []).append(ots_rect)
        elif win_w_u >= 66 and win_h_u >= 66 and (max_demand_sqm + 3.2 <= plate_cap_sqm * 0.85):
            c_notch = (win_w_u - 12, max(20, win_h_u // 3), 12, 22)
            for f_idx, f_list in floors_rooms.items():
                if f_list:
                    floor_extra_notches.setdefault(f_idx, []).append(c_notch)
                    floor_extra_daylight.setdefault(f_idx, []).append(c_notch)

    reg = SemanticSlugRegistry()
    all_spaces: dict[str, Any] = {}
    all_verts: dict[str, Any] = {}
    all_walls: dict[str, Any] = {}
    all_ops: dict[str, OpeningHost] = {}

    locked_stair: tuple[str, int, int, int, int] | None = None
    locked_elev: tuple[str, int, int, int, int] | None = None
    wet_anchor: tuple[int, int] | None = None
    prev_support_rects_u: list[tuple[int, int, int, int]] | None = None

    fr_rad = math.radians(env.axis_deg - 90.0)
    frontage_dir = env.frontage_dir_world or (math.cos(fr_rad), math.sin(fr_rad))
    add_road_dirs = list(env.additional_road_dirs_world)

    for lv in levels:
        f_idx = lv.floor_index
        f_rooms = floors_rooms.get(f_idx, [])
        if not f_rooms:
            continue

        f_open = floor_open_links.get(f_idx)
        doors = _build_default_doors(f_rooms, open_links=f_open)
        pinned_rects = _extract_pinned_rects_local(previous_bim, f_idx, f_rooms, (win_ox, win_oy), env)
        use_site_notches = env.site_notch_voids_local_u if (win_w_u == bay_w_u and win_h_u == bay_h_u) else ()
        combined_notches = tuple(use_site_notches) + tuple(floor_extra_notches.get(f_idx, []))
        extra_dl = floor_extra_daylight.get(f_idx, [])

        strict_voids = (
            _compute_empty_void_rects(prev_support_rects_u, win_w_u, win_h_u, cantilever_u=0, site_notches_u=combined_notches)
            if prev_support_rects_u
            else (list(combined_notches) if combined_notches else None)
        )
        attempts: list[tuple[set[str], list[tuple[int, int, int, int]] | None]] = [
            (set(), strict_voids),
        ]
        cant8: list[tuple[int, int, int, int]] | None = None
        if prev_support_rects_u:
            cant6 = _compute_empty_void_rects(prev_support_rects_u, win_w_u, win_h_u, cantilever_u=6, site_notches_u=combined_notches)
            cant8 = _compute_empty_void_rects(prev_support_rects_u, win_w_u, win_h_u, cantilever_u=8, site_notches_u=combined_notches)
            attempts.append((set(), cant6))
            attempts.append((set(), cant8))
            attempts.append(({"relax_min_w"}, cant8))
        attempts.append(({"relax_min_w"}, strict_voids))
        attempts.append(({"doors_soft"}, strict_voids))
        attempts.append(({"relax_min_w", "doors_soft"}, strict_voids))
        if cant8 is not None:
            attempts.append(({"relax_min_w", "doors_soft"}, cant8))

        solve_ctx = {
            "f_idx": f_idx,
            "lv": lv,
            "win_w_u": win_w_u,
            "win_h_u": win_h_u,
            "win_ox": win_ox,
            "win_oy": win_oy,
            "env": env,
            "site": site,
            "preset": preset,
            "archetype": archetype,
            "stair_preference": intent.stair_preference,
            "locked_stair": locked_stair,
            "locked_elev": locked_elev,
            "wet_anchor": wet_anchor,
            "pinned_rects": pinned_rects,
            "f_open": f_open,
            "reg": reg,
            "frontage_dir": frontage_dir,
            "add_road_dirs": add_road_dirs,
            "curved_bay": curved_bay,
        }

        solved_tuple, last_err = _solve_floor_attempts(
            cur_rooms=f_rooms,
            cur_doors=doors,
            cur_attempts=attempts,
            cur_dl=extra_dl,
            **solve_ctx,
        )

        # Constrained lot (<70 sqm or buildable width <5.5m): carve OTS lightwell notch when interior rooms lack frontage
        if (
            solved_tuple is None
            and is_constrained_lot
            and not any(r.room_type == "ots" for r in f_rooms)
            and win_w_u >= 32
            and win_h_u >= 40
            and not (f_idx == 0 and site.has_stilt_parking)
        ):
            ots_w_u = 10
            ots_h_u = 15
            notch_rect = (win_w_u - ots_w_u, max(12, (win_h_u - ots_h_u) // 2), ots_w_u, ots_h_u)
            ots_room = RoomIntent(
                room_id=f"ots_well_f{f_idx}",
                label="OTS Lightwell",
                room_type="ots",
                floor_index=f_idx,
                target_area_sqm=round((ots_w_u * GRID_MM / 1000.0) * (ots_h_u * GRID_MM / 1000.0), 2),
                min_width_m=0.9,
                preferred_rect_u=notch_rect,
                exact_pin_rect=True,
                requires_exterior_light=False,
            )
            solved_tuple, err_ots = _solve_floor_attempts(
                cur_rooms=f_rooms + [ots_room],
                cur_doors=doors,
                cur_attempts=attempts,
                cur_dl=list(extra_dl) + [notch_rect],
                **solve_ctx,
            )
            if solved_tuple is not None:
                f_rooms.append(ots_room)
            elif err_ots is not None:
                last_err = err_ots

        if solved_tuple is None:
            fallback_attempts: list[tuple[set[str], list[tuple[int, int, int, int]] | None]] = [
                ({"daylight"}, strict_voids),
                ({"daylight", "doors_soft"}, strict_voids),
                ({"daylight", "relax_min_w", "doors_soft"}, strict_voids),
            ]
            if cant8 is not None:
                fallback_attempts.append(({"daylight", "doors_soft"}, cant8))
                fallback_attempts.append(({"daylight", "relax_min_w", "doors_soft"}, cant8))
            fallback_attempts.append(({"daylight", "doors"}, strict_voids))
            fallback_attempts.append(({"daylight", "doors", "relax_min_w"}, strict_voids))
            if cant8 is not None:
                fallback_attempts.append(({"daylight", "doors", "relax_min_w"}, cant8))
            solved_tuple, err_fb = _solve_floor_attempts(
                cur_rooms=f_rooms,
                cur_doors=doors,
                cur_attempts=fallback_attempts,
                cur_dl=extra_dl,
                **solve_ctx,
            )
            if err_fb is not None:
                last_err = err_fb

        if solved_tuple is None:
            explicit_pins = {
                r.room_id: pinned_rects[r.room_id]
                for r in f_rooms
                if r.pinned and r.preferred_rect_u is not None and r.room_id in pinned_rects
            }
            if len(explicit_pins) < len(pinned_rects):
                solve_ctx_exp = {**solve_ctx, "pinned_rects": explicit_pins}
                solved_tuple, err_exp = _solve_floor_attempts(
                    cur_rooms=f_rooms,
                    cur_doors=doors,
                    cur_attempts=attempts + fallback_attempts,
                    cur_dl=extra_dl,
                    **solve_ctx_exp,
                )
                if err_exp is not None:
                    last_err = err_exp

        if solved_tuple is None:
            assert last_err is not None
            raise last_err

        cand_specs, sp_l, v_l, w_l, op_l, next_stair, next_elev, next_wet, occ_rects = solved_tuple
        locked_stair = next_stair
        locked_elev = next_elev
        wet_anchor = next_wet

        occ_solid = [rect for sp, rect in zip(cand_specs, occ_rects) if sp.get("room_type") != "ots"]
        if f_idx == 0 and site.has_stilt_parking and occ_solid:
            ox0 = min(rx for rx, _, _, _ in occ_solid)
            oy0 = min(ry for _, ry, _, _ in occ_solid)
            ox1 = max(rx + rw for rx, _, rw, _ in occ_solid)
            oy1 = max(ry + rh for _, ry, _, rh in occ_solid)
            prev_support_rects_u = [(ox0, oy0, ox1 - ox0, oy1 - oy0)]
        else:
            prev_support_rects_u = list(occ_solid)

        all_spaces.update(sp_l)
        all_verts[lv.level_id] = v_l
        all_walls.update(w_l)
        all_ops.update(op_l)

    bim = RealizedBIM(
        preset_used=preset,
        archetype=archetype,
        dominant_axis_deg=env.axis_deg,
        buildable_envelope_mm=env.buildable_world_mm,
        levels={lv.level_id: lv for lv in levels},
        spaces=all_spaces,
        vertices=all_verts,
        walls=all_walls,
        openings=all_ops,
        semantic_to_uuid=reg.export_map(),
        source_origin="program_cpsat",
    )
    bim.slab_voids = punch_double_height_slab_voids(bim)
    for sid, sp in bim.spaces.items():
        if sp.room_type == "ots" and len(sp.polygon_mm) >= 3:
            for lv in levels:
                if lv.floor_index > sp.floor_index:
                    vid = f"void_ots_{lv.level_id}_{sid}"
                    bim.slab_voids[vid] = SlabVoid(
                        void_id=vid,
                        level_id=lv.level_id,
                        polygon_mm=sp.polygon_mm,
                        reason="ots",
                    )

    return populate_interiors_and_shell(
        bim,
        site,
        theme_id=theme_id if theme_id != "warm_modern" else None,
        stair_kind=intent.stair_preference,
    )


def generate_typology_options(
    intent: IntentGraph,
    site: SiteSpec,
) -> dict[str, RealizedBIM]:
    """Generate 3 distinct architectural typology options: compact_core, courtyard_atrium, stepped_pavilion."""
    return {
        "compact_core": compile_intent_to_bim(intent, site, preset="compact_core", theme_id="minimalist_nordic"),
        "courtyard_atrium": compile_intent_to_bim(intent, site, preset="courtyard_atrium", theme_id="tropical_courtyard"),
        "stepped_pavilion": compile_intent_to_bim(intent, site, preset="stepped_pavilion", theme_id="warm_modern"),
    }


__all__ = [
    "EnvelopeResult",
    "ZoningInfeasibleError",
    "compile_intent_to_bim",
    "compute_site_envelope",
    "generate_typology_options",
    "solve_zoning_envelopes",
]
