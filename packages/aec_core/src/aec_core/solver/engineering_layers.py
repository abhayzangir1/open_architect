"""Engineering Disciplines Compiler (S-GRID/S-BEAM/S-FOOTING, IS-2470 Plumbing, IS-732 Electrical & Joinery Schedule)."""
from __future__ import annotations

import itertools
import math
from typing import Any

from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from aec_core.ir.schema import (
    BeamSegment,
    ColumnNode,
    DCELVertex,
    ElectricalCircuit,
    ElectricalNode,
    ElectricalSummary,
    EngineeringPackage,
    FootingPad,
    JoineryScheduleRow,
    PlumbingNode,
    PlumbingPipe,
    RealizedBIM,
    SiteSpec,
    SpaceVolume,
    StructuralGridLine,
    WallSegment,
)
from aec_core.packs_loader import ResolvedRegulationParams, resolve_site_regulations

_OPENING_MATERIAL_SPECS: dict[str, str] = {
    "main_door": "Teakwood Panel Shutter in Hardwood Frame, Mortise Lock & Brass Hardware",
    "room_door": "35mm Flush Door w/ Veneer Laminate, Salwood Frame & SS Hinges",
    "bath_door": "30mm Solid WPC / FRP Waterproof Shutter w/ PVC Frame",
    "sliding_door": "3-Track Anodized Aluminum / UPVC Slider w/ 8mm Toughened Clear Glass",
    "fire_door": "2-Hr Fire-Rated Hollow Metal Door w/ Panic Bar & Intumescent Seal",
    "window": "UPVC Casement / Sliding Frame w/ 6mm Tinted Toughened Glass & SS Mesh",
    "ventilator": "Powder-Coated Aluminum Louvered Frame w/ 150mm Exhaust Cutout",
}


def _index_to_alpha(idx: int) -> str:
    chars: list[str] = []
    n = idx
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _poly_centroid(poly_pts: list[tuple[int, int]]) -> tuple[float, float]:
    if not poly_pts:
        return 0.0, 0.0
    xs = [p[0] for p in poly_pts]
    ys = [p[1] for p in poly_pts]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _point_inside_poly(poly: Polygon, x: float, y: float, inset: float = 250.0) -> tuple[int, int]:
    pt = Point(x, y)
    if poly.buffer(-inset).contains(pt) or poly.contains(pt):
        return round(x), round(y)
    rp = poly.representative_point()
    return round(rp.x), round(rp.y)


def _cluster_structural_axes(coords: list[int], merge_tol_mm: int = 250, min_spacing_mm: int = 1200) -> list[int]:
    if not coords:
        return []
    sorted_vals = sorted(coords)
    clusters: list[list[int]] = [[sorted_vals[0]]]
    for val in sorted_vals[1:]:
        if val - clusters[-1][-1] <= merge_tol_mm:
            clusters[-1].append(val)
        else:
            clusters.append([val])

    centers = [(round(sum(c) / len(c)), len(c)) for c in clusters]
    filtered: list[tuple[int, int]] = []
    for pos, weight in centers:
        if not filtered:
            filtered.append((pos, weight))
            continue
        prev_pos, prev_w = filtered[-1]
        if pos - prev_pos < min_spacing_mm:
            if weight > prev_w:
                filtered[-1] = (pos, weight)
        else:
            filtered.append((pos, weight))
    return [pos for pos, _ in filtered]


def _clamp_pad_inside_plot(
    cx: float,
    cy: float,
    w: float,
    d: float,
    plot_poly: Polygon,
) -> tuple[Polygon, tuple[float, float], bool]:
    """Shift or eccentrically trim footing pad so 100% stays strictly inside plot_poly."""
    safe_plot = plot_poly if plot_poly.is_valid else plot_poly.buffer(0)
    raw = box(cx - w * 0.5, cy - d * 0.5, cx + w * 0.5, cy + d * 0.5)
    if safe_plot.buffer(1.0).contains(raw):
        return raw, (cx, cy), False

    minx, miny, maxx, maxy = safe_plot.bounds
    sx = max(minx + w * 0.5 + 20.0, min(maxx - w * 0.5 - 20.0, cx))
    sy = max(miny + d * 0.5 + 20.0, min(maxy - d * 0.5 - 20.0, cy))
    shifted = box(sx - w * 0.5, sy - d * 0.5, sx + w * 0.5, sy + d * 0.5)
    if safe_plot.buffer(1.0).contains(shifted):
        return shifted, (sx, sy), True

    anchor = safe_plot.buffer(-max(w, d) * 0.55)
    target_pt = anchor.representative_point() if not anchor.is_empty else safe_plot.representative_point()
    for alpha in (0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0):
        px = sx + (target_pt.x - sx) * alpha
        py = sy + (target_pt.y - sy) * alpha
        cand = box(px - w * 0.5, py - d * 0.5, px + w * 0.5, py + d * 0.5)
        if safe_plot.buffer(1.0).contains(cand):
            return cand, (px, py), True

    clipped = shifted.intersection(safe_plot.buffer(-5.0) if safe_plot.area > 4_000_000 else safe_plot)
    if clipped.is_empty:
        clipped = raw.intersection(safe_plot)
    if clipped.geom_type == "MultiPolygon":
        clipped = max(clipped.geoms, key=lambda g: g.area)
    rc = clipped.representative_point()
    return clipped, (rc.x, rc.y), True


def _compile_joinery_schedule(bim: RealizedBIM) -> tuple[list[JoineryScheduleRow], dict[str, str]]:
    groups: dict[tuple[str, str, int, int, int], list[tuple[str, Any]]] = {}
    for op in bim.openings.values():
        w = bim.walls.get(op.wall_id)
        lv_id = w.level_id if w else "L0"
        lv = bim.levels.get(lv_id)
        fkey = str(lv.floor_index) if lv else "0"
        key = (op.opening_type, op.block_id, int(op.width_mm), int(op.height_mm), int(op.sill_mm))
        groups.setdefault(key, []).append((fkey, op))

    prefix_counters = {"MD": 0, "SD": 0, "D": 0, "W": 0, "V": 0}
    type_priority = {
        "main_door": 0,
        "fire_door": 0,
        "sliding_door": 1,
        "room_door": 2,
        "bath_door": 3,
        "window": 4,
        "ventilator": 5,
    }
    sorted_keys = sorted(
        groups.keys(),
        key=lambda k: (type_priority.get(k[0], 9), -k[2], -k[3], k[1]),
    )

    rows: list[JoineryScheduleRow] = []
    opening_tags: dict[str, str] = {}

    for key in sorted_keys:
        otype, block_id, w_mm, h_mm, sill_mm = key
        if otype in ("main_door", "fire_door"):
            pref = "MD"
        elif otype == "sliding_door":
            pref = "SD"
        elif otype in ("room_door", "bath_door"):
            pref = "D"
        elif otype == "window":
            pref = "W"
        else:
            pref = "V"

        prefix_counters[pref] += 1
        tag = f"{pref}{prefix_counters[pref]}"

        entries = groups[key]
        floor_counts: dict[str, int] = {}
        room_names: set[str] = set()
        for fkey, op in entries:
            op.schedule_tag = tag
            opening_tags[op.opening_id] = tag
            floor_counts[fkey] = floor_counts.get(fkey, 0) + 1
            for sid in op.connects_spaces:
                if sid and sid in bim.spaces:
                    room_names.add(bim.spaces[sid].label)
            if not op.connects_spaces and op.wall_id in bim.walls:
                w = bim.walls[op.wall_id]
                for sid in (w.left_space_id, w.right_space_id):
                    if sid and sid in bim.spaces:
                        room_names.add(bim.spaces[sid].label)

        rows.append(
            JoineryScheduleRow(
                tag=tag,
                opening_type=otype,
                block_id=block_id,
                width_mm=w_mm,
                height_mm=h_mm,
                sill_mm=sill_mm,
                material_spec=_OPENING_MATERIAL_SPECS.get(otype, "Custom Architectural Joinery"),
                rooms=sorted(room_names),
                floor_counts=floor_counts,
                total_count=len(entries),
                total_area_sqm=round(len(entries) * (w_mm / 1000.0) * (h_mm / 1000.0), 2),
            )
        )

    return rows, opening_tags


def _compile_structural(
    site: SiteSpec,
    bim: RealizedBIM,
) -> tuple[list[StructuralGridLine], list[BeamSegment], list[FootingPad], str, list[dict[str, Any]]]:
    checks: list[dict[str, Any]] = []
    cols = list(bim.columns.values())
    raw_xs = [c.x_mm for c in cols]
    raw_ys = [c.y_mm for c in cols]

    if not raw_xs and bim.vertices:
        first_vmap = next(iter(bim.vertices.values()))
        raw_xs = [v.x_mm for v in first_vmap.values()]
        raw_ys = [v.y_mm for v in first_vmap.values()]

    grid_xs = _cluster_structural_axes(raw_xs, merge_tol_mm=250, min_spacing_mm=1200)
    grid_ys = _cluster_structural_axes(raw_ys, merge_tol_mm=250, min_spacing_mm=1200)

    grids: list[StructuralGridLine] = []
    for i, x_coord in enumerate(grid_xs):
        grids.append(
            StructuralGridLine(
                grid_id=f"GX_{i}",
                axis="X",
                label=_index_to_alpha(i),
                coord_mm=x_coord,
                is_primary=True,
            )
        )
    for j, y_coord in enumerate(grid_ys):
        grids.append(
            StructuralGridLine(
                grid_id=f"GY_{j}",
                axis="Y",
                label=str(j + 1),
                coord_mm=y_coord,
                is_primary=True,
            )
        )

    def _nearest_grid_coord(val: int, axes: list[int]) -> int:
        if not axes:
            return val
        best = min(axes, key=lambda a: abs(a - val))
        return best if abs(best - val) <= 350 else val

    beams: list[BeamSegment] = []
    beam_counter = 0
    levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.floor_index)

    ots_void_cores: list[Polygon] = []
    for sv in bim.slab_voids.values():
        if sv.reason == "ots" and len(sv.polygon_mm) >= 3:
            hc = Polygon(sv.polygon_mm).buffer(-50.0)
            if not hc.is_empty:
                ots_void_cores.append(hc)
    for sp in bim.spaces.values():
        if sp.room_type == "ots" and len(sp.polygon_mm) >= 3:
            hc = Polygon(sp.polygon_mm).buffer(-50.0)
            if not hc.is_empty:
                ots_void_cores.append(hc)

    for lv in levels_sorted:
        fidx = lv.floor_index
        lv_polys = [
            Polygon(sp.polygon_mm).buffer(0)
            for sp in bim.spaces.values()
            if sp.level_id == lv.level_id and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
        ]
        fp_poly = unary_union(lv_polys).buffer(250.0) if lv_polys else None
        if fp_poly is not None:
            for vc in ots_void_cores:
                fp_poly = fp_poly.difference(vc)

        fl_cols = [c for c in cols if fidx in c.floors or (fidx == 0 and 0 in c.floors)]
        seen_segs: set[tuple[int, int, int, int]] = set()
        vmap = bim.vertices.get(lv.level_id, {})

        def _add_beam(
            x1: int,
            y1: int,
            x2: int,
            y2: int,
            force_transfer: bool = False,
            _seen: set[tuple[int, int, int, int]] = seen_segs,
            _fidx: int = fidx,
        ) -> None:
            nonlocal beam_counter
            span = round(math.hypot(x2 - x1, y2 - y1))
            if span < 800:
                return
            key = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            if key in _seen:
                return
            _seen.add(key)
            is_tr = force_transfer or span > 4800
            depth = 600 if is_tr else 400
            prefix = "TB" if is_tr else ("PB" if _fidx == 0 else "FB")
            beam_counter += 1
            beams.append(
                BeamSegment(
                    beam_id=f"BM_F{_fidx}_{beam_counter}",
                    floor_index=_fidx,
                    x1_mm=x1,
                    y1_mm=y1,
                    x2_mm=x2,
                    y2_mm=y2,
                    width_mm=230,
                    depth_mm=depth,
                    span_mm=span,
                    is_transfer=is_tr,
                    label=f"{prefix}-230x{depth}",
                )
            )

        for w in bim.walls.values():
            if w.level_id == lv.level_id and w.wall_type == "open_bay":
                vs, ve = vmap.get(w.v_start), vmap.get(w.v_end)
                if vs and ve:
                    _add_beam(vs.x_mm, vs.y_mm, ve.x_mm, ve.y_mm, force_transfer=True)

        by_gx: dict[int, list[ColumnNode]] = {}
        by_gy: dict[int, list[ColumnNode]] = {}
        for col in fl_cols:
            gx = _nearest_grid_coord(col.x_mm, grid_xs)
            gy = _nearest_grid_coord(col.y_mm, grid_ys)
            by_gx.setdefault(gx, []).append(col)
            by_gy.setdefault(gy, []).append(col)

        def _beam_clear(a: ColumnNode, b: ColumnNode, _fp: Any = fp_poly) -> bool:
            mid = Point((a.x_mm + b.x_mm) * 0.5, (a.y_mm + b.y_mm) * 0.5)
            if _fp is not None and not _fp.contains(mid):
                return False
            if ots_void_cores:
                seg = LineString([(a.x_mm, a.y_mm), (b.x_mm, b.y_mm)])
                if any(vc.intersects(seg) for vc in ots_void_cores):
                    return False
            return True

        for gcols in by_gx.values():
            ordered = sorted(gcols, key=lambda c: c.y_mm)
            for a, b in itertools.pairwise(ordered):
                if _beam_clear(a, b):
                    _add_beam(a.x_mm, a.y_mm, b.x_mm, b.y_mm)

        for gcols in by_gy.values():
            ordered = sorted(gcols, key=lambda c: c.x_mm)
            for a, b in itertools.pairwise(ordered):
                if _beam_clear(a, b):
                    _add_beam(a.x_mm, a.y_mm, b.x_mm, b.y_mm)

    plot_poly = Polygon(site.plot_polygon_mm)
    if not plot_poly.is_valid:
        plot_poly = plot_poly.buffer(0)

    total_floors = max(1, len(bim.levels))
    pad_w = 1200 if total_floors <= 2 else (1500 if total_floors == 3 else 1800)
    pad_t = 450 if total_floors <= 2 else (525 if total_floors == 3 else 600)

    if site.soil_type == "black_cotton":
        soil_sys = "under_reamed_pile_or_raft"
        soil_advisory = (
            "Black Cotton expansive soil detected: design under-reamed RCC piles (IS 2911) "
            "or stiffened raft + suspended plinth beam clear of swelling active zone."
        )
        checks.append(
            {
                "rule_id": "struct_soil_black_cotton",
                "category": "structure",
                "status": "advisory",
                "title": "Black Cotton Soil — Pile / Raft Foundation Advisory",
                "detail": soil_advisory,
            }
        )
    elif site.soil_type == "rocky":
        soil_sys = "isolated_pad_rock_anchor"
        soil_advisory = "Hard/rocky strata: shallow isolated pad footings anchored to competent rock stratum."
    else:
        soil_sys = "isolated_pad"
        soil_advisory = "Normal soil assumption (SBC >= 150 kN/m² assumed); confirm via soil bearing test prior to GFC."

    raw_pads: list[dict[str, Any]] = []
    for col in cols:
        if 0 not in col.floors:
            continue
        geom, (px, py), ecc = _clamp_pad_inside_plot(col.x_mm, col.y_mm, pad_w, pad_w, plot_poly)
        raw_pads.append({"col_ids": [col.col_id], "geom": geom, "cx": px, "cy": py, "eccentric": ecc})

    merged_flags = [False] * len(raw_pads)
    footings: list[FootingPad] = []
    f_counter = 0

    for i in range(len(raw_pads)):
        if merged_flags[i]:
            continue
        cluster_geom = raw_pads[i]["geom"]
        cluster_cols = list(raw_pads[i]["col_ids"])
        cluster_ecc = bool(raw_pads[i]["eccentric"])
        is_comb = False
        merged_flags[i] = True

        changed = True
        while changed:
            changed = False
            for j in range(i + 1, len(raw_pads)):
                if merged_flags[j]:
                    continue
                if cluster_geom.buffer(150.0).intersects(raw_pads[j]["geom"]):
                    merged_flags[j] = True
                    cluster_geom = unary_union([cluster_geom, raw_pads[j]["geom"]]).envelope.intersection(plot_poly)
                    cluster_cols.extend(raw_pads[j]["col_ids"])
                    cluster_ecc = cluster_ecc or bool(raw_pads[j]["eccentric"])
                    is_comb = True
                    changed = True

        if cluster_geom.is_empty:
            continue
        if cluster_geom.geom_type == "MultiPolygon":
            cluster_geom = max(cluster_geom.geoms, key=lambda g: g.area)
        poly_coords = [(round(x), round(y)) for x, y in list(cluster_geom.exterior.coords)[:-1]]
        b = cluster_geom.bounds
        fw = round(b[2] - b[0])
        fd = round(b[3] - b[1])
        fc = cluster_geom.representative_point()
        f_counter += 1
        footings.append(
            FootingPad(
                footing_id=f"FT_{f_counter}",
                col_id="+".join(cluster_cols),
                x_mm=round(fc.x),
                y_mm=round(fc.y),
                width_mm=fw,
                depth_mm=fd,
                thickness_mm=pad_t,
                polygon_mm=poly_coords,
                is_eccentric=cluster_ecc,
                is_combined=is_comb,
                soil_system=(
                    "under_reamed_pile_or_raft"
                    if site.soil_type == "black_cotton"
                    else ("combined_footing" if is_comb else ("eccentric_strap_pad" if cluster_ecc else soil_sys))
                ),
            )
        )

    return grids, beams, footings, soil_advisory, checks


def _nearest_exterior_wall_pt(
    room: SpaceVolume,
    walls: dict[str, WallSegment],
    vmap: dict[str, DCELVertex],
) -> tuple[int, int]:
    cx, cy = _poly_centroid(room.polygon_mm)
    best_pt: tuple[float, float] | None = None
    best_d = 1e12
    for wid in room.wall_ids:
        w = walls.get(wid)
        if not w:
            continue
        is_ext = (w.left_space_id is None) or (w.right_space_id is None)
        if not is_ext:
            continue
        vs, ve = vmap.get(w.v_start), vmap.get(w.v_end)
        if not vs or not ve:
            continue
        mx, my = (vs.x_mm + ve.x_mm) * 0.5, (vs.y_mm + ve.y_mm) * 0.5
        d = math.hypot(mx - cx, my - cy)
        if d < best_d:
            best_d = d
            vx, vy = cx - mx, cy - my
            norm = max(1.0, math.hypot(vx, vy))
            best_pt = (mx + (vx / norm) * 160.0, my + (vy / norm) * 160.0)
    if best_pt:
        return round(best_pt[0]), round(best_pt[1])
    return round(cx), round(cy)


def _compile_plumbing(
    site: SiteSpec,
    bim: RealizedBIM,
    regs: ResolvedRegulationParams,
) -> tuple[list[PlumbingNode], list[PlumbingPipe], list[str], list[dict[str, Any]]]:
    nodes: list[PlumbingNode] = []
    pipes: list[PlumbingPipe] = []
    transfer_rooms: list[str] = []
    checks: list[dict[str, Any]] = []

    node_seq = 0
    pipe_seq = 0

    def _next_nid(prefix: str) -> str:
        nonlocal node_seq
        node_seq += 1
        return f"{prefix}_{node_seq}"

    def _next_pid(prefix: str) -> str:
        nonlocal pipe_seq
        pipe_seq += 1
        return f"{prefix}_{pipe_seq}"

    stacks_by_xy: list[tuple[int, int, str, str, str]] = []
    levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.floor_index)

    for lv in levels_sorted:
        fidx = lv.floor_index
        vmap = bim.vertices.get(lv.level_id, {})
        lv_spaces = [sp for sp in bim.spaces.values() if sp.level_id == lv.level_id]

        for rm in lv_spaces:
            if rm.room_type not in ("bathroom", "wc", "kitchen", "utility"):
                continue
            rid = rm.space_id
            rm_poly = Polygon(rm.polygon_mm)
            cx, cy = _poly_centroid(rm.polygon_mm)
            sx, sy = _nearest_exterior_wall_pt(rm, bim.walls, vmap)

            if rm.room_type in ("bathroom", "wc"):
                wc_pt = _point_inside_poly(rm_poly, cx - 220, cy + 160, inset=180)
                bs_pt = _point_inside_poly(rm_poly, cx + 220, cy - 160, inset=180)
                sh_pt = _point_inside_poly(rm_poly, cx + 200, cy + 200, inset=180)
                nodes.append(PlumbingNode(node_id=_next_nid("PWC"), floor_index=fidx, room_id=rid, kind="wc", x_mm=wc_pt[0], y_mm=wc_pt[1], label="WC"))
                nodes.append(PlumbingNode(node_id=_next_nid("PBS"), floor_index=fidx, room_id=rid, kind="basin", x_mm=bs_pt[0], y_mm=bs_pt[1], label="WB"))
                nodes.append(PlumbingNode(node_id=_next_nid("PSH"), floor_index=fidx, room_id=rid, kind="shower", x_mm=sh_pt[0], y_mm=sh_pt[1], label="SH"))
                fixture_anchor = wc_pt
            else:
                sk_pt = _point_inside_poly(rm_poly, sx, sy, inset=200)
                nodes.append(PlumbingNode(node_id=_next_nid("PSK"), floor_index=fidx, room_id=rid, kind="sink", x_mm=sk_pt[0], y_mm=sk_pt[1], label="SK"))
                fixture_anchor = sk_pt

            matched_stack: tuple[int, int, str, str, str] | None = None
            best_dist = 1200.0
            for st in stacks_by_xy:
                d = math.hypot(st[0] - sx, st[1] - sy)
                if d <= best_dist:
                    best_dist = d
                    matched_stack = st

            if matched_stack is None:
                idx = len(stacks_by_xy) + 1
                s_lbl, w_lbl, c_lbl = f"S{idx}", f"W{idx}", f"C{idx}"
                nodes.append(PlumbingNode(node_id=_next_nid("SST"), floor_index=fidx, room_id=rid, kind="soil_stack", x_mm=sx, y_mm=sy, label=s_lbl))
                nodes.append(PlumbingNode(node_id=_next_nid("WST"), floor_index=fidx, room_id=rid, kind="waste_stack", x_mm=sx + 140, y_mm=sy, label=w_lbl))
                nodes.append(PlumbingNode(node_id=_next_nid("CWR"), floor_index=fidx, room_id=rid, kind="cw_riser", x_mm=sx - 140, y_mm=sy, label=c_lbl))
                matched_stack = (sx, sy, s_lbl, w_lbl, c_lbl)
                stacks_by_xy.append(matched_stack)
                pipes.append(
                    PlumbingPipe(
                        pipe_id=_next_pid("PSW"),
                        floor_index=fidx,
                        system="sewer" if rm.room_type in ("bathroom", "wc") else "waste",
                        x1_mm=fixture_anchor[0],
                        y1_mm=fixture_anchor[1],
                        x2_mm=sx,
                        y2_mm=sy,
                        diameter_mm=110 if rm.room_type in ("bathroom", "wc") else 75,
                    )
                )
            else:
                stx, sty, _, _, _ = matched_stack
                pipes.append(
                    PlumbingPipe(
                        pipe_id=_next_pid("PSW"),
                        floor_index=fidx,
                        system="sewer" if rm.room_type in ("bathroom", "wc") else "waste",
                        x1_mm=fixture_anchor[0],
                        y1_mm=fixture_anchor[1],
                        x2_mm=stx,
                        y2_mm=sty,
                        diameter_mm=110 if rm.room_type in ("bathroom", "wc") else 75,
                    )
                )

            if fidx >= 1:
                lower_spaces = [sp for sp in bim.spaces.values() if sp.floor_index == fidx - 1]
                pt_c = Point(cx, cy)
                under_room: SpaceVolume | None = None
                for lrm in lower_spaces:
                    if len(lrm.polygon_mm) >= 3 and Polygon(lrm.polygon_mm).contains(pt_c):
                        under_room = lrm
                        break

                lower_wet_stacks = [
                    _poly_centroid(lrm.polygon_mm)
                    for lrm in lower_spaces
                    if lrm.room_type in ("bathroom", "wc", "kitchen", "utility")
                ]
                nearest_lower_d = min((math.hypot(lx - cx, ly - cy) for lx, ly in lower_wet_stacks), default=0.0)
                over_dry_habitable = (
                    under_room is not None
                    and under_room.room_type not in ("bathroom", "wc", "kitchen", "utility", "parking", "ots", "foyer", "corridor")
                )

                if (lower_wet_stacks and nearest_lower_d > 1200.0) or over_dry_habitable:
                    transfer_rooms.append(rid)
                    drop_mm = regs.nbc_rules.toilet_slab_drop_mm
                    target_x, target_y = matched_stack[0], matched_stack[1]
                    if stacks_by_xy:
                        target_x, target_y = min(
                            ((st[0], st[1]) for st in stacks_by_xy),
                            key=lambda p: math.hypot(p[0] - cx, p[1] - cy),
                        )
                    pipes.append(
                        PlumbingPipe(
                            pipe_id=_next_pid("PTR"),
                            floor_index=fidx,
                            system="sewer",
                            x1_mm=round(cx),
                            y1_mm=round(cy),
                            x2_mm=round(target_x),
                            y2_mm=round(target_y),
                            diameter_mm=110,
                            is_horizontal_transfer=True,
                            slope="1:50",
                            sunken_slab_mm=drop_mm,
                        )
                    )
                    checks.append(
                        {
                            "rule_id": f"mep_plumb_transfer_{rid}",
                            "category": "mep",
                            "status": "advisory",
                            "title": f"{rm.label} ({lv.label}) Requires {drop_mm}mm Sunken Slab Transfer",
                            "detail": f"Wet area requires {drop_mm}mm sunken slab or 1:50 soffit transfer pipe.",
                        }
                    )

            pipes.append(
                PlumbingPipe(
                    pipe_id=_next_pid("PCW"),
                    floor_index=fidx,
                    system="cold_water",
                    x1_mm=matched_stack[0] - 140,
                    y1_mm=matched_stack[1],
                    x2_mm=fixture_anchor[0],
                    y2_mm=fixture_anchor[1],
                    diameter_mm=25,
                )
            )

    plot_poly = Polygon(site.plot_polygon_mm)
    if not plot_poly.is_valid:
        plot_poly = plot_poly.buffer(0)
    l0_polys = [
        Polygon(sp.polygon_mm)
        for sp in bim.spaces.values()
        if sp.floor_index == 0 and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
    ]
    fp0 = unary_union(l0_polys).buffer(250.0) if l0_polys else Point(0, 0).buffer(10)
    setback_zone = plot_poly.buffer(-220.0).difference(fp0)
    if setback_zone.is_empty:
        setback_zone = plot_poly.buffer(-120.0).difference(fp0)

    pcoords = list(site.plot_polygon_mm)
    fi = max(0, min(len(pcoords) - 1, site.frontage_edge_index)) if len(pcoords) >= 3 else 0
    front_mid = (
        (
            (pcoords[fi][0] + pcoords[(fi + 1) % len(pcoords)][0]) * 0.5,
            (pcoords[fi][1] + pcoords[(fi + 1) % len(pcoords)][1]) * 0.5,
        )
        if len(pcoords) >= 3
        else (0.0, 0.0)
    )

    def _snap_to_setback(x: float, y: float) -> tuple[int, int]:
        if setback_zone.is_empty:
            pt = plot_poly.representative_point()
            return round(pt.x), round(pt.y)
        if setback_zone.contains(Point(x, y)):
            return round(x), round(y)
        pt = setback_zone.representative_point()
        try:
            best_geom = min(
                setback_zone.geoms if setback_zone.geom_type == "MultiPolygon" else [setback_zone],
                key=lambda g: g.distance(Point(x, y)),
            )
            near_p = best_geom.exterior.interpolate(best_geom.exterior.project(Point(x, y)))
            in_p = best_geom.representative_point()
            cand = Point((near_p.x * 0.65 + in_p.x * 0.35), (near_p.y * 0.65 + in_p.y * 0.35))
            if best_geom.contains(cand):
                return round(cand.x), round(cand.y)
            return round(in_p.x), round(in_p.y)
        except (ValueError, TypeError, AttributeError):
            return round(pt.x), round(pt.y)

    ic_points: list[tuple[int, int]] = []
    for idx, st in enumerate(stacks_by_xy[:4], start=1):
        icx, icy = _snap_to_setback(st[0], st[1])
        nodes.append(PlumbingNode(node_id=_next_nid("IC"), floor_index=0, room_id="site", kind="inspection_chamber", x_mm=icx, y_mm=icy, label=f"IC-{idx}"))
        ic_points.append((icx, icy))
        pipes.append(
            PlumbingPipe(
                pipe_id=_next_pid("PSW"),
                floor_index=0,
                system="sewer",
                x1_mm=st[0],
                y1_mm=st[1],
                x2_mm=icx,
                y2_mm=icy,
                diameter_mm=110,
                slope="1:50",
            )
        )

    front_ic = _snap_to_setback(front_mid[0], front_mid[1])
    nodes.append(PlumbingNode(node_id=_next_nid("IC"), floor_index=0, room_id="site", kind="inspection_chamber", x_mm=front_ic[0], y_mm=front_ic[1], label="IC-OUT"))
    for icx, icy in ic_points:
        pipes.append(
            PlumbingPipe(
                pipe_id=_next_pid("PMN"),
                floor_index=0,
                system="sewer",
                x1_mm=icx,
                y1_mm=icy,
                x2_mm=front_ic[0],
                y2_mm=front_ic[1],
                diameter_mm=150,
                slope="1:50",
            )
        )

    rwh_pt = _snap_to_setback(front_mid[0] - 1200, front_mid[1] + 500)
    sump_pt = _snap_to_setback(front_mid[0] + 1200, front_mid[1] + 500)
    nodes.append(PlumbingNode(node_id=_next_nid("RWH"), floor_index=0, room_id="site", kind="rwh_pit", x_mm=rwh_pt[0], y_mm=rwh_pt[1], label="RWH-PIT"))
    nodes.append(PlumbingNode(node_id=_next_nid("SMP"), floor_index=0, room_id="site", kind="sump", x_mm=sump_pt[0], y_mm=sump_pt[1], label="SUMP"))

    checks.append(
        {
            "rule_id": "mep_is2470_drainage",
            "category": "mep",
            "status": "pass" if not transfer_rooms else "advisory",
            "title": "IS-2470 / Municipal Drainage & Rainwater Network",
            "detail": f"{len(stacks_by_xy)} stack(s), {len(ic_points) + 1} inspection chamber(s), RWH pit & sump.",
        }
    )
    return nodes, pipes, transfer_rooms, checks


def _find_latch_switchboard_pos(
    room: SpaceVolume,
    bim: RealizedBIM,
    vmap: dict[str, DCELVertex],
) -> tuple[int, int]:
    rcx, rcy = _poly_centroid(room.polygon_mm)
    entry_op = None
    for op in bim.openings.values():
        if "door" in op.opening_type and (room.space_id in op.connects_spaces or op.wall_id in room.wall_ids):
            entry_op = op
            break

    if entry_op is not None and entry_op.wall_id in bim.walls:
        w = bim.walls[entry_op.wall_id]
        vs, ve = vmap.get(w.v_start), vmap.get(w.v_end)
        if vs and ve:
            dx, dy = ve.x_mm - vs.x_mm, ve.y_mm - vs.y_mm
            wlen = math.hypot(dx, dy)
            if wlen > 300:
                ux, uy = dx / wlen, dy / wlen
                door_center_d = entry_op.u_pos * wlen
                cand_right = door_center_d + entry_op.width_mm * 0.5 + 220.0
                cand_left = door_center_d - entry_op.width_mm * 0.5 - 220.0
                if cand_right <= wlen - 120.0:
                    sb_d = cand_right
                elif cand_left >= 120.0:
                    sb_d = cand_left
                else:
                    sb_d = max(120.0, min(wlen - 120.0, door_center_d + entry_op.width_mm * 0.5))
                wx = vs.x_mm + ux * sb_d
                wy = vs.y_mm + uy * sb_d
                vx, vy = rcx - wx, rcy - wy
                n_dot = abs(vx * (-uy) + vy * ux)
                offset = w.thickness_mm * 0.5 + 40.0
                if n_dot > 1.0:
                    sgn = 1 if (vx * (-uy) + vy * ux) >= 0 else -1
                    return round(wx + (-uy) * offset * sgn), round(wy + ux * offset * sgn)
                return round(wx), round(wy)

    return round(rcx), round(rcy)


def _compile_electrical(
    bim: RealizedBIM,
) -> tuple[list[ElectricalNode], list[ElectricalCircuit], ElectricalSummary, list[dict[str, Any]]]:
    nodes: list[ElectricalNode] = []
    circuits: list[ElectricalCircuit] = []
    checks: list[dict[str, Any]] = []
    en_seq = 0

    def _next_eid(prefix: str) -> str:
        nonlocal en_seq
        en_seq += 1
        return f"{prefix}_{en_seq}"

    tot_lights = tot_fans = tot_6a = tot_16a = tot_ac = tot_sbs = db_count = max_lighting_pts_seen = 0

    for lv in sorted(bim.levels.values(), key=lambda x: x.floor_index):
        fidx = lv.floor_index
        lv_spaces = [sp for sp in bim.spaces.values() if sp.level_id == lv.level_id]
        if not lv_spaces:
            continue
        vmap = bim.vertices.get(lv.level_id, {})

        db_room = next(
            (r for r in lv_spaces if r.room_type in ("foyer", "corridor", "living", "parking")),
            lv_spaces[0],
        )
        db_x, db_y = _poly_centroid(db_room.polygon_mm)
        if db_room.wall_ids and db_room.wall_ids[0] in bim.walls:
            w0 = bim.walls[db_room.wall_ids[0]]
            vs, ve = vmap.get(w0.v_start), vmap.get(w0.v_end)
            if vs and ve:
                mx, my = (vs.x_mm + ve.x_mm) * 0.5, (vs.y_mm + ve.y_mm) * 0.5
                vx, vy = db_x - mx, db_y - my
                norm = max(1.0, math.hypot(vx, vy))
                db_x, db_y = mx + (vx / norm) * 200.0, my + (vy / norm) * 200.0
        db_ix, db_iy = round(db_x), round(db_y)
        db_count += 1
        nodes.append(
            ElectricalNode(
                node_id=_next_eid("EDB"),
                floor_index=fidx,
                room_id=db_room.space_id,
                kind="db_panel",
                circuit_id=f"F{fidx}-MAIN",
                x_mm=db_ix,
                y_mm=db_iy,
                height_mm=1500,
                label=f"DB-{fidx + 1:02d}",
            )
        )

        fl_lighting_pts: list[ElectricalNode] = []
        fl_6a_pts: list[ElectricalNode] = []
        fl_16a_pts: list[ElectricalNode] = []
        fl_ac_pts: list[ElectricalNode] = []
        sb_by_room: dict[str, tuple[int, int]] = {}

        for rm in lv_spaces:
            rid = rm.space_id
            rm_poly = Polygon(rm.polygon_mm)
            rcx, rcy = _poly_centroid(rm.polygon_mm)

            sb_x, sb_y = _find_latch_switchboard_pos(rm, bim, vmap)
            sb_pt = _point_inside_poly(rm_poly, sb_x, sb_y, inset=80.0)
            sb_by_room[rid] = sb_pt
            tot_sbs += 1
            nodes.append(
                ElectricalNode(
                    node_id=_next_eid("ESB"),
                    floor_index=fidx,
                    room_id=rid,
                    kind="switchboard",
                    circuit_id=f"F{fidx}-L1",
                    x_mm=sb_pt[0],
                    y_mm=sb_pt[1],
                    height_mm=1200,
                    label="SB",
                )
            )

            if rm.room_type in ("living", "dining", "master_bedroom", "bedroom", "study"):
                tot_fans += 1
                fl_lighting_pts.append(
                    ElectricalNode(
                        node_id=_next_eid("EFN"),
                        floor_index=fidx,
                        room_id=rid,
                        kind="fan",
                        circuit_id="",
                        x_mm=round(rcx),
                        y_mm=round(rcy),
                        height_mm=2800,
                        label="FAN",
                    )
                )

            room_lights = [lt for lt in bim.lighting.values() if lt.space_id == rid]
            if room_lights:
                for lgt in room_lights:
                    tot_lights += 1
                    fl_lighting_pts.append(
                        ElectricalNode(
                            node_id=_next_eid("ELT"),
                            floor_index=fidx,
                            room_id=rid,
                            kind="light",
                            circuit_id="",
                            x_mm=lgt.x_mm,
                            y_mm=lgt.y_mm,
                            height_mm=2800,
                            label="L",
                        )
                    )
            else:
                tot_lights += 1
                fl_lighting_pts.append(
                    ElectricalNode(
                        node_id=_next_eid("ELT"),
                        floor_index=fidx,
                        room_id=rid,
                        kind="light",
                        circuit_id="",
                        x_mm=round(rcx),
                        y_mm=round(rcy),
                        height_mm=2800,
                        label="L",
                    )
                )

            if rm.room_type in ("living", "master_bedroom", "bedroom", "study", "dining", "office"):
                n_6a = 2 if rm.room_type in ("living", "master_bedroom", "bedroom", "office") else 1
                for idx_s in range(n_6a):
                    offset_x = 400 if idx_s == 0 else -400
                    sp_pt = _point_inside_poly(rm_poly, rcx + offset_x, rcy - 300, inset=180)
                    tot_6a += 1
                    fl_6a_pts.append(
                        ElectricalNode(
                            node_id=_next_eid("E6A"),
                            floor_index=fidx,
                            room_id=rid,
                            kind="socket_6a",
                            circuit_id="",
                            x_mm=sp_pt[0],
                            y_mm=sp_pt[1],
                            height_mm=450,
                            label="6A",
                        )
                    )

            if rm.room_type in ("kitchen", "bathroom", "wc", "utility"):
                n_16a = 2 if rm.room_type == "kitchen" else 1
                for idx_p in range(n_16a):
                    pp = _point_inside_poly(rm_poly, sb_pt[0] + (250 if idx_p == 0 else -250), sb_pt[1], inset=120)
                    tot_16a += 1
                    fl_16a_pts.append(
                        ElectricalNode(
                            node_id=_next_eid("E16"),
                            floor_index=fidx,
                            room_id=rid,
                            kind="socket_16a",
                            circuit_id="",
                            x_mm=pp[0],
                            y_mm=pp[1],
                            height_mm=1200,
                            label="16A",
                        )
                    )

            if rm.room_type in ("master_bedroom", "bedroom", "living", "office", "conference"):
                ap = _point_inside_poly(rm_poly, rcx, rcy + 500, inset=150)
                tot_ac += 1
                fl_ac_pts.append(
                    ElectricalNode(
                        node_id=_next_eid("EAC"),
                        floor_index=fidx,
                        room_id=rid,
                        kind="ac_20a",
                        circuit_id="",
                        x_mm=ap[0],
                        y_mm=ap[1],
                        height_mm=2200,
                        label="20A-AC",
                    )
                )

        for chunk_i in range(0, len(fl_lighting_pts), 10):
            chunk = fl_lighting_pts[chunk_i : chunk_i + 10]
            cid = f"F{fidx}-L{(chunk_i // 10) + 1}"
            max_lighting_pts_seen = max(max_lighting_pts_seen, len(chunk))
            pts: list[tuple[int, int]] = [(db_ix, db_iy)]
            for nd in chunk:
                nd.circuit_id = cid
                if nd.room_id in sb_by_room:
                    pts.append(sb_by_room[nd.room_id])
                pts.append((nd.x_mm, nd.y_mm))
                nodes.append(nd)
            circuits.append(
                ElectricalCircuit(
                    circuit_id=cid,
                    floor_index=fidx,
                    kind="lighting",
                    point_count=len(chunk),
                    points_mm=pts,
                )
            )

        for chunk_i in range(0, len(fl_6a_pts), 6):
            chunk = fl_6a_pts[chunk_i : chunk_i + 6]
            cid = f"F{fidx}-P{(chunk_i // 6) + 1}"
            pts = [(db_ix, db_iy)]
            for nd in chunk:
                nd.circuit_id = cid
                pts.append((nd.x_mm, nd.y_mm))
                nodes.append(nd)
            circuits.append(
                ElectricalCircuit(
                    circuit_id=cid,
                    floor_index=fidx,
                    kind="power_6a",
                    point_count=len(chunk),
                    points_mm=pts,
                )
            )

        for chunk_i in range(0, len(fl_16a_pts), 2):
            chunk = fl_16a_pts[chunk_i : chunk_i + 2]
            cid = f"F{fidx}-G{(chunk_i // 2) + 1}"
            pts = [(db_ix, db_iy)]
            for nd in chunk:
                nd.circuit_id = cid
                pts.append((nd.x_mm, nd.y_mm))
                nodes.append(nd)
            circuits.append(
                ElectricalCircuit(
                    circuit_id=cid,
                    floor_index=fidx,
                    kind="power_16a",
                    point_count=len(chunk),
                    points_mm=pts,
                )
            )

        for ac_i, nd in enumerate(fl_ac_pts, start=1):
            cid = f"F{fidx}-AC{ac_i}"
            nd.circuit_id = cid
            nodes.append(nd)
            circuits.append(
                ElectricalCircuit(
                    circuit_id=cid,
                    floor_index=fidx,
                    kind="ac_20a",
                    point_count=1,
                    points_mm=[(db_ix, db_iy), (nd.x_mm, nd.y_mm)],
                )
            )

    summary = ElectricalSummary(
        total_light_points=tot_lights,
        total_fan_points=tot_fans,
        total_socket_6a=tot_6a,
        total_socket_16a=tot_16a,
        total_ac_20a=tot_ac,
        total_switchboards=tot_sbs,
        total_circuits=len(circuits),
        db_count=db_count,
    )

    checks.append(
        {
            "rule_id": "mep_elec_circuits",
            "category": "mep",
            "status": "pass" if max_lighting_pts_seen <= 10 else "warning",
            "title": "IS-732 Electrical Circuit Distribution Verified",
            "detail": (
                f"{db_count} DB(s), {tot_sbs} latch-side switchboards, "
                f"{tot_lights} lights + {tot_fans} fans (max {max_lighting_pts_seen} pts/circuit <= 10)."
            ),
        }
    )
    return nodes, circuits, summary, checks


def compile_engineering_package(
    site: SiteSpec,
    bim: RealizedBIM,
) -> tuple[EngineeringPackage, list[dict[str, Any]]]:
    """Build complete Structural (S-GRID/S-BEAM/S-FOOTING), IS-2470 Plumbing, IS-732 Electrical & Joinery Schedule."""
    plot_poly = Polygon(site.plot_polygon_mm)
    plot_area_sqm = max(1.0, plot_poly.area / 1_000_000.0)
    regs = resolve_site_regulations(site, plot_area_sqm)

    joinery_rows, opening_tags = _compile_joinery_schedule(bim)
    grids, beams, footings, soil_adv, str_checks = _compile_structural(site, bim)
    p_nodes, p_pipes, transfer_rooms, pl_checks = _compile_plumbing(site, bim, regs)
    e_nodes, e_circuits, e_summary, el_checks = _compile_electrical(bim)

    pkg = EngineeringPackage(
        structural_grids=grids,
        beams=beams,
        footings=footings,
        soil_advisory=soil_adv,
        plumbing_nodes=p_nodes,
        plumbing_pipes=p_pipes,
        sunken_transfer_rooms=transfer_rooms,
        electrical_nodes=e_nodes,
        electrical_circuits=e_circuits,
        electrical_summary=e_summary,
        joinery_schedule=joinery_rows,
        opening_tags=opening_tags,
    )
    return pkg, str_checks + pl_checks + el_checks


def ensure_engineering_package(site: SiteSpec, bim: RealizedBIM) -> EngineeringPackage:
    """Populate `bim.engineering_package` lazily when missing."""
    if bim.engineering_package is not None:
        return bim.engineering_package
    pkg, _ = compile_engineering_package(site, bim)
    bim.engineering_package = pkg
    return pkg


__all__ = [
    "compile_engineering_package",
    "ensure_engineering_package",
]
