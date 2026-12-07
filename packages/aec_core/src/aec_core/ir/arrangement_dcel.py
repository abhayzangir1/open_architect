"""Generalized 2D Planar Arrangement DCEL + Z-Interval SpaceVolume Compiler.

Supports line, circular_arc, and cubic_spline walls at 1mm integer precision,
arc-length u_pos in [0, 1] opening anchoring, inward door swings, stilt open bays,
mid-task live wall-drag topology propagation, automatic double-height SlabVoid
punching across LevelBands, and BFS doorway reachability verification.
"""
from __future__ import annotations

import contextlib
import itertools
import math
import uuid
from collections import deque
from collections.abc import Iterable
from typing import Any

from shapely import affinity
from shapely.errors import ShapelyError
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from aec_core.ir.blocks_registry import (
    OPENING_BLOCKS,
    WALL_ASSEMBLIES,
    populate_room_architecture,
)
from aec_core.ir.schema import (
    WALL_OPEN_BAY,
    CoreAssembly,
    DCELVertex,
    ElementLock,
    LevelBand,
    OpeningHost,
    RealizedBIM,
    SlabVoid,
    SpaceVolume,
    ToolRecoveryError,
    WallSegment,
)
from aec_core.ir.semantic_registry import SemanticSlugRegistry


class RevisionConflictError(Exception):
    """Raised when an edit references a stale revision_id."""


def snap_1mm(val: float) -> int:
    return round(val)


def snap_mm(val: float, step: int = 10) -> int:
    return int(round(val / step) * step)


def discretize_wall_curve(
    p1: tuple[int, int],
    p2: tuple[int, int],
    *,
    kind: str = "line",
    arc_center_mm: tuple[int, int] | None = None,
    arc_radius_mm: int | None = None,
    arc_ccw: bool = True,
    spline_ctrl_mm: list[tuple[int, int]] | None = None,
    max_sagitta_mm: float = 5.0,
) -> list[tuple[int, int]]:
    """Discretize line, circular arc, or cubic Bezier spline to <=5mm sagitta polyline."""
    if kind == "line":
        return [p1, p2]

    if kind == "circular_arc" and arc_center_mm is not None:
        cx, cy = arc_center_mm
        r = float(arc_radius_mm or math.hypot(p1[0] - cx, p1[1] - cy))
        if r < 10.0:
            return [p1, p2]
        a1 = math.atan2(p1[1] - cy, p1[0] - cx)
        a2 = math.atan2(p2[1] - cy, p2[0] - cx)
        sweep = a2 - a1
        if arc_ccw and sweep <= 0:
            sweep += 2.0 * math.pi
        elif not arc_ccw and sweep >= 0:
            sweep -= 2.0 * math.pi
        cos_val = max(-1.0, min(1.0, 1.0 - max_sagitta_mm / r))
        max_step = max(0.02, 2.0 * math.acos(cos_val))
        steps = max(4, min(128, math.ceil(abs(sweep) / max_step)))
        pts: list[tuple[int, int]] = []
        for i in range(steps + 1):
            ang = a1 + sweep * (i / steps)
            pts.append((snap_1mm(cx + r * math.cos(ang)), snap_1mm(cy + r * math.sin(ang))))
        pts[0] = p1
        pts[-1] = p2
        return pts

    if kind == "cubic_spline" and spline_ctrl_mm and len(spline_ctrl_mm) >= 2:
        c1, c2 = spline_ctrl_mm[0], spline_ctrl_mm[1]
        chord = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        steps = max(8, min(96, math.ceil(chord / max(50.0, max_sagitta_mm * 20.0))))
        pts = []
        for i in range(steps + 1):
            t = i / steps
            mt = 1.0 - t
            bx = (mt**3) * p1[0] + 3 * (mt**2) * t * c1[0] + 3 * mt * (t**2) * c2[0] + (t**3) * p2[0]
            by = (mt**3) * p1[1] + 3 * (mt**2) * t * c1[1] + 3 * mt * (t**2) * c2[1] + (t**3) * p2[1]
            pts.append((snap_1mm(bx), snap_1mm(by)))
        pts[0] = p1
        pts[-1] = p2
        return pts

    return [p1, p2]


def curve_length_mm(pts: list[tuple[int, int]]) -> int:
    if len(pts) < 2:
        return 0
    return snap_1mm(LineString(pts).length)


def eval_curve_at_u(
    pts: list[tuple[int, int]],
    u_pos: float,
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Return (point_xy, tangent_uv, normal_uv) at normalized arc-length u_pos in [0, 1]."""
    u = max(0.0, min(1.0, float(u_pos)))
    if len(pts) < 2:
        p = (float(pts[0][0]), float(pts[0][1])) if pts else (0.0, 0.0)
        return p, (1.0, 0.0), (0.0, 1.0)
    line = LineString(pts)
    total = line.length
    if total < 1e-6:
        return (float(pts[0][0]), float(pts[0][1])), (1.0, 0.0), (0.0, 1.0)
    d = u * total
    pt = line.interpolate(d)
    eps = min(5.0, total * 0.01)
    p_a = line.interpolate(max(0.0, d - eps))
    p_b = line.interpolate(min(total, d + eps))
    dx, dy = p_b.x - p_a.x, p_b.y - p_a.y
    tlen = math.hypot(dx, dy) or 1.0
    tx, ty = dx / tlen, dy / tlen
    return (pt.x, pt.y), (tx, ty), (-ty, tx)


def choose_swing_sign(
    w: WallSegment,
    ra: str,
    rb: str | None,
    spaces: dict[str, SpaceVolume],
    vertices: dict[str, DCELVertex],
) -> int:
    """Swing door cleanly inward toward the destination room centroid (away from corridors/outside)."""
    dst_id = ra
    if rb is not None and ra in spaces and rb in spaces:
        ta, tb = spaces[ra].room_type, spaces[rb].room_type
        inward_priority = {
            "bathroom": 5,
            "wc": 5,
            "utility": 4,
            "pooja": 4,
            "bedroom": 3,
            "master_bedroom": 3,
            "study": 3,
            "kitchen": 2,
            "balcony": 2,
            "dining": 1,
            "living": 0,
            "corridor": 0,
            "foyer": 0,
            "parking": 0,
            "lobby": 0,
            "staircase": -1,
            "elevator": -1,
        }
        dst_id = rb if inward_priority.get(tb, 1) >= inward_priority.get(ta, 1) else ra
    elif rb is not None and ra not in spaces:
        dst_id = rb

    dst = spaces.get(dst_id)
    if dst is None or not dst.polygon_mm:
        return 1
    vs, ve = vertices.get(w.v_start), vertices.get(w.v_end)
    if vs is None or ve is None:
        return 1
    cx = sum(p[0] for p in dst.polygon_mm) / len(dst.polygon_mm)
    cy = sum(p[1] for p in dst.polygon_mm) / len(dst.polygon_mm)
    dx, dy = float(ve.x_mm - vs.x_mm), float(ve.y_mm - vs.y_mm)
    elen = max(1.0, math.hypot(dx, dy))
    mx, my = (vs.x_mm + ve.x_mm) * 0.5, (vs.y_mm + ve.y_mm) * 0.5
    dot = (cx - mx) * (-dy / elen) + (cy - my) * (dx / elen)
    return 1 if dot >= 0 else -1


def _segment_split_points(
    p1: tuple[int, int],
    p2: tuple[int, int],
    all_points: Iterable[tuple[int, int]],
    tol_mm: int = 8,
) -> list[tuple[int, int]]:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    len_sq = dx * dx + dy * dy
    if len_sq == 0:
        return [p1]
    length = math.sqrt(len_sq)
    t_pts: list[tuple[float, tuple[int, int]]] = [(0.0, p1), (1.0, p2)]
    for pt in all_points:
        if pt == p1 or pt == p2:
            continue
        vx, vy = pt[0] - p1[0], pt[1] - p1[1]
        cross = abs(dx * vy - dy * vx) / length
        if cross <= tol_mm:
            t = (vx * dx + vy * dy) / len_sq
            if 0.001 < t < 0.999:
                t_pts.append((t, pt))
    t_pts.sort(key=lambda item: item[0])
    dedup: list[tuple[int, int]] = []
    for _, pt in t_pts:
        if not dedup or (abs(dedup[-1][0] - pt[0]) > 3 or abs(dedup[-1][1] - pt[1]) > 3):
            dedup.append(pt)
    return dedup


def _canon_edge(a: tuple[int, int], b: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int], bool]:
    return (a, b, True) if a <= b else (b, a, False)


def _compute_min_inscribed_width(shp: Polygon) -> int:
    mic_w = round(2.0 * shp.minimum_clearance) if hasattr(shp, "minimum_clearance") else 0
    with contextlib.suppress(ImportError, ShapelyError):
        from shapely import maximum_inscribed_circle  # type: ignore[attr-defined]

        if not shp.is_empty and shp.area > 100.0:
            mic_w = round(2.0 * maximum_inscribed_circle(shp, tolerance=2.0).length)
    if mic_w <= 0 and not shp.is_empty:
        b = shp.bounds
        mic_w = round(min(b[2] - b[0], b[3] - b[1]))
    return mic_w


def compile_arrangement_level(
    *,
    level: LevelBand,
    space_specs: list[dict],
    door_pairs: list[tuple[str, str, str]],
    registry: SemanticSlugRegistry,
    open_links: set[tuple[str, str]] | None = None,
    frontage_dir_vec: tuple[float, float] = (0.0, -1.0),
    additional_road_dirs: list[tuple[float, float]] | None = None,
) -> tuple[
    dict[str, SpaceVolume],
    dict[str, DCELVertex],
    dict[str, WallSegment],
    dict[str, OpeningHost],
]:
    """Compile generalized polygons/curved edges on a LevelBand into canonical non-duplicated DCEL."""
    all_pts: set[tuple[int, int]] = set()
    norm_specs: list[dict] = []
    for sp in space_specs:
        poly = [(snap_1mm(px), snap_1mm(py)) for px, py in sp["polygon_mm"]]
        if len(poly) >= 2 and poly[0] == poly[-1]:
            poly = poly[:-1]
        if len(poly) >= 3:
            p_chk = Polygon(poly)
            if p_chk.is_valid and not p_chk.exterior.is_ccw:
                poly = list(reversed(poly))
        for pt in poly:
            all_pts.add(pt)
        norm_specs.append({**sp, "polygon_mm": poly})

    v_map: dict[tuple[int, int], str] = {}
    vertices: dict[str, DCELVertex] = {}

    def _get_vid(pt: tuple[int, int]) -> str:
        if pt not in v_map:
            vid = f"v_{level.level_id}_{uuid.uuid4().hex[:8]}"
            v_map[pt] = vid
            vertices[vid] = DCELVertex(vertex_id=vid, x_mm=pt[0], y_mm=pt[1])
        return v_map[pt]

    canon_open = {(min(a, b), max(a, b)) for (a, b) in (open_links or set())}
    spec_by_id = {str(sp["space_id"]): sp for sp in norm_specs}
    road_dirs = [frontage_dir_vec] + list(additional_road_dirs or [])

    edge_owners: dict[tuple[tuple[int, int], tuple[int, int]], dict] = {}
    space_edge_keys: dict[str, list[tuple[tuple[int, int], tuple[int, int]]]] = {}

    for sp in norm_specs:
        sid = str(sp["space_id"])
        poly = sp["polygon_mm"]
        curved_edges: dict[int, dict] = sp.get("curved_edges", {})
        space_edge_keys[sid] = []
        n = len(poly)
        for i in range(n):
            p1, p2 = poly[i], poly[(i + 1) % n]
            c_meta = curved_edges.get(i)
            if c_meta and c_meta.get("kind", "line") != "line":
                segs = [(p1, p2)]
            else:
                split_pts = _segment_split_points(p1, p2, all_pts)
                segs = list(itertools.pairwise(split_pts))
            for sa, sb in segs:
                if sa == sb:
                    continue
                ca, cb, fwd = _canon_edge(sa, sb)
                key = (ca, cb)
                space_edge_keys[sid].append(key)
                if key not in edge_owners:
                    edge_owners[key] = {
                        "left": sid if fwd else None,
                        "right": None if fwd else sid,
                        "curve": c_meta,
                    }
                else:
                    if fwd and edge_owners[key]["left"] is None:
                        edge_owners[key]["left"] = sid
                    elif not fwd and edge_owners[key]["right"] is None:
                        edge_owners[key]["right"] = sid

    walls: dict[str, WallSegment] = {}
    key_to_wid: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
    pair_to_wids: dict[tuple[str, str], list[str]] = {}

    for (ca, cb), meta in sorted(edge_owners.items()):
        ls, rs = meta["left"], meta["right"]
        c_meta = meta.get("curve") or {}
        kind = c_meta.get("kind", "line")
        pts = discretize_wall_curve(
            ca,
            cb,
            kind=kind,
            arc_center_mm=c_meta.get("arc_center_mm"),
            arc_radius_mm=c_meta.get("arc_radius_mm"),
            arc_ccw=bool(c_meta.get("arc_ccw", True)),
            spline_ctrl_mm=c_meta.get("spline_ctrl_mm"),
        )
        wlen = curve_length_mm(pts)
        is_ext = ls is None or rs is None
        faces_ots = (
            (ls in spec_by_id and spec_by_id[ls].get("room_type") == "ots")
            or (rs in spec_by_id and spec_by_id[rs].get("room_type") == "ots")
        )
        touches_stair = (
            (ls in spec_by_id and spec_by_id[ls].get("room_type") == "staircase")
            or (rs in spec_by_id and spec_by_id[rs].get("room_type") == "staircase")
        )
        pair_norm = (min(ls, rs), max(ls, rs)) if (ls and rs) else None
        is_open_bay = bool(pair_norm and pair_norm in canon_open)
        is_balcony_parapet = False

        if is_ext:
            owner_id = ls if rs is None else rs
            owner_type = str(spec_by_id[owner_id].get("room_type", "")) if owner_id in spec_by_id else ""
            if owner_type == "parking" and level.floor_index == 0:
                dx, dy = float(cb[0] - ca[0]), float(cb[1] - ca[1])
                elen = max(1.0, math.hypot(dx, dy))
                if ls is not None and rs is None:
                    out_x, out_y = dy / elen, -dx / elen
                else:
                    out_x, out_y = -dy / elen, dx / elen
                if any(out_x * rx + out_y * ry >= 0.45 for rx, ry in road_dirs):
                    is_open_bay = True
            elif owner_type == "balcony":
                is_balcony_parapet = True

        wall_z_max = level.z_top_mm
        if is_open_bay:
            asm = WALL_ASSEMBLIES[WALL_OPEN_BAY]
            wtype = "open_bay"
            asm_id = WALL_OPEN_BAY
            thick = 0 if (ls and rs) else asm.thickness_mm
        elif is_balcony_parapet:
            asm = WALL_ASSEMBLIES["WALL_PARAPET_150"]
            wtype = "parapet"
            asm_id = asm.assembly_id
            thick = asm.thickness_mm
            wall_z_max = level.z_base_mm + 1050
        elif is_ext or faces_ots:
            asm = WALL_ASSEMBLIES["WALL_EXT_230"]
            wtype = "exterior"
            asm_id = asm.assembly_id
            thick = asm.thickness_mm
        elif touches_stair:
            asm = WALL_ASSEMBLIES["WALL_LOAD_230"]
            wtype = "interior_load"
            asm_id = asm.assembly_id
            thick = asm.thickness_mm
        else:
            asm = WALL_ASSEMBLIES["WALL_INT_115"]
            wtype = "partition"
            asm_id = asm.assembly_id
            thick = asm.thickness_mm

        host_tag = ls or rs or "ext"
        slug, wid = registry.register(f"w_{level.level_id}_{host_tag}")
        walls[wid] = WallSegment(
            wall_id=wid,
            semantic_slug=slug,
            level_id=level.level_id,
            v_start=_get_vid(ca),
            v_end=_get_vid(cb),
            kind=kind,
            arc_center_mm=c_meta.get("arc_center_mm"),
            arc_radius_mm=c_meta.get("arc_radius_mm"),
            arc_ccw=bool(c_meta.get("arc_ccw", True)),
            spline_ctrl_mm=c_meta.get("spline_ctrl_mm") or [],
            z_min_mm=level.z_base_mm,
            z_max_mm=wall_z_max,
            left_space_id=ls,
            right_space_id=rs,
            thickness_mm=thick,
            wall_type=wtype,  # type: ignore[arg-type]
            assembly_id=asm_id,
            length_mm=wlen,
        )
        key_to_wid[(ca, cb)] = wid
        if pair_norm:
            pair_to_wids.setdefault(pair_norm, []).append(wid)

    spaces: dict[str, SpaceVolume] = {}
    for sp in norm_specs:
        sid = str(sp["space_id"])
        poly = sp["polygon_mm"]
        shp = Polygon(poly).buffer(0)
        area_sqm = round(shp.area / 1_000_000.0, 2) if not shp.is_empty else 0.0
        mic_w = _compute_min_inscribed_width(shp)
        slug, _ = registry.register(f"{level.level_id}_{sid}", existing_uid=sid)
        wids = list(dict.fromkeys(key_to_wid[k] for k in space_edge_keys[sid] if k in key_to_wid))
        z_span = max(1, int(sp.get("z_span_levels", 1)))
        z_top = level.z_base_mm + z_span * (level.z_top_mm - level.z_base_mm)
        ext_lit = any(
            (walls[wid].left_space_id is None or walls[wid].right_space_id is None)
            or (
                walls[wid].left_space_id in spec_by_id
                and spec_by_id[walls[wid].left_space_id].get("room_type") == "ots"
            )
            or (
                walls[wid].right_space_id in spec_by_id
                and spec_by_id[walls[wid].right_space_id].get("room_type") == "ots"
            )
            for wid in wids
        )
        rtype = str(sp["room_type"])
        spaces[sid] = SpaceVolume(
            space_id=sid,
            semantic_slug=slug,
            label=str(sp["label"]),
            room_type=rtype,
            level_id=level.level_id,
            floor_index=level.floor_index,
            z_min_mm=level.z_base_mm,
            z_max_mm=z_top,
            polygon_mm=poly,
            wall_ids=wids,
            area_sqm=area_sqm,
            min_inscribed_width_mm=mic_w,
            vastu_zone=str(sp.get("vastu_zone", "CENTER")),
            preferred_zone=sp.get("preferred_zone"),
            is_exterior_lit=ext_lit,
            is_wet_room=rtype in ("bathroom", "wc", "kitchen", "utility"),
            pinned_by_user=bool(sp.get("pinned", False)),
        )

    openings: dict[str, OpeningHost] = {}
    for ra, rb, otype in door_pairs:
        pnorm = (min(ra, rb), max(ra, rb))
        if pnorm in canon_open:
            continue
        cands = [
            wid
            for wid in pair_to_wids.get(pnorm, [])
            if walls[wid].length_mm >= 850 and walls[wid].wall_type != "open_bay"
        ]
        if not cands:
            continue
        best_wid = max(cands, key=lambda w: walls[w].length_mm)
        wlen_b = walls[best_wid].length_mm
        if otype == "bath_door":
            block_id = "D_BATH_750"
        elif otype == "sliding_door" and wlen_b >= 2600:
            block_id = "D_SLIDE_2400"
        elif wlen_b >= 1000:
            block_id = "D_ROOM_900"
        else:
            block_id = "D_BATH_750"
        spec = OPENING_BLOCKS[block_id]
        oslug, oid = registry.register(f"door_{level.level_id}_{ra}_{rb}")
        openings[oid] = OpeningHost(
            opening_id=oid,
            semantic_slug=oslug,
            wall_id=best_wid,
            block_id=block_id,
            opening_type=spec.opening_type,
            u_pos=0.5,
            width_mm=spec.width_mm,
            height_mm=spec.height_mm,
            sill_mm=spec.sill_mm,
            swing_sign=choose_swing_sign(walls[best_wid], ra, rb, spaces, vertices),
            connects_spaces=[ra, rb],
        )

    return spaces, vertices, walls, openings


def punch_double_height_slab_voids(bim: RealizedBIM) -> dict[str, SlabVoid]:
    """Automatically generate SlabVoid cutouts on upper LevelBands pierced by multi-level SpaceVolumes."""
    out = dict(bim.slab_voids)
    levels_ordered = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    for sp in bim.spaces.values():
        if sp.z_max_mm <= sp.z_min_mm:
            continue
        for lv in levels_ordered:
            if lv.z_base_mm > sp.z_min_mm and lv.z_base_mm < sp.z_max_mm:
                vid = f"void_dh_{lv.level_id}_{sp.space_id}"
                out[vid] = SlabVoid(
                    void_id=vid,
                    level_id=lv.level_id,
                    polygon_mm=sp.polygon_mm,
                    reason="ots" if sp.room_type == "ots" else "double_height",
                )
    return out


def _door_swing_sector_poly(
    op: OpeningHost,
    w: WallSegment,
    vmap: dict[str, DCELVertex],
) -> Polygon | None:
    if "door" not in op.opening_type or op.opening_type == "sliding_door":
        return None
    va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
    if not va or not vb:
        return None
    pts = discretize_wall_curve(
        (va.x_mm, va.y_mm),
        (vb.x_mm, vb.y_mm),
        kind=w.kind,
        arc_center_mm=w.arc_center_mm,
        arc_radius_mm=w.arc_radius_mm,
        arc_ccw=w.arc_ccw,
        spline_ctrl_mm=w.spline_ctrl_mm,
    )
    center, tan, _ = eval_curve_at_u(pts, op.u_pos)
    hinge = (center[0] - tan[0] * op.width_mm * 0.5, center[1] - tan[1] * op.width_mm * 0.5)
    base_ang = math.atan2(tan[1], tan[0])
    sign = 1.0 if op.swing_sign >= 0 else -1.0
    r = float(op.width_mm) * 0.90
    sec = [hinge]
    for k in range(9):
        ang = base_ang + sign * (math.pi * 0.5) * (k / 8.0)
        sec.append((hinge[0] + r * math.cos(ang), hinge[1] + r * math.sin(ang)))
    poly = Polygon(sec)
    return poly if poly.is_valid and not poly.is_empty else None


def _pick_level_root(
    spaces: dict[str, SpaceVolume],
    cores: dict[str, CoreAssembly] | None = None,
) -> str | None:
    if not spaces:
        return None
    stair_sp = next((sid for sid, sp in spaces.items() if sp.room_type == "staircase"), None)
    if stair_sp is not None:
        return stair_sp
    if cores:
        lv_indices = {sp.floor_index for sp in spaces.values()}
        for core in cores.values():
            if core.kind not in {"stair", "combined_core"}:
                continue
            if core.floors and not (set(core.floors) & lv_indices):
                continue
            cpoly = box(
                core.x_mm - core.width_mm * 0.5,
                core.y_mm - core.length_mm * 0.5,
                core.x_mm + core.width_mm * 0.5,
                core.y_mm + core.length_mm * 0.5,
            )
            best_sid: str | None = None
            best_ov = 0.0
            for sid, sp in spaces.items():
                if sp.room_type in {"ots", "bathroom", "wc"} or len(sp.polygon_mm) < 3:
                    continue
                ov = cpoly.intersection(Polygon(sp.polygon_mm)).area
                if ov > best_ov:
                    best_ov = ov
                    best_sid = sid
            if best_sid is not None:
                return best_sid
    entry_sp = next(
        (sid for sid, sp in spaces.items() if sp.room_type in {"foyer", "living", "lobby", "reception", "corridor"}),
        None,
    )
    return entry_sp or next(iter(spaces))


def verify_level_connectivity(
    spaces: dict[str, SpaceVolume],
    walls: dict[str, WallSegment],
    openings: dict[str, OpeningHost],
    root_space_id: str | None = None,
    *,
    cores: dict[str, CoreAssembly] | None = None,
    slab_voids: dict[str, SlabVoid] | None = None,
    levels: dict[str, LevelBand] | None = None,
    vertices: dict[str, dict[str, DCELVertex]] | None = None,
) -> tuple[bool, list[str]]:
    """Verify every habitable space is reachable via hosted doors/open_bay walls and optional stair continuity."""
    if not spaces:
        return True, []
    adj: dict[str, set[str]] = {sid: set() for sid in spaces}
    for op in openings.values():
        if "door" not in op.opening_type:
            continue
        w = walls.get(op.wall_id)
        if (
            w
            and w.left_space_id
            and w.right_space_id
            and w.left_space_id in adj
            and w.right_space_id in adj
        ):
            adj[w.left_space_id].add(w.right_space_id)
            adj[w.right_space_id].add(w.left_space_id)
    for w in walls.values():
        if (
            w.wall_type == "open_bay"
            and w.left_space_id
            and w.right_space_id
            and w.left_space_id in adj
            and w.right_space_id in adj
        ):
            adj[w.left_space_id].add(w.right_space_id)
            adj[w.right_space_id].add(w.left_space_id)

    root = root_space_id if (root_space_id and root_space_id in adj) else _pick_level_root(spaces, cores)
    assert root is not None
    reached: set[str] = {root}
    queue = deque([root])
    while queue:
        cur = queue.popleft()
        for nxt in adj[cur]:
            if nxt not in reached:
                reached.add(nxt)
                queue.append(nxt)
    issues = sorted(
        sid for sid in adj if sid not in reached and spaces[sid].room_type != "ots"
    )

    # Optional multi-floor stair continuity & collision verification
    if cores and levels and len(levels) >= 2:
        lv_by_id = levels
        lv_ids_in_spaces = {sp.level_id for sp in spaces.values()}
        for cid, core in cores.items():
            if core.kind not in {"stair", "combined_core"}:
                continue
            cpoly = box(
                core.x_mm - core.width_mm * 0.5,
                core.y_mm - core.length_mm * 0.5,
                core.x_mm + core.width_mm * 0.5,
                core.y_mm + core.length_mm * 0.5,
            )
            c_area = max(1.0, cpoly.area)
            served_floors = set(core.floors or [lv.floor_index for lv in lv_by_id.values()])
            for lv_id, lv in sorted(lv_by_id.items(), key=lambda kv: kv[1].z_base_mm):
                if lv.floor_index not in served_floors:
                    continue
                if slab_voids is not None and lv.floor_index > 0:
                    sv_polys = [
                        Polygon(sv.polygon_mm)
                        for sv in slab_voids.values()
                        if sv.level_id == lv_id and sv.reason == "stairwell" and len(sv.polygon_mm) >= 3
                    ]
                    ov_ratio = (cpoly.intersection(unary_union(sv_polys)).area / c_area) if sv_polys else 0.0
                    if ov_ratio < 0.70:
                        issues.append(f"{lv_id}:{cid}:missing_stair_void")
                if lv_id in lv_ids_in_spaces:
                    lv_sp = [sp for sp in spaces.values() if sp.level_id == lv_id]
                    has_landing = any(
                        sp.room_type != "ots"
                        and len(sp.polygon_mm) >= 3
                        and cpoly.intersection(Polygon(sp.polygon_mm)).area > 200_000.0
                        for sp in lv_sp
                    )
                    if not has_landing:
                        issues.append(f"{lv_id}:{cid}:no_stair_landing")
                    for sp in lv_sp:
                        if (
                            sp.room_type in {"bathroom", "wc", "ots"}
                            and len(sp.polygon_mm) >= 3
                            and cpoly.intersection(Polygon(sp.polygon_mm)).area > 50_000.0
                        ):
                            issues.append(f"{lv_id}:{cid}:overlaps_{sp.space_id}")
                    if vertices:
                        vmap = vertices.get(lv_id, {})
                        for op in openings.values():
                            w = walls.get(op.wall_id)
                            if not w or w.level_id != lv_id:
                                continue
                            sw = _door_swing_sector_poly(op, w, vmap)
                            if sw is not None and sw.buffer(-20.0).intersects(cpoly) and sw.intersection(cpoly).area > 1500.0:
                                issues.append(f"{lv_id}:{cid}:blocks_{op.opening_id}")

    return len(issues) == 0, issues


def verify_multifloor_stair_connectivity(bim: RealizedBIM) -> list[ToolRecoveryError]:
    """Verify multi-floor stair SlabVoid (>=70% shaft overlap), core non-overlap, and landing reachability."""
    errors: list[ToolRecoveryError] = []
    if len(bim.levels) < 2 or not bim.cores:
        return errors

    levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    lv_by_idx = {lv.floor_index: lv for lv in levels_sorted}

    for cid, core in bim.cores.items():
        if core.kind not in {"stair", "combined_core"}:
            continue
        cpoly = box(
            core.x_mm - core.width_mm * 0.5,
            core.y_mm - core.length_mm * 0.5,
            core.x_mm + core.width_mm * 0.5,
            core.y_mm + core.length_mm * 0.5,
        )
        c_area = max(1.0, cpoly.area)
        served_floors = sorted(core.floors or [lv.floor_index for lv in levels_sorted])

        for fidx in served_floors:
            lv = lv_by_idx.get(fidx)
            if lv is None:
                continue
            lv_id = lv.level_id
            lv_spaces = {sid: sp for sid, sp in bim.spaces.items() if sp.level_id == lv_id}

            # (a) Upper floors L1..Ln-1 must have stairwell SlabVoid covering >= 70% of core shaft
            if fidx > 0:
                sv_polys = [
                    Polygon(sv.polygon_mm)
                    for sv in bim.slab_voids.values()
                    if sv.level_id == lv_id and sv.reason == "stairwell" and len(sv.polygon_mm) >= 3
                ]
                ov_ratio = (cpoly.intersection(unary_union(sv_polys)).area / c_area) if sv_polys else 0.0
                if ov_ratio < 0.70:
                    errors.append(
                        ToolRecoveryError(
                            code="STAIR_HEADROOM_VIOLATION",
                            blocking=True,
                            element_id=cid,
                            conflict_ids=[cid, lv_id],
                            recovery_hint=(
                                f"Add stairwell SlabVoid on {lv_id} covering >=70% of stair core '{cid}' "
                                f"(current coverage {ov_ratio * 100:.0f}%)."
                            ),
                        )
                    )

            if not lv_spaces:
                continue

            # (b) Core must not overlap incompatible rooms, wet fixtures, or door swings
            landing_candidates: list[tuple[float, str]] = []
            for sid, sp in lv_spaces.items():
                if len(sp.polygon_mm) < 3:
                    continue
                sp_poly = Polygon(sp.polygon_mm)
                inter_area = cpoly.intersection(sp_poly).area
                if sp.room_type in {"bathroom", "wc", "ots"}:
                    if inter_area > 50_000.0:
                        errors.append(
                            ToolRecoveryError(
                                code="STAIR_CORE_ROOM_CONFLICT",
                                blocking=True,
                                element_id=cid,
                                conflict_ids=[cid, sid],
                                overlap_mm=round(math.sqrt(inter_area)),
                                recovery_hint=f"Stair core '{cid}' on {lv_id} overlaps incompatible space '{sid}' ({sp.room_type}).",
                            )
                        )
                elif inter_area > 200_000.0:
                    landing_candidates.append((inter_area, sid))

            for f_item in bim.furniture.values():
                if f_item.level_id != lv_id:
                    continue
                if f_item.category not in {"wc", "vanity", "shower", "kitchen_counter", "kitchen_island"}:
                    continue
                fbox = box(
                    f_item.x_mm - f_item.width_mm * 0.5,
                    f_item.y_mm - f_item.depth_mm * 0.5,
                    f_item.x_mm + f_item.width_mm * 0.5,
                    f_item.y_mm + f_item.depth_mm * 0.5,
                )
                if abs(f_item.rotation_deg) > 1e-3:
                    fbox = affinity.rotate(fbox, f_item.rotation_deg, origin=(f_item.x_mm, f_item.y_mm))
                if cpoly.intersects(fbox) and cpoly.intersection(fbox).area > 1500.0:
                    errors.append(
                        ToolRecoveryError(
                            code="STAIR_FIXTURE_CLASH",
                            blocking=True,
                            element_id=f_item.item_id,
                            conflict_ids=[cid, f_item.item_id],
                            recovery_hint=f"Stair core '{cid}' on {lv_id} collides with wet fixture '{f_item.item_id}'.",
                        )
                    )

            vmap = bim.vertices.get(lv_id, {})
            for op in bim.openings.values():
                w = bim.walls.get(op.wall_id)
                if not w or w.level_id != lv_id:
                    continue
                sw = _door_swing_sector_poly(op, w, vmap)
                if sw is not None and sw.buffer(-20.0).intersects(cpoly) and sw.intersection(cpoly).area > 1500.0:
                    errors.append(
                        ToolRecoveryError(
                            code="DOOR_STAIR_CLASH",
                            blocking=True,
                            element_id=op.opening_id,
                            conflict_ids=[op.opening_id, cid],
                            recovery_hint=f"Door '{op.opening_id}' on {lv_id} swing collides with stair core '{cid}'.",
                        )
                    )

            # (c) Level must have a stair landing/core room connected to all spaces on that level
            if not landing_candidates:
                errors.append(
                    ToolRecoveryError(
                        code="STAIR_CORE_DISCONNECTED",
                        blocking=True,
                        element_id=cid,
                        conflict_ids=[cid, lv_id],
                        recovery_hint=f"Stair core '{cid}' does not land inside any reachable circulation/room on {lv_id}.",
                    )
                )
            else:
                stair_root = next(
                    (sid for _, sid in landing_candidates if lv_spaces[sid].room_type == "staircase"),
                    max(landing_candidates)[1],
                )
                lv_walls = {wid: w for wid, w in bim.walls.items() if w.level_id == lv_id}
                lv_ops = {oid: op for oid, op in bim.openings.items() if op.wall_id in lv_walls}
                ok_conn, bad_sp = verify_level_connectivity(lv_spaces, lv_walls, lv_ops, root_space_id=stair_root)
                if not ok_conn:
                    errors.append(
                        ToolRecoveryError(
                            code="STAIR_CORE_DISCONNECTED",
                            blocking=True,
                            element_id=bad_sp[0],
                            conflict_ids=[cid, *bad_sp],
                            recovery_hint=f"Rooms {bad_sp} on {lv_id} are not reachable from stair landing '{stair_root}'.",
                        )
                    )

    return errors


def enforce_lock_guard(
    lock: ElementLock,
    element_id: str,
    mutation_category: str,
    actor_type: str = "agent",
) -> ToolRecoveryError | None:
    """Enforce hard human pin preservation against agent mutations."""
    if actor_type == "human" or lock.lock_owner != "human":
        return None
    if mutation_category in lock.lock_mask or not lock.lock_mask:
        return ToolRecoveryError(
            code="PIN_CONFLICT",
            blocking=True,
            element_id=element_id,
            conflict_ids=[element_id],
            recovery_hint=(
                f"Element '{element_id}' is human-locked for {lock.lock_mask or ['all']}. "
                "Do not alter it; modify adjacent unlocked elements instead."
            ),
        )
    return None


def repopulate_floor_architecture(
    bim: RealizedBIM,
    level_id: str | None = None,
    *,
    preserve_pinned: bool = True,
) -> RealizedBIM:
    """Recompute collision-free furniture, lighting, and MEP runs across level(s), respecting human-pinned items."""
    target_levels = {level_id} if level_id else set(bim.levels.keys())

    # Keep items on untouched levels + human-locked items on target levels
    new_furn: dict[str, Any] = {}
    pinned_obs_by_lv: dict[str, list[Polygon]] = {}

    for fid, item in bim.furniture.items():
        if item.level_id not in target_levels or (preserve_pinned and item.lock.lock_owner == "human"):
            new_furn[fid] = item
            hw, hd = item.width_mm * 0.5, item.depth_mm * 0.5
            if abs(item.rotation_deg) % 180 == 90:
                hw, hd = hd, hw
            pinned_obs_by_lv.setdefault(item.level_id, []).append(
                box(item.x_mm - hw - 80, item.y_mm - hd - 80, item.x_mm + hw + 80, item.y_mm + hd + 80)
            )

    # Stair cores as hard obstacles on all floors they serve
    for core in bim.cores.values():
        cbox = box(
            core.x_mm - core.width_mm * 0.5 - 120,
            core.y_mm - core.length_mm * 0.5 - 120,
            core.x_mm + core.width_mm * 0.5 + 120,
            core.y_mm + core.length_mm * 0.5 + 120,
        )
        for fidx in (core.floors or [0]):
            pinned_obs_by_lv.setdefault(f"L{fidx}", []).append(cbox)

    new_light = {k: v for k, v in bim.lighting.items() if v.level_id not in target_levels}
    new_mep = {k: v for k, v in bim.mep_runs.items() if v.level_id not in target_levels}

    for sp in bim.spaces.values():
        if sp.level_id not in target_levels:
            continue
        lv = bim.levels.get(sp.level_id)
        fl_h = (lv.z_top_mm - lv.z_base_mm) if lv else 3150
        vmap = bim.vertices.get(sp.level_id, {})
        ri = bim.room_interiors.get(sp.space_id)
        obs = list(pinned_obs_by_lv.get(sp.level_id, []))
        furn, light, mep = populate_room_architecture(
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
        for fid, fobj in furn.items():
            if fid not in new_furn:
                new_furn[fid] = fobj
        new_light.update(light)
        new_mep.update(mep)

    bim.furniture = new_furn
    bim.lighting = new_light
    bim.mep_runs = new_mep
    return bim


def apply_wall_drag(
    bim: RealizedBIM,
    floor_index: int = 0,
    wall_id: str = "",
    dx_mm: int = 0,
    dy_mm: int = 0,
    expected_revision_id: int | None = None,
    *,
    level_id: str | None = None,
    min_room_width_mm: int = 750,
    actor_type: str = "human",
) -> RealizedBIM:
    """
    Apply a direct manual wall translation in the canonical DCEL graph (RealizedBIM v5.1):
    - Enforces optimistic CAS revision_id when supplied
    - Respects human pin locks when actor_type == "agent"
    - Moves entire collinear wall chain cleanly along unit normal so T-junctions never skew
    - Updates ALL SpaceVolume polygons, areas, inscribed widths, and WallSegment lengths
    - Validates zero self-intersection, >= 1.0 sqm area, >= min_room_width_mm, and zero overlap
    - Clamps opening u_pos without TNP drift and repopulates affected floor architecture
    """
    if expected_revision_id is not None and bim.revision_id != expected_revision_id:
        raise RevisionConflictError(
            f"Revision mismatch: expected {expected_revision_id}, current is {bim.revision_id}"
        )

    if wall_id not in bim.walls:
        raise KeyError(f"Wall {wall_id} not found")

    target_lv = level_id or bim.walls[wall_id].level_id or f"L{floor_index}"
    if target_lv not in bim.vertices:
        raise KeyError(f"Level vertices for '{target_lv}' not found")

    if actor_type == "agent":
        err = enforce_lock_guard(bim.walls[wall_id].lock, wall_id, "geometry", actor_type="agent")
        if err is not None:
            raise ValueError(err.recovery_hint)

    candidate_bim = bim.model_copy(deep=True)
    vmap = candidate_bim.vertices[target_lv]
    wall = candidate_bim.walls[wall_id]
    vs = vmap[wall.v_start]
    ve = vmap[wall.v_end]
    wx = ve.x_mm - vs.x_mm
    wy = ve.y_mm - vs.y_mm
    wlen = math.hypot(wx, wy)
    if wlen < 1:
        return bim

    ux, uy = wx / wlen, wy / wlen
    nx_dir, ny_dir = -uy, ux
    proj = dx_mm * nx_dir + dy_mm * ny_dir
    move_x = snap_mm(proj * nx_dir, step=50)
    move_y = snap_mm(proj * ny_dir, step=50)
    if move_x == 0 and move_y == 0:
        return bim

    # Collect connected collinear wall segments on this level so T-junction splits stay orthogonal
    lv_walls = {wid: w for wid, w in candidate_bim.walls.items() if w.level_id == target_lv}
    chain_vids: set[str] = {wall.v_start, wall.v_end}
    chain_wids: set[str] = {wall_id}
    changed = True
    while changed:
        changed = False
        for cwid, cw in lv_walls.items():
            if cw.v_start in chain_vids and cw.v_end in chain_vids:
                chain_wids.add(cwid)
                continue
            if cw.v_start in chain_vids or cw.v_end in chain_vids:
                cvs, cve = vmap.get(cw.v_start), vmap.get(cw.v_end)
                if not cvs or not cve:
                    continue
                cdx, cdy = cve.x_mm - cvs.x_mm, cve.y_mm - cvs.y_mm
                clen = math.hypot(cdx, cdy)
                if clen < 1:
                    continue
                dot = abs((cdx / clen) * ux + (cdy / clen) * uy)
                if dot > 0.995:
                    if actor_type == "agent":
                        err = enforce_lock_guard(cw.lock, cwid, "geometry", actor_type="agent")
                        if err is not None:
                            raise ValueError(err.recovery_hint)
                    chain_vids.add(cw.v_start)
                    chain_vids.add(cw.v_end)
                    chain_wids.add(cwid)
                    changed = True

    if actor_type == "human":
        for cwid in chain_wids:
            lv_walls[cwid].pinned_by_user = True

    old_to_new: dict[tuple[int, int], tuple[int, int]] = {}
    for vid in chain_vids:
        v = vmap[vid]
        old_coord = (v.x_mm, v.y_mm)
        v.x_mm += move_x
        v.y_mm += move_y
        old_to_new[old_coord] = (v.x_mm, v.y_mm)

    # Recompute lengths on all walls connected to moved vertices
    for cw in lv_walls.values():
        if cw.v_start in chain_vids or cw.v_end in chain_vids:
            cvs, cve = vmap.get(cw.v_start), vmap.get(cw.v_end)
            if cvs and cve:
                cw.length_mm = round(math.hypot(cve.x_mm - cvs.x_mm, cve.y_mm - cvs.y_mm))

    # Update EVERY SpaceVolume on this level sharing any moved coordinate
    lv_spaces = [sp for sp in candidate_bim.spaces.values() if sp.level_id == target_lv]
    for sp in lv_spaces:
        touched = False
        new_poly: list[tuple[int, int]] = []
        for pt in sp.polygon_mm:
            if pt in old_to_new:
                new_poly.append(old_to_new[pt])
                touched = True
            else:
                new_poly.append(pt)
        if not touched:
            continue
        if actor_type == "agent":
            err = enforce_lock_guard(sp.lock, sp.space_id, "geometry", actor_type="agent")
            if err is not None:
                raise ValueError(err.recovery_hint)
        poly = Polygon(new_poly)
        if not poly.is_valid or not poly.is_simple or poly.area < 1_000_000:
            raise ValueError(f"Wall drag would invalidate or collapse room '{sp.label}'")
        xs = [p[0] for p in new_poly]
        ys = [p[1] for p in new_poly]
        if (max(xs) - min(xs)) < min_room_width_mm or (max(ys) - min(ys)) < min_room_width_mm:
            raise ValueError(f"Wall drag shrinks room '{sp.label}' below {min_room_width_mm}mm minimum width")
        sp.polygon_mm = new_poly
        sp.area_sqm = round(poly.area / 1_000_000.0, 2)
        sp.min_inscribed_width_mm = _compute_min_inscribed_width(poly)
        if actor_type == "human":
            sp.pinned_by_user = True

    # Validate zero pairwise overlap across all spaces on this level
    polys = [Polygon(sp.polygon_mm) for sp in lv_spaces]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            if polys[i].intersection(polys[j]).area > 500.0:
                raise ValueError(
                    f"Wall drag causes overlap between {lv_spaces[i].label} and {lv_spaces[j].label}"
                )

    # Clamp opening u_pos safely on resized adjacent walls (preserving opening_id — zero TNP drift)
    for op in candidate_bim.openings.values():
        w = lv_walls.get(op.wall_id)
        if w is None or (w.v_start not in chain_vids and w.v_end not in chain_vids):
            continue
        ws, we = vmap[w.v_start], vmap[w.v_end]
        length = math.hypot(we.x_mm - ws.x_mm, we.y_mm - ws.y_mm)
        if length < op.width_mm + 40:
            if not op.opening_type.endswith("door") and length >= 640:
                new_block = "W_STD_1500" if length >= 1580 else ("W_KITCHEN_1200" if length >= 1260 else "V_BATH_600")
                spec = OPENING_BLOCKS[new_block]
                op.block_id = spec.block_id
                op.width_mm = spec.width_mm
                op.height_mm = spec.height_mm
                op.sill_mm = spec.sill_mm
                op.opening_type = spec.opening_type
            elif op.opening_type.endswith("door") and op.width_mm > 750 and length >= 790:
                spec = OPENING_BLOCKS["D_BATH_750"]
                op.block_id = spec.block_id
                op.width_mm = spec.width_mm
            else:
                raise ValueError(f"Wall drag makes wall too short for opening {op.opening_id}")
        margin = (op.width_mm * 0.5 + 40.0) / length
        op.u_pos = max(margin, min(1.0 - margin, op.u_pos))

    repopulate_floor_architecture(candidate_bim, level_id=target_lv, preserve_pinned=True)
    candidate_bim.revision_id += 1
    return candidate_bim


__all__ = [
    "RevisionConflictError",
    "apply_wall_drag",
    "choose_swing_sign",
    "compile_arrangement_level",
    "curve_length_mm",
    "discretize_wall_curve",
    "enforce_lock_guard",
    "eval_curve_at_u",
    "punch_double_height_slab_voids",
    "repopulate_floor_architecture",
    "snap_1mm",
    "snap_mm",
    "verify_level_connectivity",
    "verify_multifloor_stair_connectivity",
]
