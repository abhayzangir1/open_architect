"""Tier-1 Geometric Clearance, Door Swing (swing_sign), Furniture, Stair & Column Raycaster (<35ms)."""
from __future__ import annotations

import math
import time

from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.schema import RealizedBIM, ToolRecoveryError
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box

from aec_verifiers.common import VerifierReport, get_wall_endpoints, make_recovery_error


def verify_clearance_raycast(bim: RealizedBIM) -> VerifierReport:
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    wall_lines: dict[str, tuple[str, LineString]] = {}
    for wid, w in bim.walls.items():
        va, vb = get_wall_endpoints(bim, w)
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
        wall_lines[wid] = (w.level_id, LineString(pts))

    # Build rotated furniture bounding polygons per level
    furn_polys: dict[str, tuple[str, Polygon]] = {}
    for fid, f in bim.furniture.items():
        hw, hd = max(50.0, f.width_mm * 0.5), max(50.0, f.depth_mm * 0.5)
        bpoly = box(f.x_mm - hw, f.y_mm - hd, f.x_mm + hw, f.y_mm + hd)
        if abs(f.rotation_deg) > 1e-3:
            bpoly = affinity.rotate(bpoly, f.rotation_deg, origin=(f.x_mm, f.y_mm))
        furn_polys[fid] = (f.level_id, bpoly)

    # Stair core footprints per floor level
    core_polys: dict[str, tuple[set[int], Polygon]] = {}
    for cid, c in bim.cores.items():
        core_polys[cid] = (
            set(c.floors or [0]),
            box(
                c.x_mm - c.width_mm * 0.5,
                c.y_mm - c.length_mm * 0.5,
                c.x_mm + c.width_mm * 0.5,
                c.y_mm + c.length_mm * 0.5,
            ),
        )

    lv_index = {lv.level_id: lv.floor_index for lv in bim.levels.values()}

    swing_checked = 0
    door_zones: dict[str, tuple[str, tuple[float, float], float, Polygon | None]] = {}
    for oid, op in bim.openings.items():
        if "door" not in op.opening_type:
            continue
        w = bim.walls.get(op.wall_id)
        if not w or op.wall_id not in wall_lines:
            continue
        va, vb = get_wall_endpoints(bim, w)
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
        center, tan, _norm = eval_curve_at_u(pts, op.u_pos)

        if op.opening_type == "sliding_door":
            door_zones[oid] = (w.level_id, (center[0], center[1]), float(op.width_mm), None)
            continue

        hinge = (
            center[0] - tan[0] * (op.width_mm * 0.5),
            center[1] - tan[1] * (op.width_mm * 0.5),
        )
        base_ang = math.atan2(tan[1], tan[0])
        sign = 1.0 if op.swing_sign >= 0 else -1.0
        sector_pts = [hinge]
        r = float(op.width_mm) * 0.90
        for k in range(9):
            ang = base_ang + sign * (math.pi * 0.5) * (k / 8.0)
            sector_pts.append((hinge[0] + r * math.cos(ang), hinge[1] + r * math.sin(ang)))
        swing_poly = Polygon(sector_pts)
        swing_checked += 1
        door_zones[oid] = (w.level_id, (center[0], center[1]), float(op.width_mm), swing_poly)

        # 1. Door swing vs other walls
        for owid, (olv, oline) in wall_lines.items():
            if owid == w.wall_id or olv != w.level_id:
                continue
            if swing_poly.buffer(-40.0).intersects(oline):
                errors.append(
                    make_recovery_error(
                        "DOOR_SWING_WALL_CLASH",
                        blocking=False,
                        element_id=oid,
                        conflict_ids=[oid, owid],
                        recovery_hint=f"Door '{oid}' swing arc touches adjacent wall '{owid}'.",
                    )
                )

        # 2. Door swing vs furniture (BLOCKING ergonomic defect, tightened 1500 mm2 tolerance)
        for fid, (flv, fpoly) in furn_polys.items():
            if flv != w.level_id:
                continue
            if swing_poly.buffer(-20.0).intersects(fpoly):
                inter = swing_poly.intersection(fpoly)
                if inter.area > 1500.0:
                    errors.append(
                        make_recovery_error(
                            "DOOR_SWING_FURNITURE_CLASH",
                            blocking=True,
                            element_id=fid,
                            conflict_ids=[oid, fid],
                            overlap_mm=round(math.sqrt(inter.area)),
                            recovery_hint=f"Relocate furniture '{fid}' clear of door '{oid}' 90-degree swing arc.",
                        )
                    )

        # 3. Door swing vs stair core (BLOCKING egress defect)
        dlv_idx = lv_index.get(w.level_id, 0)
        for cid, (cfloors, cpoly) in core_polys.items():
            if dlv_idx not in cfloors:
                continue
            if swing_poly.buffer(-20.0).intersects(cpoly):
                inter = swing_poly.intersection(cpoly)
                if inter.area > 1500.0:
                    errors.append(
                        make_recovery_error(
                            "DOOR_STAIR_CLASH",
                            blocking=True,
                            element_id=oid,
                            conflict_ids=[oid, cid],
                            overlap_mm=round(math.sqrt(inter.area)),
                            recovery_hint=f"Door '{oid}' swing collides with stair core '{cid}'; flip swing_sign or shift doorway.",
                        )
                    )

    # 4. Furniture vs Furniture overlap check (BLOCKING, tightened 1500 mm2 tolerance)
    fids = list(furn_polys.keys())
    for i in range(len(fids)):
        la, pa = furn_polys[fids[i]]
        for j in range(i + 1, len(fids)):
            lb, pb = furn_polys[fids[j]]
            if la != lb:
                continue
            if pa.intersects(pb):
                inter = pa.intersection(pb)
                if inter.area > 1500.0:
                    errors.append(
                        make_recovery_error(
                            "FURNITURE_OVERLAP",
                            blocking=True,
                            element_id=fids[i],
                            conflict_ids=[fids[i], fids[j]],
                            overlap_mm=round(math.sqrt(inter.area)),
                            recovery_hint=f"Furniture '{fids[i]}' overlaps '{fids[j]}'; separate by >= 100mm.",
                        )
                    )

    # 5. Stair Core vs Furniture overlap check (BLOCKING, tightened 1500 mm2 tolerance)
    for cid, (cfloors, cpoly) in core_polys.items():
        for fid, (flv, fpoly) in furn_polys.items():
            fidx = lv_index.get(flv, 0)
            if fidx not in cfloors:
                continue
            if cpoly.intersects(fpoly):
                inter = cpoly.intersection(fpoly)
                if inter.area > 1500.0:
                    errors.append(
                        make_recovery_error(
                            "STAIR_FURNITURE_CLASH",
                            blocking=True,
                            element_id=fid,
                            conflict_ids=[cid, fid],
                            overlap_mm=round(math.sqrt(inter.area)),
                            recovery_hint=f"Stair core '{cid}' collides with '{fid}'; relocate fixture or stairwell.",
                        )
                    )

    # 6. Structural Column vs Door Opening & Egress Path checks (BLOCKING)
    corridor_polys = [
        (sp.space_id, sp.level_id, Polygon(sp.polygon_mm))
        for sp in bim.spaces.values()
        if sp.room_type in {"corridor", "foyer"} and len(sp.polygon_mm) >= 3
    ]
    for col_id, col in bim.columns.items():
        cfloors = set(col.floors or [0])
        cbox = box(
            col.x_mm - col.width_mm * 0.5,
            col.y_mm - col.depth_mm * 0.5,
            col.x_mm + col.width_mm * 0.5,
            col.y_mm + col.depth_mm * 0.5,
        )
        for oid, (olv, (dx, dy), dw, sw_poly) in door_zones.items():
            if lv_index.get(olv, 0) not in cfloors:
                continue
            hit_doorway = cbox.distance(box(dx - 200, dy - 200, dx + 200, dy + 200)) < 120.0
            hit_swing = bool(
                sw_poly is not None
                and sw_poly.buffer(-20.0).intersects(cbox)
                and sw_poly.intersection(cbox).area > 1500.0
            )
            if hit_doorway or hit_swing:
                errors.append(
                    make_recovery_error(
                        "COLUMN_DOOR_CLASH",
                        blocking=True,
                        element_id=col_id,
                        conflict_ids=[col_id, oid],
                        recovery_hint=f"Structural column '{col_id}' obstructs door opening '{oid}' (width {dw:.0f}mm).",
                    )
                )

        # Column intruding inside stair flight core
        for cid, (sfloors, cpoly) in core_polys.items():
            if not (cfloors & sfloors):
                continue
            inner = cpoly.buffer(-120.0)
            if not inner.is_empty and inner.intersects(cbox) and inner.intersection(cbox).area > 4000.0:
                errors.append(
                    make_recovery_error(
                        "COLUMN_EGRESS_CLASH",
                        blocking=True,
                        element_id=col_id,
                        conflict_ids=[col_id, cid],
                        recovery_hint=f"Column '{col_id}' intrudes inside stair core '{cid}' egress path.",
                    )
                )

        # Column obstructing interior of narrow corridor egress
        cpt = Point(col.x_mm, col.y_mm)
        for sp_id, sp_lv, sp_poly in corridor_polys:
            if lv_index.get(sp_lv, 0) not in cfloors:
                continue
            if sp_poly.buffer(-150.0).contains(cpt):
                min_side_pass = sp_poly.exterior.distance(cpt) - max(col.width_mm, col.depth_mm) * 0.5
                if min_side_pass < 900.0:
                    errors.append(
                        make_recovery_error(
                            "COLUMN_EGRESS_CLASH",
                            blocking=True,
                            element_id=col_id,
                            conflict_ids=[col_id, sp_id],
                            measured_value=round(max(0.0, min_side_pass), 1),
                            required_value=900.0,
                            recovery_hint=f"Column '{col_id}' narrows corridor '{sp_id}' egress clearance to {min_side_pass:.0f}mm < 900mm.",
                        )
                    )

    # 7. Check bathroom minimum inscribed circulation clearance
    for sid, sp in bim.spaces.items():
        if sp.room_type == "bathroom" and sp.min_inscribed_width_mm and sp.min_inscribed_width_mm < 1100:
            errors.append(
                make_recovery_error(
                    "FIXTURE_CLEARANCE_TIGHT",
                    blocking=False,
                    element_id=sid,
                    measured_value=float(sp.min_inscribed_width_mm),
                    required_value=1100.0,
                    recovery_hint=f"Bathroom '{sid}' clear width {sp.min_inscribed_width_mm}mm < 1100mm.",
                )
            )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="clearance_raycast",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        warning_count=len(errors) - blocking,
        metrics={
            "doors_checked": swing_checked,
            "walls_indexed": len(wall_lines),
            "furniture_checked": len(furn_polys),
            "stair_cores_checked": len(core_polys),
        },
        errors=errors,
    )
