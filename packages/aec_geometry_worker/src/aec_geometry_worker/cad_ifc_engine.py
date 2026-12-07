"""Out-of-process OCCT (build123d) + CGAL-stripped IfcOpenShell 0.9.0 / ifctester / ifcfm engine."""
from __future__ import annotations

import contextlib
import math
import uuid
from pathlib import Path
from typing import Any

import build123d as bd
import ifcopenshell
import ifcopenshell.api
import ifcopenshell.geom
from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.schema import DCELVertex, RealizedBIM, WallSegment
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union


def _wall_verts(bim: RealizedBIM, w: WallSegment) -> tuple[DCELVertex | None, DCELVertex | None]:
    vmap = bim.vertices.get(w.level_id, {})
    return vmap.get(w.v_start), vmap.get(w.v_end)


def assert_occt_only_ifcopenshell() -> None:
    if not ifcopenshell.geom.has_geometry_library("opencascade"):
        raise RuntimeError("IfcOpenShell OCCT geometry library is required")
    if ifcopenshell.geom.has_geometry_library("cgal"):
        raise RuntimeError("Forbidden CGAL geometry library detected in IfcOpenShell")


def _new_guid() -> str:
    return ifcopenshell.guid.compress(uuid.uuid4().hex)


def _stair_box_primitives_m(
    core: Any,
    fl_h_m: float,
) -> list[tuple[float, float, float, float, float, float]]:
    """Return local-centered (cx_m, cy_m, z_bot_m, sx_m, sy_m, sz_m) step & landing boxes by stair_kind."""
    w_m = max(1.0, core.width_mm * 0.001)
    l_m = max(1.2, core.length_mm * 0.001)
    n_total = max(8, min(24, int(core.num_risers)))
    sh = fl_h_m / n_total
    boxes: list[tuple[float, float, float, float, float, float]] = []
    sk = getattr(core, "stair_kind", "dog_legged")

    if sk == "straight":
        if w_m > l_m:
            run_l = w_m * 0.90
            td = run_l / n_total
            fw = l_m * 0.88
            for st in range(n_total):
                sx = -run_l * 0.5 + (st + 0.5) * td
                boxes.append((sx, 0.0, st * sh, td * 1.05, fw, sh))
        else:
            run_l = l_m * 0.90
            td = run_l / n_total
            fw = w_m * 0.88
            for st in range(n_total):
                sy = -run_l * 0.5 + (st + 0.5) * td
                boxes.append((0.0, sy, st * sh, fw, td * 1.05, sh))
        return boxes

    if sk in ("l_shaped", "quarter_turn"):
        n1 = n_total // 2
        n2 = n_total - n1
        fw = min(w_m * 0.45, l_m * 0.45, 1.05)
        land_x = -w_m * 0.5 + fw * 0.5 + 0.04
        land_y = l_m * 0.5 - fw * 0.5 - 0.04
        z_mid = n1 * sh
        run1_l = max(0.8, l_m - fw - 0.08)
        td1 = run1_l / max(1, n1)
        for st in range(n1):
            sy = (-l_m * 0.5 + 0.04) + (st + 0.5) * td1
            boxes.append((land_x, sy, st * sh, fw, td1 * 1.04, sh))
        boxes.append((land_x, land_y, max(0.0, z_mid - 0.14), fw, fw, 0.14))
        run2_l = max(0.8, w_m - fw - 0.08)
        td2 = run2_l / max(1, n2)
        for st in range(n2):
            sx = (land_x + fw * 0.5) + (st + 0.5) * td2
            boxes.append((sx, land_y, z_mid + st * sh, td2 * 1.04, fw, sh))
        return boxes

    # dog_legged / bifurcated / scissor_interlocked
    n1 = n_total // 2
    n2 = n_total - n1
    gap = 0.10
    z_mid = n1 * sh
    if w_m > l_m * 1.15:
        # Horizontal X-run orientation
        fw = max(0.45, (l_m - gap - 0.08) * 0.5)
        land_d = max(0.75, min(1.05, w_m * 0.34))
        run_l = max(0.8, w_m - land_d - 0.08)
        x_start = -w_m * 0.5 + 0.04
        x_land = w_m * 0.5 - land_d * 0.5 - 0.02
        y_bot = -(fw * 0.5 + gap * 0.5)
        y_top = fw * 0.5 + gap * 0.5
        td1 = run_l / max(1, n1)
        for st in range(n1):
            sx = x_start + (st + 0.5) * td1
            boxes.append((sx, y_bot, st * sh, td1 * 1.05, fw, sh))
        boxes.append((x_land, 0.0, max(0.0, z_mid - 0.14), land_d, l_m * 0.96, 0.14))
        td2 = run_l / max(1, n2)
        for st in range(n2):
            sx = (x_start + run_l) - (st + 0.5) * td2
            boxes.append((sx, y_top, z_mid + st * sh, td2 * 1.05, fw, sh))
    else:
        fw = max(0.45, (w_m - gap - 0.08) * 0.5)
        land_d = max(0.75, min(1.05, l_m * 0.34))
        run_l = max(0.8, l_m - land_d - 0.08)
        y_start = -l_m * 0.5 + 0.04
        y_land = l_m * 0.5 - land_d * 0.5 - 0.02
        x_left = -(fw * 0.5 + gap * 0.5)
        x_right = fw * 0.5 + gap * 0.5
        td1 = run_l / max(1, n1)
        for st in range(n1):
            sy = y_start + (st + 0.5) * td1
            boxes.append((x_left, sy, st * sh, fw, td1 * 1.05, sh))
        boxes.append((0.0, y_land, max(0.0, z_mid - 0.14), w_m * 0.96, land_d, 0.14))
        td2 = run_l / max(1, n2)
        for st in range(n2):
            sy = (y_start + run_l) - (st + 0.5) * td2
            boxes.append((x_right, sy, z_mid + st * sh, fw, td2 * 1.05, sh))
    return boxes


def _matrix_from_xy_yaw(x_m: float, y_m: float, z_m: float, yaw_rad: float = 0.0) -> list[list[float]]:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    return [
        [c, -s, 0.0, float(x_m)],
        [s, c, 0.0, float(y_m)],
        [0.0, 0.0, 1.0, float(z_m)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def build_ifc4x3_from_bim(
    bim: RealizedBIM,
    out_ifc_path: Path,
    *,
    project_id: str = "aec_project",
    site_name: str = "Site",
) -> Path:
    """Compile RealizedBIM into an IFC4X3 STEP file with true void/fill openings, slabs, columns, beams, stairs, roofs, spaces & MEP."""
    assert_occt_only_ifcopenshell()
    out_ifc_path.parent.mkdir(parents=True, exist_ok=True)
    f = ifcopenshell.file(schema="IFC4X3")

    proj = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcProject", name=project_id)
    ifcopenshell.api.run("unit.assign_unit", f, length={"is_metric": True, "raw": "MILLIMETRES"})
    ctx = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    body = ifcopenshell.api.run(
        "context.add_context",
        f,
        context_type="Model",
        context_identifier="Body",
        target_view="MODEL_VIEW",
        parent=ctx,
    )

    site = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSite", name=site_name)
    bldg = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuilding", name="MainBuilding")
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=proj, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=site, products=[bldg])

    levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    storey_map: dict[str, Any] = {}
    storey_by_idx: dict[int, Any] = {}
    for lv in levels_sorted:
        st = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name=lv.level_id)
        st.Elevation = float(lv.z_base_mm)
        ifcopenshell.api.run("aggregate.assign_object", f, relating_object=bldg, products=[st])
        ifcopenshell.api.run(
            "geometry.edit_object_placement",
            f,
            product=st,
            matrix=_matrix_from_xy_yaw(0.0, 0.0, lv.z_base_mm * 0.001),
        )
        storey_map[lv.level_id] = st
        storey_by_idx[lv.floor_index] = st

    default_storey = next(iter(storey_map.values()), None)
    if default_storey is None:
        default_storey = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name="L0")
        ifcopenshell.api.run("aggregate.assign_object", f, relating_object=bldg, products=[default_storey])
        storey_map["L0"] = default_storey
        storey_by_idx[0] = default_storey

    # 1. Spaces (IfcSpace)
    for sp in bim.spaces.values():
        st = storey_map.get(sp.level_id, default_storey)
        ifc_sp = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSpace", name=sp.label)
        ifc_sp.LongName = sp.semantic_slug or sp.space_id
        ifcopenshell.api.run("aggregate.assign_object", f, relating_object=st, products=[ifc_sp])
        if len(sp.polygon_mm) >= 3:
            rep = ifcopenshell.api.run(
                "geometry.add_slab_representation",
                f,
                context=body,
                polyline=[(float(x) * 0.001, float(y) * 0.001) for x, y in sp.polygon_mm],
                depth=float(max(100, sp.z_max_mm - sp.z_min_mm)) * 0.001,
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_sp, representation=rep)
            ifcopenshell.api.run(
                "geometry.edit_object_placement",
                f,
                product=ifc_sp,
                matrix=_matrix_from_xy_yaw(0.0, 0.0, sp.z_min_mm * 0.001),
            )

    # 2. Slabs (IfcSlab) with stairwell / OTS SlabVoid cutouts via IfcOpeningElement
    for lv in levels_sorted:
        st = storey_map.get(lv.level_id, default_storey)
        lv_polys = [
            Polygon(sp.polygon_mm).buffer(0)
            for sp in bim.spaces.values()
            if sp.level_id == lv.level_id and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
        ]
        if not lv_polys:
            continue
        union_poly = unary_union(lv_polys).buffer(150.0)
        voids = [
            v
            for v in bim.slab_voids.values()
            if v.level_id == lv.level_id and len(v.polygon_mm) >= 3
        ]
        geoms = list(union_poly.geoms) if hasattr(union_poly, "geoms") else [union_poly]
        slab_t_m = max(0.10, lv.slab_thickness_mm * 0.001)
        z_slab_bot_m = lv.z_base_mm * 0.001 - slab_t_m
        for g_idx, g in enumerate(geoms):
            if not isinstance(g, Polygon) or g.is_empty:
                continue
            ext_m = [(float(x) * 0.001, float(y) * 0.001) for x, y in list(g.exterior.coords)[:-1]]
            if len(ext_m) < 3:
                continue
            ifc_slab = ifcopenshell.api.run(
                "root.create_entity",
                f,
                ifc_class="IfcSlab",
                name=f"Slab_{lv.level_id}_{g_idx + 1}",
                predefined_type="FLOOR",
            )
            ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[ifc_slab])
            rep_s = ifcopenshell.api.run(
                "geometry.add_slab_representation",
                f,
                context=body,
                polyline=ext_m,
                depth=slab_t_m,
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_slab, representation=rep_s)
            ifcopenshell.api.run(
                "geometry.edit_object_placement",
                f,
                product=ifc_slab,
                matrix=_matrix_from_xy_yaw(0.0, 0.0, z_slab_bot_m),
            )
            for v in voids:
                vp = Polygon(v.polygon_mm)
                if not vp.intersects(g):
                    continue
                ifc_sv = ifcopenshell.api.run(
                    "root.create_entity", f, ifc_class="IfcOpeningElement", name=f"Void_{v.void_id}"
                )
                rep_sv = ifcopenshell.api.run(
                    "geometry.add_slab_representation",
                    f,
                    context=body,
                    polyline=[(float(x) * 0.001, float(y) * 0.001) for x, y in v.polygon_mm],
                    depth=slab_t_m + 0.08,
                )
                ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_sv, representation=rep_sv)
                ifcopenshell.api.run(
                    "geometry.edit_object_placement",
                    f,
                    product=ifc_sv,
                    matrix=_matrix_from_xy_yaw(0.0, 0.0, z_slab_bot_m - 0.04),
                )
                ifcopenshell.api.run("feature.add_feature", f, feature=ifc_sv, element=ifc_slab)

    # 3. Walls (IfcWall) — straight + curved walls, centered on DCEL axis
    ifc_walls: dict[str, tuple[Any, list[tuple[int, int]], WallSegment]] = {}
    for wid, w in bim.walls.items():
        if w.wall_type == "open_bay":
            continue
        va, vb = _wall_verts(bim, w)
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
        st = storey_map.get(w.level_id, default_storey)
        ifc_w = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcWall", name=w.semantic_slug or wid)
        ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[ifc_w])

        height_m = float(max(300, w.z_max_mm - w.z_min_mm)) * 0.001
        thick_m = float(max(50, w.thickness_mm)) * 0.001
        z_m = w.z_min_mm * 0.001

        if w.kind == "line" or len(pts) <= 2:
            dx_mm = float(vb.x_mm - va.x_mm)
            dy_mm = float(vb.y_mm - va.y_mm)
            length_m = max(0.10, math.hypot(dx_mm, dy_mm) * 0.001)
            ang = math.atan2(dy_mm, dx_mm)
            nx, ny = -math.sin(ang), math.cos(ang)
            rep = ifcopenshell.api.run(
                "geometry.add_wall_representation",
                f,
                context=body,
                length=length_m,
                height=height_m,
                thickness=thick_m,
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_w, representation=rep)
            # Center wall thickness symmetrically along DCEL axis
            px_m = va.x_mm * 0.001 - nx * (thick_m * 0.5)
            py_m = va.y_mm * 0.001 - ny * (thick_m * 0.5)
            ifcopenshell.api.run(
                "geometry.edit_object_placement",
                f,
                product=ifc_w,
                matrix=_matrix_from_xy_yaw(px_m, py_m, z_m, ang),
            )
        else:
            # Curved wall (circular_arc / cubic_spline): swept polygon footprint
            line_m = LineString([(px * 0.001, py * 0.001) for px, py in pts])
            buf = line_m.buffer(thick_m * 0.5, cap_style=2, join_style=2)
            if buf.is_empty:
                continue
            if buf.geom_type == "MultiPolygon":
                buf = max(buf.geoms, key=lambda g: g.area)
            ext_pts = [(float(x), float(y)) for x, y in list(buf.exterior.coords)[:-1]]
            rep = ifcopenshell.api.run(
                "geometry.add_slab_representation",
                f,
                context=body,
                polyline=ext_pts,
                depth=height_m,
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_w, representation=rep)
            ifcopenshell.api.run(
                "geometry.edit_object_placement",
                f,
                product=ifc_w,
                matrix=_matrix_from_xy_yaw(0.0, 0.0, z_m),
            )

        ifc_walls[wid] = (ifc_w, pts, w)

    # 4. Hosted Openings: IfcOpeningElement (IfcRelVoidsElement) + IfcDoor/IfcWindow (IfcRelFillsElement)
    for op in bim.openings.values():
        wall_entry = ifc_walls.get(op.wall_id)
        if not wall_entry:
            continue
        ifc_w, pts, w = wall_entry
        st = storey_map.get(w.level_id, default_storey)

        center_mm, tan, _ = eval_curve_at_u(pts, op.u_pos)
        cx_m, cy_m = center_mm[0] * 0.001, center_mm[1] * 0.001
        ang = math.atan2(tan[1], tan[0])
        ow_m = max(0.35, op.width_mm * 0.001)
        oh_m = max(0.35, op.height_mm * 0.001)
        thick_m = max(0.08, w.thickness_mm * 0.001)
        osill_m = (w.z_min_mm + op.sill_mm) * 0.001

        # Opening void cutting cleanly through wall thickness
        ifc_open = ifcopenshell.api.run(
            "root.create_entity", f, ifc_class="IfcOpeningElement", name=f"Open_{op.opening_id}"
        )
        void_d = thick_m + 0.12
        open_rep = ifcopenshell.api.run(
            "geometry.add_slab_representation",
            f,
            context=body,
            polyline=[
                (-ow_m * 0.5, -void_d * 0.5),
                (ow_m * 0.5, -void_d * 0.5),
                (ow_m * 0.5, void_d * 0.5),
                (-ow_m * 0.5, void_d * 0.5),
            ],
            depth=oh_m,
        )
        ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_open, representation=open_rep)
        ifcopenshell.api.run(
            "geometry.edit_object_placement",
            f,
            product=ifc_open,
            matrix=_matrix_from_xy_yaw(cx_m, cy_m, osill_m, ang),
        )
        ifcopenshell.api.run("feature.add_feature", f, feature=ifc_open, element=ifc_w)

        cls = "IfcDoor" if "door" in op.opening_type else "IfcWindow"
        prod = ifcopenshell.api.run(
            "root.create_entity", f, ifc_class=cls, name=op.semantic_slug or op.opening_id
        )
        ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[prod])
        leaf_d = 0.048 if cls == "IfcDoor" else 0.032
        prod_rep = ifcopenshell.api.run(
            "geometry.add_slab_representation",
            f,
            context=body,
            polyline=[
                (-ow_m * 0.48, -leaf_d * 0.5),
                (ow_m * 0.48, -leaf_d * 0.5),
                (ow_m * 0.48, leaf_d * 0.5),
                (-ow_m * 0.48, leaf_d * 0.5),
            ],
            depth=max(0.25, oh_m - 0.03),
        )
        ifcopenshell.api.run("geometry.assign_representation", f, product=prod, representation=prod_rep)
        ifcopenshell.api.run(
            "geometry.edit_object_placement",
            f,
            product=prod,
            matrix=_matrix_from_xy_yaw(cx_m, cy_m, osill_m, ang),
        )
        ifcopenshell.api.run("feature.add_filling", f, opening=ifc_open, element=prod)

    # 5. Columns (IfcColumn)
    for col in bim.columns.values():
        f0 = col.floors[0] if col.floors else 0
        st = storey_by_idx.get(f0, default_storey)
        ifc_col = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcColumn", name=col.col_id)
        ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[ifc_col])
        cw_m = float(col.width_mm) * 0.001
        cd_m = float(col.depth_mm) * 0.001
        ch_m = float(max(500, col.z_max_mm - col.z_min_mm)) * 0.001
        rep_c = ifcopenshell.api.run(
            "geometry.add_slab_representation",
            f,
            context=body,
            polyline=[
                (-cw_m * 0.5, -cd_m * 0.5),
                (cw_m * 0.5, -cd_m * 0.5),
                (cw_m * 0.5, cd_m * 0.5),
                (-cw_m * 0.5, cd_m * 0.5),
            ],
            depth=ch_m,
        )
        ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_col, representation=rep_c)
        ifcopenshell.api.run(
            "geometry.edit_object_placement",
            f,
            product=ifc_col,
            matrix=_matrix_from_xy_yaw(col.x_mm * 0.001, col.y_mm * 0.001, col.z_min_mm * 0.001),
        )

    # 6. Structural Beams (IfcBeam) from EngineeringPackage
    if bim.engineering_package is not None:
        for bm in bim.engineering_package.beams:
            st = storey_by_idx.get(bm.floor_index, default_storey)
            lv = next((x for x in levels_sorted if x.floor_index == bm.floor_index), None)
            z_top_m = (lv.z_top_mm * 0.001) if lv else 3.15
            bd_m = max(0.20, bm.depth_mm * 0.001)
            bw_m = max(0.15, bm.width_mm * 0.001)
            dx_m = (bm.x2_mm - bm.x1_mm) * 0.001
            dy_m = (bm.y2_mm - bm.y1_mm) * 0.001
            span_m = math.hypot(dx_m, dy_m)
            if span_m < 0.25:
                continue
            ang = math.atan2(dy_m, dx_m)
            ifc_bm = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBeam", name=bm.beam_id)
            ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[ifc_bm])
            rep_b = ifcopenshell.api.run(
                "geometry.add_slab_representation",
                f,
                context=body,
                polyline=[
                    (-span_m * 0.5, -bw_m * 0.5),
                    (span_m * 0.5, -bw_m * 0.5),
                    (span_m * 0.5, bw_m * 0.5),
                    (-span_m * 0.5, bw_m * 0.5),
                ],
                depth=bd_m,
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_bm, representation=rep_b)
            ifcopenshell.api.run(
                "geometry.edit_object_placement",
                f,
                product=ifc_bm,
                matrix=_matrix_from_xy_yaw(
                    (bm.x1_mm + bm.x2_mm) * 0.0005,
                    (bm.y1_mm + bm.y2_mm) * 0.0005,
                    z_top_m - bd_m,
                    ang,
                ),
            )

    # 7. Staircase Flights (IfcStairFlight) — branches cleanly by core.stair_kind
    for core in bim.cores.values():
        if len(levels_sorted) < 2:
            continue
        cx_m, cy_m = core.x_mm * 0.001, core.y_mm * 0.001
        for fl_i in range(len(levels_sorted) - 1):
            lv = levels_sorted[fl_i]
            nxt = levels_sorted[fl_i + 1]
            st = storey_map.get(lv.level_id, default_storey)
            fl_h_m = max(2.2, (nxt.z_base_mm - lv.z_base_mm) * 0.001)
            z0_m = lv.z_base_mm * 0.001
            ifc_sf = ifcopenshell.api.run(
                "root.create_entity", f, ifc_class="IfcStairFlight", name=f"{core.core_id}_F{fl_i}"
            )
            ifc_sf.ObjectType = str(core.stair_kind)
            ifc_sf.NumberOfRisers = int(core.num_risers)
            ifc_sf.NumberOfTreads = max(1, int(core.num_risers) - 1)
            ifc_sf.RiserHeight = float(core.riser_mm)
            ifc_sf.TreadLength = float(core.tread_mm)
            ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[ifc_sf])

            verts_m: list[list[float]] = []
            faces_idx: list[list[int]] = []
            for bx, by, bz, sx_m, sy_m, sz_m in _stair_box_primitives_m(core, fl_h_m):
                hx, hy = sx_m * 0.5, sy_m * 0.5
                x0, x1 = bx - hx, bx + hx
                y0, y1 = by - hy, by + hy
                z_lo, z_hi = bz, bz + sz_m
                bi = len(verts_m)
                verts_m.extend([
                    [x0, y0, z_lo], [x1, y0, z_lo], [x1, y1, z_lo], [x0, y1, z_lo],
                    [x0, y0, z_hi], [x1, y0, z_hi], [x1, y1, z_hi], [x0, y1, z_hi],
                ])
                faces_idx.extend([
                    [bi + 0, bi + 3, bi + 2, bi + 1],
                    [bi + 4, bi + 5, bi + 6, bi + 7],
                    [bi + 0, bi + 1, bi + 5, bi + 4],
                    [bi + 1, bi + 2, bi + 6, bi + 5],
                    [bi + 2, bi + 3, bi + 7, bi + 6],
                    [bi + 3, bi + 0, bi + 4, bi + 7],
                ])
            rep_st = ifcopenshell.api.run(
                "geometry.add_mesh_representation",
                f,
                context=body,
                vertices=[verts_m],
                faces=[faces_idx],
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_sf, representation=rep_st)
            ifcopenshell.api.run(
                "geometry.edit_object_placement",
                f,
                product=ifc_sf,
                matrix=_matrix_from_xy_yaw(cx_m, cy_m, z0_m),
            )

    # 8. Roof (IfcRoof) — true straight-skeleton sloped faces when available
    top_storey = storey_map.get(levels_sorted[-1].level_id, default_storey) if levels_sorted else default_storey
    if bim.roof_assembly is not None and bim.roof_assembly.faces:
        ifc_rf = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcRoof", name="RoofAssembly")
        ifcopenshell.api.run("spatial.assign_container", f, relating_structure=top_storey, products=[ifc_rf])
        r_verts: list[list[float]] = []
        r_faces: list[list[int]] = []
        for rf_face in bim.roof_assembly.faces:
            pts = rf_face.vertices_mm
            if len(pts) < 3:
                continue
            bi = len(r_verts)
            n = len(pts)
            for vx, vy, vz in pts:
                r_verts.append([vx * 0.001, vy * 0.001, vz * 0.001])
            for vx, vy, vz in pts:
                r_verts.append([vx * 0.001, vy * 0.001, vz * 0.001 - 0.12])
            r_faces.append(list(range(bi, bi + n)))
            r_faces.append(list(reversed(range(bi + n, bi + 2 * n))))
            for k in range(n):
                kn = (k + 1) % n
                r_faces.append([bi + k, bi + n + k, bi + n + kn, bi + kn])
        if r_verts and r_faces:
            rep_r = ifcopenshell.api.run(
                "geometry.add_mesh_representation",
                f,
                context=body,
                vertices=[r_verts],
                faces=[r_faces],
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_rf, representation=rep_r)
    else:
        for rf in bim.roofs.values():
            if len(rf.footprint_mm) >= 3:
                ifc_rf = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcRoof", name=rf.roof_id)
                ifcopenshell.api.run("spatial.assign_container", f, relating_structure=top_storey, products=[ifc_rf])
                rep_r = ifcopenshell.api.run(
                    "geometry.add_slab_representation",
                    f,
                    context=body,
                    polyline=[(float(x) * 0.001, float(y) * 0.001) for x, y in rf.footprint_mm],
                    depth=0.22,
                )
                ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_rf, representation=rep_r)
                ifcopenshell.api.run(
                    "geometry.edit_object_placement",
                    f,
                    product=ifc_rf,
                    matrix=_matrix_from_xy_yaw(0.0, 0.0, rf.base_z_mm * 0.001),
                )

    # 9. MEP Flow Segments (IfcFlowSegment)
    if bim.engineering_package is not None:
        for pipe in bim.engineering_package.plumbing_pipes[:60]:
            st = storey_by_idx.get(pipe.floor_index, default_storey)
            lv = next((x for x in levels_sorted if x.floor_index == pipe.floor_index), None)
            z_p = ((lv.z_base_mm if lv else 0) + 150) * 0.001
            dx_m = (pipe.x2_mm - pipe.x1_mm) * 0.001
            dy_m = (pipe.y2_mm - pipe.y1_mm) * 0.001
            plen = math.hypot(dx_m, dy_m)
            if plen < 0.1:
                continue
            ang = math.atan2(dy_m, dx_m)
            diam_m = max(0.03, pipe.diameter_mm * 0.001)
            ifc_seg = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcFlowSegment", name=pipe.pipe_id)
            ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[ifc_seg])
            rep_p = ifcopenshell.api.run(
                "geometry.add_slab_representation",
                f,
                context=body,
                polyline=[
                    (-plen * 0.5, -diam_m * 0.5),
                    (plen * 0.5, -diam_m * 0.5),
                    (plen * 0.5, diam_m * 0.5),
                    (-plen * 0.5, diam_m * 0.5),
                ],
                depth=diam_m,
            )
            ifcopenshell.api.run("geometry.assign_representation", f, product=ifc_seg, representation=rep_p)
            ifcopenshell.api.run(
                "geometry.edit_object_placement",
                f,
                product=ifc_seg,
                matrix=_matrix_from_xy_yaw(
                    (pipe.x1_mm + pipe.x2_mm) * 0.0005,
                    (pipe.y1_mm + pipe.y2_mm) * 0.0005,
                    z_p,
                    ang,
                ),
            )

    f.write(str(out_ifc_path))
    return out_ifc_path


def export_glb_via_occt(ifc_path: Path, out_glb_path: Path) -> Path:
    """Export IFC to GLB using IfcOpenShell OCCT geometry serializer with explicit `del ser` flush."""
    assert_occt_only_ifcopenshell()
    out_glb_path.parent.mkdir(parents=True, exist_ok=True)
    ifc_file = ifcopenshell.open(str(ifc_path))
    settings = ifcopenshell.geom.settings()
    settings.set(settings.USE_WORLD_COORDS, True)
    ser = ifcopenshell.geom.serializers.glb(str(out_glb_path), settings)
    ser.setFile(ifc_file)
    ser.setUnitNameAndMagnitude("METER", 1.0)
    ser.writeHeader()
    iterator = ifcopenshell.geom.iterator(settings, ifc_file)
    if iterator.initialize():
        while True:
            shape = iterator.get()
            if shape:
                ser.write(shape)
            if not iterator.next():
                break
    ser.finalize()
    del ser  # Mandatory in IfcOpenShell 0.9 to flush GLB buffer cleanly
    return out_glb_path


def validate_ifc_against_ids(ifc_path: Path, ids_xml: str) -> dict[str, Any]:
    """Run clean-room ifctester IDS 1.0 validation."""
    from ifctester import ids

    specs = ids.from_string(ids_xml)
    ifc_file = ifcopenshell.open(str(ifc_path))
    specs.validate(ifc_file)
    results = []
    passed = True
    for sp in specs.specifications:
        ok = bool(sp.status)
        if not ok:
            passed = False
        results.append({"name": sp.name, "passed": ok, "applicable": len(sp.applicable_entities)})
    return {"passed": passed, "specifications": results}


def _extrude_polygon_solid(pts_xy: list[tuple[float, float]], z0: float, height: float) -> bd.Shape | None:
    if len(pts_xy) < 3 or height <= 1.0:
        return None
    clean: list[tuple[float, float]] = []
    for p in pts_xy:
        if not clean or math.hypot(p[0] - clean[-1][0], p[1] - clean[-1][1]) > 1.0:
            clean.append((float(p[0]), float(p[1])))
    if len(clean) >= 2 and math.hypot(clean[0][0] - clean[-1][0], clean[0][1] - clean[-1][1]) <= 1.0:
        clean.pop()
    if len(clean) < 3:
        return None
    closed = clean + [clean[0]]
    with contextlib.suppress(Exception):
        face = bd.make_face(bd.Polyline(closed))
        solid = bd.extrude(face, amount=float(height))
        if abs(z0) > 1e-3:
            solid = solid.locate(bd.Location((0.0, 0.0, float(z0))))
        return solid
    return None


def export_brep_step_via_build123d(bim: RealizedBIM, out_step_path: Path) -> Path:
    """Build full OCCT B-Rep solid assembly (punched walls, slabs w/ voids, columns, beams, stairs & roof) and export STEP."""
    out_step_path.parent.mkdir(parents=True, exist_ok=True)
    solids: list[bd.Shape] = []

    ops_by_wall: dict[str, list] = {}
    for op in bim.openings.values():
        ops_by_wall.setdefault(op.wall_id, []).append(op)

    # 1. Walls with punched opening cutouts (including discretized curved segments)
    for wid, w in bim.walls.items():
        if w.wall_type == "open_bay":
            continue
        va, vb = _wall_verts(bim, w)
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
        h = max(300.0, float(w.z_max_mm - w.z_min_mm))
        thick = max(60.0, float(w.thickness_mm))
        wall_parts: list[bd.Shape] = []
        for idx in range(len(pts) - 1):
            p0, p1 = pts[idx], pts[idx + 1]
            dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            seg_len = math.hypot(dx, dy)
            if seg_len < 30.0:
                continue
            ang_deg = math.degrees(math.atan2(dy, dx))
            seg_box = bd.Box(seg_len + thick * 0.25, thick, h).locate(
                bd.Location((p0[0] + dx * 0.5, p0[1] + dy * 0.5, w.z_min_mm + h * 0.5), (0, 0, ang_deg))
            )
            wall_parts.append(seg_box)
        if not wall_parts:
            continue

        w_ops = ops_by_wall.get(wid, [])
        cut_boxes: list[bd.Shape] = []
        for op in w_ops:
            c_mm, tan, _ = eval_curve_at_u(pts, op.u_pos)
            ang_op = math.degrees(math.atan2(tan[1], tan[0]))
            ow = max(300.0, float(op.width_mm))
            oh = max(300.0, float(op.height_mm))
            oz = float(w.z_min_mm + op.sill_mm) + oh * 0.5
            cut_boxes.append(
                bd.Box(ow, thick + 160.0, oh).locate(bd.Location((c_mm[0], c_mm[1], oz), (0, 0, ang_op)))
            )

        for wp in wall_parts:
            cur = wp
            for cb in cut_boxes:
                with contextlib.suppress(Exception):
                    diff = cur - cb
                    if diff is not None and diff.is_valid:
                        cur = diff
            solids.append(cur)

    # 2. Floor Slabs with SlabVoid cutouts
    levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    for lv in levels_sorted:
        lv_polys = [
            Polygon(sp.polygon_mm).buffer(0)
            for sp in bim.spaces.values()
            if sp.level_id == lv.level_id and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
        ]
        if not lv_polys:
            continue
        union_poly = unary_union(lv_polys).buffer(150.0)
        voids = [
            Polygon(v.polygon_mm)
            for v in bim.slab_voids.values()
            if v.level_id == lv.level_id and len(v.polygon_mm) >= 3
        ]
        if voids:
            union_poly = union_poly.difference(unary_union(voids))
        geoms = list(union_poly.geoms) if hasattr(union_poly, "geoms") else [union_poly]
        slab_t = max(100.0, float(lv.slab_thickness_mm))
        for g in geoms:
            if not isinstance(g, Polygon) or g.is_empty:
                continue
            sh = _extrude_polygon_solid(list(g.exterior.coords)[:-1], lv.z_base_mm - slab_t, slab_t)
            if sh is None:
                continue
            for ring in g.interiors:
                hole_sh = _extrude_polygon_solid(list(ring.coords)[:-1], lv.z_base_mm - slab_t - 40.0, slab_t + 80.0)
                if hole_sh is not None:
                    with contextlib.suppress(Exception):
                        sh = sh - hole_sh
            solids.append(sh)

    # 3. Structural Columns & Beams
    for col in bim.columns.values():
        ch = max(400.0, float(col.z_max_mm - col.z_min_mm))
        solids.append(
            bd.Box(max(200.0, float(col.width_mm)), max(200.0, float(col.depth_mm)), ch).locate(
                bd.Location((float(col.x_mm), float(col.y_mm), float(col.z_min_mm) + ch * 0.5))
            )
        )

    if bim.engineering_package is not None:
        for bm in bim.engineering_package.beams:
            lv = next((x for x in levels_sorted if x.floor_index == bm.floor_index), None)
            z_top = float(lv.z_top_mm if lv else 3150)
            dx, dy = float(bm.x2_mm - bm.x1_mm), float(bm.y2_mm - bm.y1_mm)
            span = math.hypot(dx, dy)
            if span < 200.0:
                continue
            ang_deg = math.degrees(math.atan2(dy, dx))
            solids.append(
                bd.Box(span, max(150.0, float(bm.width_mm)), max(200.0, float(bm.depth_mm))).locate(
                    bd.Location(
                        ((bm.x1_mm + bm.x2_mm) * 0.5, (bm.y1_mm + bm.y2_mm) * 0.5, z_top - bm.depth_mm * 0.5),
                        (0, 0, ang_deg),
                    )
                )
            )

    # 4. Staircase Flights — branches cleanly by core.stair_kind
    for core in bim.cores.values():
        if len(levels_sorted) < 2:
            continue
        for fl_i in range(len(levels_sorted) - 1):
            lv = levels_sorted[fl_i]
            nxt = levels_sorted[fl_i + 1]
            fl_h_m = max(2.2, (nxt.z_base_mm - lv.z_base_mm) * 0.001)
            for bx_m, by_m, bz_m, sx_m, sy_m, sz_m in _stair_box_primitives_m(core, fl_h_m):
                solids.append(
                    bd.Box(sx_m * 1000.0, sy_m * 1000.0, sz_m * 1000.0).locate(
                        bd.Location(
                            (
                                float(core.x_mm) + bx_m * 1000.0,
                                float(core.y_mm) + by_m * 1000.0,
                                float(lv.z_base_mm) + (bz_m + sz_m * 0.5) * 1000.0,
                            )
                        )
                    )
                )

    # 5. Roof Assembly / RoofZone Solids
    if bim.roof_assembly is not None and bim.roof_assembly.faces:
        for rf_face in bim.roof_assembly.faces:
            pts = rf_face.vertices_mm
            if len(pts) < 3:
                continue
            mean_z = sum(vz for _, _, vz in pts) / len(pts)
            sh = _extrude_polygon_solid([(vx, vy) for vx, vy, _ in pts], mean_z - 120.0, 140.0)
            if sh is not None:
                solids.append(sh)
    else:
        for rf in bim.roofs.values():
            if len(rf.footprint_mm) >= 3:
                sh = _extrude_polygon_solid(
                    [(float(x), float(y)) for x, y in rf.footprint_mm], float(rf.base_z_mm), 220.0
                )
                if sh is not None:
                    solids.append(sh)

    if not solids:
        solids.append(bd.Box(1000.0, 1000.0, 300.0))
    comp = bd.Compound(children=solids)
    bd.export_step(comp, str(out_step_path))
    return out_step_path
