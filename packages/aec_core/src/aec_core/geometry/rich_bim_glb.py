"""Fast Rich PBR Architectural GLB 2.0 Generator using Manifold3D + glb_packer."""
from __future__ import annotations

import math

import manifold3d
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from aec_core.geometry.glb_packer import GlbMeshInput, pack_meshes_to_glb
from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.blocks_registry import (
    FIXTURE_BLOCKS,
    SubBox3D,
    get_block_spec_for_item,
)
from aec_core.ir.schema import RealizedBIM, RoofFace3D, SiteSpec


def _hex_to_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = (hex_str or "").lstrip("#")
    if len(h) != 6:
        return (0.85, 0.85, 0.85, alpha)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, alpha)
    except ValueError:
        return (0.85, 0.85, 0.85, alpha)


def _manifold_to_glb_input(
    name: str,
    mf: manifold3d.Manifold,
    rgba: tuple[float, float, float, float],
    metallic: float = 0.05,
    roughness: float = 0.7,
) -> GlbMeshInput | None:
    mesh = mf.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float32)
    inds = np.asarray(mesh.tri_verts, dtype=np.uint32)
    if len(verts) == 0 or len(inds) == 0:
        return None
    verts_yup = np.column_stack([verts[:, 0], verts[:, 2], -verts[:, 1]]).astype(np.float32)
    return GlbMeshInput(
        name=name,
        vertices_m=verts_yup,
        indices=inds,
        base_color_rgba=rgba,
        metallic=metallic,
        roughness=roughness,
    )


def _extrude_box(
    cx: float,
    cy: float,
    z0: float,
    wx: float,
    wy: float,
    h: float,
    yaw_rad: float = 0.0,
) -> manifold3d.Manifold:
    b = manifold3d.Manifold.cube([max(0.015, wx), max(0.015, wy), max(0.015, h)], center=True)
    if abs(yaw_rad) > 1e-6:
        b = b.rotate([0.0, 0.0, math.degrees(yaw_rad)])
    return b.translate([cx, cy, z0 + h * 0.5])


def _extrude_poly_2d(
    outer_m: list[tuple[float, float]],
    holes_m: list[list[tuple[float, float]]],
    z0_m: float,
    thickness_m: float,
) -> manifold3d.Manifold | None:
    rings: list[list[tuple[float, float]]] = [outer_m]
    for h in holes_m:
        if len(h) >= 3:
            rings.append(list(reversed(h)))
    try:
        cs = manifold3d.CrossSection(rings)
        mf = manifold3d.Manifold.extrude(cs, thickness_m)
        return mf.translate([0.0, 0.0, z0_m])
    except Exception:  # noqa: BLE001
        return None


def _combine(mfs: list[manifold3d.Manifold]) -> manifold3d.Manifold | None:
    if not mfs:
        return None
    if len(mfs) == 1:
        return mfs[0]
    try:
        return manifold3d.Manifold.batch_boolean(mfs, manifold3d.OpType.Add)
    except Exception:  # noqa: BLE001
        comb = mfs[0]
        for m in mfs[1:]:
            comb = comb + m
        return comb


def _subbox_to_manifold(
    sb: SubBox3D,
    item_x_m: float,
    item_y_m: float,
    item_z_m: float,
    item_rot_deg: float,
) -> manifold3d.Manifold:
    w = max(0.015, sb.w_mm / 1000.0)
    d = max(0.015, sb.d_mm / 1000.0)
    h = max(0.015, sb.h_mm / 1000.0)
    if sb.shape == "cylinder":
        r = max(0.01, min(w, d) * 0.5)
        prim = manifold3d.Manifold.cylinder(h, r, r, 14)
        if abs(w - d) > 0.01:
            prim = prim.scale([w / (2.0 * r), d / (2.0 * r), 1.0])
    elif sb.shape == "cone":
        r_lo = max(0.01, min(w, d) * 0.5)
        r_hi = max(0.005, r_lo * 0.25)
        prim = manifold3d.Manifold.cylinder(h, r_lo, r_hi, 14)
    elif sb.shape == "sphere":
        prim = manifold3d.Manifold.sphere(0.5, 12).scale([w, d, h]).translate([0.0, 0.0, h * 0.5])
    else:
        prim = manifold3d.Manifold.cube([w, d, h], center=True).translate([0.0, 0.0, h * 0.5])

    rx, ry, rz = sb.rot_deg
    if abs(rx) > 1e-4 or abs(ry) > 1e-4 or abs(rz) > 1e-4:
        prim = prim.rotate([rx, ry, rz])
    prim = prim.translate([sb.x_mm / 1000.0, sb.y_mm / 1000.0, sb.z_mm / 1000.0])
    if abs(item_rot_deg) > 1e-4:
        prim = prim.rotate([0.0, 0.0, item_rot_deg])
    return prim.translate([item_x_m, item_y_m, item_z_m])


def _roof_faces_to_glb_inputs(faces: list[RoofFace3D]) -> list[GlbMeshInput]:
    """Convert RoofFace3D polygons into watertight thickened glTF Y-up meshes grouped by tag/color."""
    buckets: dict[tuple[str, str], tuple[list[list[float]], list[list[int]]]] = {}
    slab_drop_m = 0.12

    for rf in faces:
        pts = rf.vertices_mm
        if len(pts) < 3:
            continue
        key = (rf.material_tag, rf.color_hex or "#8C4A32")
        v_list, i_list = buckets.setdefault(key, ([], []))
        base_idx = len(v_list)
        n = len(pts)

        # Top face vertices in glTF Y-up meters: (x, z, -y)
        for vx, vy, vz in pts:
            v_list.append([vx / 1000.0, vz / 1000.0, -vy / 1000.0])
        # Bottom face vertices dropped by slab_drop_m
        for vx, vy, vz in pts:
            v_list.append([vx / 1000.0, vz / 1000.0 - slab_drop_m, -vy / 1000.0])

        # Fan-triangulate top & bottom faces (plus side skirts)
        for k in range(1, n - 1):
            i_list.append([base_idx, base_idx + k, base_idx + k + 1])
            i_list.append([base_idx + n, base_idx + n + k + 1, base_idx + n + k])
        for k in range(n):
            kn = (k + 1) % n
            t0, t1 = base_idx + k, base_idx + kn
            b0, b1 = base_idx + n + k, base_idx + n + kn
            i_list.append([t0, b0, b1])
            i_list.append([t0, b1, t1])

    out: list[GlbMeshInput] = []
    for idx, ((mtag, hex_col), (v_list, i_list)) in enumerate(buckets.items()):
        if not v_list or not i_list:
            continue
        rough = 0.35 if mtag == "roof_metal" else (0.55 if mtag == "pergola_wood" else 0.72)
        metal = 0.65 if mtag == "roof_metal" else 0.08
        out.append(
            GlbMeshInput(
                name=f"roof_{mtag}_{idx}",
                vertices_m=np.asarray(v_list, dtype=np.float32),
                indices=np.asarray(i_list, dtype=np.uint32),
                base_color_rgba=_hex_to_rgba(hex_col, 1.0),
                metallic=metal,
                roughness=rough,
            )
        )
    return out


def _build_stair_core_manifolds(
    bim: RealizedBIM,
) -> tuple[list[manifold3d.Manifold], list[manifold3d.Manifold]]:
    """Build detailed risers, treads, landings, stringers, and handrails per CoreAssembly."""
    step_mfs: list[manifold3d.Manifold] = []
    rail_mfs: list[manifold3d.Manifold] = []
    lv_sorted = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)

    for c in bim.cores.values():
        cx_m, cy_m = c.x_mm / 1000.0, c.y_mm / 1000.0
        w_m, l_m = max(1.0, c.width_mm / 1000.0), max(1.2, c.length_mm / 1000.0)
        n_total = max(10, c.num_risers)

        for fl in range(max(0, len(lv_sorted) - 1)):
            z_base = lv_sorted[fl].z_base_mm / 1000.0
            floor_h = max(2.2, (lv_sorted[fl + 1].z_base_mm - lv_sorted[fl].z_base_mm) / 1000.0)
            sh = floor_h / n_total

            if c.stair_kind == "straight":
                run_l = l_m * 0.90
                tread_d = run_l / n_total
                flight_w = w_m * 0.88
                for st in range(n_total):
                    sy = cy_m - run_l * 0.5 + (st + 0.5) * tread_d
                    step_mfs.append(
                        _extrude_box(cx_m, sy, z_base + st * sh, flight_w, tread_d * 1.05, sh)
                    )
                # Side stringers/rails
                for sx_off in (-flight_w * 0.48, flight_w * 0.48):
                    rail_mfs.append(
                        _extrude_box(cx_m + sx_off, cy_m, z_base + floor_h * 0.5 + 0.45, 0.04, run_l, 0.90)
                    )

            elif c.stair_kind in ("l_shaped", "quarter_turn"):
                n1 = n_total // 2
                n2 = n_total - n1
                flight_w = min(w_m * 0.45, l_m * 0.45, 1.05)
                land_x = cx_m - w_m * 0.5 + flight_w * 0.5 + 0.04
                land_y = cy_m + l_m * 0.5 - flight_w * 0.5 - 0.04
                z_mid = z_base + n1 * sh
                # Flight 1 along +Y into landing
                run1_l = max(0.8, l_m - flight_w - 0.08)
                td1 = run1_l / max(1, n1)
                for st in range(n1):
                    sy = (cy_m - l_m * 0.5 + 0.04) + (st + 0.5) * td1
                    step_mfs.append(_extrude_box(land_x, sy, z_base + st * sh, flight_w, td1 * 1.04, sh))
                # Corner landing
                step_mfs.append(_extrude_box(land_x, land_y, z_mid - 0.14, flight_w, flight_w, 0.14))
                # Flight 2 along +X from landing
                run2_l = max(0.8, w_m - flight_w - 0.08)
                td2 = run2_l / max(1, n2)
                for st in range(n2):
                    sx = (land_x + flight_w * 0.5) + (st + 0.5) * td2
                    step_mfs.append(_extrude_box(sx, land_y, z_mid + st * sh, td2 * 1.04, flight_w, sh))
                rail_mfs.append(_extrude_box(land_x + flight_w * 0.48, cy_m, z_base + floor_h * 0.3, 0.04, run1_l, 0.85))
                rail_mfs.append(_extrude_box(cx_m, land_y - flight_w * 0.48, z_mid + floor_h * 0.25, run2_l, 0.04, 0.85))

            else:
                # Dog-legged / bifurcated / scissor: two parallel flights + mid-landing
                n1 = n_total // 2
                n2 = n_total - n1
                gap = 0.10
                flight_w = max(0.45, (w_m - gap - 0.08) * 0.5)
                land_d = max(0.75, min(1.05, l_m * 0.34))
                run_l = max(0.8, l_m - land_d - 0.08)
                y_start = cy_m - l_m * 0.5 + 0.04
                y_land_center = cy_m + l_m * 0.5 - land_d * 0.5 - 0.02
                x_left = cx_m - (flight_w * 0.5 + gap * 0.5)
                x_right = cx_m + (flight_w * 0.5 + gap * 0.5)
                z_mid = z_base + n1 * sh

                # Flight 1 (up +Y on left)
                td1 = run_l / max(1, n1)
                for st in range(n1):
                    sy = y_start + (st + 0.5) * td1
                    step_mfs.append(_extrude_box(x_left, sy, z_base + st * sh, flight_w, td1 * 1.05, sh))
                # Mid-landing slab
                step_mfs.append(_extrude_box(cx_m, y_land_center, z_mid - 0.14, w_m * 0.96, land_d, 0.14))
                # Flight 2 (returning -Y on right)
                td2 = run_l / max(1, n2)
                for st in range(n2):
                    sy = (y_start + run_l) - (st + 0.5) * td2
                    step_mfs.append(_extrude_box(x_right, sy, z_mid + st * sh, flight_w, td2 * 1.05, sh))
                # Handrails & newel posts
                rail_mfs.append(_extrude_box(cx_m, y_start + run_l * 0.5, z_base + floor_h * 0.5 + 0.42, 0.04, run_l, 0.88))
                rail_mfs.append(_extrude_box(cx_m, y_land_center, z_mid, w_m * 0.90, 0.04, 0.88))

    return step_mfs, rail_mfs


def build_rich_architectural_glb(bim: RealizedBIM, site: SiteSpec | None = None) -> bytes:
    """Compile cutout walls, slabs w/ voids, straight-skeleton roofs, multi-part furniture, stairs & landscape."""
    items: list[GlbMeshInput] = []
    theme = bim.theme

    # 1. Site Lawn/Plinth Pad
    if site and len(site.plot_polygon_mm) >= 3:
        plot_m = [(x / 1000.0, y / 1000.0) for x, y in site.plot_polygon_mm]
        if (mf := _extrude_poly_2d(plot_m, [], -0.18, 0.18)) and (
            gi := _manifold_to_glb_input("site_plot", mf, (0.20, 0.27, 0.22, 1.0), 0.0, 0.92)
        ):
            items.append(gi)

    # 2. Floor Slabs with Double-Height, Stair & Courtyard OTS SlabVoids carved out cleanly
    for lv_id, lv in sorted(bim.levels.items(), key=lambda kv: kv[1].z_base_mm):
        lv_polys = [
            Polygon(sp.polygon_mm)
            for sp in bim.spaces.values()
            if sp.level_id == lv_id and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
        ]
        if not lv_polys:
            lv_polys = [
                Polygon(sp.polygon_mm)
                for sp in bim.spaces.values()
                if sp.room_type != "ots" and len(sp.polygon_mm) >= 3
            ]
        if not lv_polys:
            continue
        union_poly = unary_union(lv_polys).buffer(150.0)
        voids = [
            Polygon(v.polygon_mm)
            for v in bim.slab_voids.values()
            if v.level_id == lv_id and len(v.polygon_mm) >= 3
        ]
        if voids:
            union_poly = union_poly.difference(unary_union(voids))
        geoms = list(union_poly.geoms) if hasattr(union_poly, "geoms") else [union_poly]
        slab_mfs: list[manifold3d.Manifold] = []
        for g in geoms:
            if not isinstance(g, Polygon) or g.is_empty:
                continue
            ext_m = [(x / 1000.0, y / 1000.0) for x, y in list(g.exterior.coords)[:-1]]
            holes_m = [[(x / 1000.0, y / 1000.0) for x, y in list(r.coords)[:-1]] for r in g.interiors]
            if mf := _extrude_poly_2d(ext_m, holes_m, lv.z_base_mm / 1000.0 - 0.15, 0.15):
                slab_mfs.append(mf)
        if (comb := _combine(slab_mfs)) and (
            gi := _manifold_to_glb_input(f"slab_{lv_id}", comb, (0.76, 0.74, 0.70, 1.0), 0.05, 0.8)
        ):
            items.append(gi)

    # 3. Cutout Walls + Timber Doors + Glazing
    ext_wall_mfs: list[manifold3d.Manifold] = []
    int_wall_mfs: list[manifold3d.Manifold] = []
    glass_mfs: list[manifold3d.Manifold] = []
    door_mfs: list[manifold3d.Manifold] = []

    ops_by_wall: dict[str, list] = {}
    for op in bim.openings.values():
        ops_by_wall.setdefault(op.wall_id, []).append(op)

    for wid, w in bim.walls.items():
        if w.wall_type == "open_bay":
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
        z0 = w.z_min_mm / 1000.0
        h = max(0.3, (w.z_max_mm - w.z_min_mm) / 1000.0)
        thick = max(0.08, w.thickness_mm / 1000.0)

        seg_mfs = []
        for idx in range(len(pts) - 1):
            x0, y0 = pts[idx][0] / 1000.0, pts[idx][1] / 1000.0
            x1, y1 = pts[idx + 1][0] / 1000.0, pts[idx + 1][1] / 1000.0
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 0.02:
                continue
            yaw = math.atan2(y1 - y0, x1 - x0)
            seg_mfs.append(_extrude_box((x0 + x1) * 0.5, (y0 + y1) * 0.5, z0, seg_len + thick * 0.5, thick, h, yaw))
        wall_mf = _combine(seg_mfs)
        if wall_mf is None:
            continue

        for op in ops_by_wall.get(wid, []):
            c_mm, tan, _ = eval_curve_at_u(pts, op.u_pos)
            ox, oy = c_mm[0] / 1000.0, c_mm[1] / 1000.0
            yaw_op = math.atan2(tan[1], tan[0])
            ow = max(0.4, op.width_mm / 1000.0)
            oh = max(0.4, op.height_mm / 1000.0)
            osill = z0 + op.sill_mm / 1000.0
            wall_mf = wall_mf - _extrude_box(ox, oy, osill, ow, thick + 0.18, oh, yaw_op)
            if "door" in op.opening_type:
                door_mfs.append(_extrude_box(ox, oy, osill, ow * 0.95, 0.045, oh * 0.97, yaw_op))
            else:
                glass_mfs.append(_extrude_box(ox, oy, osill + 0.04, ow * 0.94, 0.028, oh - 0.08, yaw_op))

        is_ext = w.left_space_id is None or w.right_space_id is None
        (ext_wall_mfs if is_ext else int_wall_mfs).append(wall_mf)

    for label, mf_list, rgba, rough in [
        ("exterior_walls", ext_wall_mfs, _hex_to_rgba(theme.exterior_wall_color), 0.78),
        ("interior_walls", int_wall_mfs, _hex_to_rgba(theme.interior_wall_color), 0.75),
        ("doors_timber", door_mfs, _hex_to_rgba(theme.accent_cladding_color), 0.55),
        ("windows_glass", glass_mfs, (0.45, 0.78, 0.96, 0.44), 0.08),
    ]:
        if (comb := _combine(mf_list)) and (
            gi := _manifold_to_glb_input(label, comb, rgba, 0.1 if "glass" in label else 0.04, rough)
        ):
            items.append(gi)

    # 4. Structural Columns
    if (
        col_comb := _combine([
            _extrude_box(
                c.x_mm / 1000.0,
                c.y_mm / 1000.0,
                c.z_min_mm / 1000.0,
                c.width_mm / 1000.0,
                c.depth_mm / 1000.0,
                max(0.5, (c.z_max_mm - c.z_min_mm) / 1000.0),
            )
            for c in bim.columns.values()
        ])
    ) and (gi := _manifold_to_glb_input("structural_columns", col_comb, (0.55, 0.57, 0.60, 1.0), 0.12, 0.65)):
        items.append(gi)

    # 5. Detailed Dog-Legged / L-Shaped / Straight Staircase Cores + Handrails
    stair_steps, stair_rails = _build_stair_core_manifolds(bim)
    if (st_comb := _combine(stair_steps)) and (
        gi := _manifold_to_glb_input("stair_core", st_comb, _hex_to_rgba(theme.accent_cladding_color), 0.1, 0.55)
    ):
        items.append(gi)
    if (sr_comb := _combine(stair_rails)) and (
        gi := _manifold_to_glb_input("stair_handrails", sr_comb, _hex_to_rgba(theme.trim_color), 0.45, 0.35)
    ):
        items.append(gi)

    # 6. True Straight-Skeleton Sloped Roof Faces (`bim.roof_assembly`) w/ `bim.roofs` Fallback
    if bim.roof_assembly is not None and bim.roof_assembly.faces:
        items.extend(_roof_faces_to_glb_inputs(bim.roof_assembly.faces))
    else:
        roof_mfs: list[manifold3d.Manifold] = []
        for rf in bim.roofs.values():
            if len(rf.footprint_mm) >= 3:
                rp = Polygon(rf.footprint_mm).buffer(rf.overhang_mm)
                ext_m = [(x / 1000.0, y / 1000.0) for x, y in list(rp.exterior.coords)[:-1]]
                holes_m = [[(x / 1000.0, y / 1000.0) for x, y in h] for h in rf.holes_mm if len(h) >= 3]
                z0 = rf.base_z_mm / 1000.0
                if base_mf := _extrude_poly_2d(ext_m, holes_m, z0, 0.20):
                    roof_mfs.append(base_mf)
        if (r_comb := _combine(roof_mfs)) and (
            gi := _manifold_to_glb_input("roof_assembly", r_comb, _hex_to_rgba(theme.trim_color), 0.15, 0.6)
        ):
            items.append(gi)

    # 7. Multi-Part SubBox3D Furniture, Lighting & MEP Fixtures
    # Bucket SubBox3D primitives by material signature for crisp multi-part PBR meshes
    mat_buckets: dict[tuple[str, float, float, float], list[manifold3d.Manifold]] = {}
    for f in bim.furniture.values():
        fx, fy, fz = f.x_mm / 1000.0, f.y_mm / 1000.0, f.z_mm / 1000.0
        spec = get_block_spec_for_item(f)
        if spec and spec.boxes_3d:
            for sb in spec.boxes_3d:
                bkey = (sb.color_hex, round(sb.opacity, 2), round(sb.metalness, 2), round(sb.roughness, 2))
                mat_buckets.setdefault(bkey, []).append(
                    _subbox_to_manifold(sb, fx, fy, fz, f.rotation_deg)
                )
        else:
            bkey = (f.color_hex, 1.0, 0.04, 0.65)
            mat_buckets.setdefault(bkey, []).append(
                _extrude_box(
                    fx, fy, fz,
                    f.width_mm / 1000.0, f.depth_mm / 1000.0, f.height_mm / 1000.0,
                    math.radians(f.rotation_deg),
                )
            )

    for mep in bim.mep_runs.values():
        mx, my, mz = mep.x_mm / 1000.0, mep.y_mm / 1000.0, max(0.0, mep.z_mm / 1000.0 - 0.3)
        block_map = {
            "plumbing_stack": "PLUMBING_STACK",
            "electrical_db": "ELECTRICAL_DB",
            "hvac_cassette": "SPLIT_AC_WALL",
        }
        f_spec = FIXTURE_BLOCKS.get(block_map.get(mep.kind, ""))
        if f_spec and f_spec.boxes_3d:
            base_z_m = 0.0 if mep.kind == "plumbing_stack" else mz
            for sb in f_spec.boxes_3d:
                bkey = (sb.color_hex, round(sb.opacity, 2), round(sb.metalness, 2), round(sb.roughness, 2))
                mat_buckets.setdefault(bkey, []).append(
                    _subbox_to_manifold(sb, mx, my, base_z_m, 0.0)
                )

    for b_idx, ((col_hex, alpha, metal, rough), mfs) in enumerate(mat_buckets.items()):
        if (comb := _combine(mfs)) and (
            gi := _manifold_to_glb_input(f"furn_mep_part_{b_idx}", comb, _hex_to_rgba(col_hex, alpha), metal, rough)
        ):
            items.append(gi)

    if (
        lt_comb := _combine([
            _extrude_box(lt.x_mm / 1000.0, lt.y_mm / 1000.0, lt.z_mm / 1000.0, 0.24, 0.24, 0.05)
            for lt in bim.lighting.values()
        ])
    ) and (gi := _manifold_to_glb_input("ceiling_lighting", lt_comb, (1.0, 0.94, 0.72, 1.0), 0.1, 0.2)):
        items.append(gi)

    # 8. Scale-Adaptive Landscape (`bim.landscape_features`) + Exterior Articulation (`bim.exterior_features`)
    drive_mfs: list[manifold3d.Manifold] = []
    lawn_mfs: list[manifold3d.Manifold] = []
    trunk_mfs: list[manifold3d.Manifold] = []
    canopy_mfs: list[manifold3d.Manifold] = []
    gate_mfs: list[manifold3d.Manifold] = []
    rendered_lf_ids: set[str] = set()

    for lf in bim.landscape_features:
        rendered_lf_ids.add(lf.feature_id)
        lx, ly = lf.x_mm / 1000.0, lf.y_mm / 1000.0
        lw, ld, lh = lf.width_mm / 1000.0, lf.depth_mm / 1000.0, max(0.04, lf.height_mm / 1000.0)
        yaw = math.radians(lf.rotation_deg)
        if lf.kind == "paver_driveway":
            if len(lf.polygon_mm) >= 3:
                if mf := _extrude_poly_2d([(x / 1000.0, y / 1000.0) for x, y in lf.polygon_mm], [], 0.0, 0.06):
                    drive_mfs.append(mf)
            else:
                drive_mfs.append(_extrude_box(lx, ly, 0.0, lw, ld, 0.06, yaw))
        elif lf.kind == "lawn":
            if len(lf.polygon_mm) >= 3:
                if mf := _extrude_poly_2d([(x / 1000.0, y / 1000.0) for x, y in lf.polygon_mm], [], 0.0, 0.04):
                    lawn_mfs.append(mf)
            else:
                lawn_mfs.append(_extrude_box(lx, ly, 0.0, lw, ld, 0.04, yaw))
        elif lf.kind == "compound_gate":
            gate_mfs.append(_extrude_box(lx, ly, 0.0, lw, ld, lh, yaw))
            ux, uy = math.cos(yaw), math.sin(yaw)
            for sgn in (-1.0, 1.0):
                px = lx + ux * (lw * 0.5 + 0.18) * sgn
                py = ly + uy * (lw * 0.5 + 0.18) * sgn
                gate_mfs.append(_extrude_box(px, py, 0.0, 0.36, 0.36, lh + 0.25, yaw))
        elif lf.kind == "planter":
            gate_mfs.append(_extrude_box(lx, ly, 0.0, lw, ld, lh * 0.55, yaw))
            canopy_mfs.append(
                manifold3d.Manifold.sphere(max(0.2, min(lw, ld) * 0.42), 12).translate([lx, ly, lh * 0.72])
            )
        elif lf.kind == "tree":
            trunk_h = lh * 0.45
            trunk_mfs.append(
                manifold3d.Manifold.cylinder(trunk_h, 0.16, 0.11, 10).translate([lx, ly, 0.0])
            )
            canopy_r = max(0.55, min(lw, ld) * 0.45)
            canopy_mfs.append(
                manifold3d.Manifold.sphere(canopy_r, 12)
                .scale([1.0, 1.0, 0.85])
                .translate([lx, ly, trunk_h + canopy_r * 0.65])
            )

    facade_acc_mfs: list[manifold3d.Manifold] = []
    rail_mfs: list[manifold3d.Manifold] = []
    for ef in bim.exterior_features.values():
        if ef.feature_id in rendered_lf_ids:
            continue
        fx, fy, fz = ef.x_mm / 1000.0, ef.y_mm / 1000.0, ef.z_mm / 1000.0
        fw, fd, fh = ef.width_mm / 1000.0, ef.depth_mm / 1000.0, ef.height_mm / 1000.0
        yaw = math.radians(ef.rotation_deg)
        if ef.kind == "balcony":
            facade_acc_mfs.append(_extrude_box(fx, fy, fz - 0.14, fw, fd, 0.14, yaw))
            rail_mfs.append(_extrude_box(fx, fy - fd * 0.48, fz, fw, 0.05, fh, yaw))
        elif ef.kind == "tree_canopy":
            trunk_mfs.append(manifold3d.Manifold.cylinder(fh * 0.45, 0.15, 0.11, 10).translate([fx, fy, fz]))
            canopy_mfs.append(
                manifold3d.Manifold.sphere(max(0.5, min(fw, fd) * 0.42), 12).translate([fx, fy, fz + fh * 0.65])
            )
        elif ef.kind == "driveway":
            drive_mfs.append(_extrude_box(fx, fy, fz, fw, fd, max(0.05, fh), yaw))
        else:
            facade_acc_mfs.append(_extrude_box(fx, fy, fz, fw, fd, fh, yaw))

    for name, mfs, rgba, metal, rough in [
        ("landscape_driveway", drive_mfs, (0.58, 0.62, 0.68, 1.0), 0.02, 0.88),
        ("landscape_lawns", lawn_mfs, (0.30, 0.55, 0.31, 1.0), 0.0, 0.92),
        ("landscape_trunks", trunk_mfs, (0.42, 0.28, 0.18, 1.0), 0.0, 0.85),
        ("landscape_trees", canopy_mfs, (0.18, 0.46, 0.24, 1.0), 0.0, 0.88),
        ("landscape_gates", gate_mfs, _hex_to_rgba(theme.trim_color), 0.35, 0.45),
        ("exterior_architecture", facade_acc_mfs, _hex_to_rgba(theme.accent_cladding_color), 0.1, 0.65),
        ("balcony_glass_rails", rail_mfs, (0.55, 0.82, 0.95, 0.45), 0.15, 0.1),
    ]:
        if (comb := _combine(mfs)) and (gi := _manifold_to_glb_input(name, comb, rgba, metal, rough)):
            items.append(gi)

    return pack_meshes_to_glb(items)
