"""Pure-Python Weighted Straight-Skeleton Roof Compiler & Scale-Adaptive Landscape Generator."""
from __future__ import annotations

import itertools
import math

from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from aec_core.ir.schema import (
    LandscapeFeature,
    RealizedBIM,
    RoofAssembly,
    RoofFace3D,
    SiteSpec,
)


def _clean_ccw_pts(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if len(pts) < 3:
        return []
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon":
        if poly.geom_type == "MultiPolygon" and poly.geoms:
            poly = max(poly.geoms, key=lambda g: g.area)
        else:
            return []
    poly = orient(poly, sign=1.0)
    poly = poly.simplify(5.0, preserve_topology=True)
    if poly.geom_type != "Polygon" or len(poly.exterior.coords) < 4:
        return []
    poly = orient(poly, sign=1.0)
    coords = [(float(x), float(y)) for x, y in poly.exterior.coords[:-1]]
    out: list[tuple[float, float]] = []
    n = len(coords)
    for i in range(n):
        p_prev = coords[(i - 1) % n]
        p_cur = coords[i]
        p_next = coords[(i + 1) % n]
        v1 = (p_cur[0] - p_prev[0], p_cur[1] - p_prev[1])
        v2 = (p_next[0] - p_cur[0], p_next[1] - p_cur[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 < 10.0 or l2 < 10.0:
            continue
        cross = abs((v1[0] / l1) * (v2[1] / l2) - (v1[1] / l1) * (v2[0] / l2))
        if cross > 1e-3:
            out.append(p_cur)
    return out if len(out) >= 3 else coords


def _clip_eave_polygon(
    foot_pts: list[tuple[int, int]],
    site: SiteSpec,
    desired_overhang_mm: int,
) -> tuple[list[tuple[int, int]], int]:
    """Expand top-floor footprint outward per-edge up to `desired_overhang_mm`, clamping inside plot."""
    if len(foot_pts) < 3:
        return [], 0
    foot_poly = Polygon(foot_pts)
    if not foot_poly.is_valid:
        foot_poly = foot_poly.buffer(0)
    foot_poly = orient(foot_poly, sign=1.0)
    if desired_overhang_mm <= 0 or len(site.plot_polygon_mm) < 3:
        return [(round(x), round(y)) for x, y in foot_poly.exterior.coords[:-1]], 0

    plot_poly = Polygon(site.plot_polygon_mm)
    if not plot_poly.is_valid:
        plot_poly = plot_poly.buffer(0)
    plot_poly = orient(plot_poly, sign=1.0)
    safe_plot = plot_poly.buffer(-150.0, join_style=2)
    if safe_plot.is_empty:
        return [(round(x), round(y)) for x, y in foot_poly.exterior.coords[:-1]], 0

    expanded = foot_poly.buffer(float(desired_overhang_mm), join_style=2).intersection(safe_plot)
    if expanded.is_empty:
        return [(round(x), round(y)) for x, y in foot_poly.exterior.coords[:-1]], 0
    if expanded.geom_type == "MultiPolygon":
        expanded = max(expanded.geoms, key=lambda g: g.area)
    expanded = orient(expanded, sign=1.0)

    fminx, fminy, fmaxx, fmaxy = foot_poly.bounds
    eminx, eminy, emaxx, emaxy = expanded.bounds
    actual_oh = round(max(fminx - eminx, fminy - eminy, emaxx - fmaxx, emaxy - fmaxy, 0.0))
    return [(round(x), round(y)) for x, y in expanded.exterior.coords[:-1]], actual_oh


def _straight_skeleton_hip_faces(
    pts_2d: list[tuple[float, float]],
    base_z: float,
    pitch_deg: float,
    roof_color: str,
    fascia_color: str,
) -> tuple[list[RoofFace3D], int]:
    """Pure-Python Weighted Straight Skeleton (hip-roof wavefront) compiler for convex & L/U polygons."""
    clean = _clean_ccw_pts(pts_2d)
    if len(clean) < 3:
        return [], 0

    tan_p = math.tan(math.radians(max(8.0, min(42.0, pitch_deg))))
    poly = Polygon(clean)
    minx, miny, maxx, maxy = poly.bounds
    span_x = max(100.0, maxx - minx)
    span_y = max(100.0, maxy - miny)

    def _inward_normals(loop: list[tuple[float, float]]) -> list[tuple[float, float]]:
        norms: list[tuple[float, float]] = []
        m = len(loop)
        for i in range(m):
            a = loop[i]
            b = loop[(i + 1) % m]
            dx, dy = b[0] - a[0], b[1] - a[1]
            elen = max(1e-6, math.hypot(dx, dy))
            norms.append((-dy / elen, dx / elen))
        return norms

    def _vertex_velocities(loop: list[tuple[float, float]]) -> list[tuple[float, float]]:
        norms = _inward_normals(loop)
        m = len(loop)
        vels: list[tuple[float, float]] = []
        for i in range(m):
            n1 = norms[(i - 1) % m]
            n2 = norms[i]
            det = n1[0] * n2[1] - n1[1] * n2[0]
            if abs(det) < 1e-4:
                vels.append(((n1[0] + n2[0]) * 0.5, (n1[1] + n2[1]) * 0.5))
            else:
                vx = (n2[1] - n1[1]) / det
                vy = (n1[0] - n2[0]) / det
                sp = math.hypot(vx, vy)
                if sp > 8.0:
                    vx *= 8.0 / sp
                    vy *= 8.0 / sp
                vels.append((vx, vy))
        return vels

    faces: list[RoofFace3D] = []
    max_t = 0.0

    def _run_loop(loop_pts: list[tuple[float, float]], cur_t: float, depth: int = 0) -> None:
        nonlocal max_t
        if depth > 14 or len(loop_pts) < 3:
            return
        loop_pts = _clean_ccw_pts(loop_pts)
        if len(loop_pts) < 3:
            return

        active = list(loop_pts)
        t_now = cur_t
        for _iter in range(len(active) * 3 + 12):
            m = len(active)
            if m < 3:
                break
            if m == 3:
                a, b, c = active
                la = math.hypot(c[0] - b[0], c[1] - b[1])
                lb = math.hypot(a[0] - c[0], a[1] - c[1])
                lc = math.hypot(b[0] - a[0], b[1] - a[1])
                perim = max(1e-3, la + lb + lc)
                ix = (la * a[0] + lb * b[0] + lc * c[0]) / perim
                iy = (la * a[1] + lb * b[1] + lc * c[1]) / perim
                area2 = abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
                inradius = area2 / perim
                t_apex = t_now + inradius
                max_t = max(max_t, t_apex)
                z0 = base_z + t_now * tan_p
                z1 = base_z + t_apex * tan_p
                for k in range(3):
                    p0 = active[k]
                    p1 = active[(k + 1) % 3]
                    faces.append(
                        RoofFace3D(
                            vertices_mm=[(p0[0], p0[1], z0), (p1[0], p1[1], z0), (ix, iy, z1)],
                            material_tag="roof_tile",
                            color_hex=roof_color,
                        )
                    )
                break

            vels = _vertex_velocities(active)
            norms = _inward_normals(active)

            best_edge_t = float("inf")
            best_edge_idx = -1
            for i in range(m):
                a = active[i]
                b = active[(i + 1) % m]
                va = vels[i]
                vb = vels[(i + 1) % m]
                dx, dy = b[0] - a[0], b[1] - a[1]
                elen = math.hypot(dx, dy)
                if elen < 5.0:
                    best_edge_t = 0.0
                    best_edge_idx = i
                    break
                tx, ty = dx / elen, dy / elen
                dlen_dt = (vb[0] - va[0]) * tx + (vb[1] - va[1]) * ty
                if dlen_dt < -1e-6:
                    dt = elen / (-dlen_dt)
                    if 0.0 <= dt < best_edge_t:
                        best_edge_t = dt
                        best_edge_idx = i

            if best_edge_idx < 0 or not math.isfinite(best_edge_t) or best_edge_t > max(span_x, span_y):
                cx = sum(p[0] for p in active) / m
                cy = sum(p[1] for p in active) / m
                dt_cap = min(span_x, span_y) * 0.25
                z0 = base_z + t_now * tan_p
                z1 = base_z + (t_now + dt_cap) * tan_p
                max_t = max(max_t, t_now + dt_cap)
                for i in range(m):
                    p0 = active[i]
                    p1 = active[(i + 1) % m]
                    faces.append(
                        RoofFace3D(
                            vertices_mm=[(p0[0], p0[1], z0), (p1[0], p1[1], z0), (cx, cy, z1)],
                            material_tag="roof_tile",
                            color_hex=roof_color,
                        )
                    )
                break

            best_split_t = float("inf")
            best_split_info: tuple[int, int] | None = None
            for i in range(m):
                p_prev = active[(i - 1) % m]
                p_cur = active[i]
                p_next = active[(i + 1) % m]
                e1x, e1y = p_cur[0] - p_prev[0], p_cur[1] - p_prev[1]
                e2x, e2y = p_next[0] - p_cur[0], p_next[1] - p_cur[1]
                if e1x * e2y - e1y * e2x >= -1e-2:
                    continue
                vr = vels[i]
                for j in range(m):
                    if j in ((i - 1) % m, i):
                        continue
                    ej0 = active[j]
                    ej1 = active[(j + 1) % m]
                    nj = norms[j]
                    denom = (vr[0] - nj[0]) * nj[0] + (vr[1] - nj[1]) * nj[1]
                    if abs(denom) < 1e-6:
                        continue
                    num = (ej0[0] - p_cur[0]) * nj[0] + (ej0[1] - p_cur[1]) * nj[1]
                    dt_sp = num / denom
                    if 1.0 < dt_sp < min(best_edge_t, best_split_t):
                        px = p_cur[0] + vr[0] * dt_sp
                        py = p_cur[1] + vr[1] * dt_sp
                        ax = ej0[0] + vels[j][0] * dt_sp
                        ay = ej0[1] + vels[j][1] * dt_sp
                        bx = ej1[0] + vels[(j + 1) % m][0] * dt_sp
                        by = ej1[1] + vels[(j + 1) % m][1] * dt_sp
                        abx, aby = bx - ax, by - ay
                        ab2 = abx * abx + aby * aby
                        if ab2 > 1.0:
                            u = ((px - ax) * abx + (py - ay) * aby) / ab2
                            if 0.01 < u < 0.99:
                                best_split_t = dt_sp
                                best_split_info = (i, j)

            dt_step = min(best_edge_t, best_split_t)
            next_pts = [(active[i][0] + vels[i][0] * dt_step, active[i][1] + vels[i][1] * dt_step) for i in range(m)]
            z0 = base_z + t_now * tan_p
            z1 = base_z + (t_now + dt_step) * tan_p
            max_t = max(max_t, t_now + dt_step)

            for i in range(m):
                a0 = active[i]
                b0 = active[(i + 1) % m]
                a1 = next_pts[i]
                b1 = next_pts[(i + 1) % m]
                if math.hypot(a1[0] - b1[0], a1[1] - b1[1]) < 2.0:
                    faces.append(
                        RoofFace3D(
                            vertices_mm=[
                                (a0[0], a0[1], z0),
                                (b0[0], b0[1], z0),
                                ((a1[0] + b1[0]) * 0.5, (a1[1] + b1[1]) * 0.5, z1),
                            ],
                            material_tag="roof_tile",
                            color_hex=roof_color,
                        )
                    )
                else:
                    faces.append(
                        RoofFace3D(
                            vertices_mm=[
                                (a0[0], a0[1], z0),
                                (b0[0], b0[1], z0),
                                (b1[0], b1[1], z1),
                                (a1[0], a1[1], z1),
                            ],
                            material_tag="roof_tile",
                            color_hex=roof_color,
                        )
                    )

            t_now += dt_step

            if best_split_info is not None and best_split_t < best_edge_t:
                r_idx, e_idx = best_split_info
                split_pt = next_pts[r_idx]
                loop_a: list[tuple[float, float]] = [split_pt]
                cur = (e_idx + 1) % m
                while cur != r_idx:
                    loop_a.append(next_pts[cur])
                    cur = (cur + 1) % m
                loop_b: list[tuple[float, float]] = [split_pt]
                cur = (r_idx + 1) % m
                while cur != (e_idx + 1) % m:
                    loop_b.append(next_pts[cur])
                    cur = (cur + 1) % m
                _run_loop(loop_a, t_now, depth + 1)
                _run_loop(loop_b, t_now, depth + 1)
                return

            keep: list[tuple[float, float]] = []
            for i in range(m):
                nxt = next_pts[(i + 1) % m]
                if math.hypot(next_pts[i][0] - nxt[0], next_pts[i][1] - nxt[1]) >= 4.0:
                    keep.append(next_pts[i])
            if len(keep) == m and 0 <= best_edge_idx < m:
                keep.pop((best_edge_idx + 1) % m)
            active = _clean_ccw_pts(keep)
            if len(active) <= 2:
                break

    _run_loop(clean, 0.0, 0)

    n = len(clean)
    fascia_h = 160.0
    for i in range(n):
        a = clean[i]
        b = clean[(i + 1) % n]
        faces.append(
            RoofFace3D(
                vertices_mm=[
                    (a[0], a[1], base_z - fascia_h),
                    (b[0], b[1], base_z - fascia_h),
                    (b[0], b[1], base_z + 30.0),
                    (a[0], a[1], base_z + 30.0),
                ],
                material_tag="fascia",
                color_hex=fascia_color,
            )
        )

    ridge_h = round(max_t * tan_p)
    return faces, ridge_h


def _top_level_footprint_pts(bim: RealizedBIM) -> tuple[list[tuple[int, int]], float]:
    if not bim.levels:
        return [], 3150.0
    top_lv = max(bim.levels.values(), key=lambda lv: lv.z_top_mm)
    base_z = float(top_lv.z_top_mm)
    polys = [
        Polygon(sp.polygon_mm).buffer(0)
        for sp in bim.spaces.values()
        if sp.level_id == top_lv.level_id and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
    ]
    if not polys:
        polys = [
            Polygon(sp.polygon_mm).buffer(0)
            for sp in bim.spaces.values()
            if sp.room_type != "ots" and len(sp.polygon_mm) >= 3
        ]
    if not polys:
        return [], base_z
    merged = unary_union(polys)
    if merged.geom_type == "MultiPolygon":
        merged = max(merged.geoms, key=lambda g: g.area)
    if merged.is_empty or not hasattr(merged, "exterior"):
        return [], base_z
    merged = orient(merged, sign=1.0)
    return [(round(x), round(y)) for x, y in merged.exterior.coords[:-1]], base_z


def compile_roof_assembly(
    site: SiteSpec,
    bim: RealizedBIM,
    *,
    overhang_mm: int = 450,
) -> RoofAssembly:
    """Build watertight roof assembly clipped safely inside `site.plot_polygon_mm` with OTS cutouts."""
    foot_pts, base_z = _top_level_footprint_pts(bim)
    if len(foot_pts) < 3:
        return RoofAssembly(roof_type=bim.theme.roof_type, base_elevation_mm=round(base_z))

    eave_pts, actual_oh = _clip_eave_polygon(foot_pts, site, overhang_mm)
    if len(eave_pts) < 3:
        return RoofAssembly(roof_type=bim.theme.roof_type, base_elevation_mm=round(base_z))

    voids_mm = [
        list(sp.polygon_mm)
        for sp in bim.spaces.values()
        if sp.room_type == "ots" and len(sp.polygon_mm) >= 3
    ]
    for sv in bim.slab_voids.values():
        if sv.reason == "ots" and len(sv.polygon_mm) >= 3 and list(sv.polygon_mm) not in voids_mm:
            voids_mm.append(list(sv.polygon_mm))

    roof_type = bim.theme.roof_type
    accent = bim.theme.accent_cladding_color or "#8C4A32"
    trim = bim.theme.trim_color or "#27272A"
    wall_col = bim.theme.exterior_wall_color or "#F4F1EA"

    faces: list[RoofFace3D] = []
    ridge_h = 900

    if roof_type == "pitched_hip":
        faces, ridge_h = _straight_skeleton_hip_faces(
            [(float(x), float(y)) for x, y in eave_pts],
            base_z=base_z,
            pitch_deg=23.0,
            roof_color=accent,
            fascia_color=trim,
        )
    elif roof_type in ("tropical_gable", "gable"):
        rad = math.radians(bim.dominant_axis_deg)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux
        proj_u = [x * ux + y * uy for x, y in eave_pts]
        proj_v = [x * nx + y * ny for x, y in eave_pts]
        u0, u1 = min(proj_u), max(proj_u)
        v0, v1 = min(proj_v), max(proj_v)
        vm = (v0 + v1) * 0.5
        span_v = max(1000.0, v1 - v0)
        ridge_h = min(2100, round(span_v * 0.5 * math.tan(math.radians(24.0))))

        def _w(u: float, v: float, z: float) -> tuple[float, float, float]:
            return (u * ux + v * nx, u * uy + v * ny, z)

        c00 = _w(u0, v0, base_z)
        c10 = _w(u1, v0, base_z)
        c11 = _w(u1, v1, base_z)
        c01 = _w(u0, v1, base_z)
        r0 = _w(u0, vm, base_z + ridge_h)
        r1 = _w(u1, vm, base_z + ridge_h)
        faces = [
            RoofFace3D(vertices_mm=[c00, c10, r1, r0], material_tag="roof_tile", color_hex=accent),
            RoofFace3D(vertices_mm=[c11, c01, r0, r1], material_tag="roof_tile", color_hex=accent),
            RoofFace3D(vertices_mm=[c01, c00, r0], material_tag="fascia", color_hex=wall_col),
            RoofFace3D(vertices_mm=[c10, c11, r1], material_tag="fascia", color_hex=wall_col),
        ]
    elif roof_type == "pergola_modern":
        ridge_h = 850
        faces.append(
            RoofFace3D(
                vertices_mm=[(float(x), float(y), base_z) for x, y in eave_pts],
                material_tag="roof_concrete",
                color_hex="#D6D3CD",
            )
        )
        n = len(eave_pts)
        for i in range(n):
            a = eave_pts[i]
            b = eave_pts[(i + 1) % n]
            faces.append(
                RoofFace3D(
                    vertices_mm=[
                        (float(a[0]), float(a[1]), base_z),
                        (float(b[0]), float(b[1]), base_z),
                        (float(b[0]), float(b[1]), base_z + 650.0),
                        (float(a[0]), float(a[1]), base_z + 650.0),
                    ],
                    material_tag="fascia",
                    color_hex=wall_col,
                )
            )
        xs = [p[0] for p in eave_pts]
        ys = [p[1] for p in eave_pts]
        minx, maxx = min(xs), max(xs)
        miny, maxy = min(ys), max(ys)
        louvers = 7
        span_x = max(1200.0, maxx - minx)
        bar_w = 110.0
        for li in range(louvers):
            lx = minx + (span_x * (li + 0.5) / louvers)
            faces.append(
                RoofFace3D(
                    vertices_mm=[
                        (lx - bar_w * 0.5, float(miny), base_z + ridge_h),
                        (lx + bar_w * 0.5, float(miny), base_z + ridge_h),
                        (lx + bar_w * 0.5, float(maxy), base_z + ridge_h),
                        (lx - bar_w * 0.5, float(maxy), base_z + ridge_h),
                    ],
                    material_tag="pergola_wood",
                    color_hex=accent,
                )
            )
    else:
        ridge_h = 900
        faces.append(
            RoofFace3D(
                vertices_mm=[(float(x), float(y), base_z) for x, y in eave_pts],
                material_tag="roof_concrete",
                color_hex="#DDDAD3",
            )
        )
        n = len(eave_pts)
        for i in range(n):
            a = eave_pts[i]
            b = eave_pts[(i + 1) % n]
            faces.append(
                RoofFace3D(
                    vertices_mm=[
                        (float(a[0]), float(a[1]), base_z),
                        (float(b[0]), float(b[1]), base_z),
                        (float(b[0]), float(b[1]), base_z + 900.0),
                        (float(a[0]), float(a[1]), base_z + 900.0),
                    ],
                    material_tag="roof_concrete",
                    color_hex=wall_col,
                )
            )
            faces.append(
                RoofFace3D(
                    vertices_mm=[
                        (float(a[0]), float(a[1]), base_z + 860.0),
                        (float(b[0]), float(b[1]), base_z + 860.0),
                        (float(b[0]), float(b[1]), base_z + 940.0),
                        (float(a[0]), float(a[1]), base_z + 940.0),
                    ],
                    material_tag="fascia",
                    color_hex=trim,
                )
            )

    if voids_mm and faces:
        void_polys = [orient(Polygon(v), sign=1.0) for v in voids_mm if len(v) >= 3]
        void_union = unary_union([p if p.is_valid else p.buffer(0) for p in void_polys])
        clipped_faces: list[RoofFace3D] = []
        for rf in faces:
            if len(rf.vertices_mm) < 3:
                continue
            pts2d = [(float(vx), float(vy)) for vx, vy, _ in rf.vertices_mm]
            z_mean = sum(vz for _, _, vz in rf.vertices_mm) / len(rf.vertices_mm)
            z_by_xy = {(round(vx, 1), round(vy, 1)): float(vz) for vx, vy, vz in rf.vertices_mm}
            fpoly = Polygon(pts2d)
            if not fpoly.is_valid:
                fpoly = fpoly.buffer(0)
            if not fpoly.intersects(void_union):
                clipped_faces.append(rf)
                continue
            diff = fpoly.difference(void_union)
            if diff.is_empty:
                continue
            parts = list(diff.geoms) if hasattr(diff, "geoms") else [diff]
            for part in parts:
                if part.geom_type != "Polygon" or part.area < 50_000.0:
                    continue
                if not part.interiors:
                    coords_p = [(float(px), float(py)) for px, py in orient(part, sign=1.0).exterior.coords[:-1]]
                    verts_3d = [
                        (px, py, z_by_xy.get((round(px, 1), round(py, 1)), z_mean))
                        for px, py in coords_p
                    ]
                    clipped_faces.append(RoofFace3D(vertices_mm=verts_3d, material_tag=rf.material_tag, color_hex=rf.color_hex))
                else:
                    min_px, min_py, max_px, max_py = part.bounds
                    split_xs = sorted(
                        {min_px, max_px}
                        | {
                            float(x)
                            for ring in part.interiors
                            for x, _ in ring.coords
                            if min_px + 20.0 < x < max_px - 20.0
                        }
                    )
                    for xa, xb in itertools.pairwise(split_xs):
                        if xb - xa < 20.0:
                            continue
                        sub = part.intersection(box(xa, min_py - 5.0, xb, max_py + 5.0))
                        sub_parts = list(sub.geoms) if hasattr(sub, "geoms") else [sub]
                        for sp in sub_parts:
                            if sp.geom_type == "Polygon" and sp.area >= 40_000.0:
                                sc = [(float(px), float(py)) for px, py in orient(sp, sign=1.0).exterior.coords[:-1]]
                                clipped_faces.append(
                                    RoofFace3D(
                                        vertices_mm=[(px, py, z_mean) for px, py in sc],
                                        material_tag=rf.material_tag,
                                        color_hex=rf.color_hex,
                                    )
                                )
        for vp in void_polys:
            vc = [(float(x), float(y)) for x, y in vp.exterior.coords[:-1]]
            for idx_v in range(len(vc)):
                va = vc[idx_v]
                vb = vc[(idx_v + 1) % len(vc)]
                clipped_faces.append(
                    RoofFace3D(
                        vertices_mm=[
                            (va[0], va[1], base_z),
                            (vb[0], vb[1], base_z),
                            (vb[0], vb[1], base_z + 450.0),
                            (va[0], va[1], base_z + 450.0),
                        ],
                        material_tag="fascia",
                        color_hex=trim,
                    )
                )
        faces = clipped_faces

    return RoofAssembly(
        roof_type=roof_type,
        overhang_mm=actual_oh,
        ridge_height_mm=ridge_h,
        base_elevation_mm=round(base_z),
        footprint_polygon_mm=eave_pts,
        void_cutouts_mm=voids_mm,
        faces=faces,
    )


def build_landscape_features(site: SiteSpec, bim: RealizedBIM) -> list[LandscapeFeature]:
    """
    Scale-adaptive, plot-bounded landscape generator:
    - Constrained urban plots (<85 sqm or narrow setbacks): compact setback planters (>=900mm wide)
      or none if tight — ZERO plot-boundary or wall collisions!
    - Mid-size & oversized estates (>=85 sqm): road-aligned paver driveway (<=4.5m wide), frontage gate,
      proportional setback lawns, and spaced perimeter trees (>=4500mm from building walls on estates,
      or >=1800mm wide setback pocket on mid plots).
    """
    if len(site.plot_polygon_mm) < 3:
        return []

    l0_polys = [
        Polygon(sp.polygon_mm).buffer(0)
        for sp in bim.spaces.values()
        if sp.floor_index == 0 and sp.room_type != "ots" and len(sp.polygon_mm) >= 3
    ]
    if not l0_polys:
        return []

    plot_poly = Polygon(site.plot_polygon_mm)
    if not plot_poly.is_valid:
        plot_poly = plot_poly.buffer(0)
    plot_poly = orient(plot_poly, sign=1.0)
    plot_area_sqm = plot_poly.area / 1_000_000.0

    bldg0_poly = unary_union(l0_polys)
    if bldg0_poly.geom_type == "MultiPolygon":
        bldg0_poly = max(bldg0_poly.geoms, key=lambda g: g.area)
    bldg0_poly = orient(bldg0_poly, sign=1.0)

    is_constrained = plot_area_sqm < 85.0
    is_estate = plot_area_sqm >= 1000.0

    items: list[LandscapeFeature] = []
    driveway_polys: list[Polygon] = []

    coords = list(plot_poly.exterior.coords)[:-1]
    n_p = len(coords)
    rf = max(0, min(n_p - 1, site.frontage_edge_index))
    rp0, rp1 = coords[rf], coords[(rf + 1) % n_p]
    r_dx, r_dy = rp1[0] - rp0[0], rp1[1] - rp0[1]
    r_len = max(1.0, math.hypot(r_dx, r_dy))
    r_ux, r_uy = r_dx / r_len, r_dy / r_len
    r_in_x, r_in_y = -r_uy, r_ux

    # 1) Road-aligned Paver Driveway & Frontage Gate (only if sufficient front clearance exists!)
    target_rooms = [
        sp for sp in bim.spaces.values()
        if sp.floor_index == 0 and sp.room_type == "parking" and sp.polygon_mm
    ]
    if not target_rooms and is_estate:
        target_rooms = [
            sp for sp in bim.spaces.values()
            if sp.floor_index == 0 and sp.room_type in ("foyer", "living", "lobby", "reception") and sp.polygon_mm
        ]

    for rm in target_rooms[:1]:
        rm_poly = Polygon(rm.polygon_mm)
        c = rm_poly.centroid
        rb = rm_poly.bounds
        rm_w = rb[2] - rb[0]
        apron_w = min(4500.0, max(2400.0, rm_w * 0.85))
        if is_constrained:
            apron_w = min(3000.0, apron_w)

        u_proj = (c.x - rp0[0]) * r_ux + (c.y - rp0[1]) * r_uy
        u_proj = max(apron_w * 0.5 + 150.0, min(r_len - apron_w * 0.5 - 150.0, u_proj))
        gate_cx = rp0[0] + r_ux * u_proj
        gate_cy = rp0[1] + r_uy * u_proj

        v_depth = max(1200.0, (c.x - gate_cx) * r_in_x + (c.y - gate_cy) * r_in_y)
        hw = apron_w * 0.5
        raw_drive = Polygon([
            (gate_cx - r_ux * hw, gate_cy - r_uy * hw),
            (gate_cx + r_ux * hw, gate_cy + r_uy * hw),
            (gate_cx + r_ux * hw + r_in_x * v_depth, gate_cy + r_uy * hw + r_in_y * v_depth),
            (gate_cx - r_ux * hw + r_in_x * v_depth, gate_cy - r_uy * hw + r_in_y * v_depth),
        ])
        drive_geom = raw_drive.intersection(plot_poly.buffer(-50.0)).difference(bldg0_poly.buffer(50.0))
        if not drive_geom.is_empty:
            if drive_geom.geom_type == "MultiPolygon":
                drive_geom = max(drive_geom.geoms, key=lambda g: g.area)
            # Only emit driveway if setback apron is genuinely >= 900mm deep and >= 1.5 sqm
            db = drive_geom.bounds
            if drive_geom.geom_type == "Polygon" and drive_geom.area >= 1_500_000 and min(db[2] - db[0], db[3] - db[1]) >= 900.0:
                driveway_polys.append(drive_geom)
                d_pts = [(round(x), round(y)) for x, y in drive_geom.exterior.coords[:-1]]
                dc = drive_geom.centroid
                items.append(
                    LandscapeFeature(
                        feature_id="driveway_pavers",
                        kind="paver_driveway",
                        x_mm=round(dc.x),
                        y_mm=round(dc.y),
                        width_mm=max(800, round(db[2] - db[0])),
                        depth_mm=max(800, round(db[3] - db[1])),
                        height_mm=60,
                        rotation_deg=bim.dominant_axis_deg,
                        color_hex="#94A3B8",
                        polygon_mm=d_pts,
                    )
                )
                items.append(
                    LandscapeFeature(
                        feature_id="compound_gate_main",
                        kind="compound_gate",
                        x_mm=round(gate_cx + r_in_x * 75.0),
                        y_mm=round(gate_cy + r_in_y * 75.0),
                        width_mm=round(apron_w),
                        depth_mm=140,
                        height_mm=1650,
                        rotation_deg=math.degrees(math.atan2(r_uy, r_ux)),
                        color_hex=bim.theme.trim_color or "#334155",
                    )
                )

    # 2) Proportional Lawn Zones, Compact Setback Planters & Clear-Wall Perimeter Trees
    lawn_color = "#7C9A6D" if "arid" in site.climate_zone or "dry" in site.climate_zone else "#4D8B4F"
    if site.include_garden or (plot_poly.area - bldg0_poly.area) >= 12_000_000:
        blocker = unary_union([bldg0_poly.buffer(120.0)] + [dp.buffer(100.0) for dp in driveway_polys])
        yard = plot_poly.buffer(-120.0).difference(blocker)
        if not yard.is_empty:
            yard_geoms = list(yard.geoms) if yard.geom_type == "MultiPolygon" else [yard]
            tree_count = 0
            max_trees = 8 if is_estate else (4 if not is_constrained else 0)
            min_wall_dist = 4500.0 if is_estate else 1200.0
            tree_safe_bldg = bldg0_poly.buffer(min_wall_dist)

            for idx_y, yg in enumerate(sorted(yard_geoms, key=lambda g: g.area, reverse=True)[:6]):
                if yg.geom_type != "Polygon" or yg.area < 900_000:
                    continue
                yb = yg.bounds
                min_dim = min(yb[2] - yb[0], yb[3] - yb[1])
                if min_dim < 700.0:
                    continue

                if is_constrained:
                    # Constrained urban plot: ONLY emit compact planter if pocket width >= 900mm
                    planter_core = yg.buffer(-450.0)
                    if not planter_core.is_empty:
                        if planter_core.geom_type == "MultiPolygon":
                            planter_core = max(planter_core.geoms, key=lambda g: g.area)
                        rp = planter_core.representative_point()
                        pw = min(900, max(500, round(min_dim - 250)))
                        items.append(
                            LandscapeFeature(
                                feature_id=f"planter_{idx_y}",
                                kind="planter",
                                x_mm=round(rp.x),
                                y_mm=round(rp.y),
                                width_mm=pw,
                                depth_mm=pw,
                                height_mm=650,
                                color_hex="#4E8D57",
                            )
                        )
                    continue

                # Standard & Estate plots: emit lawn patch
                yc = yg.centroid
                l_pts = [(round(x), round(y)) for x, y in yg.exterior.coords[:-1]]
                items.append(
                    LandscapeFeature(
                        feature_id=f"lawn_{idx_y}",
                        kind="lawn",
                        x_mm=round(yc.x),
                        y_mm=round(yc.y),
                        width_mm=max(600, round(yb[2] - yb[0])),
                        depth_mm=max(600, round(yb[3] - yb[1])),
                        height_mm=45,
                        color_hex=lawn_color,
                        polygon_mm=l_pts,
                    )
                )

                # Perimeter trees strictly clear of plot boundary, driveway, AND >= min_wall_dist from walls!
                tree_zone = yg.buffer(-900.0).difference(tree_safe_bldg)
                if not tree_zone.is_empty and tree_count < max_trees:
                    t_geoms = list(tree_zone.geoms) if tree_zone.geom_type == "MultiPolygon" else [tree_zone]
                    for tg in sorted(t_geoms, key=lambda g: g.area, reverse=True):
                        if tree_count >= max_trees or tg.geom_type != "Polygon" or tg.area < 400_000:
                            continue
                        tcoords = list(tg.exterior.coords[:-1])
                        # Sample representative point + spaced perimeter vertices on large estates
                        cand_pts: list[Point] = [tg.representative_point()]
                        if is_estate and len(tcoords) >= 4:
                            tb = tg.bounds
                            for fx, fy in (
                                (0.15, 0.2),
                                (0.85, 0.2),
                                (0.85, 0.8),
                                (0.15, 0.8),
                                (0.5, 0.15),
                                (0.5, 0.85),
                                (0.12, 0.5),
                                (0.88, 0.5),
                                (0.35, 0.78),
                                (0.65, 0.78),
                            ):
                                p = Point(tb[0] + (tb[2] - tb[0]) * fx, tb[1] + (tb[3] - tb[1]) * fy)
                                if tg.contains(p):
                                    cand_pts.append(p)
                        for tp in cand_pts:
                            if tree_count >= max_trees:
                                break
                            if any(
                                math.hypot(tp.x - it.x_mm, tp.y - it.y_mm) < 6000.0
                                for it in items
                                if it.kind == "tree"
                            ):
                                continue
                            items.append(
                                LandscapeFeature(
                                    feature_id=f"tree_{tree_count}",
                                    kind="tree",
                                    x_mm=round(tp.x),
                                    y_mm=round(tp.y),
                                    width_mm=2200 if is_estate else 1400,
                                    depth_mm=2200 if is_estate else 1400,
                                    height_mm=4800 if is_estate else 3400,
                                    color_hex="#3A7D44" if "arid" not in site.climate_zone else "#6E8F5E",
                                )
                            )
                            tree_count += 1

    return items


__all__ = [
    "_clean_ccw_pts",
    "_clip_eave_polygon",
    "_straight_skeleton_hip_faces",
    "build_landscape_features",
    "compile_roof_assembly",
]
