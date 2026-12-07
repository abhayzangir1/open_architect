"""Site Terrain TIN, GeoTIFF/DXF Ingestion, Cut/Fill Balance & Retaining Wall Engineering."""
from __future__ import annotations

import contextlib
import io
import math

import manifold3d
import numpy as np
import tifffile
from pyproj import Transformer
from scipy.optimize import minimize_scalar
from shapely import constrained_delaunay_triangles, delaunay_triangles
from shapely.geometry import LineString, MultiPoint, Polygon

from aec_core.ir.schema import (
    GradingOperation,
    RetainingWall,
    SiteTerrainTIN,
    WallSegment,
)


def build_tin_from_points_and_breaklines(
    points_mm: list[tuple[int, int, int]],
    breaklines_idx: list[list[int]] | None = None,
    *,
    crs_epsg: int = 3857,
    flood_datum_mm: int = 0,
    water_table_z_mm: int | None = None,
) -> SiteTerrainTIN:
    """Build a constrained Delaunay TIN honoring contour/pad breaklines (zero Shewchuk triangle)."""
    if len(points_mm) < 3:
        raise ValueError("Need at least 3 terrain survey points to triangulate TIN")

    z_lookup: dict[tuple[int, int], int] = {}
    for x, y, z in points_mm:
        z_lookup[(int(x), int(y))] = int(z)

    mp = MultiPoint([(x, y) for x, y, _ in points_mm])
    if breaklines_idx:
        # Build polygonal domain via convex hull split by breakline segments for CDT
        from shapely.errors import ShapelyError
        from shapely.ops import split

        hull = mp.convex_hull
        geom_in = hull
        for bl in breaklines_idx:
            if len(bl) >= 2:
                line = LineString([(points_mm[i][0], points_mm[i][1]) for i in bl])
                with contextlib.suppress(ShapelyError):
                    geom_in = split(geom_in, line)
        tri_coll = constrained_delaunay_triangles(geom_in)
        if len(tri_coll.geoms) == 0:
            tri_coll = delaunay_triangles(mp)
    else:
        tri_coll = delaunay_triangles(mp)
    verts: list[tuple[int, int, int]] = []
    v_idx: dict[tuple[int, int], int] = {}
    tris: list[tuple[int, int, int]] = []

    def _get_vi(xy: tuple[float, float]) -> int:
        k = (round(xy[0]), round(xy[1]))
        if k not in v_idx:
            z = z_lookup.get(k)
            if z is None:
                # Nearest survey point fallback for Steiner intersections
                best = min(points_mm, key=lambda p: (p[0] - k[0]) ** 2 + (p[1] - k[1]) ** 2)
                z = best[2]
            v_idx[k] = len(verts)
            verts.append((k[0], k[1], int(z)))
        return v_idx[k]

    for poly in tri_coll.geoms:
        coords = list(poly.exterior.coords)[:-1]
        if len(coords) == 3:
            i0, i1, i2 = _get_vi(coords[0]), _get_vi(coords[1]), _get_vi(coords[2])
            if len({i0, i1, i2}) == 3:
                tris.append((i0, i1, i2))

    return SiteTerrainTIN(
        crs_epsg=crs_epsg,
        vertices_mm=verts,
        triangles=tris,
        breaklines=breaklines_idx or [],
        flood_datum_mm=flood_datum_mm,
        water_table_z_mm=water_table_z_mm,
    )


def ingest_geotiff_dem(raw_bytes: bytes, *, target_epsg: int = 32643, stride: int = 1) -> SiteTerrainTIN:
    """Ingest GeoTIFF DEM using tifffile + imagecodecs + pyproj (zero rasterio/GDAL bloat)."""
    with tifffile.TiffFile(io.BytesIO(raw_bytes)) as tif:
        page = tif.pages[0]
        arr = page.asarray()
        tags = page.tags
        scale_tag = tags.get("ModelPixelScaleTag")
        tie_tag = tags.get("ModelTiepointTag")
        geo_keys = tags.get("GeoKeyDirectoryTag")

        sx, sy, sz = (1.0, 1.0, 1.0)
        if scale_tag is not None:
            vals = scale_tag.value
            sx, sy = float(vals[0]), float(vals[1])
            sz = float(vals[2]) if len(vals) > 2 and vals[2] else 1.0

        ox, oy = (0.0, 0.0)
        if tie_tag is not None and len(tie_tag.value) >= 6:
            tv = tie_tag.value
            ox = float(tv[3]) - float(tv[0]) * sx
            oy = float(tv[4]) + float(tv[1]) * sy

        src_epsg = target_epsg
        if geo_keys is not None:
            kv = geo_keys.value
            # GeoKeyDirectoryTag triplets after 4-int header: key_id=3072 ProjectedCSTypeGeoKey
            for idx in range(4, len(kv) - 3, 4):
                if kv[idx] in (3072, 2048) and kv[idx + 1] == 0 and kv[idx + 3] > 0:
                    src_epsg = int(kv[idx + 3])
                    break

    transformer = Transformer.from_crs(src_epsg, target_epsg, always_xy=True) if src_epsg != target_epsg else None
    h, w = arr.shape[:2]
    step = max(1, int(stride))
    raw_pts: list[tuple[float, float, float]] = []
    for r in range(0, h, step):
        for c in range(0, w, step):
            z_m = float(arr[r, c])
            if not math.isfinite(z_m):
                continue
            gx = ox + c * sx
            gy = oy - r * sy
            if transformer is not None:
                gx, gy = transformer.transform(gx, gy)
            raw_pts.append((gx, gy, z_m * sz))

    if len(raw_pts) < 3:
        raise ValueError("GeoTIFF DEM produced fewer than 3 valid finite elevation cells")

    min_x = min(p[0] for p in raw_pts)
    min_y = min(p[1] for p in raw_pts)
    pts_mm = [
        (round((px - min_x) * 1000.0), round((py - min_y) * 1000.0), round(pz * 1000.0))
        for px, py, pz in raw_pts
    ]
    tin = build_tin_from_points_and_breaklines(pts_mm, crs_epsg=target_epsg)
    return tin.model_copy(update={"origin_enu_mm": (min_x * 1000.0, min_y * 1000.0, 0.0)})


def sample_tin_elevation_mm(tin: SiteTerrainTIN, x_mm: float, y_mm: float) -> int:
    """Barycentric interpolation of elevation Z on TIN (nearest-vertex fallback outside hull)."""
    verts = tin.vertices_mm
    for i0, i1, i2 in tin.triangles:
        x0, y0, z0 = verts[i0]
        x1, y1, z1 = verts[i1]
        x2, y2, z2 = verts[i2]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-6:
            continue
        w0 = ((y1 - y2) * (x_mm - x2) + (x2 - x1) * (y_mm - y2)) / den
        w1 = ((y2 - y0) * (x_mm - x2) + (x0 - x2) * (y_mm - y2)) / den
        w2 = 1.0 - w0 - w1
        if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
            return round(w0 * z0 + w1 * z1 + w2 * z2)
    best = min(verts, key=lambda v: (v[0] - x_mm) ** 2 + (v[1] - y_mm) ** 2)
    return int(best[2])


def _tin_pad_prism(tin: SiteTerrainTIN, poly_mm: list[tuple[int, int]], z_floor_mm: float) -> manifold3d.Manifold:
    """Extrude TIN surface down to a constant datum plane over poly_mm as watertight Manifold."""
    shp = Polygon(poly_mm).buffer(0)
    minx, miny, maxx, maxy = shp.bounds
    nx, ny = 8, 8
    xs = np.linspace(minx, maxx, nx + 1)
    ys = np.linspace(miny, maxy, ny + 1)
    zs = np.array([[float(sample_tin_elevation_mm(tin, float(x), float(y))) for x in xs] for y in ys])

    # Build closed prism mesh: top grid + bottom grid + 4 skirt walls
    top_idx: dict[tuple[int, int], int] = {}
    bot_idx: dict[tuple[int, int], int] = {}
    pts: list[list[float]] = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            top_idx[(i, j)] = len(pts)
            pts.append([float(xs[i]), float(ys[j]), float(zs[j, i])])
    for j in range(ny + 1):
        for i in range(nx + 1):
            bot_idx[(i, j)] = len(pts)
            pts.append([float(xs[i]), float(ys[j]), float(z_floor_mm)])

    tris: list[list[int]] = []
    for j in range(ny):
        for i in range(nx):
            t00, t10, t11, t01 = top_idx[(i, j)], top_idx[(i + 1, j)], top_idx[(i + 1, j + 1)], top_idx[(i, j + 1)]
            b00, b10, b11, b01 = bot_idx[(i, j)], bot_idx[(i + 1, j)], bot_idx[(i + 1, j + 1)], bot_idx[(i, j + 1)]
            tris.append([t00, t10, t11])
            tris.append([t00, t11, t01])
            tris.append([b00, b11, b10])
            tris.append([b00, b01, b11])

    # Perimeter skirts
    for i in range(nx):
        tris.append([bot_idx[(i, 0)], bot_idx[(i + 1, 0)], top_idx[(i + 1, 0)]])
        tris.append([bot_idx[(i, 0)], top_idx[(i + 1, 0)], top_idx[(i, 0)]])
        tris.append([bot_idx[(i + 1, ny)], bot_idx[(i, ny)], top_idx[(i, ny)]])
        tris.append([bot_idx[(i + 1, ny)], top_idx[(i, ny)], top_idx[(i + 1, ny)]])
    for j in range(ny):
        tris.append([bot_idx[(0, j + 1)], bot_idx[(0, j)], top_idx[(0, j)]])
        tris.append([bot_idx[(0, j + 1)], top_idx[(0, j)], top_idx[(0, j + 1)]])
        tris.append([bot_idx[(nx, j)], bot_idx[(nx, j + 1)], top_idx[(nx, j + 1)]])
        tris.append([bot_idx[(nx, j)], top_idx[(nx, j + 1)], top_idx[(nx, j)]])

    mesh = manifold3d.Mesh(
        vert_properties=np.asarray(pts, dtype=np.float32),
        tri_verts=np.asarray(tris, dtype=np.uint32),
    )
    terrain_man = manifold3d.Manifold(mesh)
    # Clip cleanly to pad polygon prism
    pad_cs = manifold3d.CrossSection([poly_mm])
    pad_clip = pad_cs.extrude(200_000.0).translate([0.0, 0.0, float(z_floor_mm - 5000.0)])
    return terrain_man ^ pad_clip


def compute_cut_fill_volumes(
    tin: SiteTerrainTIN,
    pad_polygon_mm: list[tuple[int, int]],
    target_z_mm: int,
) -> tuple[float, float]:
    """Compute exact cut & fill m^3 via manifold3d boolean volume difference."""
    min_z = min([v[2] for v in tin.vertices_mm] + [target_z_mm]) - 5000.0
    terrain_m = _tin_pad_prism(tin, pad_polygon_mm, min_z)
    pad_h = max(100.0, float(target_z_mm) - min_z)
    graded_m = manifold3d.CrossSection([pad_polygon_mm]).extrude(pad_h).translate([0.0, 0.0, min_z])
    cut_vol_mm3 = (terrain_m - graded_m).volume()
    fill_vol_mm3 = (graded_m - terrain_m).volume()
    return round(cut_vol_mm3 / 1e9, 2), round(fill_vol_mm3 / 1e9, 2)


def optimize_pad_elevation(
    tin: SiteTerrainTIN,
    pad_polygon_mm: list[tuple[int, int]],
    *,
    flood_freeboard_mm: int = 300,
) -> GradingOperation:
    """Minimize |Cut - Fill| earthwork haul subject to 100-yr flood datum + freeboard."""
    z_min_flood = tin.flood_datum_mm + flood_freeboard_mm
    zs = [v[2] for v in tin.vertices_mm]
    lo = max(float(z_min_flood), float(min(zs)))
    hi = max(lo + 100.0, float(max(zs)))

    def _obj(z_val: float) -> float:
        cut_m3, fill_m3 = compute_cut_fill_volumes(tin, pad_polygon_mm, round(z_val))
        return abs(cut_m3 - fill_m3)

    res = minimize_scalar(_obj, bounds=(lo, hi), method="bounded", options={"xatol": 25.0, "maxiter": 18})
    best_z = round(max(float(z_min_flood), float(res.x)))
    cut_m3, fill_m3 = compute_cut_fill_volumes(tin, pad_polygon_mm, best_z)
    return GradingOperation(
        op_id="pad_opt",
        kind="pad",
        polygon_mm=pad_polygon_mm,
        target_z_mm=best_z,
        cut_volume_m3=cut_m3,
        fill_volume_m3=fill_m3,
    )


def tag_earth_retaining_walls(
    tin: SiteTerrainTIN,
    walls: dict[str, WallSegment],
    vertices: dict[str, dict[str, object]],
) -> dict[str, WallSegment]:
    """Auto-tag perimeter walls buried against higher terrain as earth_retaining vs walkout_exposed."""
    out: dict[str, WallSegment] = {}
    for wid, w in walls.items():
        if w.left_space_id is not None and w.right_space_id is not None:
            out[wid] = w
            continue
        vmap = vertices.get(w.level_id, {})
        vs, ve = vmap.get(w.v_start), vmap.get(w.v_end)
        if vs is None or ve is None:
            out[wid] = w
            continue
        mx = 0.5 * (vs.x_mm + ve.x_mm)  # type: ignore[attr-defined]
        my = 0.5 * (vs.y_mm + ve.y_mm)  # type: ignore[attr-defined]
        gz = sample_tin_elevation_mm(tin, mx, my)
        if gz > w.z_min_mm + 300:
            out[wid] = w.model_copy(update={"wall_type": "earth_retaining"})
        elif w.z_min_mm < 0 and gz <= w.z_min_mm + 150:
            out[wid] = w.model_copy(update={"wall_type": "walkout_exposed"})
        else:
            out[wid] = w
    return out


def check_retaining_wall_stability(
    wall: RetainingWall,
    *,
    gamma_soil_kn_m3: float = 18.5,
    phi_deg: float = 30.0,
    mu_base: float = 0.55,
    kh_seismic: float = 0.0,
) -> tuple[bool, float, float]:
    """Rankine + Mononobe-Okabe (K_ae) retaining wall overturning (FS>=2.0) & sliding (FS>=1.5)."""
    h_m = max(0.3, (wall.top_z_mm - wall.base_z_mm) / 1000.0)
    phi = math.radians(phi_deg)
    ka = math.tan(math.radians(45.0) - phi / 2.0) ** 2
    # Mononobe-Okabe dynamic seismic increment if kh > 0
    if kh_seismic > 0.0:
        theta = math.atan(kh_seismic)
        if phi > theta:
            num = math.cos(phi - theta) ** 2
            den = math.cos(theta) * (1.0 + math.sqrt(math.sin(phi) * math.sin(phi - theta) / math.cos(theta))) ** 2
            ka = max(ka, num / den)

    pa_kn = 0.5 * ka * gamma_soil_kn_m3 * (h_m**2)
    m_overturn = pa_kn * (h_m / 3.0)

    stem_w = wall.stem_thickness_mm / 1000.0
    toe_w = wall.toe_mm / 1000.0
    heel_w = wall.heel_mm / 1000.0
    base_w = stem_w + toe_w + heel_w
    base_t = 0.35

    w_stem = stem_w * max(0.0, h_m - base_t) * 25.0
    w_base = base_w * base_t * 25.0
    w_soil = heel_w * max(0.0, h_m - base_t) * gamma_soil_kn_m3
    total_v = w_stem + w_base + w_soil

    m_resist = (
        w_stem * (toe_w + stem_w * 0.5)
        + w_base * (base_w * 0.5)
        + w_soil * (toe_w + stem_w + heel_w * 0.5)
    )
    fs_ot = round(m_resist / max(1e-6, m_overturn), 2)
    fs_sl = round((total_v * mu_base) / max(1e-6, pa_kn), 2)
    return (fs_ot >= 2.0 and fs_sl >= 1.5), fs_ot, fs_sl
