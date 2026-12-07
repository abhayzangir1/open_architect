"""Tier-2 Deep Physics Pack Orchestrator (CalculiX, EnergyPlus, Radiance, CONTAM) + Crash-Recovery Journal."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.schema import RealizedBIM, SiteSpec
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

Tier2Engine = Literal["energyplus", "radiance", "contam", "calculix"]
Tier2Status = Literal["queued", "running", "completed", "deck_generated_native_unavailable", "failed"]

_CITY_LOCATIONS: dict[str, tuple[str, float, float, float, float]] = {
    "bengaluru": ("Bengaluru_IND", 12.9716, 77.5946, 5.5, 920.0),
    "delhi_ncr": ("Delhi_IND", 28.6139, 77.2090, 5.5, 216.0),
    "mumbai": ("Mumbai_IND", 19.0760, 72.8777, 5.5, 14.0),
    "chennai": ("Chennai_IND", 13.0827, 80.2707, 5.5, 6.0),
    "hyderabad": ("Hyderabad_IND", 17.3850, 78.4867, 5.5, 505.0),
    "pune": ("Pune_IND", 18.5204, 73.8567, 5.5, 560.0),
    "us_national_avg": ("KansasCity_USA", 39.0997, -94.5786, -6.0, 270.0),
    "us_high_cost": ("SanFrancisco_USA", 37.7749, -122.4194, -8.0, 16.0),
    "us_hot_dry": ("Phoenix_USA", 33.4484, -112.0740, -7.0, 331.0),
    "us_cold_north": ("Chicago_USA", 41.8781, -87.6298, -6.0, 181.0),
}


@dataclass(slots=True)
class Tier2JobRecord:
    job_id: str
    engine: Tier2Engine
    status: Tier2Status
    work_dir: str
    output_metrics: dict[str, Any]
    created_at_utc: str
    updated_at_utc: str


def find_py312_tier2_executable() -> str | None:
    """Locate isolated Python 3.12 runtime for openstudio/frads (which stop at cp312/cp313)."""
    candidates = [
        Path("tier2_py312/Scripts/python.exe"),
        Path("tier2_py312/bin/python"),
    ]
    for c in candidates:
        if c.exists():
            return str(c.resolve())
    return shutil.which("python3.12")


def _get_wall_pts(bim: RealizedBIM, wall_id: str) -> list[tuple[int, int]] | None:
    w = bim.walls.get(wall_id)
    if not w:
        return None
    vmap = bim.vertices.get(w.level_id, {})
    va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
    if va is None or vb is None:
        for vm in bim.vertices.values():
            va = va or vm.get(w.v_start)
            vb = vb or vm.get(w.v_end)
    if va is None or vb is None:
        return None
    return discretize_wall_curve(
        (va.x_mm, va.y_mm),
        (vb.x_mm, vb.y_mm),
        kind=w.kind,
        arc_center_mm=w.arc_center_mm,
        arc_radius_mm=w.arc_radius_mm,
        arc_ccw=w.arc_ccw,
        spline_ctrl_mm=w.spline_ctrl_mm,
    )


def generate_energyplus_idf(
    bim: RealizedBIM,
    out_idf: Path,
    *,
    site: SiteSpec | None = None,
) -> Path:
    """Generate real EnergyPlus 24.2 IDF input deck from RealizedBIM zones, walls, slabs, and OpeningHost windows."""
    out_idf.parent.mkdir(parents=True, exist_ok=True)
    city_key = (site.city_index_key if site else "bengaluru").lower()
    city_name, lat, lon, tz, elev = _CITY_LOCATIONS.get(city_key, _CITY_LOCATIONS["bengaluru"])
    north_deg = float(site.north_angle_deg) if site else 0.0
    climate = (site.climate_zone if site else "temperate").lower()
    glazing_u = 1.9 if "us_" in city_key or "cold" in climate else 2.8
    glazing_shgc = 0.28 if "hot" in climate else 0.35

    lines: list[str] = [
        "Version,24.2;",
        f"Building,AgenticAECStudio,{north_deg:.1f},Suburbs,0.04,0.4,FullExterior,25,6;",
        f"Site:Location,{city_name},{lat:.4f},{lon:.4f},{tz:.1f},{elev:.1f};",
        "Material,Masonry_230mm,MediumRough,0.23,0.72,1800,840,0.9,0.7,0.7;",
        "Material,Partition_115mm,MediumSmooth,0.115,0.65,1600,840,0.9,0.6,0.6;",
        "Material,RCC_Slab_150mm,MediumRough,0.15,1.75,2400,880,0.9,0.65,0.65;",
        f"WindowMaterial:SimpleGlazingSystem,Glazing_Spec,{glazing_u:.2f},{glazing_shgc:.2f},0.72;",
        "Construction,ExtWall_230mm,Masonry_230mm;",
        "Construction,IntPart_115mm,Partition_115mm;",
        "Construction,RoofSlab_150mm,RCC_Slab_150mm;",
        "Construction,FloorSlab_150mm,RCC_Slab_150mm;",
        "Construction,Glazing_Dbl,Glazing_Spec;",
    ]

    max_floor_idx = max((sp.floor_index for sp in bim.spaces.values() if sp.room_type != "ots"), default=0)

    # Index openings by wall_id
    openings_by_wall: dict[str, list[Any]] = {}
    for op in bim.openings.values():
        if op.opening_type in {"window", "ventilator", "sliding_door"}:
            openings_by_wall.setdefault(op.wall_id, []).append(op)

    walls_by_space: dict[str, list[str]] = {}
    for wid, w in bim.walls.items():
        if w.left_space_id:
            walls_by_space.setdefault(w.left_space_id, []).append(wid)
        if w.right_space_id:
            walls_by_space.setdefault(w.right_space_id, []).append(wid)

    for sid, sp in bim.spaces.items():
        if sp.room_type == "ots":
            continue
        z0 = sp.z_min_mm / 1000.0
        z1 = sp.z_max_mm / 1000.0
        ceil_h = max(2.4, z1 - z0)
        vol = max(10.0, sp.area_sqm * ceil_h)
        lines.append(f"Zone,{sid},0,0,0,0,1,1,{ceil_h:.3f},{vol:.3f};")

        pts = sp.polygon_mm
        if len(pts) >= 3:
            # Floor surface (outward normal -Z -> clockwise in XY)
            fl_pts = list(reversed(pts))
            fl_coords = ", ".join(f"{x / 1000.0:.3f},{y / 1000.0:.3f},{z0:.3f}" for x, y in fl_pts)
            bc_floor = "Ground" if sp.floor_index == 0 else "Adiabatic"
            lines.append(
                f"BuildingSurface:Detailed,{sid}_Floor,Floor,FloorSlab_150mm,{sid},,{bc_floor},,SunExposed,NoWind,0.0,{len(fl_pts)},{fl_coords};"
            )
            # Roof / Ceiling surface
            rf_coords = ", ".join(f"{x / 1000.0:.3f},{y / 1000.0:.3f},{z1:.3f}" for x, y in pts)
            is_top = sp.floor_index >= max_floor_idx
            surf_type = "Roof" if is_top else "Ceiling"
            bc_top = "Outdoors" if is_top else "Adiabatic"
            sun_top = "SunExposed" if is_top else "NoSun"
            wind_top = "WindExposed" if is_top else "NoWind"
            lines.append(
                f"BuildingSurface:Detailed,{sid}_Top,{surf_type},RoofSlab_150mm,{sid},,{bc_top},,{sun_top},{wind_top},0.0,{len(pts)},{rf_coords};"
            )

        # Wall surfaces from DCEL walls (or polygon edges fallback)
        sp_wids = sp.wall_ids or walls_by_space.get(sid, [])
        if sp_wids:
            for wid in sp_wids:
                w = bim.walls.get(wid)
                if not w or w.wall_type == "open_bay":
                    continue
                wpts = _get_wall_pts(bim, wid)
                if not wpts or len(wpts) < 2:
                    continue
                is_ext = (
                    w.left_space_id is None
                    or w.right_space_id is None
                    or (w.left_space_id in bim.spaces and bim.spaces[w.left_space_id].room_type == "ots")
                    or (w.right_space_id in bim.spaces and bim.spaces[w.right_space_id].room_type == "ots")
                )
                constr = "ExtWall_230mm" if is_ext else "IntPart_115mm"
                bc = "Outdoors" if is_ext else "Adiabatic"
                sun = "SunExposed" if is_ext else "NoSun"
                wind = "WindExposed" if is_ext else "NoWind"
                p_a, p_b = wpts[0], wpts[-1]
                surf_name = f"{sid}_Wall_{wid}"
                wz0, wz1 = w.z_min_mm / 1000.0, w.z_max_mm / 1000.0
                w_coords = (
                    f"{p_a[0]/1000.0:.3f},{p_a[1]/1000.0:.3f},{wz1:.3f}, "
                    f"{p_a[0]/1000.0:.3f},{p_a[1]/1000.0:.3f},{wz0:.3f}, "
                    f"{p_b[0]/1000.0:.3f},{p_b[1]/1000.0:.3f},{wz0:.3f}, "
                    f"{p_b[0]/1000.0:.3f},{p_b[1]/1000.0:.3f},{wz1:.3f}"
                )
                lines.append(
                    f"BuildingSurface:Detailed,{surf_name},Wall,{constr},{sid},,{bc},,{sun},{wind},0.5,4,{w_coords};"
                )

                # Fenestration surfaces hosted on this wall
                if is_ext:
                    for op in openings_by_wall.get(wid, []):
                        center, tan, _ = eval_curve_at_u(wpts, op.u_pos)
                        half_w = (op.width_mm * 0.5) / 1000.0
                        cx_m, cy_m = center[0] / 1000.0, center[1] / 1000.0
                        tx, ty = tan[0], tan[1]
                        x1, y1 = cx_m - tx * half_w, cy_m - ty * half_w
                        x2, y2 = cx_m + tx * half_w, cy_m + ty * half_w
                        fz0 = wz0 + (op.sill_mm / 1000.0)
                        fz1 = min(wz1 - 0.05, fz0 + (op.height_mm / 1000.0))
                        if fz1 <= fz0 + 0.05:
                            continue
                        f_coords = (
                            f"{x1:.3f},{y1:.3f},{fz1:.3f}, "
                            f"{x1:.3f},{y1:.3f},{fz0:.3f}, "
                            f"{x2:.3f},{y2:.3f},{fz0:.3f}, "
                            f"{x2:.3f},{y2:.3f},{fz1:.3f}"
                        )
                        lines.append(
                            f"FenestrationSurface:Detailed,{sid}_{op.opening_id},Window,Glazing_Dbl,{surf_name},,,,0.5,4,{f_coords};"
                        )
        elif len(pts) >= 3:
            for idx in range(len(pts)):
                pa, pb = pts[idx], pts[(idx + 1) % len(pts)]
                surf_name = f"{sid}_EdgeWall_{idx}"
                w_coords = (
                    f"{pa[0]/1000.0:.3f},{pa[1]/1000.0:.3f},{z1:.3f}, "
                    f"{pa[0]/1000.0:.3f},{pa[1]/1000.0:.3f},{z0:.3f}, "
                    f"{pb[0]/1000.0:.3f},{pb[1]/1000.0:.3f},{z0:.3f}, "
                    f"{pb[0]/1000.0:.3f},{pb[1]/1000.0:.3f},{z1:.3f}"
                )
                lines.append(
                    f"BuildingSurface:Detailed,{surf_name},Wall,ExtWall_230mm,{sid},,Outdoors,,SunExposed,WindExposed,0.5,4,{w_coords};"
                )

    out_idf.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_idf


def generate_radiance_scene(bim: RealizedBIM, out_rad: Path) -> Path:
    """Generate Radiance .rad scene geometry & glazing polygons from RealizedBIM walls/openings."""
    out_rad.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Agentic AEC Studio Radiance Scene",
        "void plastic wall_plaster 0 0 5 0.72 0.70 0.66 0.02 0.05",
        "void glass clear_glazing 0 0 3 0.78 0.78 0.78",
    ]
    for wid, w in bim.walls.items():
        if w.wall_type == "open_bay":
            continue
        pts = _get_wall_pts(bim, wid)
        if not pts:
            continue
        z0, z1 = w.z_min_mm / 1000.0, w.z_max_mm / 1000.0
        for idx in range(len(pts) - 1):
            x0, y0 = pts[idx][0] / 1000.0, pts[idx][1] / 1000.0
            x1, y1 = pts[idx + 1][0] / 1000.0, pts[idx + 1][1] / 1000.0
            lines.append(
                f"wall_plaster polygon {wid}_{idx}\n0\n0\n12\n"
                f"  {x0:.3f} {y0:.3f} {z0:.3f}\n  {x1:.3f} {y1:.3f} {z0:.3f}\n"
                f"  {x1:.3f} {y1:.3f} {z1:.3f}\n  {x0:.3f} {y0:.3f} {z1:.3f}"
            )

    for oid, op in bim.openings.items():
        if op.opening_type not in {"window", "ventilator", "sliding_door"}:
            continue
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        pts = _get_wall_pts(bim, w.wall_id)
        if not pts:
            continue
        center, tan, _ = eval_curve_at_u(pts, op.u_pos)
        half_w = (op.width_mm * 0.5) / 1000.0
        cx_m, cy_m = center[0] / 1000.0, center[1] / 1000.0
        x0, y0 = cx_m - tan[0] * half_w, cy_m - tan[1] * half_w
        x1, y1 = cx_m + tan[0] * half_w, cy_m + tan[1] * half_w
        z0 = (w.z_min_mm + op.sill_mm) / 1000.0
        z1 = min(w.z_max_mm / 1000.0, z0 + op.height_mm / 1000.0)
        lines.append(
            f"clear_glazing polygon {oid}\n0\n0\n12\n"
            f"  {x0:.3f} {y0:.3f} {z0:.3f}\n  {x1:.3f} {y1:.3f} {z0:.3f}\n"
            f"  {x1:.3f} {y1:.3f} {z1:.3f}\n  {x0:.3f} {y0:.3f} {z1:.3f}"
        )

    out_rad.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_rad


def generate_radiance_sky_and_sensors(
    bim: RealizedBIM,
    work_dir: Path,
    *,
    site: SiteSpec | None = None,
) -> tuple[Path, Path, list[str]]:
    """Generate self-contained Radiance sky dome (.rad) and room workplane sensor grid (.pts)."""
    _ = site
    work_dir.mkdir(parents=True, exist_ok=True)
    sky_rad = work_dir / "sky.rad"
    sky_rad.write_text(
        (
            "# Self-contained Radiance Sky & Ground Dome\n"
            "void glow sky_glow\n"
            "0\n"
            "0\n"
            "4 18.0 19.0 21.0 0\n\n"
            "sky_glow source sky_dome\n"
            "0\n"
            "0\n"
            "4 0 0 1 180\n\n"
            "void glow ground_glow\n"
            "0\n"
            "0\n"
            "4 3.2 3.0 2.8 0\n\n"
            "ground_glow source ground_dome\n"
            "0\n"
            "0\n"
            "4 0 0 -1 180\n"
        ),
        encoding="utf-8",
    )

    pts_lines: list[str] = []
    sensor_ids: list[str] = []
    for sid, sp in bim.spaces.items():
        if sp.room_type == "ots" or len(sp.polygon_mm) < 3:
            continue
        c = Polygon(sp.polygon_mm).centroid
        z_wp_m = sp.z_min_mm / 1000.0 + 0.85
        pts_lines.append(f"{c.x / 1000.0:.3f} {c.y / 1000.0:.3f} {z_wp_m:.3f} 0 0 1")
        sensor_ids.append(sid)
    if not pts_lines:
        pts_lines.append("0.000 0.000 0.850 0 0 1")
        sensor_ids.append("origin")

    pts_file = work_dir / "sensors.pts"
    pts_file.write_text("\n".join(pts_lines) + "\n", encoding="utf-8")
    return sky_rad, pts_file, sensor_ids


def generate_contam_prj(bim: RealizedBIM, out_prj: Path) -> Path:
    """Generate NIST CONTAM .prj multi-zone airflow network & opening paths from RealizedBIM."""
    out_prj.parent.mkdir(parents=True, exist_ok=True)
    zone_ids: dict[str, int] = {}
    zone_lines: list[str] = []
    for sp in bim.spaces.values():
        if sp.room_type == "ots":
            continue
        zid = len(zone_ids) + 1
        zone_ids[sp.space_id] = zid
        h_m = max(2.4, (sp.z_max_mm - sp.z_min_mm) / 1000.0)
        vol_m3 = max(10.0, sp.area_sqm * h_m)
        z_base_m = sp.z_min_mm / 1000.0
        zone_lines.append(f"{zid} 0 {sp.space_id} {vol_m3:.1f} 24.0 {z_base_m:.2f}")

    path_lines: list[str] = []
    pid = 1
    for oid, op in bim.openings.items():
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        area_m2 = (op.width_mm / 1000.0) * (op.height_mm / 1000.0)
        z_mid_m = (w.z_min_mm + op.sill_mm + op.height_mm * 0.5) / 1000.0
        za = zone_ids.get(w.left_space_id or "", -1)
        zb = zone_ids.get(w.right_space_id or "", -1)
        if za == -1 and zb == -1:
            continue
        if za == -1:
            za, zb = zb, -1
        elem_id = 1 if "door" in op.opening_type else 2
        path_lines.append(f"{pid} {za} {zb} {elem_id} {area_m2:.3f} {z_mid_m:.2f} ! {oid} ({op.opening_type})")
        pid += 1

    for wid, w in bim.walls.items():
        if w.wall_type != "open_bay":
            continue
        za = zone_ids.get(w.left_space_id or "", -1)
        zb = zone_ids.get(w.right_space_id or "", -1)
        if za == -1 and zb == -1:
            continue
        if za == -1:
            za, zb = zb, -1
        area_m2 = max(1.0, (w.length_mm / 1000.0) * max(2.4, (w.z_max_mm - w.z_min_mm) / 1000.0))
        z_mid_m = ((w.z_min_mm + w.z_max_mm) * 0.5) / 1000.0
        path_lines.append(f"{pid} {za} {zb} 1 {area_m2:.3f} {z_mid_m:.2f} ! {wid} (open_bay)")
        pid += 1

    prj_lines = [
        "ContamW 3.4 0",
        f"! Agentic AEC Studio Multi-Zone Network ({len(zone_lines)} zones, {len(path_lines)} airflow paths)",
        "! airflow elements",
        "1 plr_orifice door_opening 0.65 0.50",
        "2 plr_orifice window_opening 0.62 0.50",
        "! zones",
        *zone_lines,
        "! airflow paths",
        *path_lines,
        "* end project",
    ]
    out_prj.write_text("\n".join(prj_lines) + "\n", encoding="utf-8")
    return out_prj


def generate_calculix_inp(bim: RealizedBIM, out_inp: Path) -> Path:
    """Generate CalculiX ccx 3D shell/beam FEA .inp deck from RealizedBIM slabs, slab_voids, columns & beams."""
    out_inp.parent.mkdir(parents=True, exist_ok=True)

    void_polys_m = [
        Polygon([(px / 1000.0, py / 1000.0) for px, py in sv.polygon_mm])
        for sv in bim.slab_voids.values()
        if len(sv.polygon_mm) >= 3
    ]
    levels_sorted = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    slab_t_m = (
        max((lv.slab_thickness_mm for lv in levels_sorted), default=150) / 1000.0
    )

    node_map: dict[tuple[int, int, int], int] = {}
    nodes_list: list[tuple[int, float, float, float]] = []

    def _get_nid(x_m: float, y_m: float, z_m: float) -> int:
        key = (round(x_m * 1000), round(y_m * 1000), round(z_m * 1000))
        if key not in node_map:
            nid = len(nodes_list) + 1
            node_map[key] = nid
            nodes_list.append((nid, x_m, y_m, z_m))
        return node_map[key]

    slab_elems: list[tuple[int, int, int, int, int]] = []
    col_elems: list[tuple[int, int, int]] = []
    beam_elems: list[tuple[int, int, int]] = []
    support_nids: set[int] = set()

    non_ots_spaces = [sp for sp in bim.spaces.values() if sp.room_type != "ots" and len(sp.polygon_mm) >= 3]
    if non_ots_spaces:
        # Build shell slab mesh per level (or roof/floor slab) over actual space polygons excluding slab_voids
        level_groups: dict[str, list[Any]] = {}
        for sp in non_ots_spaces:
            level_groups.setdefault(sp.level_id, []).append(sp)

        for lv_id, sp_list in sorted(level_groups.items()):
            lv = bim.levels.get(lv_id)
            z_slab_m = (lv.z_top_mm / 1000.0) if lv else (max(sp.z_max_mm for sp in sp_list) / 1000.0)
            polys_m = [Polygon([(x / 1000.0, y / 1000.0) for x, y in sp.polygon_mm]).buffer(0) for sp in sp_list]
            fp_union = unary_union(polys_m)
            minx, miny, maxx, maxy = fp_union.bounds
            nx = max(2, min(8, math.ceil((maxx - minx) / 2.0)))
            ny = max(2, min(8, math.ceil((maxy - miny) / 2.0)))
            xs = [minx + (maxx - minx) * i / nx for i in range(nx + 1)]
            ys = [miny + (maxy - miny) * j / ny for j in range(ny + 1)]
            for i in range(nx):
                for j in range(ny):
                    x0, x1 = xs[i], xs[i + 1]
                    y0, y1 = ys[j], ys[j + 1]
                    cpt = Point((x0 + x1) * 0.5, (y0 + y1) * 0.5)
                    if not fp_union.buffer(0.05).contains(cpt):
                        continue
                    if any(vp.contains(cpt) for vp in void_polys_m):
                        continue
                    n1 = _get_nid(x0, y0, z_slab_m)
                    n2 = _get_nid(x1, y0, z_slab_m)
                    n3 = _get_nid(x1, y1, z_slab_m)
                    n4 = _get_nid(x0, y1, z_slab_m)
                    slab_elems.append((len(slab_elems) + len(col_elems) + len(beam_elems) + 1, n1, n2, n3, n4))

        # Add real ColumnNode elements
        z_base_min = min((lv.z_base_mm / 1000.0 for lv in levels_sorted), default=0.0)
        for col in bim.columns.values():
            cx_m, cy_m = col.x_mm / 1000.0, col.y_mm / 1000.0
            cfloors = sorted(set(col.floors or [0]))
            if levels_sorted:
                for fidx in cfloors:
                    matching = [lv for lv in levels_sorted if lv.floor_index == fidx]
                    if not matching:
                        continue
                    lv = matching[0]
                    nb = _get_nid(cx_m, cy_m, lv.z_base_mm / 1000.0)
                    nt = _get_nid(cx_m, cy_m, lv.z_top_mm / 1000.0)
                    if lv.z_base_mm / 1000.0 <= z_base_min + 0.05:
                        support_nids.add(nb)
                    if nb != nt:
                        eid = len(slab_elems) + len(col_elems) + len(beam_elems) + 1
                        col_elems.append((eid, nb, nt))
            else:
                nb = _get_nid(cx_m, cy_m, col.z_min_mm / 1000.0)
                nt = _get_nid(cx_m, cy_m, col.z_max_mm / 1000.0)
                support_nids.add(nb)
                if nb != nt:
                    eid = len(slab_elems) + len(col_elems) + len(beam_elems) + 1
                    col_elems.append((eid, nb, nt))

        # Add real BeamSegment elements from engineering_package
        eng_beams = bim.engineering_package.structural_beams if bim.engineering_package else []
        for bm in eng_beams:
            matching = [lv for lv in levels_sorted if lv.floor_index == bm.floor_index]
            z_bm = (matching[0].z_top_mm / 1000.0) if matching else 3.15
            na = _get_nid(bm.x1_mm / 1000.0, bm.y1_mm / 1000.0, z_bm)
            nb = _get_nid(bm.x2_mm / 1000.0, bm.y2_mm / 1000.0, z_bm)
            if na != nb:
                eid = len(slab_elems) + len(col_elems) + len(beam_elems) + 1
                beam_elems.append((eid, na, nb))

    # Fallback if BIM has 0 spaces/elements
    if not slab_elems:
        n1 = _get_nid(0.0, 0.0, 0.0)
        n2 = _get_nid(5.0, 0.0, 0.0)
        n3 = _get_nid(5.0, 4.0, 0.0)
        n4 = _get_nid(0.0, 4.0, 0.0)
        slab_elems.append((1, n1, n2, n3, n4))
        support_nids.update({n1, n2})

    if not support_nids and nodes_list:
        min_z = min(z for _, _, _, z in nodes_list)
        support_nids = {nid for nid, _, _, z in nodes_list if abs(z - min_z) < 0.05}
        if not support_nids:
            support_nids = {nodes_list[0][0], nodes_list[min(1, len(nodes_list) - 1)][0]}

    lines: list[str] = [
        "*HEADING",
        f"Agentic AEC Studio CalculiX Frame/Slab Deck ({len(slab_elems)} shells, {len(col_elems)} cols, {len(beam_elems)} beams)",
        "*NODE, NSET=NALL",
    ]
    for nid, x, y, z in nodes_list:
        lines.append(f"{nid}, {x:.3f}, {y:.3f}, {z:.3f}")

    lines.append("*ELEMENT, TYPE=S4, ELSET=SLAB")
    for eid, n1, n2, n3, n4 in slab_elems:
        lines.append(f"{eid}, {n1}, {n2}, {n3}, {n4}")

    if col_elems:
        lines.append("*ELEMENT, TYPE=B31, ELSET=COLS")
        for eid, n1, n2 in col_elems:
            lines.append(f"{eid}, {n1}, {n2}")

    if beam_elems:
        lines.append("*ELEMENT, TYPE=B31, ELSET=BEAMS")
        for eid, n1, n2 in beam_elems:
            lines.append(f"{eid}, {n1}, {n2}")

    lines.extend(
        [
            "*SHELL SECTION, ELSET=SLAB, MATERIAL=M25",
            f"{slab_t_m:.3f}",
        ]
    )
    if col_elems:
        lines.extend(["*BEAM SECTION, ELSET=COLS, MATERIAL=M25, SECTION=RECT", "0.30, 0.30"])
    if beam_elems:
        lines.extend(["*BEAM SECTION, ELSET=BEAMS, MATERIAL=M25, SECTION=RECT", "0.23, 0.40"])

    lines.extend(
        [
            "*MATERIAL, NAME=M25",
            "*ELASTIC",
            "25000000.0, 0.2",
            "*DENSITY",
            "2500.0",
            "*BOUNDARY",
        ]
    )
    for snid in sorted(support_nids):
        lines.append(f"{snid}, 1, 6")

    lines.extend(
        [
            "*STEP",
            "*STATIC",
            "*DLOAD",
            "SLAB, P, -6.25",
            "*NODE PRINT, NSET=NALL",
            "U",
            "*END STEP",
        ]
    )

    out_inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_inp


class Tier2JobJournal:
    """Durable JSONL/file crash-recovery journal for long-running Tier-2 physics jobs."""

    def __init__(self, journal_dir: Path) -> None:
        self.journal_dir = journal_dir
        self.journal_dir.mkdir(parents=True, exist_ok=True)

    def submit_and_run(
        self,
        bim: RealizedBIM,
        engine: Tier2Engine,
        *,
        site: SiteSpec | None = None,
    ) -> Tier2JobRecord:
        jid = uuid.uuid4().hex[:12]
        wdir = self.journal_dir / jid
        wdir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(UTC).isoformat()

        if engine == "energyplus":
            deck = generate_energyplus_idf(bim, wdir / "in.idf", site=site)
            native_bin = shutil.which("energyplus")
        elif engine == "calculix":
            deck = generate_calculix_inp(bim, wdir / "model.inp")
            native_bin = shutil.which("ccx")
        elif engine == "radiance":
            deck = generate_radiance_scene(bim, wdir / "scene.rad")
            sky_rad, pts_file, sensor_ids = generate_radiance_sky_and_sensors(bim, wdir, site=site)
            native_bin = shutil.which("rtrace")
        else:
            deck = generate_contam_prj(bim, wdir / "airflow.prj")
            native_bin = shutil.which("contamx3")

        metrics: dict[str, Any] = {
            "deck_path": str(deck),
            "native_binary_found": bool(native_bin),
            "zones_exported": sum(1 for sp in bim.spaces.values() if sp.room_type != "ots"),
            "openings_exported": len(bim.openings),
            "columns_exported": len(bim.columns),
            "slab_voids_modeled": len(bim.slab_voids),
        }
        if engine == "radiance":
            metrics["sky_path"] = str(sky_rad)
            metrics["sensors_path"] = str(pts_file)

        status: Tier2Status
        if native_bin:
            if engine == "calculix":
                proc = subprocess.run(
                    [native_bin, "-i", str(deck.with_suffix(""))],
                    cwd=wdir,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=180,
                )
                rc = proc.returncode
            elif engine == "energyplus":
                proc = subprocess.run(
                    [native_bin, "-d", str(wdir), str(deck)],
                    cwd=wdir,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=180,
                )
                rc = proc.returncode
            elif engine == "contam":
                proc = subprocess.run(
                    [native_bin, str(deck)],
                    cwd=wdir,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=180,
                )
                rc = proc.returncode
            else:
                oconv_bin = shutil.which("oconv")
                if not oconv_bin:
                    rc = 1
                    metrics["error"] = "oconv executable not found alongside rtrace"
                else:
                    oct_path = wdir / "scene.oct"
                    oconv_proc = subprocess.run(
                        [oconv_bin, str(sky_rad), str(deck)],
                        cwd=wdir,
                        capture_output=True,
                        check=False,
                        timeout=120,
                    )
                    if oconv_proc.returncode != 0 or not oconv_proc.stdout:
                        rc = oconv_proc.returncode or 1
                        metrics["stderr"] = (
                            oconv_proc.stderr.decode("utf-8", errors="replace")[:500]
                            if isinstance(oconv_proc.stderr, bytes)
                            else str(oconv_proc.stderr or "")[:500]
                        )
                    else:
                        oct_path.write_bytes(oconv_proc.stdout)
                        rtrace_proc = subprocess.run(
                            [native_bin, "-I", "-h", "-ab", "2", "-aa", "0.1", "-ad", "512", str(oct_path)],
                            cwd=wdir,
                            input=pts_file.read_text(encoding="utf-8"),
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=120,
                        )
                        rc = rtrace_proc.returncode
                        if rc == 0:
                            lux_by_space: dict[str, float] = {}
                            out_lines = [ln.strip() for ln in rtrace_proc.stdout.splitlines() if ln.strip()]
                            for sid_k, ln in zip(sensor_ids, out_lines):
                                parts = ln.split()
                                if len(parts) >= 3:
                                    try:
                                        r_v, g_v, b_v = float(parts[0]), float(parts[1]), float(parts[2])
                                        lux = 179.0 * (0.265 * r_v + 0.670 * g_v + 0.065 * b_v)
                                        lux_by_space[sid_k] = round(lux, 1)
                                    except ValueError:
                                        pass
                            metrics["octree_path"] = str(oct_path)
                            metrics["room_illuminance_lux"] = lux_by_space
                            if lux_by_space:
                                metrics["mean_illuminance_lux"] = round(
                                    sum(lux_by_space.values()) / len(lux_by_space), 1
                                )
                        else:
                            metrics["stderr"] = (rtrace_proc.stderr or "")[:500]
            metrics["exit_code"] = rc
            metrics["mode"] = "native_solver_executed"
            status = "completed" if rc == 0 else "failed"
        else:
            metrics["mode"] = "deck_generated_native_unavailable"
            status = "deck_generated_native_unavailable"

        rec = Tier2JobRecord(
            job_id=jid,
            engine=engine,
            status=status,
            work_dir=str(wdir),
            output_metrics=metrics,
            created_at_utc=now,
            updated_at_utc=datetime.now(UTC).isoformat(),
        )
        (wdir / "job.json").write_text(
            json.dumps(
                {
                    "job_id": rec.job_id,
                    "engine": rec.engine,
                    "status": rec.status,
                    "output_metrics": rec.output_metrics,
                    "created_at_utc": rec.created_at_utc,
                    "updated_at_utc": rec.updated_at_utc,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return rec
