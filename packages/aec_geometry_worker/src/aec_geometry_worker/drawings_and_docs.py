"""ISO/AIA 21+ Layer DXF Exporter (ezdxf) & Multi-Sheet A3 GFC Vector PDF Generator (ReportLab)."""
from __future__ import annotations

import contextlib
import io
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import ezdxf
from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.blocks_registry import get_block_spec_for_item
from aec_core.ir.schema import (
    EngineeringPackage,
    LevelBand,
    RealizedBIM,
    SiteSpec,
    SpaceVolume,
)
from aec_core.solver.engineering_layers import ensure_engineering_package
from ezdxf.enums import TextEntityAlignment
from reportlab.lib import colors
from reportlab.lib.pagesizes import A3, landscape
from reportlab.lib.units import mm
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

from aec_geometry_worker.boq_export import (
    TwoTierCostSummary,
    _default_site_from_bim,
    compute_finishes_ffe_schedule,
    compute_two_tier_cost,
)
from aec_geometry_worker.sections_svg import _camera_basis

_DXF_TEXT_CONTROL_CHARS = str.maketrans({chr(i): " " for i in range(32)})


def _sanitize_dxf_text(val: Any) -> str:
    cleaned = str(val or "").translate(_DXF_TEXT_CONTROL_CHARS).replace("\x7f", " ")
    return " ".join(cleaned.split())[:120]


def export_bim_to_dxf_bytes(
    site: SiteSpec | None,
    bim: RealizedBIM,
    project_id: str = "aec_project",
) -> bytes:
    """Compile RealizedBIM into an ISO/AIA 21+ layer AutoCAD R2018 DXF with double-line hatched walls, swings, furniture, grids & MEP."""
    eff_site = site or _default_site_from_bim(bim)
    eng = ensure_engineering_package(eff_site, bim)

    doc = ezdxf.new("R2018", setup=True)
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()

    # 21+ ISO / AIA Layers
    layers = [
        ("A-SITE", 3),
        ("A-SETBACK", 2),
        ("A-WALL-EXT", 7),
        ("A-WALL-INT", 8),
        ("A-WALL-PRPT", 9),
        ("A-WALL-HATCH", 252),
        ("A-DOOR", 30),
        ("A-GLAZ", 4),
        ("A-ANNO-TAG", 40),
        ("A-STAIR", 6),
        ("A-FURN", 9),
        ("A-ANNO-TEXT", 7),
        ("A-ANNO-DIMS", 1),
        ("A-ROOF-OTLN", 6),
        ("A-TITLE", 5),
        ("S-GRID", 1),
        ("S-COLS", 1),
        ("S-BEAM", 6),
        ("S-FOOTING", 3),
        ("M-PLUMB-WATER", 4),
        ("M-PLUMB-SEWER", 32),
        ("E-ELEC-LIGHT", 2),
        ("E-ELEC-PWR", 10),
    ]
    for name, color in layers:
        if name not in doc.layers:
            doc.layers.add(name, color=color)

    plot_xs = [p[0] for p in eff_site.plot_polygon_mm]
    plot_ys = [p[1] for p in eff_site.plot_polygon_mm]
    min_px = min(plot_xs) if plot_xs else 0
    max_px = max(plot_xs) if plot_xs else 10000
    min_py = min(plot_ys) if plot_ys else 0
    max_py = max(plot_ys) if plot_ys else 10000
    sheet_dx = max(16000, (max_px - min_px) + 6000)

    levels_ordered = sorted(bim.levels.values(), key=lambda lv: lv.floor_index)
    if not levels_ordered:
        levels_ordered = [LevelBand(level_id="L0", floor_index=0, label="Ground Floor", z_base_mm=0, z_top_mm=3150)]

    openings_by_wall: dict[str, list] = {}
    for op in bim.openings.values():
        openings_by_wall.setdefault(op.wall_id, []).append(op)

    for idx_lv, lv in enumerate(levels_ordered):
        fidx = lv.floor_index
        ox = idx_lv * sheet_dx
        vmap = bim.vertices.get(lv.level_id, {})

        # Site & Buildable Envelope
        if len(eff_site.plot_polygon_mm) >= 3:
            msp.add_lwpolyline([(x + ox, y) for x, y in eff_site.plot_polygon_mm], close=True, dxfattribs={"layer": "A-SITE"})
        if bim.buildable_envelope_mm and len(bim.buildable_envelope_mm) >= 3:
            msp.add_lwpolyline([(x + ox, y) for x, y in bim.buildable_envelope_mm], close=True, dxfattribs={"layer": "A-SETBACK"})

        # Structural Grid S-GRID
        _draw_dxf_structural_grid(msp, eng, ox, min_px, max_px, min_py, max_py)

        # Title
        title_y = min_py - 1400
        msp.add_text(
            f"{_sanitize_dxf_text(lv.label).upper()} PLAN (SCALE 1:100 @ MM)",
            height=340,
            dxfattribs={"layer": "A-TITLE"},
        ).set_placement((ox, title_y), align=TextEntityAlignment.LEFT)

        # Double-line masonry wall piers split around openings + Hatch
        for wid, w in bim.walls.items():
            if w.level_id != lv.level_id:
                continue
            va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
            if not va or not vb:
                continue
            if w.wall_type == "open_bay":
                msp.add_line((va.x_mm + ox, va.y_mm), (vb.x_mm + ox, vb.y_mm), dxfattribs={"layer": "S-BEAM"})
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
            layer = "A-WALL-PRPT" if w.wall_type == "parapet" else ("A-WALL-EXT" if w.thickness_mm >= 200 else "A-WALL-INT")
            ht = max(50.0, w.thickness_mm * 0.5)

            if w.kind == "line" or len(pts) <= 2:
                x1, y1 = va.x_mm + ox, va.y_mm
                x2, y2 = vb.x_mm + ox, vb.y_mm
                dx, dy = x2 - x1, y2 - y1
                length = math.hypot(dx, dy)
                if length < 5:
                    continue
                ux, uy = dx / length, dy / length
                nx, ny = -uy, ux

                cuts = sorted(
                    (
                        max(0.0, op.u_pos * length - op.width_mm * 0.5),
                        min(length, op.u_pos * length + op.width_mm * 0.5),
                    )
                    for op in openings_by_wall.get(wid, [])
                )
                merged_cuts: list[tuple[float, float]] = []
                for s_d, e_d in cuts:
                    if merged_cuts and s_d <= merged_cuts[-1][1]:
                        merged_cuts[-1] = (merged_cuts[-1][0], max(merged_cuts[-1][1], e_d))
                    else:
                        merged_cuts.append((s_d, e_d))
                cursor = 0.0
                piers: list[tuple[float, float]] = []
                for s_d, e_d in merged_cuts:
                    if s_d > cursor + 20.0:
                        piers.append((cursor, s_d))
                    cursor = max(cursor, e_d)
                if length > cursor + 20.0:
                    piers.append((cursor, length))

                for p_s, p_e in piers:
                    ax, ay = x1 + ux * p_s, y1 + uy * p_s
                    bx, by = x1 + ux * p_e, y1 + uy * p_e
                    poly_pts = [
                        (ax + nx * ht, ay + ny * ht),
                        (bx + nx * ht, by + ny * ht),
                        (bx - nx * ht, by - ny * ht),
                        (ax - nx * ht, ay - ny * ht),
                    ]
                    msp.add_lwpolyline(poly_pts, close=True, dxfattribs={"layer": layer})
                    if w.thickness_mm >= 200:
                        with contextlib.suppress(Exception):
                            hatch = msp.add_hatch(dxfattribs={"layer": "A-WALL-HATCH"})
                            hatch.set_pattern_fill("ANSI31", scale=45.0, angle=45.0)
                            hatch.paths.add_polyline_path(poly_pts, is_closed=True)
            else:
                # Curved double-line wall outline
                left_side: list[tuple[float, float]] = []
                right_side: list[tuple[float, float]] = []
                for pi in range(len(pts)):
                    p_prev = pts[max(0, pi - 1)]
                    p_next = pts[min(len(pts) - 1, pi + 1)]
                    tdx, tdy = float(p_next[0] - p_prev[0]), float(p_next[1] - p_prev[1])
                    tl = max(1.0, math.hypot(tdx, tdy))
                    nx, ny = -tdy / tl, tdx / tl
                    left_side.append((pts[pi][0] + ox + nx * ht, pts[pi][1] + ny * ht))
                    right_side.append((pts[pi][0] + ox - nx * ht, pts[pi][1] + ny * ht))
                msp.add_lwpolyline(left_side + list(reversed(right_side)), close=True, dxfattribs={"layer": layer})

        # Doors & Windows with Swings, Glazing Rails & Joinery Tags
        for op in bim.openings.values():
            w = bim.walls.get(op.wall_id)
            if not w or w.level_id != lv.level_id:
                continue
            va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
            if not va or not vb:
                continue
            pts = discretize_wall_curve((va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm), kind=w.kind)
            c_mm, tan, norm = eval_curve_at_u(pts, op.u_pos)
            cx, cy = c_mm[0] + ox, c_mm[1]
            ux, uy = tan
            nx, ny = norm
            hw = op.width_mm * 0.5
            ht = w.thickness_mm * 0.5
            tag = op.schedule_tag or eng.opening_tags.get(op.opening_id, "")

            if "door" in op.opening_type:
                hinge = (cx - ux * hw, cy - uy * hw)
                sgn = 1 if op.swing_sign >= 0 else -1
                tip = (hinge[0] + nx * op.width_mm * sgn, hinge[1] + ny * op.width_mm * sgn)
                msp.add_line(hinge, tip, dxfattribs={"layer": "A-DOOR"})
                ang0 = math.degrees(math.atan2(uy, ux))
                ang1 = math.degrees(math.atan2(ny * sgn, nx * sgn))
                sa, ea = (ang0, ang1) if sgn > 0 else (ang1, ang0)
                msp.add_arc(center=hinge, radius=op.width_mm, start_angle=sa, end_angle=ea, dxfattribs={"layer": "A-DOOR"})
                if tag:
                    msp.add_text(_sanitize_dxf_text(tag), height=130, dxfattribs={"layer": "A-ANNO-TAG"}).set_placement(
                        (cx + nx * (ht + 240) * sgn, cy + ny * (ht + 240) * sgn),
                        align=TextEntityAlignment.MIDDLE_CENTER,
                    )
            else:
                p_a = (cx - ux * hw, cy - uy * hw)
                p_b = (cx + ux * hw, cy + uy * hw)
                msp.add_line(p_a, p_b, dxfattribs={"layer": "A-GLAZ"})
                msp.add_line((p_a[0] + nx * ht * 0.65, p_a[1] + ny * ht * 0.65), (p_b[0] + nx * ht * 0.65, p_b[1] + ny * ht * 0.65), dxfattribs={"layer": "A-GLAZ"})
                msp.add_line((p_a[0] - nx * ht * 0.65, p_a[1] - ny * ht * 0.65), (p_b[0] - nx * ht * 0.65, p_b[1] - ny * ht * 0.65), dxfattribs={"layer": "A-GLAZ"})
                if tag:
                    msp.add_text(_sanitize_dxf_text(tag), height=130, dxfattribs={"layer": "A-ANNO-TAG"}).set_placement(
                        (cx + nx * (ht + 260), cy + ny * (ht + 260)),
                        align=TextEntityAlignment.MIDDLE_CENTER,
                    )

        # Spaces & Room Labels + Stair Symbology
        lv_spaces = [sp for sp in bim.spaces.values() if sp.level_id == lv.level_id and len(sp.polygon_mm) >= 3]
        for sp in lv_spaces:
            cx = sum(p[0] for p in sp.polygon_mm) / len(sp.polygon_mm) + ox
            cy = sum(p[1] for p in sp.polygon_mm) / len(sp.polygon_mm)
            msp.add_text(
                f"{_sanitize_dxf_text(sp.label)} ({sp.area_sqm:.1f} m2)",
                height=180,
                dxfattribs={"layer": "A-ANNO-TEXT"},
            ).set_placement((cx, cy), align=TextEntityAlignment.MIDDLE_CENTER)

        for core in bim.cores.values():
            if fidx in core.floors or fidx == 0:
                sx0 = ox + core.x_mm - core.width_mm * 0.5
                sx1 = ox + core.x_mm + core.width_mm * 0.5
                sy0 = core.y_mm - core.length_mm * 0.5
                sy1 = core.y_mm + core.length_mm * 0.5
                msp.add_lwpolyline([(sx0, sy0), (sx1, sy0), (sx1, sy1), (sx0, sy1)], close=True, dxfattribs={"layer": "A-STAIR"})
                n_t = max(6, core.num_risers // 2)
                for ti in range(1, n_t):
                    ty = sy0 + (sy1 - sy0) * (ti / n_t)
                    msp.add_line((sx0, ty), (sx1, ty), dxfattribs={"layer": "A-STAIR"})

        # Multi-part Furniture 2D Primitives on A-FURN
        for item in bim.furniture.values():
            if item.level_id != lv.level_id:
                continue
            spec = get_block_spec_for_item(item)
            if spec and spec.primitives_2d:
                rad = math.radians(item.rotation_deg)
                c, s = math.cos(rad), math.sin(rad)
                hw, hd = item.width_mm * 0.5, item.depth_mm * 0.5
                for prim in spec.primitives_2d:
                    if prim.kind == "rect" and len(prim.coords) >= 4:
                        rx, ry, rw, rd = prim.coords[:4]
                        pts_l = [(rx - hw, ry - hd), (rx + rw - hw, ry - hd), (rx + rw - hw, ry + rd - hd), (rx - hw, ry + rd - hd)]
                        pts_w = [(item.x_mm + ox + px * c - py * s, item.y_mm + py * c + px * s) for px, py in pts_l]
                        msp.add_lwpolyline(pts_w, close=True, dxfattribs={"layer": "A-FURN"})
                    elif prim.kind == "circle" and len(prim.coords) >= 3:
                        lcx, lcy, r_mm = prim.coords[:3]
                        lx, ly = lcx - hw, lcy - hd
                        msp.add_circle((item.x_mm + ox + lx * c - ly * s, item.y_mm + ly * c + lx * s), radius=max(10.0, r_mm), dxfattribs={"layer": "A-FURN"})
            else:
                hw, hd = item.width_mm * 0.5, item.depth_mm * 0.5
                msp.add_lwpolyline(
                    [(ox + item.x_mm - hw, item.y_mm - hd), (ox + item.x_mm + hw, item.y_mm - hd), (ox + item.x_mm + hw, item.y_mm + hd), (ox + item.x_mm - hw, item.y_mm + hd)],
                    close=True,
                    dxfattribs={"layer": "A-FURN"},
                )

        # Columns S-COLS
        for col in bim.columns.values():
            if fidx in col.floors:
                hw, hd = col.width_mm * 0.5, col.depth_mm * 0.5
                cx, cy = col.x_mm + ox, col.y_mm
                msp.add_lwpolyline([(cx - hw, cy - hd), (cx + hw, cy - hd), (cx + hw, cy + hd), (cx - hw, cy + hd)], close=True, dxfattribs={"layer": "S-COLS"})

        # Beams, Footings, Plumbing & Electrical layers
        _draw_dxf_engineering_layers(msp, ox, fidx, eng)

        # Overall exterior linear dimensions A-ANNO-DIMS
        if lv_spaces:
            pts_f = [p for sp in lv_spaces for p in sp.polygon_mm]
            fx0, fx1 = min(p[0] for p in pts_f) + ox, max(p[0] for p in pts_f) + ox
            fy0, fy1 = min(p[1] for p in pts_f), max(p[1] for p in pts_f)
            if fx1 - fx0 > 300:
                dim_h = msp.add_linear_dim(base=(fx0, fy0 - 800), p1=(fx0, fy0), p2=(fx1, fy0), angle=0, dimstyle="EZDXF", dxfattribs={"layer": "A-ANNO-DIMS"})
                dim_h.render()
            if fy1 - fy0 > 300:
                dim_v = msp.add_linear_dim(base=(fx0 - 800, fy0), p1=(fx0, fy0), p2=(fx0, fy1), angle=90, dimstyle="EZDXF", dxfattribs={"layer": "A-ANNO-DIMS"})
                dim_v.render()

    # Roof Outline A-ROOF-OTLN on Ground Sheet
    for rf in bim.roofs.values():
        if len(rf.footprint_mm) >= 3:
            msp.add_lwpolyline(rf.footprint_mm, close=True, dxfattribs={"layer": "A-ROOF-OTLN"})

    # Joinery Schedule CAD Table
    if eng.joinery_schedule:
        sched_ox = max(1, len(levels_ordered)) * sheet_dx
        _draw_dxf_joinery_table(msp, eng, sched_ox, max_py)

    psp = doc.paperspace()
    psp.add_lwpolyline([(0, 0), (420, 0), (420, 297), (0, 297)], close=True)
    psp.add_text(f"AGENTIC AEC STUDIO - {_sanitize_dxf_text(project_id)}", height=6).set_placement((15, 20))

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")


def _draw_dxf_structural_grid(
    msp: Any, eng: EngineeringPackage, ox: float, min_px: int, max_px: int, min_py: int, max_py: int
) -> None:
    y_bot, y_top = min_py - 800, max_py + 800
    x_lft, x_rgt = min_px - 800, max_px + 800
    for gr in eng.structural_grids:
        if gr.axis == "X":
            gx = gr.coord_mm + ox
            msp.add_line((gx, y_bot), (gx, y_top), dxfattribs={"layer": "S-GRID"})
            msp.add_circle((gx, y_top + 300), 260, dxfattribs={"layer": "S-GRID"})
            msp.add_text(_sanitize_dxf_text(gr.label), height=200, dxfattribs={"layer": "S-GRID"}).set_placement(
                (gx, y_top + 300), align=TextEntityAlignment.MIDDLE_CENTER
            )
        else:
            gy = gr.coord_mm
            msp.add_line((x_lft + ox, gy), (x_rgt + ox, gy), dxfattribs={"layer": "S-GRID"})
            msp.add_circle((x_lft + ox - 300, gy), 260, dxfattribs={"layer": "S-GRID"})
            msp.add_text(_sanitize_dxf_text(gr.label), height=200, dxfattribs={"layer": "S-GRID"}).set_placement(
                (x_lft + ox - 300, gy), align=TextEntityAlignment.MIDDLE_CENTER
            )


def _draw_dxf_engineering_layers(msp: Any, ox: float, fidx: int, eng: EngineeringPackage) -> None:
    for bm in eng.beams:
        if bm.floor_index != fidx:
            continue
        msp.add_line((bm.x1_mm + ox, bm.y1_mm), (bm.x2_mm + ox, bm.y2_mm), dxfattribs={"layer": "S-BEAM"})
    if fidx == 0:
        for ft in eng.footings:
            if len(ft.polygon_mm) >= 3:
                msp.add_lwpolyline([(x + ox, y) for x, y in ft.polygon_mm], close=True, dxfattribs={"layer": "S-FOOTING"})
    for pipe in eng.plumbing_pipes:
        if pipe.floor_index != fidx:
            continue
        layer = "M-PLUMB-WATER" if pipe.system == "cold_water" else "M-PLUMB-SEWER"
        msp.add_line((pipe.x1_mm + ox, pipe.y1_mm), (pipe.x2_mm + ox, pipe.y2_mm), dxfattribs={"layer": layer})
    for pnode in eng.plumbing_nodes:
        if pnode.floor_index != fidx:
            continue
        layer = "M-PLUMB-WATER" if pnode.kind in ("cw_riser", "sump") else "M-PLUMB-SEWER"
        msp.add_circle((pnode.x_mm + ox, pnode.y_mm), 120, dxfattribs={"layer": layer})
    for ckt in eng.electrical_circuits:
        if ckt.floor_index != fidx or len(ckt.points_mm) < 2:
            continue
        layer = "E-ELEC-LIGHT" if ckt.kind == "lighting" else "E-ELEC-PWR"
        msp.add_lwpolyline([(x + ox, y) for x, y in ckt.points_mm], close=False, dxfattribs={"layer": layer})
    for enode in eng.electrical_nodes:
        if enode.floor_index != fidx:
            continue
        layer = "E-ELEC-LIGHT" if enode.kind in ("light", "fan", "switchboard") else "E-ELEC-PWR"
        msp.add_circle((enode.x_mm + ox, enode.y_mm), 95, dxfattribs={"layer": layer})


def _draw_dxf_joinery_table(msp: Any, eng: EngineeringPackage, ox: float, top_y: int) -> None:
    msp.add_text("DOOR & WINDOW JOINERY SCHEDULE", height=280, dxfattribs={"layer": "A-TITLE"}).set_placement(
        (ox, top_y), align=TextEntityAlignment.LEFT
    )
    headers = [("TAG", 0), ("TYPE", 1200), ("SIZE (MM)", 3000), ("SILL", 4700), ("QTY", 5700), ("AREA (SQM)", 6600)]
    y = top_y - 500
    for h_txt, dx in headers:
        msp.add_text(h_txt, height=160, dxfattribs={"layer": "A-ANNO-TEXT"}).set_placement((ox + dx, y), align=TextEntityAlignment.LEFT)
    y -= 350
    for row in eng.joinery_schedule:
        vals = [
            (row.tag, 0),
            (row.opening_type.replace("_", " ").upper(), 1200),
            (f"{row.width_mm}x{row.height_mm}", 3000),
            (str(row.sill_mm), 4700),
            (str(row.total_count), 5700),
            (f"{row.total_area_sqm:.2f}", 6600),
        ]
        for txt, dx in vals:
            msp.add_text(_sanitize_dxf_text(txt), height=150, dxfattribs={"layer": "A-ANNO-TEXT"}).set_placement((ox + dx, y), align=TextEntityAlignment.LEFT)
        y -= 340


def export_iso19650_dxf(
    bim: RealizedBIM,
    out_dxf_path: Path,
    *,
    project_id: str = "aec_project",
    site: SiteSpec | None = None,
) -> Path:
    """Export RealizedBIM to ISO/AIA 21+ layer R2018 DXF file."""
    out_dxf_path.parent.mkdir(parents=True, exist_ok=True)
    raw = export_bim_to_dxf_bytes(site, bim, project_id=project_id)
    out_dxf_path.write_bytes(raw)
    return out_dxf_path


# ---------------------------------------------------------------------------
# Multi-Sheet A3 GFC PDF Compiler (BSD ReportLab)
# ---------------------------------------------------------------------------

def _draw_wrapped_text(
    c: canvas.Canvas,
    x: float,
    y: float,
    text: str,
    font_name: str,
    font_size: float,
    max_width: float,
    line_height: float = 10.5,
    min_y: float = 30 * mm,
) -> float:
    c.setFont(font_name, font_size)
    lines = simpleSplit(str(text), font_name, font_size, max_width)
    for ln in lines:
        if y < min_y:
            break
        c.drawString(x, y, ln)
        y -= line_height
    return y


def _build_transform(
    fl_pts: list[tuple[int, int]],
    origin_x: float,
    origin_y: float,
    box_w: float,
    box_h: float,
) -> tuple[float, Callable[[float, float], tuple[float, float]]]:
    min_x = min(p[0] for p in fl_pts)
    max_x = max(p[0] for p in fl_pts)
    min_y = min(p[1] for p in fl_pts)
    max_y = max(p[1] for p in fl_pts)
    span_x = max(1000.0, float(max_x - min_x))
    span_y = max(1000.0, float(max_y - min_y))
    scale = min((box_w - 20 * mm) / span_x, (box_h - 20 * mm) / span_y)
    pad_x = origin_x + (box_w - span_x * scale) * 0.5
    pad_y = origin_y + (box_h - span_y * scale) * 0.5

    def tx(x_mm: float, y_mm: float) -> tuple[float, float]:
        return pad_x + (x_mm - min_x) * scale, pad_y + (y_mm - min_y) * scale

    return scale, tx


def _draw_sheet_frame(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    project_name: str,
    sheet_title: str,
    site: SiteSpec,
    bim: RealizedBIM | None,
    sheet_num: int,
    total_sheets: int,
) -> None:
    c.setStrokeColor(colors.HexColor("#1E293B"))
    c.setLineWidth(1.2)
    c.rect(12 * mm, 12 * mm, page_w - 24 * mm, page_h - 24 * mm)

    c.setFillColor(colors.HexColor("#FEF2F2"))
    c.rect(12 * mm, 12 * mm, page_w - 24 * mm, 14 * mm, fill=1, stroke=1)
    c.setFillColor(colors.HexColor("#991B1B"))
    c.setFont("Helvetica-Bold", 8.2)
    c.drawString(
        16 * mm,
        17.5 * mm,
        "SCHEMATIC CONCEPT ONLY — NOT FOR CONSTRUCTION OR STATUTORY SUBMISSION (REQUIRES LICENSED ARCHITECT & STRUCTURAL ENGINEER SIGN-OFF)",
    )

    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 11.5)
    c.drawString(16 * mm, page_h - 20 * mm, f"{project_name} — {sheet_title}")
    c.setFont("Helvetica", 8.2)
    c.setFillColor(colors.HexColor("#475569"))
    br = bim.branch_id.upper() if bim else "MAIN"
    rev = bim.revision_id if bim else 1
    c.drawString(
        16 * mm,
        page_h - 25 * mm,
        f"DCR Pack: {site.dcr_pack_id} | Vastu: {site.vastu_mode.upper()} | Soil: {site.soil_type} | Branch: {br} (Rev {rev}) | Sheet {sheet_num}/{total_sheets}",
    )


def _draw_plot_and_setback_outline(
    c: canvas.Canvas,
    site: SiteSpec,
    bim: RealizedBIM,
    tx: Callable[[float, float], tuple[float, float]],
) -> None:
    c.saveState()
    c.setDash(4, 3)
    c.setStrokeColor(colors.HexColor("#16A34A"))
    c.setLineWidth(1.0)
    if len(site.plot_polygon_mm) >= 3:
        p = c.beginPath()
        for i, (px, py) in enumerate(site.plot_polygon_mm):
            sx, sy = tx(px, py)
            p.moveTo(sx, sy) if i == 0 else p.lineTo(sx, sy)
        p.close()
        c.drawPath(p, stroke=1, fill=0)

    if bim.buildable_envelope_mm and len(bim.buildable_envelope_mm) >= 3:
        c.setStrokeColor(colors.HexColor("#F59E0B"))
        c.setLineWidth(0.7)
        p2 = c.beginPath()
        for i, (px, py) in enumerate(bim.buildable_envelope_mm):
            sx, sy = tx(px, py)
            p2.moveTo(sx, sy) if i == 0 else p2.lineTo(sx, sy)
        p2.close()
        c.drawPath(p2, stroke=1, fill=0)
    c.restoreState()


def _draw_north_arrow_and_scale(
    c: canvas.Canvas, na_x: float, na_y: float, north_angle_deg: float, scale: float
) -> None:
    c.saveState()
    c.translate(na_x, na_y)
    c.rotate(-north_angle_deg)
    c.setStrokeColor(colors.HexColor("#0F172A"))
    c.setFillColor(colors.HexColor("#0F172A"))
    c.circle(0, 0, 6.5 * mm, stroke=1, fill=0)
    c.line(0, -4.5 * mm, 0, 4.5 * mm)
    c.setFont("Helvetica-Bold", 7)
    c.drawCentredString(0, 7.5 * mm, "N")
    c.restoreState()

    # 2m scale bar
    bar_len = max(8 * mm, min(35 * mm, 2000.0 * scale))
    bx = na_x - 24 * mm
    by = na_y - 12 * mm
    c.setStrokeColor(colors.HexColor("#0F172A"))
    c.setLineWidth(1.0)
    c.rect(bx, by, bar_len, 2.0 * mm, stroke=1, fill=0)
    c.setFillColor(colors.HexColor("#0F172A"))
    c.rect(bx, by, bar_len * 0.5, 2.0 * mm, stroke=0, fill=1)
    c.setFont("Helvetica", 6.2)
    c.drawString(bx, by - 3.2 * mm, "0")
    c.drawRightString(bx + bar_len, by - 3.2 * mm, "2.0 m")


def _draw_floor_plan_vector(
    c: canvas.Canvas,
    lv: LevelBand,
    site: SiteSpec,
    bim: RealizedBIM,
    eng: EngineeringPackage,
    origin_x: float,
    origin_y: float,
    box_w: float,
    box_h: float,
) -> None:
    vmap = bim.vertices.get(lv.level_id, {})
    lv_spaces = [sp for sp in bim.spaces.values() if sp.level_id == lv.level_id and len(sp.polygon_mm) >= 3]
    pts = list(site.plot_polygon_mm) + [(v.x_mm, v.y_mm) for v in vmap.values()] + [p for sp in lv_spaces for p in sp.polygon_mm]
    if not pts:
        return
    scale, tx = _build_transform(pts, origin_x, origin_y, box_w, box_h)
    _draw_plot_and_setback_outline(c, site, bim, tx)

    # Room fills & labels
    for sp in lv_spaces:
        p = c.beginPath()
        for i, (px, py) in enumerate(sp.polygon_mm):
            sx, sy = tx(px, py)
            p.moveTo(sx, sy) if i == 0 else p.lineTo(sx, sy)
        p.close()
        c.setFillColor(colors.HexColor("#DCFCE7" if sp.room_type == "ots" else "#F8FAFC"))
        c.setStrokeColor(colors.HexColor("#CBD5E1"))
        c.setLineWidth(0.35)
        c.drawPath(p, stroke=1, fill=1)

        xs_s = [pt[0] for pt in sp.polygon_mm]
        ys_s = [pt[1] for pt in sp.polygon_mm]
        cx, cy = sum(xs_s) / len(xs_s), sum(ys_s) / len(ys_s)
        scx, scy = tx(cx, cy)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 7.0)
        c.drawCentredString(scx, scy + 2.5, sp.label.upper()[:24])
        c.setFont("Helvetica", 6.0)
        c.setFillColor(colors.HexColor("#475569"))
        rw_m = (max(xs_s) - min(xs_s)) / 1000.0
        rd_m = (max(ys_s) - min(ys_s)) / 1000.0
        c.drawCentredString(scx, scy - 5.0, f"{sp.area_sqm:.1f} m² ({rw_m:.2f}×{rd_m:.2f}m)")

    # Furniture outlines
    for f in bim.furniture.values():
        if f.level_id != lv.level_id:
            continue
        fw, fd = f.width_mm, f.depth_mm
        if abs(f.rotation_deg) % 180 == 90:
            fw, fd = fd, fw
        sx, sy = tx(f.x_mm - fw * 0.5, f.y_mm - fd * 0.5)
        c.setFillColor(colors.HexColor("#E2E8F0"))
        c.setStrokeColor(colors.HexColor("#94A3B8"))
        c.setLineWidth(0.3)
        c.rect(sx, sy, fw * scale, fd * scale, fill=1, stroke=1)

    # Staircase treads
    for core in bim.cores.values():
        if lv.floor_index in core.floors or lv.floor_index == 0:
            sx0, sy0 = tx(core.x_mm - core.width_mm * 0.5, core.y_mm - core.length_mm * 0.5)
            c.setStrokeColor(colors.HexColor("#D97706"))
            c.setLineWidth(0.6)
            c.rect(sx0, sy0, core.width_mm * scale, core.length_mm * scale, stroke=1, fill=0)
            n_t = max(6, core.num_risers // 2)
            for ti in range(1, n_t):
                ty_mm = core.y_mm - core.length_mm * 0.5 + core.length_mm * (ti / n_t)
                c.line(*tx(core.x_mm - core.width_mm * 0.5, ty_mm), *tx(core.x_mm + core.width_mm * 0.5, ty_mm))

    # Double-line split walls around openings
    openings_by_wall: dict[str, list] = {}
    for op in bim.openings.values():
        openings_by_wall.setdefault(op.wall_id, []).append(op)

    for wid, w in bim.walls.items():
        if w.level_id != lv.level_id:
            continue
        va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
        if not va or not vb:
            continue
        if w.wall_type == "open_bay":
            c.saveState()
            c.setDash(3, 3)
            c.setStrokeColor(colors.HexColor("#94A3B8"))
            c.setLineWidth(0.9)
            c.line(*tx(va.x_mm, va.y_mm), *tx(vb.x_mm, vb.y_mm))
            c.restoreState()
            continue

        dx, dy = vb.x_mm - va.x_mm, vb.y_mm - va.y_mm
        length = math.hypot(dx, dy)
        if length < 5:
            continue
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        ht = w.thickness_mm * 0.5

        cuts = sorted(
            (max(0.0, op.u_pos * length - op.width_mm * 0.5), min(length, op.u_pos * length + op.width_mm * 0.5))
            for op in openings_by_wall.get(wid, [])
        )
        cursor = 0.0
        intervals: list[tuple[float, float]] = []
        for s_d, e_d in cuts:
            if s_d > cursor + 20.0:
                intervals.append((cursor, s_d))
            cursor = max(cursor, e_d)
        if length > cursor + 20.0:
            intervals.append((cursor, length))

        c.setFillColor(colors.HexColor("#1E293B") if w.thickness_mm >= 200 else colors.HexColor("#475569"))
        c.setStrokeColor(colors.HexColor("#0F172A"))
        c.setLineWidth(0.4)
        for p0, p1 in intervals:
            ax, ay = va.x_mm + ux * p0, va.y_mm + uy * p0
            bx, by = va.x_mm + ux * p1, va.y_mm + uy * p1
            poly = [
                (ax + nx * ht, ay + ny * ht),
                (bx + nx * ht, by + ny * ht),
                (bx - nx * ht, by - ny * ht),
                (ax - nx * ht, ay - ny * ht),
            ]
            p = c.beginPath()
            for i, (px, py) in enumerate(poly):
                sx, sy = tx(px, py)
                p.moveTo(sx, sy) if i == 0 else p.lineTo(sx, sy)
            p.close()
            c.drawPath(p, stroke=1, fill=1)

    # Openings + Swings + Tags
    for op in bim.openings.values():
        w = bim.walls.get(op.wall_id)
        if not w or w.level_id != lv.level_id:
            continue
        va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
        if not va or not vb:
            continue
        pts_w = discretize_wall_curve((va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm), kind=w.kind)
        c_mm, tan, norm = eval_curve_at_u(pts_w, op.u_pos)
        hw = op.width_mm * 0.5
        p1x, p1y = tx(c_mm[0] - tan[0] * hw, c_mm[1] - tan[1] * hw)
        p2x, p2y = tx(c_mm[0] + tan[0] * hw, c_mm[1] + tan[1] * hw)
        c.setStrokeColor(colors.HexColor("#D97706") if "door" in op.opening_type else colors.HexColor("#0284C7"))
        c.setLineWidth(1.8)
        c.line(p1x, p1y, p2x, p2y)

        tag = op.schedule_tag or eng.opening_tags.get(op.opening_id, "")
        if tag:
            off_sign = (1 if op.swing_sign >= 0 else -1) if "door" in op.opening_type else 1
            tx_tag, ty_tag = tx(c_mm[0] + norm[0] * (w.thickness_mm + 280) * off_sign, c_mm[1] + norm[1] * (w.thickness_mm + 280) * off_sign)
            c.setFillColor(colors.HexColor("#B45309") if "door" in op.opening_type else colors.HexColor("#0369A1"))
            c.setFont("Helvetica-Bold", 5.8)
            c.drawCentredString(tx_tag, ty_tag - 2, tag)

    # Dimension Chains along building bbox
    if lv_spaces:
        fpts = [p for sp in lv_spaces for p in sp.polygon_mm]
        fx0, fx1 = min(p[0] for p in fpts), max(p[0] for p in fpts)
        fy0, fy1 = min(p[1] for p in fpts), max(p[1] for p in fpts)
        c.setStrokeColor(colors.HexColor("#64748B"))
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setLineWidth(0.5)
        c.setFont("Helvetica", 6.0)
        d1a, d1b = tx(fx0, fy0 - 600), tx(fx1, fy0 - 600)
        c.line(d1a[0], d1a[1], d1b[0], d1b[1])
        c.drawCentredString((d1a[0] + d1b[0]) * 0.5, d1a[1] - 7, f"{(fx1 - fx0) / 1000:.2f} m")
        d2a, d2b = tx(fx0 - 600, fy0), tx(fx0 - 600, fy1)
        c.line(d2a[0], d2a[1], d2b[0], d2b[1])
        c.drawRightString(d2a[0] - 3, (d2a[1] + d2b[1]) * 0.5, f"{(fy1 - fy0) / 1000:.2f} m")

    # Columns
    for col in bim.columns.values():
        if lv.floor_index in col.floors:
            sx, sy = tx(col.x_mm - col.width_mm * 0.5, col.y_mm - col.depth_mm * 0.5)
            c.setFillColor(colors.HexColor("#DC2626"))
            c.rect(sx, sy, col.width_mm * scale, col.depth_mm * scale, fill=1, stroke=0)

    _draw_north_arrow_and_scale(c, origin_x + box_w - 14 * mm, origin_y + box_h - 14 * mm, site.north_angle_deg, scale)


def _draw_right_schedule_panel(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    lv: LevelBand,
    bim: RealizedBIM,
    cs: TwoTierCostSummary,
    verifier_reports: list[dict[str, Any]],
) -> None:
    x0 = 276 * mm
    w_panel = page_w - x0 - 16 * mm
    y = page_h - 36 * mm

    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.rect(x0, 29 * mm, w_panel, page_h - 62 * mm, stroke=1, fill=0)

    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 8.8)
    c.drawString(x0 + 4 * mm, y, "ROOM SCHEDULE & AREA STATEMENT")
    y -= 5.0 * mm
    lv_spaces: list[SpaceVolume] = [sp for sp in bim.spaces.values() if sp.level_id == lv.level_id]
    for sp in lv_spaces:
        if y < 115 * mm:
            break
        c.setFont("Helvetica", 7.0)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.drawString(x0 + 4 * mm, y, f"{sp.label[:24]} [{sp.vastu_zone}]")
        c.drawRightString(x0 + w_panel - 4 * mm, y, f"{sp.area_sqm:.1f} m²")
        y -= 3.8 * mm

    y -= 3 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 8.8)
    c.drawString(x0 + 4 * mm, y, "Elemental Cost Takeoff")
    y -= 4.8 * mm
    y = _draw_wrapped_text(c, x0 + 4 * mm, y, f"Total BUA: {cs.built_up_area_sqm:.1f} m² ({cs.built_up_area_sqft:.0f} sq.ft)", "Helvetica", 7.0, w_panel - 8 * mm, 9.0, 50 * mm)
    y = _draw_wrapped_text(c, x0 + 4 * mm, y, f"ROM Band: {cs.currency} {cs.rom_low:,.0f} - {cs.rom_high:,.0f}", "Helvetica", 7.0, w_panel - 8 * mm, 9.0, 50 * mm)
    y = _draw_wrapped_text(c, x0 + 4 * mm, y, f"SoQ + Overheads: {cs.currency} {cs.total_estimated:,.0f}", "Helvetica-Bold", 7.6, w_panel - 8 * mm, 10.0, 50 * mm)

    y -= 3 * mm
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 8.5)
    c.drawString(x0 + 4 * mm, y, "ENGINEERING VERIFICATION MATRIX")
    y -= 4.5 * mm
    for rep in verifier_reports[:10]:
        if y < 32 * mm:
            break
        ok = bool(rep.get("passed", False))
        c.setFillColor(colors.HexColor("#15803D" if ok else "#991B1B"))
        y = _draw_wrapped_text(
            c, x0 + 4 * mm, y,
            f"[{'PASS' if ok else 'FAIL'}] {rep.get('verifier_name', 'verifier')}",
            "Helvetica", 6.8, w_panel - 8 * mm, 8.6, 31 * mm,
        )


def _draw_structural_sheet(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    project_name: str,
    levels: list[LevelBand],
    site: SiteSpec,
    bim: RealizedBIM,
    eng: EngineeringPackage,
    sheet_num: int,
    total_sheets: int,
) -> None:
    _draw_sheet_frame(c, page_w, page_h, project_name, "STRUCTURAL GRID, FOOTINGS & FRAMING PLAN", site, bim, sheet_num, total_sheets)
    pts = list(site.plot_polygon_mm) + [(v.x_mm, v.y_mm) for vmap in bim.vertices.values() for v in vmap.values()]
    if not pts:
        return
    origin_x, origin_y, box_w, box_h = 24 * mm, 36 * mm, 240 * mm, 226 * mm
    scale, tx = _build_transform(pts, origin_x, origin_y, box_w, box_h)
    _draw_plot_and_setback_outline(c, site, bim, tx)

    min_px = min(p[0] for p in site.plot_polygon_mm)
    max_px = max(p[0] for p in site.plot_polygon_mm)
    min_py = min(p[1] for p in site.plot_polygon_mm)
    max_py = max(p[1] for p in site.plot_polygon_mm)

    for gr in eng.structural_grids:
        c.saveState()
        c.setDash([6, 3, 1, 3])
        c.setStrokeColor(colors.HexColor("#EF4444"))
        c.setLineWidth(0.6)
        if gr.axis == "X":
            p1, p2 = tx(gr.coord_mm, min_py - 500), tx(gr.coord_mm, max_py + 500)
            c.line(p1[0], p1[1], p2[0], p2[1])
            c.setDash()
            c.circle(p2[0], p2[1] + 3.5 * mm, 3.0 * mm, stroke=1, fill=0)
            c.setFont("Helvetica-Bold", 6.5)
            c.setFillColor(colors.HexColor("#B91C1C"))
            c.drawCentredString(p2[0], p2[1] + 2.5 * mm, gr.label)
        else:
            p1, p2 = tx(min_px - 500, gr.coord_mm), tx(max_px + 500, gr.coord_mm)
            c.line(p1[0], p1[1], p2[0], p2[1])
            c.setDash()
            c.circle(p1[0] - 3.5 * mm, p1[1], 3.0 * mm, stroke=1, fill=0)
            c.setFont("Helvetica-Bold", 6.5)
            c.setFillColor(colors.HexColor("#B91C1C"))
            c.drawCentredString(p1[0] - 3.5 * mm, p1[1] - 1.0 * mm, gr.label)
        c.restoreState()

    for ft in eng.footings:
        if len(ft.polygon_mm) < 3:
            continue
        p = c.beginPath()
        for i, (fx, fy) in enumerate(ft.polygon_mm):
            sx, sy = tx(fx, fy)
            p.moveTo(sx, sy) if i == 0 else p.lineTo(sx, sy)
        p.close()
        c.setFillColor(colors.HexColor("#DBEAFE"))
        c.setStrokeColor(colors.HexColor("#2563EB"))
        c.setLineWidth(0.8)
        c.drawPath(p, stroke=1, fill=1)

    for bm in eng.beams:
        if bm.floor_index > 1:
            continue
        c.saveState()
        c.setStrokeColor(colors.HexColor("#D97706") if bm.is_transfer else colors.HexColor("#7C3AED"))
        c.setLineWidth(1.5 if bm.is_transfer else 0.9)
        if bm.is_transfer:
            c.setDash(4, 2)
        c.line(*tx(bm.x1_mm, bm.y1_mm), *tx(bm.x2_mm, bm.y2_mm))
        c.restoreState()

    for col in bim.columns.values():
        sx, sy = tx(col.x_mm - col.width_mm * 0.5, col.y_mm - col.depth_mm * 0.5)
        c.setFillColor(colors.HexColor("#DC2626"))
        c.rect(sx, sy, col.width_mm * scale, col.depth_mm * scale, fill=1, stroke=0)

    x0 = 276 * mm
    w_panel = page_w - x0 - 16 * mm
    y = page_h - 36 * mm
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.rect(x0, 29 * mm, w_panel, page_h - 62 * mm, stroke=1, fill=0)
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 9.0)
    c.drawString(x0 + 4 * mm, y, "STRUCTURAL SCHEDULE (S-GRID / S-BEAM / S-FOOTING)")
    y -= 6 * mm
    notes = [
        f"Grid Axes: {len([g for g in eng.structural_grids if g.axis == 'X'])} X-Grids × {len([g for g in eng.structural_grids if g.axis == 'Y'])} Y-Grids",
        f"RCC Columns: {len(bim.columns)} aligned vertical columns",
        f"Footings: {len(eng.footings)} foundation pads (100% plot-bounded)",
        f"Beams: {len(eng.beams)} framing beams ({len([b for b in eng.beams if b.is_transfer])} transfer beams)",
        f"Soil Design Basis ({site.soil_type}): {eng.soil_advisory}",
    ]
    c.setFillColor(colors.HexColor("#1E293B"))
    for note in notes:
        y = _draw_wrapped_text(c, x0 + 4 * mm, y, note, "Helvetica", 7.4, w_panel - 8 * mm, 10.0, 40 * mm)
        y -= 2.5 * mm


def _draw_mep_sheet(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    project_name: str,
    levels: list[LevelBand],
    site: SiteSpec,
    bim: RealizedBIM,
    eng: EngineeringPackage,
    sheet_num: int,
    total_sheets: int,
) -> None:
    _draw_sheet_frame(c, page_w, page_h, project_name, "COORDINATED PLUMBING & ELECTRICAL (MEP) SERVICES", site, bim, sheet_num, total_sheets)
    lv = levels[1] if (site.has_stilt_parking and len(levels) > 1) else levels[0]
    vmap = bim.vertices.get(lv.level_id, {})
    pts = list(site.plot_polygon_mm) + [(v.x_mm, v.y_mm) for v in vmap.values()]
    if not pts:
        return
    origin_x, origin_y, box_w, box_h = 24 * mm, 36 * mm, 240 * mm, 226 * mm
    _, tx = _build_transform(pts, origin_x, origin_y, box_w, box_h)
    _draw_plot_and_setback_outline(c, site, bim, tx)

    c.setStrokeColor(colors.HexColor("#94A3B8"))
    c.setLineWidth(0.7)
    for w in bim.walls.values():
        if w.level_id != lv.level_id:
            continue
        va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
        if va and vb:
            c.line(*tx(va.x_mm, va.y_mm), *tx(vb.x_mm, vb.y_mm))

    for pipe in eng.plumbing_pipes:
        if pipe.floor_index not in (0, lv.floor_index):
            continue
        c.saveState()
        c.setStrokeColor(colors.HexColor("#0284C7" if pipe.system == "cold_water" else ("#EA580C" if pipe.is_horizontal_transfer else "#059669")))
        c.setLineWidth(1.4 if pipe.is_horizontal_transfer else 1.0)
        c.line(*tx(pipe.x1_mm, pipe.y1_mm), *tx(pipe.x2_mm, pipe.y2_mm))
        c.restoreState()

    for pnode in eng.plumbing_nodes:
        if pnode.floor_index not in (0, lv.floor_index):
            continue
        px, py = tx(pnode.x_mm, pnode.y_mm)
        c.setFillColor(colors.HexColor("#0284C7" if pnode.kind in ("cw_riser", "sump") else "#059669"))
        c.circle(px, py, 2.2, stroke=0, fill=1)

    for ckt in eng.electrical_circuits:
        if ckt.floor_index != lv.floor_index or len(ckt.points_mm) < 2:
            continue
        c.saveState()
        c.setStrokeColor(colors.HexColor("#D97706" if ckt.kind == "lighting" else "#DC2626"))
        c.setLineWidth(0.6)
        c.setDash(4, 2)
        p = c.beginPath()
        for i, (cx, cy) in enumerate(ckt.points_mm):
            sx, sy = tx(cx, cy)
            p.moveTo(sx, sy) if i == 0 else p.lineTo(sx, sy)
        c.drawPath(p, stroke=1, fill=0)
        c.restoreState()

    x0 = 276 * mm
    w_panel = page_w - x0 - 16 * mm
    y = page_h - 36 * mm
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.rect(x0, 29 * mm, w_panel, page_h - 62 * mm, stroke=1, fill=0)
    es = eng.electrical_summary
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 9.0)
    c.drawString(x0 + 4 * mm, y, f"MEP SCHEDULE ({lv.label.upper()} + SITE)")
    y -= 6 * mm
    mep_lines = [
        f"Distribution Boards: {es.db_count} DB(s), {es.total_switchboards} switchboards",
        f"Lighting & Fans: {es.total_light_points} lights + {es.total_fan_points} fans",
        f"Power Sockets: {es.total_socket_6a}× 6A, {es.total_socket_16a}× 16A, {es.total_ac_20a}× 20A AC",
        f"Electrical Circuits: {es.total_circuits} IS-732 branch circuits",
        f"Plumbing Stacks & Site: {len([n for n in eng.plumbing_nodes if n.kind == 'soil_stack'])} stacks, {len([n for n in eng.plumbing_nodes if n.kind == 'inspection_chamber'])} ICs, RWH Pit & Sump",
    ]
    c.setFillColor(colors.HexColor("#1E293B"))
    for ln in mep_lines:
        y = _draw_wrapped_text(c, x0 + 4 * mm, y, ln, "Helvetica", 7.4, w_panel - 8 * mm, 9.8, 36 * mm)
        y -= 2.2 * mm


def _draw_single_elevation_panel(
    c: canvas.Canvas,
    levels: list[LevelBand],
    bim: RealizedBIM,
    view: str,
    qx: float,
    qy: float,
    qw: float,
    qh: float,
) -> None:
    u_vec, d_vec, vtitle = _camera_basis("front" if view == "section" else view, bim.dominant_axis_deg)
    if view == "section":
        vtitle = "CROSS-SECTION A-A"
    pts_xy = [(v.x_mm, v.y_mm) for vmap in bim.vertices.values() for v in vmap.values()]
    if not pts_xy:
        pts_xy = [p for sp in bim.spaces.values() for p in sp.polygon_mm]
    if not pts_xy:
        return
    us = [p[0] * u_vec[0] + p[1] * u_vec[1] for p in pts_xy]
    min_u, max_u = min(us), max(us)
    span_u = max(4000.0, max_u - min_u)
    roof_h = bim.roof_assembly.ridge_height_mm if (bim.roof_assembly and bim.roof_assembly.ridge_height_mm > 0) else 900
    total_h = float(levels[-1].z_top_mm + roof_h + 450)
    scale = min((qw - 30 * mm) / span_u, (qh - 20 * mm) / max(3000.0, total_h))

    ox = qx + 12 * mm
    oy = qy + 8 * mm
    ext = bim.exterior_spec
    c.setStrokeColor(colors.HexColor("#CBD5E1"))
    c.setLineWidth(0.5)
    c.rect(qx, qy, qw, qh, stroke=1, fill=0)
    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 7.8)
    c.drawString(qx + 4 * mm, qy + qh - 5.2 * mm, vtitle)
    c.setStrokeColor(colors.HexColor("#16A34A"))
    c.line(ox - 4 * mm, oy, ox + span_u * scale + 8 * mm, oy)

    def _safe_col(hx: str, fb: str) -> Any:
        with contextlib.suppress(ValueError, TypeError):
            return colors.HexColor(hx)
        return colors.HexColor(fb)

    wall_col = _safe_col(ext.wall_render_hex, "#EFEAE1")
    plinth_col = _safe_col(ext.plinth_color_hex, "#475569")
    trim_col = _safe_col(ext.window_frame_color, "#27272A")

    for lv in levels:
        lv_pts = [p for sp in bim.spaces.values() if sp.level_id == lv.level_id for p in sp.polygon_mm] or pts_xy
        fl_us = [p[0] * u_vec[0] + p[1] * u_vec[1] for p in lv_pts]
        fx0 = ox + (min(fl_us) - min_u) * scale
        fw = (max(fl_us) - min(fl_us)) * scale
        z0 = oy + lv.z_base_mm * scale
        fh = (lv.z_top_mm - lv.z_base_mm) * scale
        c.setFillColor(wall_col)
        c.setStrokeColor(trim_col)
        c.setLineWidth(0.5)
        c.rect(fx0, z0, fw, fh, stroke=1, fill=1)
        if lv.floor_index == 0 and ext.plinth_height_mm > 0:
            c.setFillColor(plinth_col)
            c.rect(fx0, z0, fw, min(850, ext.plinth_height_mm) * scale, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#475569"))
        c.setFont("Helvetica", 5.8)
        c.drawString(ox + span_u * scale + 1.5 * mm, z0 + fh - 0.5 * mm, f"+{lv.z_top_mm / 1000:.2f}m")

    if bim.roof_assembly and bim.roof_assembly.faces:
        roof_sorted = sorted(
            (rf for rf in bim.roof_assembly.faces if len(rf.vertices_mm) >= 3),
            key=lambda rf: -sum(v[0] * d_vec[0] + v[1] * d_vec[1] for v in rf.vertices_mm) / len(rf.vertices_mm),
        )
        for rf in roof_sorted:
            p = c.beginPath()
            for idx_v, (vx, vy, vz) in enumerate(rf.vertices_mm):
                px = ox + ((vx * u_vec[0] + vy * u_vec[1]) - min_u) * scale
                py = oy + vz * scale
                p.moveTo(px, py) if idx_v == 0 else p.lineTo(px, py)
            p.close()
            c.setFillColor(_safe_col(rf.color_hex, "#8C4A32"))
            c.setStrokeColor(trim_col)
            c.setLineWidth(0.4)
            c.drawPath(p, stroke=1, fill=1)


def _draw_elevations_and_section_sheet(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    project_name: str,
    levels: list[LevelBand],
    site: SiteSpec,
    bim: RealizedBIM,
    sheet_num: int,
    total_sheets: int,
) -> None:
    _draw_sheet_frame(c, page_w, page_h, project_name, "4-SIDE ORTHOGRAPHIC ELEVATIONS & CROSS-SECTION A-A", site, bim, sheet_num, total_sheets)
    qw = (page_w - 48 * mm) / 3.0
    qh = (page_h - 68 * mm) * 0.5
    views = ["front", "right", "rear", "left", "section"]
    coords = [
        (18 * mm, 32 * mm + qh + 4 * mm),
        (22 * mm + qw, 32 * mm + qh + 4 * mm),
        (26 * mm + 2 * qw, 32 * mm + qh + 4 * mm),
        (18 * mm, 28 * mm),
        (22 * mm + qw, 28 * mm),
    ]
    for vname, (qx, qy) in zip(views, coords):
        _draw_single_elevation_panel(c, levels, bim, vname, qx, qy, qw, qh)


def _draw_schedules_and_boq_sheet(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    project_name: str,
    site: SiteSpec,
    bim: RealizedBIM | None,
    eng: EngineeringPackage | None,
    cs: TwoTierCostSummary | None,
    verifier_reports: list[dict[str, Any]],
    sheet_num: int,
    total_sheets: int,
) -> None:
    _draw_sheet_frame(c, page_w, page_h, project_name, "JOINERY SCHEDULE, ELEMENTAL COST TAKEOFF & VERIFICATION", site, bim, sheet_num, total_sheets)
    y = page_h - 36 * mm
    left_x = 18 * mm

    if eng and eng.joinery_schedule:
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 9.5)
        c.drawString(left_x, y, "DOOR & WINDOW JOINERY SCHEDULE (MD1 / SD1 / D1 / W1 / V1)")
        y -= 5.0 * mm
        c.setFont("Helvetica-Bold", 7.0)
        for title_c, cx in [("TAG", 18 * mm), ("TYPE", 34 * mm), ("SIZE (MM)", 68 * mm), ("SILL", 92 * mm), ("QTY", 108 * mm), ("AREA (m²)", 122 * mm), ("SPECIFICATION", 142 * mm)]:
            c.drawString(cx, y, title_c)
        y -= 4.2 * mm
        for row in eng.joinery_schedule[:12]:
            if y < 145 * mm:
                break
            c.setFont("Helvetica-Bold", 7.0)
            c.drawString(18 * mm, y, row.tag)
            c.setFont("Helvetica", 7.0)
            c.drawString(34 * mm, y, row.opening_type.replace("_", " ").upper())
            c.drawString(68 * mm, y, f"{row.width_mm} × {row.height_mm}")
            c.drawString(92 * mm, y, f"{row.sill_mm}mm")
            c.drawString(108 * mm, y, str(row.total_count))
            c.drawString(122 * mm, y, f"{row.total_area_sqm:.2f}")
            y_next = _draw_wrapped_text(c, 142 * mm, y, row.material_spec, "Helvetica", 6.8, page_w - 158 * mm, 8.8, 35 * mm)
            y = min(y - 4.0 * mm, y_next)
        y -= 4 * mm

    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(left_x, y, "Elemental Cost Takeoff")
    y -= 5.0 * mm
    if cs is not None:
        c.setFont("Helvetica-Bold", 7.0)
        c.drawString(18 * mm, y, "CODE")
        c.drawString(36 * mm, y, "DESCRIPTION")
        c.drawRightString(270 * mm, y, "QTY & UNIT")
        c.drawRightString(320 * mm, y, "UNIT RATE")
        c.drawRightString(398 * mm, y, "AMOUNT")
        y -= 4.2 * mm
        for li in cs.line_items:
            if y < 65 * mm:
                break
            c.setFont("Helvetica", 6.8)
            c.drawString(18 * mm, y, li.item_code)
            c.drawRightString(270 * mm, y, f"{li.quantity:,.1f} {li.unit}")
            c.drawRightString(320 * mm, y, f"{cs.currency} {li.unit_rate:,.2f}")
            c.drawRightString(398 * mm, y, f"{cs.currency} {li.amount:,.0f}")
            y_after = _draw_wrapped_text(c, 36 * mm, y, li.description, "Helvetica", 6.8, 170 * mm, 8.6, 32 * mm)
            y = min(y - 3.8 * mm, y_after)
        y -= 2 * mm
        c.setFont("Helvetica-Bold", 7.8)
        c.drawString(36 * mm, y, f"TOTAL ESTIMATED COST (INCL. WASTAGE, PROFIT, GST & CONTINGENCY): {cs.currency} {cs.total_estimated:,.0f}")
        y -= 6 * mm

    if verifier_reports and y > 45 * mm:
        c.setFont("Helvetica-Bold", 8.8)
        c.drawString(left_x, y, "MULTI-DISCIPLINE VERIFICATION MATRIX")
        y -= 4.5 * mm
        for rep in verifier_reports[:8]:
            if y < 30 * mm:
                break
            ok = bool(rep.get("passed", False))
            c.setFillColor(colors.HexColor("#15803D" if ok else "#991B1B"))
            c.setFont("Helvetica", 6.8)
            c.drawString(left_x, y, f"[{'PASS' if ok else 'FAIL'}] {rep.get('verifier_name', 'verifier')} ({float(rep.get('elapsed_ms', 0.0)):.1f} ms)")
            y -= 3.8 * mm


def _draw_finishes_and_rationales_sheet(
    c: canvas.Canvas,
    page_w: float,
    page_h: float,
    project_name: str,
    site: SiteSpec,
    bim: RealizedBIM,
    sheet_num: int,
    total_sheets: int,
) -> None:
    _draw_sheet_frame(c, page_w, page_h, project_name, "FINISHES SCHEDULE, FF&E & ARCHITECTURAL RATIONALES", site, bim, sheet_num, total_sheets)
    y = page_h - 35 * mm
    left_x = 18 * mm
    ext = bim.exterior_spec

    c.setFillColor(colors.HexColor("#0F172A"))
    c.setFont("Helvetica-Bold", 9.5)
    c.drawString(left_x, y, "EXTERIOR FACADE & SPACE EFFICIENCY SUMMARY")
    y -= 5.0 * mm
    c.setFont("Helvetica", 7.6)
    c.drawString(
        left_x,
        y,
        f"Style: {ext.architectural_style.replace('_', ' ').title()} | Cladding: {ext.cladding_material.replace('_', ' ')} | "
        f"Wall: {ext.wall_render_hex} | Plinth: {ext.plinth_height_mm}mm | Chajja: {ext.sunshade_chajja_mm}mm",
    )
    y -= 6.0 * mm

    c.setFont("Helvetica-Bold", 8.8)
    c.drawString(left_x, y, "ROOM-BY-ROOM FINISHES / FF&E & ARCHITECTURAL RATIONALES")
    y -= 5.0 * mm
    ffe = compute_finishes_ffe_schedule(site, bim)
    for row in ffe["room_rows"]:
        if y < 34 * mm:
            break
        sid = row["space_id"]
        rat = bim.rationales.get(sid)
        c.setFont("Helvetica-Bold", 7.0)
        c.setFillColor(colors.HexColor("#0F172A"))
        c.drawString(18 * mm, y, f"{row['label']} (F{row['floor_index']}, {row['area_sqm']:.1f} m²)")
        c.setFont("Helvetica", 7.0)
        c.drawString(76 * mm, y, f"{row['floor_finish']} | {row['accent_wall']} | {row['ceiling_design']}")
        rat_str = f"{rat.placement_reason} {rat.daylight_reason}" if rat else "Optimized daylight & ventilation."
        y_after = _draw_wrapped_text(c, 166 * mm, y, rat_str, "Helvetica", 6.8, page_w - 182 * mm, 8.5, 22 * mm)
        y = min(y - 4.2 * mm, y_after) - 1.5 * mm


def export_bim_to_pdf_bytes(
    site: SiteSpec | None,
    bim: RealizedBIM | None,
    project_name: str = "Custom Residence",
    verifier_reports: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate multi-sheet A3 Landscape GFC vector PDF via BSD ReportLab retaining required section headings."""
    buf = io.BytesIO()
    page_w, page_h = landscape(A3)
    c = canvas.Canvas(buf, pagesize=(page_w, page_h))
    reports = verifier_reports or []

    if bim is None or not bim.levels:
        eff_site = site or SiteSpec(plot_polygon_mm=[(0, 0), (12000, 0), (12000, 10000), (0, 10000)])
        _draw_sheet_frame(c, page_w, page_h, project_name, "Architectural Floorplan Plates", eff_site, bim, 1, 2)
        c.setFont("Helvetica-Bold", 11)
        c.drawString(20 * mm, page_h - 42 * mm, "Architectural Floorplan Plates")
        c.showPage()
        _draw_schedules_and_boq_sheet(c, page_w, page_h, project_name, eff_site, None, None, None, reports, 2, 2)
        c.showPage()
        c.save()
        return buf.getvalue()

    eff_site = site or _default_site_from_bim(bim)
    eng = ensure_engineering_package(eff_site, bim)
    cs = compute_two_tier_cost(eff_site, bim)
    levels = sorted(bim.levels.values(), key=lambda lv: lv.floor_index)
    total_sheets = len(levels) + 5
    sheet_idx = 1

    # Sheets 1..N: Architectural Floorplan Plates
    for lv in levels:
        _draw_sheet_frame(
            c, page_w, page_h, project_name,
            f"Architectural Floorplan Plates — {lv.label.upper()}",
            eff_site, bim, sheet_idx, total_sheets,
        )
        c.setFillColor(colors.HexColor("#0F172A"))
        c.setFont("Helvetica-Bold", 9.0)
        c.drawString(22 * mm, page_h - 32 * mm, f"Architectural Floorplan Plates — {lv.label} ({lv.level_id})")
        _draw_floor_plan_vector(c, lv, eff_site, bim, eng, origin_x=22 * mm, origin_y=36 * mm, box_w=245 * mm, box_h=224 * mm)
        _draw_right_schedule_panel(c, page_w, page_h, lv, bim, cs, reports)
        c.showPage()
        sheet_idx += 1

    # Sheet N+1: Structural Framing & Foundation
    _draw_structural_sheet(c, page_w, page_h, project_name, levels, eff_site, bim, eng, sheet_idx, total_sheets)
    c.showPage()
    sheet_idx += 1

    # Sheet N+2: Coordinated MEP
    _draw_mep_sheet(c, page_w, page_h, project_name, levels, eff_site, bim, eng, sheet_idx, total_sheets)
    c.showPage()
    sheet_idx += 1

    # Sheet N+3: 4-Side Orthographic Elevations & Cross-Section A-A
    _draw_elevations_and_section_sheet(c, page_w, page_h, project_name, levels, eff_site, bim, sheet_idx, total_sheets)
    c.showPage()
    sheet_idx += 1

    # Sheet N+4: Joinery Schedule + Elemental Cost Takeoff + Verification Matrix
    _draw_schedules_and_boq_sheet(c, page_w, page_h, project_name, eff_site, bim, eng, cs, reports, sheet_idx, total_sheets)
    c.showPage()
    sheet_idx += 1

    # Sheet N+5: Finishes Schedule & Architectural Rationales
    _draw_finishes_and_rationales_sheet(c, page_w, page_h, project_name, eff_site, bim, sheet_idx, total_sheets)
    c.showPage()

    c.save()
    return buf.getvalue()


def compile_typst_calc_pdf(
    title: str,
    project_id: str,
    verifier_reports: list[dict[str, Any]],
    out_pdf_path: Path,
    *,
    bim: RealizedBIM | None = None,
    site: SiteSpec | None = None,
) -> Path:
    """Compile multi-sheet A3 GFC Drawing Book & Engineering Dossier PDF."""
    out_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_bytes = export_bim_to_pdf_bytes(
        site=site,
        bim=bim,
        project_name=title or project_id,
        verifier_reports=verifier_reports,
    )
    out_pdf_path.write_bytes(pdf_bytes)
    return out_pdf_path


__all__ = [
    "compile_typst_calc_pdf",
    "export_bim_to_dxf_bytes",
    "export_bim_to_pdf_bytes",
    "export_iso19650_dxf",
]
