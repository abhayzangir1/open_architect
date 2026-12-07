"""Orthographic 4-Side Elevations & Cross-Section A-A Vector SVG Compiler."""
from __future__ import annotations

import html
import math
from typing import Literal

from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.schema import RealizedBIM, SiteSpec


def _camera_basis(view: str, dominant_deg: float = 0.0) -> tuple[tuple[float, float], tuple[float, float], str]:
    """
    Return (u_right, d_into_screen, label) unit vectors in XY world frame for orthographic view.
    SVG X runs right along u_right; larger depth values are farther away (painter sort far->near).
    """
    base_rad = math.radians(dominant_deg)
    ca, sa = math.cos(base_rad), math.sin(base_rad)

    def _rot(vx: float, vy: float) -> tuple[float, float]:
        return vx * ca - vy * sa, vx * sa + vy * ca

    if view == "right":
        return _rot(0.0, 1.0), _rot(-1.0, 0.0), "RIGHT (EAST) ELEVATION"
    if view == "rear":
        return _rot(-1.0, 0.0), _rot(0.0, -1.0), "REAR (NORTH) ELEVATION"
    if view == "left":
        return _rot(0.0, -1.0), _rot(1.0, 0.0), "LEFT (WEST) ELEVATION"
    return _rot(1.0, 0.0), _rot(0.0, 1.0), "FRONT (SOUTH) ELEVATION"


def export_elevation_and_section_svg(
    site: SiteSpec | None,
    bim: RealizedBIM,
    mode: str = "elevation",
    view: Literal["front", "right", "rear", "left", "section"] = "front",
) -> str:
    """
    Deterministically compile Front/Right/Rear/Left Elevations or Cross-Section A-A directly
    from RealizedBIM v5.1 using true camera basis (u_right, depth, z), painter's depth sorting,
    rotated opening foreshortening (|cos theta|), plinths, mullions, chajjas, stairs & roof.
    """
    levels = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    if not levels:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 400"></svg>'

    eff_view = "section" if mode == "section" or view == "section" else view
    is_sec = eff_view == "section"
    u_vec, d_vec, view_title = _camera_basis("front" if is_sec else eff_view, bim.dominant_axis_deg)
    if is_sec:
        view_title = "CROSS-SECTION A-A"

    pts_xy: list[tuple[int, int]] = [
        (v.x_mm, v.y_mm) for vmap in bim.vertices.values() for v in vmap.values()
    ]
    if not pts_xy:
        pts_xy = [p for sp in bim.spaces.values() for p in sp.polygon_mm]
    if not pts_xy:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 400"></svg>'

    def proj_u(px: float, py: float) -> float:
        return px * u_vec[0] + py * u_vec[1]

    def proj_d(px: float, py: float) -> float:
        return px * d_vec[0] + py * d_vec[1]

    us_all = [proj_u(px, py) for px, py in pts_xy]
    ds_all = [proj_d(px, py) for px, py in pts_xy]
    min_u, max_u = min(us_all), max(us_all)
    mid_d = (min(ds_all) + max(ds_all)) * 0.5
    span_u = max(4000.0, max_u - min_u)

    top_lv = levels[-1]
    roof_h_extra = 900
    if bim.roof_assembly and bim.roof_assembly.ridge_height_mm > 0:
        roof_h_extra = bim.roof_assembly.ridge_height_mm
    elif bim.roofs:
        roof_h_extra = max((r.ridge_height_mm for r in bim.roofs.values()), default=900)
    total_h = float(top_lv.z_top_mm + max(900, roof_h_extra))

    pad_x = 1800.0
    pad_top = 1500.0
    pad_bot = 1100.0
    vb_x = min_u - pad_x
    vb_w = span_u + pad_x * 2.0 + 1800.0
    vb_h = total_h + pad_top + pad_bot

    def sy(z_mm: float) -> float:
        return vb_h - pad_bot - z_mm

    ext = bim.exterior_spec
    wall_col = html.escape(ext.wall_render_hex or bim.theme.exterior_wall_color or "#EFEAE1")
    plinth_col = html.escape(ext.plinth_color_hex or "#475569")
    clad_col = html.escape(ext.secondary_facade_hex or "#9E6B43")
    trim_col = html.escape(ext.window_frame_color or "#27272A")
    has_stilt = bool(site and site.has_stilt_parking)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb_x:.0f} 0 {vb_w:.0f} {vb_h:.0f}" style="background:#0f172a;width:100%;height:100%;">',
        f'<text x="{min_u:.0f}" y="800" fill="#38bdf8" font-size="380" font-weight="bold" font-family="sans-serif">{html.escape(view_title)} — {html.escape(ext.architectural_style.replace("_", " ").upper())}</text>',
        f'<line x1="{min_u - 1000:.0f}" y1="{sy(0):.1f}" x2="{max_u + 1600:.0f}" y2="{sy(0):.1f}" stroke="#22c55e" stroke-width="60" />',
        f'<text x="{max_u + 400:.0f}" y="{sy(0) + 280:.1f}" fill="#4ade80" font-size="220" font-family="monospace">GL ±0.00m</text>',
    ]

    openings_by_wall: dict[str, list] = {}
    for op in bim.openings.values():
        openings_by_wall.setdefault(op.wall_id, []).append(op)

    for lv in levels:
        lv_pts = [p for sp in bim.spaces.values() if sp.level_id == lv.level_id for p in sp.polygon_mm] or pts_xy
        fl_us = [proj_u(p[0], p[1]) for p in lv_pts]
        fx0, fx1 = min(fl_us), max(fl_us)
        fw = max(400.0, fx1 - fx0)
        z0 = float(lv.z_base_mm)
        fh = float(max(1000, lv.z_top_mm - lv.z_base_mm))
        slab_t = float(lv.slab_thickness_mm)

        vmap = bim.vertices.get(lv.level_id, {})
        wall_items = []
        for wid, w in bim.walls.items():
            if w.level_id != lv.level_id:
                continue
            vs, ve = vmap.get(w.v_start), vmap.get(w.v_end)
            if not vs or not ve:
                continue
            wlen = math.hypot(ve.x_mm - vs.x_mm, ve.y_mm - vs.y_mm)
            if wlen < 100:
                continue
            u1, u2 = proj_u(vs.x_mm, vs.y_mm), proj_u(ve.x_mm, ve.y_mm)
            d1, d2 = proj_d(vs.x_mm, vs.y_mm), proj_d(ve.x_mm, ve.y_mm)
            wall_items.append(((d1 + d2) * 0.5, wid, w, vs, ve, u1, u2, d1, d2, wlen))
        wall_items.sort(key=lambda it: -it[0])

        if is_sec:
            fill_col = "#1e293b" if (has_stilt and lv.floor_index == 0) else "#111827"
            parts.append(
                f'<rect x="{fx0:.1f}" y="{sy(z0 + fh):.1f}" width="{fw:.1f}" height="{fh:.1f}" fill="{fill_col}" stroke="#64748b" stroke-width="35" />'
            )
            for _mid_d, _wid, w, _vs, _ve, u1, u2, d1, d2, _wlen in wall_items:
                if min(d1, d2) - 100 <= mid_d <= max(d1, d2) + 100 and abs(d2 - d1) >= 200:
                    wu = (u1 + u2) * 0.5
                    wh = float(max(300, w.z_max_mm - w.z_min_mm))
                    parts.append(
                        f'<rect x="{wu - w.thickness_mm * 0.5:.1f}" y="{sy(w.z_min_mm + wh):.1f}" width="{w.thickness_mm}" height="{wh:.1f}" fill="#f8fafc" stroke="#0f172a" stroke-width="20" />'
                    )
        else:
            is_stilt_f0 = has_stilt and lv.floor_index == 0
            if not is_stilt_f0:
                parts.append(
                    f'<rect x="{fx0:.1f}" y="{sy(z0 + fh):.1f}" width="{fw:.1f}" height="{fh:.1f}" fill="{wall_col}" fill-opacity="0.20" stroke="#475569" stroke-width="20" />'
                )

            for _mid_d, wid, w, vs, ve, u1, u2, _d1, _d2, wlen in wall_items:
                is_ext = (w.left_space_id is None) or (w.right_space_id is None)
                if not is_ext or w.wall_type == "open_bay":
                    continue
                proj_len = abs(u2 - u1)
                if proj_len < 150.0:
                    continue
                w_left = min(u1, u2)
                cos_proj = min(1.0, proj_len / wlen)
                wh = float(max(300, w.z_max_mm - w.z_min_mm))

                fill_w = "#94a3b8" if w.wall_type == "parapet" else wall_col
                parts.append(
                    f'<rect x="{w_left:.1f}" y="{sy(w.z_min_mm + wh):.1f}" width="{proj_len:.1f}" height="{wh:.1f}" fill="{fill_w}" fill-opacity="0.95" stroke="{trim_col}" stroke-width="24" />'
                )

                if lv.floor_index == 0 and ext.plinth_height_mm > 0 and w.wall_type == "exterior":
                    pl_h = min(850, ext.plinth_height_mm)
                    parts.append(
                        f'<rect x="{w_left:.1f}" y="{sy(pl_h):.1f}" width="{proj_len:.1f}" height="{pl_h}" fill="{plinth_col}" stroke="{trim_col}" stroke-width="18" />'
                    )

                w_ops = openings_by_wall.get(wid, [])
                if ext.cladding_material != "none" and not w_ops and proj_len >= 900:
                    band_w = min(1400.0, proj_len * 0.55)
                    bx = w_left + (proj_len - band_w) * 0.5
                    parts.append(
                        f'<rect x="{bx:.1f}" y="{sy(w.z_min_mm + wh - 200):.1f}" width="{band_w:.1f}" height="{max(600.0, wh - 450):.1f}" fill="{clad_col}" fill-opacity="0.72" />'
                    )

                pts_w = discretize_wall_curve((vs.x_mm, vs.y_mm), (ve.x_mm, ve.y_mm), kind=w.kind)
                for op in w_ops:
                    c_mm, _, _ = eval_curve_at_u(pts_w, op.u_pos)
                    oc_u = proj_u(c_mm[0], c_mm[1])
                    vis_w = max(140.0, op.width_mm * cos_proj)
                    op_x = oc_u - vis_w * 0.5
                    if op.opening_type in ("window", "ventilator"):
                        parts.append(
                            f'<rect x="{op_x:.1f}" y="{sy(z0 + op.sill_mm + op.height_mm):.1f}" width="{vis_w:.1f}" height="{op.height_mm}" fill="#bae6fd" stroke="{trim_col}" stroke-width="32" />'
                        )
                        if ext.window_mullion_style != "single_casement":
                            parts.append(
                                f'<line x1="{oc_u:.1f}" y1="{sy(z0 + op.sill_mm):.1f}" x2="{oc_u:.1f}" y2="{sy(z0 + op.sill_mm + op.height_mm):.1f}" stroke="{trim_col}" stroke-width="24" />'
                            )
                        if ext.sunshade_chajja_mm > 0:
                            parts.append(
                                f'<rect x="{op_x - 80 * cos_proj:.1f}" y="{sy(z0 + op.sill_mm + op.height_mm + 90):.1f}" width="{vis_w + 160 * cos_proj:.1f}" height="90" fill="{trim_col}" />'
                            )
                    else:
                        parts.append(
                            f'<rect x="{op_x:.1f}" y="{sy(z0 + op.sill_mm + op.height_mm):.1f}" width="{vis_w:.1f}" height="{op.height_mm}" fill="#92400e" stroke="{trim_col}" stroke-width="32" />'
                        )

            if ext.stringcourse_bands:
                parts.append(
                    f'<rect x="{fx0 - 120:.1f}" y="{sy(z0 + fh):.1f}" width="{fw + 240:.1f}" height="100" fill="{plinth_col}" />'
                )

        parts.append(
            f'<rect x="{fx0 - 150:.1f}" y="{sy(z0 + fh):.1f}" width="{fw + 300:.1f}" height="{slab_t}" fill="#94a3b8" stroke="#f8fafc" stroke-width="25" />'
        )
        parts.append(
            f'<line x1="{fx1 + 300:.1f}" y1="{sy(z0 + fh):.1f}" x2="{max_u + 1600:.1f}" y2="{sy(z0 + fh):.1f}" stroke="#64748b" stroke-width="20" stroke-dasharray="100,80" />'
        )
        parts.append(
            f'<text x="{max_u + 400:.1f}" y="{sy(z0 + fh) - 100:.1f}" fill="#94a3b8" font-size="210" font-family="monospace">+{(z0 + fh) / 1000:.2f}m</text>'
        )

    # Roof profile projected in current camera basis sorted far->near
    top_pts = [p for sp in bim.spaces.values() if sp.level_id == top_lv.level_id for p in sp.polygon_mm] or pts_xy
    top_us = [proj_u(p[0], p[1]) for p in top_pts]
    tx0, tx1 = min(top_us), max(top_us)
    z_roof = float(top_lv.z_top_mm)

    ra = bim.roof_assembly
    if ra and ra.faces and ra.roof_type in ("pitched_hip", "tropical_gable", "gable"):
        roof_sorted = sorted(
            (rf for rf in ra.faces if len(rf.vertices_mm) >= 3),
            key=lambda rf: -sum(proj_d(v[0], v[1]) for v in rf.vertices_mm) / len(rf.vertices_mm),
        )
        for rf in roof_sorted:
            pts_str = " ".join(f"{proj_u(x, y):.1f},{sy(z):.1f}" for x, y, z in rf.vertices_mm)
            parts.append(
                f'<polygon points="{pts_str}" fill="{html.escape(rf.color_hex)}" fill-opacity="0.78" stroke="#e2e8f0" stroke-width="35" />'
            )
    elif ra and ra.roof_type == "pergola_modern":
        oh = max(0, ra.overhang_mm)
        parts.append(
            f'<rect x="{tx0 - oh:.1f}" y="{sy(z_roof + 850):.1f}" width="{(tx1 - tx0) + oh * 2:.1f}" height="140" fill="{clad_col}" fill-opacity="0.80" stroke="#e2e8f0" stroke-width="30" />'
        )
        parts.append(
            f'<rect x="{tx0:.1f}" y="{sy(z_roof + 650):.1f}" width="{tx1 - tx0:.1f}" height="650" fill="{wall_col}" fill-opacity="0.35" stroke="#cbd5e1" stroke-width="35" />'
        )
    else:
        parts.append(
            f'<rect x="{tx0:.1f}" y="{sy(z_roof + 900):.1f}" width="{tx1 - tx0:.1f}" height="900" fill="{wall_col}" fill-opacity="0.45" stroke="#cbd5e1" stroke-width="40" />'
        )

    # Staircase stepped profile in Section A-A
    if is_sec and len(levels) >= 2:
        for core in bim.cores.values():
            n_steps = max(8, core.num_risers // 2)
            sw = max(1200, core.width_mm)
            su0 = proj_u(core.x_mm - sw * 0.5, core.y_mm)
            for fl_i in range(len(levels) - 1):
                lv = levels[fl_i]
                sz0 = float(lv.z_base_mm)
                fl_h = float(levels[fl_i + 1].z_base_mm - lv.z_base_mm)
                step_h = fl_h / n_steps
                step_dx = sw / n_steps
                for s in range(n_steps):
                    parts.append(
                        f'<rect x="{su0 + s * step_dx:.1f}" y="{sy(sz0 + (s + 1) * step_h):.1f}" width="{step_dx:.1f}" height="{step_h:.1f}" fill="#f59e0b" fill-opacity="0.55" stroke="#fbbf24" stroke-width="15" />'
                    )

    parts.append(
        f'<text x="{min_u:.0f}" y="480" fill="#f87171" font-size="200" font-family="sans-serif">SCHEMATIC CONCEPT ONLY — NOT FOR CONSTRUCTION</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


__all__ = ["_camera_basis", "export_elevation_and_section_svg"]
