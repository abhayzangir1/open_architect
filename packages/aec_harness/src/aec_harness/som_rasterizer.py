"""Deterministic SoM (Set-of-Marks) SVG Compiler + resvg_py Rasterizer (1536x1536) with Bundled Fonts."""
from __future__ import annotations

import html
from pathlib import Path

import resvg_py
from aec_core.ir.arrangement_dcel import discretize_wall_curve, eval_curve_at_u
from aec_core.ir.schema import RealizedBIM
from aec_core.packs_loader import resolve_packs_dir

DEFAULT_FONT_DIR = resolve_packs_dir() / "fonts"


def compile_plan_som_svg(
    bim: RealizedBIM,
    *,
    level_id: str | None = None,
    size_px: int = 1536,
) -> tuple[str, dict[str, str]]:
    """Render deterministic architectural floorplan SVG with Set-of-Marks numeric tags [M1..Mn]."""
    target_lv = level_id or (
        min(bim.levels.values(), key=lambda lv: lv.z_base_mm).level_id if bim.levels else "L0"
    )
    spaces = [sp for sp in bim.spaces.values() if sp.level_id == target_lv]
    walls = [w for w in bim.walls.values() if w.level_id == target_lv]

    xs: list[float] = []
    ys: list[float] = []
    for sp in spaces:
        for x, y in sp.polygon_mm:
            xs.append(float(x))
            ys.append(float(y))
    if not xs:
        xs, ys = [0.0, 10000.0], [0.0, 10000.0]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(1000.0, max(max_x - min_x, max_y - min_y))
    pad = 120.0
    scale = (size_px - 2 * pad) / span

    def tx(x: float) -> float:
        return pad + (x - min_x) * scale

    def ty(y: float) -> float:
        return size_px - pad - (y - min_y) * scale

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size_px}" height="{size_px}" viewBox="0 0 {size_px} {size_px}">',
        f'<rect width="{size_px}" height="{size_px}" fill="#F8F7F4"/>',
    ]

    som_map: dict[str, str] = {}
    mark_idx = 1

    # Spaces fill + SoM badge
    for sp in spaces:
        if len(sp.polygon_mm) < 3:
            continue
        pts_str = " ".join(f"{tx(x):.1f},{ty(y):.1f}" for x, y in sp.polygon_mm)
        fill = "#E8EEF2" if sp.room_type == "bathroom" else "#EFECE6"
        parts.append(f'<polygon points="{pts_str}" fill="{fill}" stroke="#C8C2B8" stroke-width="1"/>')
        cx = sum(p[0] for p in sp.polygon_mm) / len(sp.polygon_mm)
        cy = sum(p[1] for p in sp.polygon_mm) / len(sp.polygon_mm)
        tag = f"M{mark_idx}"
        mark_idx += 1
        som_map[tag] = sp.semantic_slug or sp.space_id
        sx, sy = tx(cx), ty(cy)
        parts.append(
            f'<rect x="{sx-46:.1f}" y="{sy-22:.1f}" width="92" height="44" rx="6" fill="#18181B" opacity="0.88"/>'
        )
        parts.append(
            f'<text x="{sx:.1f}" y="{sy-2:.1f}" text-anchor="middle" font-family="DejaVu Sans" font-size="16" font-weight="bold" fill="#FFFFFF">{html.escape(tag)}</text>'
        )
        parts.append(
            f'<text x="{sx:.1f}" y="{sy+16:.1f}" text-anchor="middle" font-family="DejaVu Sans" font-size="13" fill="#D4D4D8">{html.escape(sp.label[:12])}</text>'
        )

    # Walls
    vmap = bim.vertices.get(target_lv, {})
    for w in walls:
        if w.wall_type == "open_bay":
            continue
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
        d = " ".join(f"{'M' if i == 0 else 'L'} {tx(p[0]):.1f} {ty(p[1]):.1f}" for i, p in enumerate(pts))
        sw = max(3.0, w.thickness_mm * scale)
        parts.append(f'<path d="{d}" fill="none" stroke="#1F2937" stroke-width="{sw:.1f}" stroke-linecap="square"/>')

    # Openings
    for op in bim.openings.values():
        w = bim.walls.get(op.wall_id)
        if not w or w.level_id != target_lv:
            continue
        va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
        if not va or not vb:
            continue
        pts = discretize_wall_curve((va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm), kind=w.kind)
        c, _, _ = eval_curve_at_u(pts, op.u_pos)
        color = "#B45309" if "door" in op.opening_type else "#0284C7"
        parts.append(f'<circle cx="{tx(c[0]):.1f}" cy="{ty(c[1]):.1f}" r="10" fill="{color}" stroke="#FFFFFF" stroke-width="2"/>')

    # North arrow & 1m scale bar
    parts.append('<text x="60" y="65" font-family="DejaVu Sans" font-size="22" font-weight="bold" fill="#18181B">N ↑</text>')
    bar_px = 1000.0 * scale
    parts.append(f'<line x1="60" y1="{size_px-50}" x2="{60+bar_px:.1f}" y2="{size_px-50}" stroke="#18181B" stroke-width="4"/>')
    parts.append(f'<text x="60" y="{size_px-60}" font-family="DejaVu Sans" font-size="16" fill="#18181B">1.0 m</text>')
    parts.append("</svg>")
    return "\n".join(parts), som_map


def render_plan_som_png(
    bim: RealizedBIM,
    *,
    level_id: str | None = None,
    size_px: int = 1536,
    font_dirs: list[Path] | None = None,
) -> tuple[bytes, dict[str, str]]:
    """Rasterize SoM SVG to PNG bytes via resvg_py with isolated font directories."""
    svg, som_map = compile_plan_som_svg(bim, level_id=level_id, size_px=size_px)
    resolved_font_dir = resolve_packs_dir() / "fonts"
    fdirs = [str(p) for p in (font_dirs or ([resolved_font_dir] if resolved_font_dir.exists() else []))]
    png_bytes = resvg_py.svg_to_bytes(
        svg_string=svg,
        skip_system_fonts=bool(fdirs),
        font_dirs=fdirs or None,
    )
    return png_bytes, som_map
