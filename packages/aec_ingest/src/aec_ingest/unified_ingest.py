"""Universal Any-Input Architectural Reverse-Engineering: Images/Photos/PDFs, 2D DXF, 3D IFC, and 3D Meshes."""
from __future__ import annotations

import base64
import contextlib
import ctypes
import inspect
import io
import itertools
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import ifcopenshell
import numpy as np
import scipy.ndimage as ndi
import trimesh
from aec_agents.llm_gateway import (
    invoke_llm_json,
    load_llm_settings,
    profile_is_usable,
    resolve_target_for_role,
)
from aec_core.ir.architectural_enricher import THEME_PRESETS, populate_interiors_and_shell
from aec_core.ir.arrangement_dcel import compile_arrangement_level
from aec_core.ir.schema import (
    ArchitecturalTheme,
    DCELVertex,
    LevelBand,
    OpeningHost,
    RealizedBIM,
    SiteSpec,
    SpaceVolume,
    WallSegment,
)
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.security.import_quarantine import (
    quarantine_image,
    quarantine_pdf,
    safe_read_zip_entries,
    sanitize_untrusted_label,
)
from PIL import Image
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import polygonize, unary_union

from aec_ingest.dxf_ingest import ingest_generic_dxf_to_bim

MAX_IMAGE_INGEST_BYTES = 10 * 1024 * 1024   # 10 MB image cap
MAX_CAD_BIM_PDF_BYTES = 50 * 1024 * 1024    # 50 MB CAD/BIM/PDF/Mesh cap


@dataclass(slots=True)
class IngestOutcome:
    ok: bool
    source_kind: str
    scale_calibrated: bool
    bim: RealizedBIM
    site: SiteSpec
    warnings: list[str] = field(default_factory=list)
    summary: str = ""


VISION_FLOORPLAN_PROMPT = """Analyze this architectural floorplan, exterior building photo, interior design image, or hand sketch.
Reverse-engineer ALL rooms/zones or massing bays accurately in normalized [0..1] coordinates and estimate scale + style.
Return ONLY valid JSON:
{
  "input_type": "floorplan_2d|exterior_photo|interior_photo|sketch",
  "width_m": 14.0,
  "depth_m": 12.0,
  "num_floors": 1,
  "theme_id": "warm_modern|minimalist_nordic|tropical_courtyard|luxury_dark",
  "rooms": [
    {"space_id": "living", "label": "Living Room", "room_type": "living", "floor_index": 0, "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.5, "h_norm": 0.5}
  ]
}"""


def _infer_room_type(name: str, area_sqm: float = 12.0) -> str:
    n = name.lower()
    if any(k in n for k in ("ots", "court", "atrium", "patio")):
        return "ots"
    if any(k in n for k in ("balcon", "veranda", "terrace", "sitout", "deck")):
        return "balcony"
    if any(k in n for k in ("passage", "corridor", "hallway")):
        return "corridor"
    if "stair" in n:
        return "staircase"
    if any(k in n for k in ("duct", "shaft", "utility", "store", "laundry")):
        return "utility"
    if any(k in n for k in ("kit", "pantry")):
        return "kitchen"
    if any(k in n for k in ("bath", "wc", "toilet", "wash", "restroom")):
        return "bathroom"
    if any(k in n for k in ("master", "m.bed")):
        return "master_bedroom"
    if any(k in n for k in ("bed", "suite")):
        return "bedroom"
    if any(k in n for k in ("din",)):
        return "dining"
    if any(k in n for k in ("study", "lib")):
        return "study"
    if any(k in n for k in ("cafe", "coffee", "bistro")):
        return "cafe"
    if any(k in n for k in ("conf", "meet")):
        return "conference"
    if any(k in n for k in ("off", "work", "studio")):
        return "office"
    if any(k in n for k in ("lobby", "foyer")):
        return "foyer"
    if area_sqm <= 5.2:
        return "bathroom"
    if area_sqm <= 9.5:
        return "kitchen"
    return "living"


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    return f"#{max(0, min(255, round(r))):02X}{max(0, min(255, round(g))):02X}{max(0, min(255, round(b))):02X}"


def _extract_foreground_palette_and_theme(img: Image.Image) -> tuple[str, ArchitecturalTheme]:
    """Foreground-masked reference photo palette extractor (ignores sky, lawn & neutral margins)."""
    arr = np.asarray(img.convert("RGB").resize((64, 64)), dtype=np.float32)
    h, w, _ = arr.shape
    lum = np.mean(arr, axis=2)
    sat = np.max(arr, axis=2) - np.min(arr, axis=2)

    # Mask out likely sky (top 35% blue-dominant), grass/ground (bottom 30% green-dominant), & extremes
    yy, _xx = np.mgrid[0:h, 0:w]
    is_sky = (yy < int(h * 0.40)) & (arr[:, :, 2] > arr[:, :, 0] + 20.0) & (arr[:, :, 2] > 110.0)
    is_lawn = (yy > int(h * 0.65)) & (arr[:, :, 1] > arr[:, :, 0] + 15.0) & (arr[:, :, 1] > arr[:, :, 2] + 15.0)
    is_extreme = (lum > 242.0) | (lum < 16.0)
    fg_mask = ~(is_sky | is_lawn | is_extreme)

    if int(np.sum(fg_mask)) < 48:
        fg_mask = ~is_extreme
    if int(np.sum(fg_mask)) < 16:
        fg_mask = np.ones((h, w), dtype=bool)

    fg_pixels = arr[fg_mask]
    fg_sat = sat[fg_mask]
    fg_lum = float(np.mean(fg_pixels))
    r_m, g_m, b_m = [float(np.median(fg_pixels[:, c])) for c in range(3)]

    if fg_lum < 95.0:
        theme_id = "luxury_dark"
    elif fg_lum > 215.0 and abs(r_m - b_m) < 14.0:
        theme_id = "minimalist_nordic"
    elif r_m - b_m > 16.0 and g_m >= b_m:
        theme_id = "tropical_courtyard" if fg_lum < 185.0 else "warm_modern"
    else:
        theme_id = "warm_modern"

    base_theme = THEME_PRESETS[theme_id].model_copy(deep=True)
    # Derive vivid accent from highest-saturation foreground pixels
    vivid = fg_pixels[fg_sat > float(np.percentile(fg_sat, 65))] if len(fg_pixels) > 8 else fg_pixels
    if len(vivid) > 0:
        ar, ag, ab = [float(np.median(vivid[:, c])) for c in range(3)]
        base_theme.accent_cladding_color = _rgb_to_hex(ar, ag, ab)
    # Light-biased foreground wall tone
    neutral_fg = fg_pixels[fg_sat <= float(np.percentile(fg_sat, 50))] if len(fg_pixels) > 8 else fg_pixels
    if len(neutral_fg) > 0:
        wr, wg, wb = [float(np.median(neutral_fg[:, c])) for c in range(3)]
        if (wr + wg + wb) / 3.0 > 120.0:
            base_theme.exterior_wall_color = _rgb_to_hex(wr, wg, wb)
    base_theme.source = "photo_extract"
    return theme_id, base_theme


def _detect_split_layout(is_wall: np.ndarray) -> Literal["single", "split_lr", "split_tb"]:
    """Detect side-by-side (split_lr) or stacked (split_tb) multi-floor drawing sheets."""
    h, w = is_wall.shape
    if w >= 200:
        cx0, cx1 = int(w * 0.44), int(w * 0.56)
        gutter_v = float(np.mean(is_wall[:, cx0:cx1]))
        left_ink = float(np.mean(is_wall[:, :cx0]))
        right_ink = float(np.mean(is_wall[:, cx1:]))
        if gutter_v < 0.008 and left_ink > 0.015 and right_ink > 0.015:
            return "split_lr"
    if h >= 200:
        cy0, cy1 = int(h * 0.44), int(h * 0.56)
        gutter_h = float(np.mean(is_wall[cy0:cy1, :]))
        top_ink = float(np.mean(is_wall[:cy0, :]))
        bot_ink = float(np.mean(is_wall[cy1:, :]))
        if gutter_h < 0.008 and top_ink > 0.015 and bot_ink > 0.015:
            return "split_tb"
    return "single"


def _trace_mask_polygon(
    comp_mask: np.ndarray,
    scale_x_mm: float,
    scale_y_mm: float,
    total_h_px: int,
    origin_x_px: int = 0,
    origin_y_px: int = 0,
) -> list[tuple[int, int]]:
    """Extract clean simplified millimeter polygon directly from connected component binary mask."""
    ys, xs = np.where(comp_mask)
    if len(xs) < 9:
        return []
    row_polys: list[Polygon] = []
    min_r, max_r = int(ys.min()), int(ys.max())
    for r in range(min_r, max_r + 1):
        cols = np.where(comp_mask[r])[0]
        if len(cols) == 0:
            continue
        splits = np.where(np.diff(cols) > 1)[0] + 1
        for run in np.split(cols, splits):
            x0 = int(run[0]) - origin_x_px
            x1 = int(run[-1]) + 1 - origin_x_px
            y0_cad = total_h_px - (r + 1 - origin_y_px)
            y1_cad = total_h_px - (r - origin_y_px)
            row_polys.append(
                Polygon([
                    (x0 * scale_x_mm, y0_cad * scale_y_mm),
                    (x1 * scale_x_mm, y0_cad * scale_y_mm),
                    (x1 * scale_x_mm, y1_cad * scale_y_mm),
                    (x0 * scale_x_mm, y1_cad * scale_y_mm),
                ])
            )
    if not row_polys:
        return []
    merged = unary_union(row_polys)
    if isinstance(merged, MultiPolygon):
        merged = max(merged.geoms, key=lambda g: g.area)
    if not isinstance(merged, Polygon) or merged.is_empty:
        return []
    tol = max(250.0, min(scale_x_mm, scale_y_mm) * 4.5)
    simp = merged.simplify(tol, preserve_topology=True)
    if not isinstance(simp, Polygon) or len(simp.exterior.coords) < 4:
        simp = merged
    coords = [
        (round(float(x) / 100.0) * 100, round(float(y) / 100.0) * 100)
        for x, y in list(simp.exterior.coords)[:-1]
    ]
    cleaned: list[tuple[int, int]] = []
    for pt in coords:
        if not cleaned or pt != cleaned[-1]:
            cleaned.append(pt)
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1]:
        cleaned.pop()
    return cleaned if len(cleaned) >= 3 else []


def _extract_true_cv_plan_from_image(
    img_bytes: bytes,
    *,
    width_m: float,
    depth_m: float,
    floor_index_override: int | None = None,
) -> tuple[list[dict[str, Any]], str, str, ArchitecturalTheme | None, list[str]]:
    """True SciPy/NumPy morphological adaptive wall & room polygon extractor w/ split-sheet & photo palette support."""
    with Image.open(io.BytesIO(img_bytes)) as im_raw:
        theme_id, extracted_theme = _extract_foreground_palette_and_theme(im_raw)
        w0, h0 = im_raw.size
        aspect = w0 / max(1.0, float(h0))
        target_w = 480
        target_h = max(180, min(640, round(target_w / max(0.35, min(2.8, aspect)))))
        im_gray = im_raw.convert("L").resize((target_w, target_h))
        rgb = np.asarray(im_raw.convert("RGB").resize((target_w, target_h)), dtype=np.float32)

    gray = np.asarray(im_gray, dtype=np.float32)
    warns: list[str] = []

    color_std = float(np.std(rgb[:, :, 0] - rgb[:, :, 2]))
    lum_std = float(np.std(gray))
    white_paper_frac = float(np.mean((gray > 215.0) & (np.max(rgb, axis=2) - np.min(rgb, axis=2) < 28.0)))

    # Adaptive local threshold + global dark stroke + multi-channel RGB Sobel gradient
    local_mean = ndi.uniform_filter(gray, size=25)
    adaptive_dark = (gray < local_mean - 18.0) & (gray < 195.0)
    dark_wall = gray < min(155.0, float(np.percentile(gray, 22)) + 28.0)
    sobel_x = ndi.sobel(gray, axis=1)
    sobel_y = ndi.sobel(gray, axis=0)
    grad = np.hypot(sobel_x, sobel_y)

    rgb_gx = np.maximum.reduce([np.abs(ndi.sobel(rgb[:, :, c], axis=1)) for c in range(3)])
    rgb_gy = np.maximum.reduce([np.abs(ndi.sobel(rgb[:, :, c], axis=0)) for c in range(3)])
    rgb_grad = np.hypot(rgb_gx, rgb_gy)
    edge_mag = np.maximum(grad, rgb_grad)
    edge_thresh = max(38.0, float(np.percentile(edge_mag, 86)))
    edge_wall = edge_mag > edge_thresh

    strong_edges = edge_mag > max(36.0, float(np.percentile(edge_mag, 85)))
    n_strong = int(np.sum(strong_edges))
    if n_strong >= 20:
        is_ortho = (rgb_gx > 2.2 * rgb_gy) | (rgb_gy > 2.2 * rgb_gx)
        ortho_edge_frac = float(np.mean(is_ortho[strong_edges]))
        row_dens = np.mean(strong_edges & (rgb_gy > 2.0 * rgb_gx), axis=1)
        col_dens = np.mean(strong_edges & (rgb_gx > 2.0 * rgb_gy), axis=0)
        axis_line_count = int(np.sum(row_dens >= 0.20)) + int(np.sum(col_dens >= 0.20))
    else:
        ortho_edge_frac = 0.0
        axis_line_count = 0

    combined_dark = dark_wall | adaptive_dark
    # Colored 2D floorplans may have low white_paper_frac and color-zone boundaries rather than dark ink on white
    if white_paper_frac < 0.30 and float(np.mean(combined_dark)) >= 0.28:
        wall_mask = edge_wall
    elif white_paper_frac < 0.30 and ortho_edge_frac >= 0.55:
        wall_mask = combined_dark | edge_wall
    else:
        wall_mask = combined_dark if float(np.mean(combined_dark)) < 0.35 else edge_wall

    panel_layout = _detect_split_layout(wall_mask) if floor_index_override is None else "single"

    struct = np.ones((3, 3), dtype=bool)
    wall_closed = ndi.binary_closing(wall_mask, structure=struct, iterations=2)
    wall_closed = ndi.binary_dilation(wall_closed, structure=struct, iterations=1)

    free_space = ~wall_closed
    labeled, n_comp = ndi.label(free_space)

    border_labels = set(np.unique(labeled[0, :]).tolist())
    border_labels.update(np.unique(labeled[-1, :]).tolist())
    border_labels.update(np.unique(labeled[:, 0]).tolist())
    border_labels.update(np.unique(labeled[:, -1]).tolist())
    border_labels.discard(0)

    eff_aspect = (aspect * 0.5 if panel_layout == "split_lr" else (aspect * 2.0 if panel_layout == "split_tb" else aspect))
    w_mm = max(6000, round(width_m * 1000.0))
    d_mm = max(6000, round(max(width_m / max(0.35, eff_aspect), depth_m) * 1000.0))
    panel_w_px = target_w // 2 if panel_layout == "split_lr" else target_w
    panel_h_px = target_h // 2 if panel_layout == "split_tb" else target_h
    sx_mm = w_mm / float(panel_w_px)
    sy_mm = d_mm / float(panel_h_px)

    total_px = target_w * target_h
    interior_comps: list[tuple[int, int]] = []
    min_comp_px = max(48, int(total_px * 0.0028))
    for cid in range(1, n_comp + 1):
        if cid in border_labels:
            continue
        px_count = int(np.sum(labeled == cid))
        if px_count >= min_comp_px:
            interior_comps.append((cid, px_count))

    if len(interior_comps) < 2 and white_paper_frac >= 0.40 and ortho_edge_frac >= 0.45:
        bridged = (
            ndi.binary_closing(wall_mask, structure=np.ones((1, 9), dtype=bool))
            | ndi.binary_closing(wall_mask, structure=np.ones((9, 1), dtype=bool))
        )
        bridged = ndi.binary_dilation(bridged, structure=struct, iterations=1)
        labeled_b, n_comp_b = ndi.label(~bridged)
        bl_b = set(np.unique(labeled_b[0, :]).tolist())
        bl_b.update(np.unique(labeled_b[-1, :]).tolist())
        bl_b.update(np.unique(labeled_b[:, 0]).tolist())
        bl_b.update(np.unique(labeled_b[:, -1]).tolist())
        bl_b.discard(0)
        comps_b = [
            (cid, int(np.sum(labeled_b == cid)))
            for cid in range(1, n_comp_b + 1)
            if cid not in bl_b and int(np.sum(labeled_b == cid)) >= min_comp_px
        ]
        if len(comps_b) > len(interior_comps):
            labeled, interior_comps = labeled_b, comps_b

    interior_comps.sort(key=lambda t: t[1], reverse=True)

    # Check photographic sky+lawn signature vs multi-room orthogonal 2D floorplan
    h_img = rgb.shape[0]
    top_band = rgb[: max(1, int(h_img * 0.35)), :, :]
    bot_band = rgb[min(h_img - 1, int(h_img * 0.65)) :, :, :]
    top_sky_frac = float(np.mean((top_band[:, :, 2] > top_band[:, :, 0] + 15.0) & (top_band[:, :, 2] > 100.0)))
    bot_lawn_frac = float(np.mean((bot_band[:, :, 1] > bot_band[:, :, 0] + 10.0) & (bot_band[:, :, 1] > bot_band[:, :, 2] + 10.0)))
    interior_area_frac = sum(px for _c, px in interior_comps) / max(1, total_px)

    looks_like_colored_2d_plan = (
        len(interior_comps) >= 2
        and ortho_edge_frac >= 0.55
        and (axis_line_count >= 4 or interior_area_frac >= 0.25)
        and not (top_sky_frac > 0.35 and bot_lawn_frac > 0.25 and interior_area_frac < 0.40)
    )

    if color_std > 14.0 and (lum_std > 18.0 or color_std > 28.0) and white_paper_frac < 0.30 and not looks_like_colored_2d_plan:
        source_kind = "exterior_photo" if color_std > 16.0 else "interior_reference"
        warns.append(
            f"Detected photographic reference ({source_kind}, no closed 2D plan lines); extracted foreground palette ('{theme_id}', wall={extracted_theme.exterior_wall_color}, accent={extracted_theme.accent_cladding_color})."
        )
        specs = [
            {
                "space_id": f"photo_f{floor_index_override or 0}_zone",
                "label": "Reference Primary Bay",
                "room_type": "living",
                "floor_index": floor_index_override or 0,
                "polygon_mm": [(0, 0), (w_mm, 0), (w_mm, d_mm), (0, d_mm)],
            }
        ]
        return specs, source_kind, theme_id, extracted_theme, warns

    specs: list[dict[str, Any]] = []
    for idx, (cid, _px_count) in enumerate(interior_comps[:16]):
        comp_mask = labeled == cid
        ys_c, xs_c = np.where(comp_mask)
        cx_px, cy_px = float(np.mean(xs_c)), float(np.mean(ys_c))

        f_idx = floor_index_override if floor_index_override is not None else 0
        ox_px, oy_px = 0, 0
        if floor_index_override is None:
            if panel_layout == "split_lr" and cx_px > target_w * 0.5:
                f_idx = 1
                ox_px = target_w // 2
            elif panel_layout == "split_tb" and cy_px > target_h * 0.5:
                f_idx = 1
                oy_px = target_h // 2

        poly = _trace_mask_polygon(comp_mask, sx_mm, sy_mm, panel_h_px, origin_x_px=ox_px, origin_y_px=oy_px)
        if len(poly) < 3:
            continue
        p_area = Polygon(poly).area / 1_000_000.0
        if p_area < 1.2:
            continue
        sid = f"cv_f{f_idx}_room_{idx + 1}"
        if idx == 0:
            rt, lbl = "living", "Main Hall / Living"
        elif idx == 1 and p_area >= 9.0:
            rt, lbl = "bedroom", f"Room {idx + 1}"
        elif p_area <= 5.5:
            rt, lbl = "bathroom", f"Wet Zone {idx + 1}"
        elif p_area <= 9.5:
            rt, lbl = "kitchen", f"Kitchen / Service {idx + 1}"
        else:
            rt, lbl = "bedroom", f"Suite {idx + 1}"
        specs.append({
            "space_id": sid,
            "label": lbl,
            "room_type": rt,
            "floor_index": f_idx,
            "polygon_mm": poly,
        })

    if specs:
        source_kind = "floorplan_cv"
        if panel_layout != "single":
            warns.append(f"Detected multi-floor split sheet ({panel_layout}) with {len(specs)} polygon rooms.")
        else:
            warns.append(f"Extracted {len(specs)} true geometric polygon room(s) via morphological contour tracing.")
        return specs, source_kind, theme_id, None, warns

    if white_paper_frac < 0.42 and (color_std > 12.0 or lum_std > 18.0):
        source_kind = "exterior_photo" if color_std > 16.0 else "interior_reference"
        warns.append(
            f"Detected photographic reference ({source_kind}, no closed 2D plan lines); extracted foreground palette ('{theme_id}', wall={extracted_theme.exterior_wall_color}, accent={extracted_theme.accent_cladding_color})."
        )
        specs = [
            {
                "space_id": f"photo_f{floor_index_override or 0}_zone",
                "label": "Reference Primary Bay",
                "room_type": "living",
                "floor_index": floor_index_override or 0,
                "polygon_mm": [(0, 0), (w_mm, 0), (w_mm, d_mm), (0, d_mm)],
            }
        ]
        return specs, source_kind, theme_id, extracted_theme, warns

    warns.append("Image contains no enclosed multi-room partitions; imported as single unpartitioned bounding bay.")
    specs = [
        {
            "space_id": f"sketch_f{floor_index_override or 0}_bay_1",
            "label": "Unpartitioned Sketch Bay",
            "room_type": "living",
            "floor_index": floor_index_override or 0,
            "polygon_mm": [(0, 0), (w_mm, 0), (w_mm, d_mm), (0, d_mm)],
        }
    ]
    return specs, "sketch_unpartitioned", theme_id, None, warns


def _extract_vector_pdf_page(
    page: Any,
    *,
    width_m: float,
    depth_m: float,
    floor_index: int,
    auto_scale: bool = False,
) -> list[dict[str, Any]]:
    """Extract enclosed architectural polygons and room text labels from a vector PDF page via pypdfium2."""
    import pypdfium2.raw as pdf_raw

    tp = page.get_textpage()
    raw_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    text_labels: list[tuple[float, float, str]] = []

    for obj in page.get_objects():
        if obj.type == pdf_raw.FPDF_PAGEOBJ_TEXT:
            with contextlib.suppress(Exception):
                x0, y0, x1, y1 = obj.get_bounds()
                txt = sanitize_untrusted_label(tp.get_text_bounded(x0, y0, x1, y1))
                if txt:
                    text_labels.append(((x0 + x1) * 0.5, (y0 + y1) * 0.5, txt))
        elif obj.type == pdf_raw.FPDF_PAGEOBJ_PATH:
            n_seg = pdf_raw.FPDFPath_CountSegments(obj.raw)
            if n_seg < 2 or n_seg > 4000:
                continue
            mat = obj.get_matrix()
            pts_cur: list[tuple[float, float]] = []
            start_pt: tuple[float, float] | None = None
            for i in range(n_seg):
                seg = pdf_raw.FPDFPath_GetPathSegment(obj.raw, i)
                px_c, py_c = ctypes.c_float(), ctypes.c_float()
                pdf_raw.FPDFPathSegment_GetPoint(seg, ctypes.byref(px_c), ctypes.byref(py_c))
                wx, wy = mat.on_point(float(px_c.value), float(py_c.value))
                seg_type = pdf_raw.FPDFPathSegment_GetType(seg)
                is_close = bool(pdf_raw.FPDFPathSegment_GetClose(seg))
                if seg_type == pdf_raw.FPDF_SEGMENT_MOVETO:
                    pts_cur = [(wx, wy)]
                    start_pt = (wx, wy)
                else:
                    if pts_cur:
                        raw_lines.append((pts_cur[-1], (wx, wy)))
                    pts_cur.append((wx, wy))
                    if is_close and start_pt is not None:
                        raw_lines.append(((wx, wy), start_pt))

    if len(raw_lines) < 4:
        return []

    all_x = [p[0] for seg in raw_lines for p in seg]
    all_y = [p[1] for seg in raw_lines for p in seg]
    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)

    # Filter out outer titleblock/sheet border lines spanning >= 92% of page bounds
    filtered_lines = []
    for a, b in raw_lines:
        seg_len = math.hypot(b[0] - a[0], b[1] - a[1])
        if seg_len <= 2.0:
            continue
        dx_s, dy_s = abs(b[0] - a[0]), abs(b[1] - a[1])
        is_sheet_frame = (
            (dx_s >= 0.92 * span_x and (a[1] <= min_y + 0.03 * span_y or a[1] >= max_y - 0.03 * span_y))
            or (dy_s >= 0.92 * span_y and (a[0] <= min_x + 0.03 * span_x or a[0] >= max_x - 0.03 * span_x))
        )
        if not is_sheet_frame:
            filtered_lines.append((a, b))
    if len(filtered_lines) < 4:
        filtered_lines = [(a, b) for a, b in raw_lines if math.hypot(b[0] - a[0], b[1] - a[1]) > 2.0]

    # Auto-infer imperial building width from matched room dimension text when scale is uncalibrated
    fx_x = [p[0] for seg in filtered_lines for p in seg] or all_x
    fy_y = [p[1] for seg in filtered_lines for p in seg] or all_y
    f_min_x, f_max_x = min(fx_x), max(fx_x)
    f_min_y = min(fy_y)
    f_span_x = max(1.0, f_max_x - f_min_x)

    w_mm = max(6000.0, width_m * 1000.0)
    scale = w_mm / f_span_x

    if auto_scale and text_labels:
        _dim_re = re.compile(r"(\d+)['′]\s*-?\s*(\d+)?[\"″]?\s*[xX×]\s*(\d+)['′]\s*-?\s*(\d+)?[\"″]?")
        pt_lines = [LineString([a, b]) for a, b in filtered_lines]
        with contextlib.suppress(Exception):
            pt_polys = [p for p in polygonize(unary_union(pt_lines)) if p.area >= 400.0]
            scale_ests: list[float] = []
            for p_pt in pt_polys:
                if any(q.area < p_pt.area * 0.78 and p_pt.contains(q.representative_point()) for q in pt_polys if q is not p_pt):
                    continue
                for lx, ly, ltxt in text_labels:
                    m_dim = _dim_re.search(ltxt)
                    if m_dim and p_pt.contains(Point(lx, ly)):
                        rw_ft = int(m_dim.group(1)) + int(m_dim.group(2) or 0) / 12.0
                        rd_ft = int(m_dim.group(3)) + int(m_dim.group(4) or 0) / 12.0
                        area_mm2 = rw_ft * rd_ft * (304.8 ** 2)
                        s_est = math.sqrt(area_mm2 / p_pt.area)
                        if 5.0 <= (f_span_x * s_est) / 1000.0 <= 120.0:
                            scale_ests.append(s_est)
                        break
            if scale_ests:
                scale_ests.sort()
                scale = scale_ests[len(scale_ests) // 2]
                w_mm = max(6000.0, f_span_x * scale)

    scaled_lines = [
        LineString([((a[0] - f_min_x) * scale, (a[1] - f_min_y) * scale), ((b[0] - f_min_x) * scale, (b[1] - f_min_y) * scale)])
        for a, b in filtered_lines
    ]
    noded_lines = unary_union(scaled_lines)
    raw_cycles = [p for p in polygonize(noded_lines) if p.area >= 1_200_000.0]
    if len(raw_cycles) < 2:
        return []

    # Reject thin double-wall cavity slivers (half-width <= 350mm), keeping real rooms, passages & balconies
    non_sliver = [p for p in raw_cycles if not p.buffer(-350.0).is_empty]
    cycles = non_sliver if len(non_sliver) >= 2 else raw_cycles

    # Drop outer container wrappers that strictly enclose 2+ inner rooms
    max_area = max(p.area for p in cycles)
    non_wrappers: list[Polygon] = []
    for p in cycles:
        if p.area >= max_area * 0.92 and len(cycles) >= 3:
            continue
        inner_count = sum(
            1 for q in cycles if q is not p and q.area < p.area * 0.78 and p.contains(q.representative_point())
        )
        if inner_count >= 2:
            continue
        non_wrappers.append(p)
    chosen = non_wrappers if len(non_wrappers) >= 2 else cycles
    chosen.sort(key=lambda p: (round(p.bounds[1] / 2500.0), round(p.bounds[0] / 2500.0), -p.area))

    def _pick_best_label(poly: Polygon, idx: int) -> str:
        cands: list[str] = []
        for lx, ly, ltxt in text_labels:
            pt_mm = Point((lx - f_min_x) * scale, (ly - f_min_y) * scale)
            if poly.contains(pt_mm):
                cands.append(ltxt)
        room_kw = ("living", "bed", "master", "kitchen", "toilet", "bath", "balcon", "passage", "stair", "study", "dining", "hall", "ots", "foyer")
        for c in cands:
            if any(k in c.lower() for k in room_kw):
                return c
        for c in cands:
            if "fridge" not in c.lower() and any(ch.isalpha() for ch in c):
                return c
        return f"PDF Room {idx + 1}"

    specs: list[dict[str, Any]] = []
    for idx, poly in enumerate(chosen[:40]):
        coords = [(round(px / 50.0) * 50, round(py / 50.0) * 50) for px, py in list(poly.exterior.coords)[:-1]]
        if len(coords) < 3:
            continue
        area_s = round(poly.area / 1_000_000.0, 2)
        lbl = _pick_best_label(poly, idx)
        specs.append({
            "space_id": f"pdf_f{floor_index}_room_{idx + 1}",
            "label": lbl,
            "room_type": _infer_room_type(lbl, area_s),
            "floor_index": floor_index,
            "polygon_mm": coords,
        })
    return specs


def _compile_normalized_rooms(
    rooms: list[dict[str, Any]],
    *,
    width_m: float,
    depth_m: float,
    num_floors: int = 1,
    theme_id: str = "warm_modern",
    extracted_theme: ArchitecturalTheme | None = None,
    source_origin: str = "image_ingest",
    scale_calibrated: bool = True,
) -> tuple[RealizedBIM, SiteSpec]:
    w_mm = max(6000, round(width_m * 1000.0))
    d_mm = max(6000, round(depth_m * 1000.0))

    by_floor: dict[int, list[dict[str, Any]]] = {}
    for i, r in enumerate(rooms):
        f_idx = max(0, int(r.get("floor_index", 0)))
        if "polygon_mm" in r and len(r["polygon_mm"]) >= 3:
            spec = dict(r)
            spec.setdefault("space_id", f"room_f{f_idx}_{i + 1}")
        else:
            x_n = max(0.0, min(0.98, float(r.get("x_norm", 0.0))))
            y_n = max(0.0, min(0.98, float(r.get("y_norm", 0.0))))
            w_n = max(0.02, min(1.0 - x_n, float(r.get("w_norm", 0.25))))
            h_n = max(0.02, min(1.0 - y_n, float(r.get("h_norm", 0.25))))
            x0 = round(x_n * w_mm / 50.0) * 50
            # Flip image top-down y_norm into CAD bottom-up (+Y north) coordinates
            y0 = max(0, round((1.0 - y_n - h_n) * d_mm / 50.0) * 50)
            rw = max(1000, round(w_n * w_mm / 50.0) * 50)
            rh = max(1000, round(h_n * d_mm / 50.0) * 50)
            sid = sanitize_untrusted_label(str(r.get("space_id") or f"room_f{f_idx}_{i + 1}")) or f"room_{i+1}"
            rt_raw = str(r.get("room_type") or "").strip().lower()
            rt_norm = rt_raw if rt_raw in {"living", "bedroom", "master_bedroom", "kitchen", "bathroom", "balcony", "corridor", "staircase", "utility", "dining", "study", "foyer", "ots", "office", "cafe", "conference"} else _infer_room_type(str(r.get("label") or rt_raw or sid))
            spec = {
                "space_id": sid,
                "label": sanitize_untrusted_label(str(r.get("label") or sid.title())) or sid,
                "room_type": rt_norm,
                "floor_index": f_idx,
                "polygon_mm": [(x0, y0), (x0 + rw, y0), (x0 + rw, y0 + rh), (x0, y0 + rh)],
            }
        by_floor.setdefault(f_idx, []).append(spec)

    max_f_idx = max(by_floor.keys(), default=0)
    eff_floors = max(num_floors, max_f_idx + 1)

    reg = SemanticSlugRegistry()
    levels: dict[str, LevelBand] = {}
    all_spaces: dict[str, SpaceVolume] = {}
    all_verts: dict[str, dict[str, DCELVertex]] = {}
    all_walls: dict[str, WallSegment] = {}
    all_ops: dict[str, OpeningHost] = {}

    for f_idx in range(eff_floors):
        lid = f"L{f_idx}"
        z0 = f_idx * 3150
        lv = LevelBand(
            level_id=lid,
            label="Ground Floor" if f_idx == 0 else f"Level {f_idx}",
            floor_index=f_idx,
            z_base_mm=z0,
            z_top_mm=z0 + 3150,
        )
        levels[lid] = lv
        f_specs = by_floor.get(f_idx, [])
        if not f_specs:
            continue
        sp_l, v_l, w_l, op_l = compile_arrangement_level(level=lv, space_specs=f_specs, door_pairs=[], registry=reg)
        sids = list(sp_l.keys())
        for a, b in itertools.pairwise(sids):
            for w in w_l.values():
                if {w.left_space_id, w.right_space_id} == {a, b} and w.length_mm >= 900:
                    oid = f"door_{lid}_{a}_{b}"
                    op_l[oid] = OpeningHost(
                        opening_id=oid,
                        semantic_slug=oid,
                        wall_id=w.wall_id,
                        block_id="D_ROOM_900",
                        opening_type="room_door",
                        u_pos=0.5,
                        width_mm=900,
                        height_mm=2100,
                        sill_mm=0,
                        connects_spaces=[a, b],
                    )
                    break
        all_spaces.update(sp_l)
        all_verts[lid] = v_l
        all_walls.update(w_l)
        all_ops.update(op_l)

    all_x = [p[0] for sp in all_spaces.values() for p in sp.polygon_mm] or [0, w_mm]
    all_y = [p[1] for sp in all_spaces.values() for p in sp.polygon_mm] or [0, d_mm]
    site = SiteSpec(
        plot_polygon_mm=[
            (min(all_x) - 1500, min(all_y) - 1500),
            (max(all_x) + 1500, min(all_y) - 1500),
            (max(all_x) + 1500, max(all_y) + 1500),
            (min(all_x) - 1500, max(all_y) + 1500),
        ],
        num_floors=eff_floors,
    )
    bim = RealizedBIM(
        levels=levels,
        spaces=all_spaces,
        vertices=all_verts,
        walls=all_walls,
        openings=all_ops,
        semantic_to_uuid=reg.export_map(),
        scale_calibrated=scale_calibrated,
        source_origin=source_origin,
    )
    if extracted_theme is not None:
        bim.theme = extracted_theme
    return populate_interiors_and_shell(bim, site, theme_id=theme_id if extracted_theme is None else None), site


def _extract_ifc_wall_endpoints(iwall: Any, to_mm: float) -> tuple[tuple[int, int], tuple[int, int], int] | None:
    """Extract exact wall centerline endpoints & thickness from Axis/Polyline or ExtrudedAreaSolid."""
    import ifcopenshell.util.placement as ifc_place

    if not iwall.ObjectPlacement:
        return None
    mat = ifc_place.get_local_placement(iwall.ObjectPlacement)

    def _xform(lx: float, ly: float) -> tuple[int, int]:
        wx = float(mat[0, 0]) * lx + float(mat[0, 1]) * ly + float(mat[0, 3]) * to_mm
        wy = float(mat[1, 0]) * lx + float(mat[1, 1]) * ly + float(mat[1, 3]) * to_mm
        return round(wx), round(wy)

    reps = iwall.Representation.Representations if iwall.Representation else []
    # 1) Prefer Axis representation if present (exact centerline!)
    for rep in reps:
        if getattr(rep, "RepresentationIdentifier", "") == "Axis":
            for item in rep.Items:
                pts = getattr(item, "Points", None)
                if pts and len(pts) >= 2:
                    p0 = pts[0].Coordinates
                    p1 = pts[-1].Coordinates
                    return _xform(float(p0[0]) * to_mm, float(p0[1]) * to_mm), _xform(float(p1[0]) * to_mm, float(p1[1]) * to_mm), 230

    # 2) Extract exact dimensions from Body IfcExtrudedAreaSolid
    for rep in reps:
        for item in rep.Items:
            prof = getattr(item, "SweptArea", None)
            if prof is None:
                continue
            if hasattr(prof, "XDim") and hasattr(prof, "YDim"):
                lx = float(prof.XDim) * to_mm
                ly = float(prof.YDim) * to_mm
                pos = getattr(prof, "Position", None)
                cx_off = float(pos.Location.Coordinates[0]) * to_mm if pos and pos.Location else 0.0
                cy_off = float(pos.Location.Coordinates[1]) * to_mm if pos and pos.Location else 0.0
                if lx >= ly:
                    return _xform(cx_off - lx * 0.5, cy_off), _xform(cx_off + lx * 0.5, cy_off), max(60, round(ly))
                return _xform(cx_off, cy_off - ly * 0.5), _xform(cx_off, cy_off + ly * 0.5), max(60, round(lx))

            outer = getattr(prof, "OuterCurve", None)
            pts_raw: list[tuple[float, float]] = []
            if outer is not None and hasattr(outer, "Points") and outer.Points is not None:
                coord_list = getattr(outer.Points, "CoordList", None)
                if coord_list:
                    pts_raw = [(float(c[0]) * to_mm, float(c[1]) * to_mm) for c in coord_list]
                else:
                    pts_raw = [(float(p.Coordinates[0]) * to_mm, float(p.Coordinates[1]) * to_mm) for p in outer.Points]
            if len(pts_raw) >= 3:
                xs = [p[0] for p in pts_raw]
                ys = [p[1] for p in pts_raw]
                dx, dy = max(xs) - min(xs), max(ys) - min(ys)
                if dx >= dy:
                    ym = (min(ys) + max(ys)) * 0.5
                    return _xform(min(xs), ym), _xform(max(xs), ym), max(60, min(350, round(dy)))
                xm = (min(xs) + max(xs)) * 0.5
                return _xform(xm, min(ys)), _xform(xm, max(ys)), max(60, min(350, round(dx)))

    return None


def _extract_ifc_poly_points(entity: Any, mat: Any, to_mm: float) -> list[tuple[int, int]]:
    """Extract world-space XY polygon points from IfcSpace or IfcSlab."""
    def _xform(lx: float, ly: float) -> tuple[int, int]:
        wx = float(mat[0, 0]) * lx + float(mat[0, 1]) * ly + float(mat[0, 3]) * to_mm
        wy = float(mat[1, 0]) * lx + float(mat[1, 1]) * ly + float(mat[1, 3]) * to_mm
        return round(wx), round(wy)

    if entity.Representation:
        for rep in entity.Representation.Representations:
            for item in rep.Items:
                prof = getattr(item, "SweptArea", None)
                if prof is None:
                    continue
                if hasattr(prof, "XDim") and hasattr(prof, "YDim"):
                    sx = max(600.0, float(prof.XDim) * to_mm)
                    sy = max(600.0, float(prof.YDim) * to_mm)
                    return [_xform(0.0, 0.0), _xform(sx, 0.0), _xform(sx, sy), _xform(0.0, sy)]
                outer = getattr(prof, "OuterCurve", None)
                if outer is not None and hasattr(outer, "Points") and outer.Points is not None:
                    coord_list = getattr(outer.Points, "CoordList", None)
                    if coord_list:
                        pts = [_xform(float(c[0]) * to_mm, float(c[1]) * to_mm) for c in coord_list]
                    else:
                        pts = [_xform(float(p.Coordinates[0]) * to_mm, float(p.Coordinates[1]) * to_mm) for p in outer.Points]
                    if len(pts) >= 2 and pts[0] == pts[-1]:
                        pts = pts[:-1]
                    if len(pts) >= 3:
                        return pts
    return []


async def ingest_architectural_file(
    *,
    filename: str,
    raw_bytes: bytes,
    workspace_dir: Path,
    reference_width_m: float | None = None,
    vision_analyst: Callable[..., Any] | None = None,
    selected_pages: list[int] | None = None,
) -> IngestOutcome:
    """Unified reverse-engineering for Images/Photos/PDFs, DXF, multi-storey IFC, and multi-storey 3D Meshes."""
    ext = Path(filename).suffix.lower()

    # Handle .zip bundles safely via import_quarantine
    if ext == ".zip":
        entries = safe_read_zip_entries(raw_bytes)
        for ename, ebytes in entries.items():
            sub_ext = Path(ename).suffix.lower()
            if sub_ext in {".dxf", ".ifc", ".pdf", ".png", ".jpg", ".jpeg", ".glb", ".obj", ".stl"}:
                return await ingest_architectural_file(
                    filename=ename,
                    raw_bytes=ebytes,
                    workspace_dir=workspace_dir,
                    reference_width_m=reference_width_m,
                    vision_analyst=vision_analyst,
                    selected_pages=selected_pages,
                )
        raise ValueError("ZIP archive contains no supported architectural files")

    # 1. Image or Multi-Page Vector/Scanned PDF -> Quarantine + VLM/vision_analyst + Deterministic CV
    if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf"}:
        warns: list[str] = []
        width_m = float(reference_width_m or 14.0)
        depth_m = width_m * 0.85
        scale_ok = reference_width_m is not None
        if not scale_ok:
            warns.append("Scale defaulted to 14.0m frontage; enter Reference Width (m) to calibrate exact dimensions.")

        if ext == ".pdf":
            import pypdfium2 as pdfium

            if len(raw_bytes) > MAX_CAD_BIM_PDF_BYTES:
                raise ValueError(f"PDF exceeds {MAX_CAD_BIM_PDF_BYTES // (1024 * 1024)} MB cap")
            q_pdf = quarantine_pdf(raw_bytes)
            warns.extend(q_pdf.stripped_threats)
            pdf_doc = pdfium.PdfDocument(raw_bytes)
            n_pages = len(pdf_doc)
            if n_pages == 0:
                raise ValueError("PDF contains zero pages")
            pages_sel = selected_pages if selected_pages is not None else list(range(min(n_pages, 4)))
            pages_sel = [p for p in pages_sel if 0 <= p < n_pages] or [0]

            all_pdf_rooms: list[dict[str, Any]] = []
            theme_id = "warm_modern"
            vector_pages = 0
            resolved_vis = resolve_target_for_role(workspace_dir, "vision_analyst")
            store_pdf = load_llm_settings(workspace_dir)
            prof_pdf = resolved_vis[0] if resolved_vis else store_pdf.profiles.get(store_pdf.active_profile_id)
            has_vlm_pdf = (vision_analyst is not None) or profile_is_usable(prof_pdf, workspace_dir)

            for fl_i, p_idx in enumerate(pages_sel):
                page = pdf_doc[p_idx]
                vec_rooms = _extract_vector_pdf_page(
                    page,
                    width_m=width_m,
                    depth_m=depth_m,
                    floor_index=fl_i,
                    auto_scale=not scale_ok,
                )
                max_vec_area_sqm = (
                    max((Polygon(r["polygon_mm"]).area / 1_000_000.0 for r in vec_rooms if r.get("polygon_mm")), default=0.0)
                    if vec_rooms
                    else 0.0
                )
                ocr_txt = ""
                with contextlib.suppress(Exception):
                    ocr_txt = page.get_textpage().get_text_bounded()[:2200]
                ocr_room_mentions = len(
                    re.findall(r"\b(?:bedroom|kitchen|living|toilet|bath|balcony|passage|dining|study|stair)\b", ocr_txt, re.IGNORECASE)
                )

                pg_png: bytes | None = None
                needs_vlm_fusion = (
                    not vec_rooms
                    or (
                        has_vlm_pdf
                        and (
                            len(vec_rooms) < 4
                            or max_vec_area_sqm > 90.0
                            or ocr_room_mentions >= max(8, len(vec_rooms) + 4)
                        )
                    )
                )
                if needs_vlm_fusion:
                    pil_page = page.render(scale=2.5).to_pil()
                    pbuf = io.BytesIO()
                    pil_page.save(pbuf, format="PNG")
                    pg_png = pbuf.getvalue()

                vlm_rooms: list[dict[str, Any]] = []
                if pg_png is not None and has_vlm_pdf:
                    try:
                        if vision_analyst is not None:
                            vout = vision_analyst(pg_png, filename=f"{filename}#p{p_idx + 1}")
                            if inspect.isawaitable(vout):
                                vout = await vout
                        else:
                            ocr_note = f"\nPDF embedded OCR text for exact labels & dimensions:\n{ocr_txt}" if ocr_txt else ""
                            vout = await invoke_llm_json(
                                workspace_dir,
                                system_prompt=VISION_FLOORPLAN_PROMPT,
                                user_prompt=(
                                    f"Reverse-engineer architectural rooms/zones, stairs, balconies, bathrooms & scale from PDF page {p_idx + 1} of '{filename}'.{ocr_note}"
                                ),
                                image_b64=base64.b64encode(pg_png).decode("ascii"),
                                role_id="vision_analyst",
                            )
                        if isinstance(vout, dict) and isinstance(vout.get("rooms"), list) and len(vout["rooms"]) >= 2:
                            vlm_rooms = [
                                {
                                    **dict(rm),
                                    "floor_index": fl_i,
                                    "room_type": _infer_room_type(f"{rm.get('room_type', '')} {rm.get('label', '')}"),
                                }
                                for rm in vout["rooms"]
                                if isinstance(rm, dict)
                            ]
                            if fl_i == 0:
                                with contextlib.suppress(Exception):
                                    w_est = float(vout.get("width_m") or 0)
                                    d_est = float(vout.get("depth_m") or 0)
                                    if reference_width_m is None and 6.0 <= w_est <= 120.0:
                                        width_m = w_est
                                    if 5.0 <= d_est <= 120.0:
                                        depth_m = d_est
                                    scale_ok = scale_ok or (6.0 <= w_est <= 120.0)
                            tid_v = str(vout.get("theme_id", theme_id))
                            if tid_v in THEME_PRESETS:
                                theme_id = tid_v
                    except Exception as exc:  # noqa: BLE001
                        warns.append(f"PDF VLM fallback ({exc})")

                if vlm_rooms and (not vec_rooms or max_vec_area_sqm > 90.0 or len(vlm_rooms) > len(vec_rooms)):
                    all_pdf_rooms.extend(vlm_rooms)
                    warns.append(f"Extracted {len(vlm_rooms)} semantic rooms from PDF page {p_idx + 1} via Vision + OCR fusion.")
                elif vec_rooms:
                    all_pdf_rooms.extend(vec_rooms)
                    vector_pages += 1
                elif pg_png is not None:
                    pg_rooms, _pg_kind, pg_theme, _pg_ext_theme, pg_warns = _extract_true_cv_plan_from_image(
                        pg_png, width_m=width_m, depth_m=depth_m, floor_index_override=fl_i
                    )
                    all_pdf_rooms.extend(pg_rooms)
                    theme_id = pg_theme
                    warns.extend(pg_warns)

            if vector_pages:
                warns.append(f"Extracted vector CAD geometry from {vector_pages}/{len(pages_sel)} PDF page(s) (total {n_pages} page(s)).")

            bim, site = _compile_normalized_rooms(
                all_pdf_rooms,
                width_m=width_m,
                depth_m=depth_m,
                num_floors=max(1, len(pages_sel)),
                theme_id=theme_id,
                source_origin="pdf_drawing",
                scale_calibrated=scale_ok,
            )
            return IngestOutcome(
                ok=True,
                source_kind="pdf_drawing",
                scale_calibrated=scale_ok,
                bim=bim,
                site=site,
                warnings=warns,
                summary=f"Ingested {len(pages_sel)}-page PDF '{filename}' ({n_pages} total pages) -> {len(bim.levels)} level(s), {len(bim.spaces)} space(s).",
            )

        # Raster Image Path (<= 10 MB, <= 25 MP, no animated/SVG, EXIF/GPS stripped)
        if len(raw_bytes) > MAX_IMAGE_INGEST_BYTES:
            raise ValueError(f"Image exceeds {MAX_IMAGE_INGEST_BYTES // (1024 * 1024)} MB quarantine cap")
        q_img = quarantine_image(raw_bytes)
        clean_png = q_img.clean_bytes
        base_kind = "image_sketch"

        rooms: list[dict[str, Any]] = []
        theme_id = "warm_modern"
        extracted_theme: ArchitecturalTheme | None = None
        num_floors = 1
        source_kind = base_kind

        if vision_analyst is not None:
            try:
                vout = vision_analyst(clean_png, filename=filename)
                if inspect.isawaitable(vout):
                    vout = await vout
                if isinstance(vout, dict) and vout.get("rooms"):
                    rooms = list(vout["rooms"])
                    width_m = float(reference_width_m or vout.get("width_m", width_m))
                    depth_m = float(vout.get("depth_m", depth_m))
                    num_floors = max(1, int(vout.get("num_floors", 1)))
                    tid_v = str(vout.get("theme_id", "warm_modern"))
                    if tid_v in THEME_PRESETS:
                        theme_id = tid_v
                    source_kind = str(vout.get("input_type", base_kind))
            except Exception as exc:  # noqa: BLE001
                warns.append(f"vision_analyst hook fallback ({exc})")

        if not rooms:
            resolved_vis = resolve_target_for_role(workspace_dir, "vision_analyst")
            store = load_llm_settings(workspace_dir)
            prof = resolved_vis[0] if resolved_vis else store.profiles.get(store.active_profile_id)
            has_llm = profile_is_usable(prof, workspace_dir)
            if has_llm:
                try:
                    vout = await invoke_llm_json(
                        workspace_dir,
                        system_prompt=VISION_FLOORPLAN_PROMPT,
                        user_prompt=f"Reverse-engineer architectural layout/style from '{filename}'.",
                        image_b64=base64.b64encode(clean_png).decode("ascii"),
                        role_id="vision_analyst",
                    )
                    rooms = list(vout.get("rooms", []))
                    w_est = float(vout.get("width_m") or width_m)
                    if reference_width_m is None and 6.0 <= w_est <= 120.0:
                        width_m = w_est
                    d_est = float(vout.get("depth_m") or 0)
                    if 5.0 <= d_est <= 120.0:
                        depth_m = d_est
                    num_floors = max(1, int(vout.get("num_floors", 1)))
                    tid_v = str(vout.get("theme_id", "warm_modern"))
                    if tid_v in THEME_PRESETS:
                        theme_id = tid_v
                    source_kind = str(vout.get("input_type", base_kind))
                except Exception as exc:  # noqa: BLE001
                    warns.append(f"Vision VLM fallback ({exc})")

        if not rooms:
            cv_rooms, cv_kind, cv_theme, cv_ext_theme, cv_warns = _extract_true_cv_plan_from_image(
                clean_png, width_m=width_m, depth_m=depth_m
            )
            rooms = cv_rooms
            source_kind = cv_kind
            theme_id = cv_theme
            extracted_theme = cv_ext_theme
            warns.extend(cv_warns)

        bim, site = _compile_normalized_rooms(
            rooms,
            width_m=width_m,
            depth_m=depth_m,
            num_floors=num_floors,
            theme_id=theme_id,
            extracted_theme=extracted_theme,
            source_origin=source_kind,
            scale_calibrated=scale_ok,
        )
        return IngestOutcome(
            ok=True,
            source_kind=source_kind,
            scale_calibrated=scale_ok,
            bim=bim,
            site=site,
            warnings=warns,
            summary=f"Reverse-engineered {source_kind} '{filename}' -> {len(bim.spaces)} polygon space(s), {len(bim.walls)} walls.",
        )

    # 2. 2D CAD DXF -> Quarantine + Multi-Floor Polylines / Wall Segments / Unit Inference
    if ext == ".dxf":
        bim, site, dxf_warns = ingest_generic_dxf_to_bim(filename, raw_bytes)
        return IngestOutcome(
            ok=True,
            source_kind="dxf_2d",
            scale_calibrated=True,
            bim=bim,
            site=site,
            warnings=dxf_warns,
            summary=f"Ingested 2D DXF '{filename}' -> {len(bim.levels)} level(s), {len(bim.walls)} walls, {len(bim.spaces)} polygon room(s).",
        )

    # 3. 3D OpenBIM IFC -> Multi-Storey, Exact Wall Endpoints, IfcSpace/IfcSlab Polygons & Void/Fill Openings
    if ext == ".ifc":
        import ifcopenshell.util.element as ifc_elem
        import ifcopenshell.util.placement as ifc_place
        import ifcopenshell.util.unit as ifc_unit

        if len(raw_bytes) > MAX_CAD_BIM_PDF_BYTES:
            raise ValueError(f"IFC exceeds {MAX_CAD_BIM_PDF_BYTES // (1024 * 1024)} MB quarantine cap")

        ifc = ifcopenshell.file.from_string(raw_bytes.decode("utf-8", errors="ignore"))
        unit_scale = float(ifc_unit.calculate_unit_scale(ifc) or 1.0)
        to_mm = unit_scale * 1000.0

        # Parse all IfcBuildingStorey levels sorted by elevation
        raw_storeys = list(ifc.by_type("IfcBuildingStorey"))
        storey_entries: list[tuple[float, Any]] = []
        for idx, st in enumerate(raw_storeys):
            elev = getattr(st, "Elevation", None)
            if elev is not None:
                z_mm = float(elev) * to_mm
            elif st.ObjectPlacement:
                mat = ifc_place.get_local_placement(st.ObjectPlacement)
                z_mm = float(mat[2, 3]) * to_mm
            else:
                z_mm = float(idx * 3150)
            storey_entries.append((z_mm, st))
        storey_entries.sort(key=lambda t: t[0])

        levels: dict[str, LevelBand] = {}
        storey_to_lid: dict[int, str] = {}
        for idx, (z_mm, st) in enumerate(storey_entries):
            lid = f"L{idx}"
            next_z = storey_entries[idx + 1][0] if idx + 1 < len(storey_entries) else (z_mm + 3150.0)
            fl_h = max(2400, min(5000, round(next_z - z_mm)))
            lbl = sanitize_untrusted_label(str(st.Name or lid)) or lid
            levels[lid] = LevelBand(
                level_id=lid,
                label=lbl,
                floor_index=idx,
                z_base_mm=round(z_mm),
                z_top_mm=round(z_mm) + fl_h,
            )
            storey_to_lid[st.id()] = lid

        if not levels:
            levels["L0"] = LevelBand(level_id="L0", label="Level 0", floor_index=0, z_base_mm=0, z_top_mm=3150)

        def _resolve_lid(elem: Any) -> str:
            with contextlib.suppress(Exception):
                cont = ifc_elem.get_container(elem)
                if cont is not None and cont.id() in storey_to_lid:
                    return storey_to_lid[cont.id()]
            with contextlib.suppress(Exception):
                if getattr(elem, "Decomposes", None):
                    for rel in elem.Decomposes:
                        obj = rel.RelatingObject
                        if obj and obj.id() in storey_to_lid:
                            return storey_to_lid[obj.id()]
            with contextlib.suppress(Exception):
                if elem.ObjectPlacement:
                    mat = ifc_place.get_local_placement(elem.ObjectPlacement)
                    ez = float(mat[2, 3]) * to_mm
                    return min(levels.values(), key=lambda lv: abs(lv.z_base_mm - ez)).level_id
            return "L0"

        verts_by_lv: dict[str, dict[str, DCELVertex]] = {lid: {} for lid in levels}
        walls_out: dict[str, WallSegment] = {}
        ifc_wall_map: dict[int, tuple[str, tuple[int, int], tuple[int, int], str]] = {}
        all_pts: list[tuple[int, int]] = []

        # Extract exact IfcWall endpoints & thicknesses
        for widx, iwall in enumerate(ifc.by_type("IfcWall")):
            lid = _resolve_lid(iwall)
            lv = levels[lid]
            seg = _extract_ifc_wall_endpoints(iwall, to_mm)
            if seg is None:
                continue
            (x0, y0), (x1, y1), thick = seg
            wlen = round(math.hypot(x1 - x0, y1 - y0))
            if wlen < 50:
                continue
            all_pts.extend([(x0, y0), (x1, y1)])
            vmap = verts_by_lv.setdefault(lid, {})
            va_id, vb_id = f"ifc_{lid}_v_{x0}_{y0}", f"ifc_{lid}_v_{x1}_{y1}"
            vmap.setdefault(va_id, DCELVertex(vertex_id=va_id, x_mm=x0, y_mm=y0))
            vmap.setdefault(vb_id, DCELVertex(vertex_id=vb_id, x_mm=x1, y_mm=y1))
            wid = f"ifc_w_{widx + 1}"
            walls_out[wid] = WallSegment(
                wall_id=wid,
                semantic_slug=sanitize_untrusted_label(str(iwall.Name or wid)) or wid,
                level_id=lid,
                v_start=va_id,
                v_end=vb_id,
                z_min_mm=lv.z_base_mm,
                z_max_mm=lv.z_top_mm,
                thickness_mm=thick,
                length_mm=wlen,
            )
            ifc_wall_map[iwall.id()] = (wid, (x0, y0), (x1, y1), lid)

        # Extract hosted IfcDoor / IfcWindow via IfcRelVoidsElement -> IfcRelFillsElement
        ops_out: dict[str, OpeningHost] = {}
        for rel_void in ifc.by_type("IfcRelVoidsElement"):
            host_el = rel_void.RelatingBuildingElement
            opening_el = rel_void.RelatedOpeningElement
            if not host_el or not opening_el or host_el.id() not in ifc_wall_map:
                continue
            wid, (wx0, wy0), (wx1, wy1), _lid = ifc_wall_map[host_el.id()]
            dx, dy = float(wx1 - wx0), float(wy1 - wy0)
            wlen2 = dx * dx + dy * dy
            if wlen2 < 1.0:
                continue

            # Determine opening center & dimensions
            ox_mm, oy_mm, oz_mm = (wx0 + wx1) * 0.5, (wy0 + wy1) * 0.5, 0.0
            with contextlib.suppress(Exception):
                if opening_el.ObjectPlacement:
                    omat = ifc_place.get_local_placement(opening_el.ObjectPlacement)
                    ox_mm = float(omat[0, 3]) * to_mm
                    oy_mm = float(omat[1, 3]) * to_mm
                    oz_mm = float(omat[2, 3]) * to_mm
            u_pos = max(0.08, min(0.92, ((ox_mm - wx0) * dx + (oy_mm - wy0) * dy) / wlen2))

            ow_mm, oh_mm = 900, 2100
            with contextlib.suppress(Exception):
                if opening_el.Representation:
                    for rep in opening_el.Representation.Representations:
                        for item in rep.Items:
                            if hasattr(item, "Depth"):
                                oh_mm = max(350, round(float(item.Depth) * to_mm))
                            prof = getattr(item, "SweptArea", None)
                            if prof and hasattr(prof, "XDim"):
                                ow_mm = max(400, round(float(prof.XDim) * to_mm))
                            elif prof and hasattr(prof, "OuterCurve") and hasattr(prof.OuterCurve, "Points"):
                                cl = getattr(prof.OuterCurve.Points, "CoordList", None)
                                if cl:
                                    xs_o = [float(p[0]) * to_mm for p in cl]
                                    ow_mm = max(400, round(max(xs_o) - min(xs_o)))

            fill_rels = getattr(opening_el, "HasFillings", None) or []
            for frel in fill_rels:
                filler = frel.RelatedBuildingElement
                if not filler:
                    continue
                is_door = filler.is_a("IfcDoor")
                otype = "room_door" if is_door else "window"
                sill_mm = 0 if is_door else max(300, round(oz_mm - levels[walls_out[wid].level_id].z_base_mm))
                oid = f"ifc_op_{len(ops_out) + 1}"
                ops_out[oid] = OpeningHost(
                    opening_id=oid,
                    semantic_slug=sanitize_untrusted_label(str(filler.Name or oid)) or oid,
                    wall_id=wid,
                    block_id="D_ROOM_900" if is_door else "W_STD_1500",
                    opening_type=otype,
                    u_pos=round(u_pos, 3),
                    width_mm=ow_mm,
                    height_mm=oh_mm,
                    sill_mm=sill_mm,
                )

        # Derive enclosed room polygons (or wall-bounding zones) from walls_out per storey
        wall_zones_by_lv: dict[str, list[list[tuple[int, int]]]] = {}
        wall_bbox_by_lv: dict[str, list[tuple[int, int]]] = {}
        for lid in levels:
            vmap_l = verts_by_lv.get(lid, {})
            lines_l: list[LineString] = []
            w_xs: list[int] = []
            w_ys: list[int] = []
            for w in walls_out.values():
                if w.level_id != lid:
                    continue
                va = vmap_l.get(w.v_start)
                vb = vmap_l.get(w.v_end)
                if not va or not vb:
                    continue
                w_xs.extend([va.x_mm, vb.x_mm])
                w_ys.extend([va.y_mm, vb.y_mm])
                if math.hypot(vb.x_mm - va.x_mm, vb.y_mm - va.y_mm) >= 200.0:
                    lines_l.append(LineString([(va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm)]))
            if w_xs and w_ys and (max(w_xs) - min(w_xs) >= 1500) and (max(w_ys) - min(w_ys) >= 1500):
                wall_bbox_by_lv[lid] = [
                    (min(w_xs), min(w_ys)),
                    (max(w_xs), min(w_ys)),
                    (max(w_xs), max(w_ys)),
                    (min(w_xs), max(w_ys)),
                ]
            if lines_l:
                with contextlib.suppress(Exception):
                    noded = unary_union(lines_l)
                    cycles = [p for p in polygonize(noded) if p.area >= 1_200_000.0]
                    if len(cycles) >= 2:
                        max_a = max(p.area for p in cycles)
                        inner_c = [p for p in cycles if p.area < max_a * 0.92]
                        if inner_c:
                            cycles = inner_c
                    for pg in sorted(cycles, key=lambda p: p.area, reverse=True):
                        coords = [(round(px), round(py)) for px, py in list(pg.exterior.coords)[:-1]]
                        if len(coords) >= 3:
                            wall_zones_by_lv.setdefault(lid, []).append(coords)

        slab_polys_by_lv: dict[str, list[list[tuple[int, int]]]] = {}
        for islab in ifc.by_type("IfcSlab"):
            sl_lid = _resolve_lid(islab)
            with contextlib.suppress(Exception):
                if islab.ObjectPlacement:
                    smat = ifc_place.get_local_placement(islab.ObjectPlacement)
                    spts = _extract_ifc_poly_points(islab, smat, to_mm)
                    if len(spts) >= 3:
                        slab_polys_by_lv.setdefault(sl_lid, []).append(spts)

        # Extract IfcSpace polygons on their actual storey (deriving from extracted walls_out on failure)
        spaces: dict[str, SpaceVolume] = {}
        used_wall_zones: dict[str, int] = {}
        for idx, isp in enumerate(ifc.by_type("IfcSpace")):
            lid = _resolve_lid(isp)
            lv = levels[lid]
            sid = f"ifc_sp_{idx + 1}"
            poly_pts: list[tuple[int, int]] = []
            with contextlib.suppress(Exception):
                if isp.ObjectPlacement:
                    mat = ifc_place.get_local_placement(isp.ObjectPlacement)
                    poly_pts = _extract_ifc_poly_points(isp, mat, to_mm)
            if len(poly_pts) < 3:
                wzones = wall_zones_by_lv.get(lid, [])
                u_idx = used_wall_zones.get(lid, 0)
                if u_idx < len(wzones):
                    poly_pts = wzones[u_idx]
                    used_wall_zones[lid] = u_idx + 1
                elif lid in wall_bbox_by_lv:
                    poly_pts = wall_bbox_by_lv[lid]
                elif slab_polys_by_lv.get(lid):
                    poly_pts = slab_polys_by_lv[lid][0]
                else:
                    continue
            all_pts.extend(poly_pts)
            lbl = sanitize_untrusted_label(str(isp.LongName or isp.Name or sid)) or sid
            poly_shp = Polygon(poly_pts)
            area_s = round(poly_shp.area / 1_000_000.0, 2)
            b_sp = poly_shp.bounds
            spaces[sid] = SpaceVolume(
                space_id=sid,
                semantic_slug=sid,
                label=lbl,
                room_type=_infer_room_type(lbl, area_s),
                level_id=lid,
                floor_index=lv.floor_index,
                z_min_mm=lv.z_base_mm,
                z_max_mm=lv.z_top_mm,
                polygon_mm=poly_pts,
                area_sqm=area_s,
                min_inscribed_width_mm=round(min(b_sp[2] - b_sp[0], b_sp[3] - b_sp[1])),
            )

        # Fallback: derive rooms from extracted walls_out cycles/extents per storey before slab/single fallback
        if not spaces:
            for lid, lv in levels.items():
                wzones = wall_zones_by_lv.get(lid) or ([wall_bbox_by_lv[lid]] if lid in wall_bbox_by_lv else [])
                for z_i, poly_pts in enumerate(wzones[:12]):
                    sid = f"ifc_wall_zone_{lid}_{z_i + 1}"
                    all_pts.extend(poly_pts)
                    poly_shp = Polygon(poly_pts)
                    area_s = round(poly_shp.area / 1_000_000.0, 2)
                    b_sp = poly_shp.bounds
                    spaces[sid] = SpaceVolume(
                        space_id=sid,
                        semantic_slug=sid,
                        label=f"Zone {z_i + 1} {lv.label}",
                        room_type=_infer_room_type(f"Zone {z_i + 1}", area_s),
                        level_id=lid,
                        floor_index=lv.floor_index,
                        z_min_mm=lv.z_base_mm,
                        z_max_mm=lv.z_top_mm,
                        polygon_mm=poly_pts,
                        area_sqm=area_s,
                        min_inscribed_width_mm=round(min(b_sp[2] - b_sp[0], b_sp[3] - b_sp[1])),
                    )

        # Fallback: extract IfcSlab boundaries if IfcSpace and wall zones were absent
        if not spaces:
            for lid, slist in slab_polys_by_lv.items():
                lv = levels[lid]
                for idx, pts_sl in enumerate(slist):
                    sid = f"ifc_slab_zone_{lid}_{idx + 1}"
                    all_pts.extend(pts_sl)
                    area_s = round(Polygon(pts_sl).area / 1_000_000.0, 2)
                    spaces[sid] = SpaceVolume(
                        space_id=sid,
                        semantic_slug=sid,
                        label=f"Slab Floor {lv.label}",
                        room_type="living",
                        level_id=lid,
                        floor_index=lv.floor_index,
                        z_min_mm=lv.z_base_mm,
                        z_max_mm=lv.z_top_mm,
                        polygon_mm=pts_sl,
                        area_sqm=area_s,
                    )

        if not spaces:
            spaces["ifc_main"] = SpaceVolume(
                space_id="ifc_main",
                label="Imported IFC Zone",
                room_type="living",
                level_id="L0",
                polygon_mm=[(0, 0), (6000, 0), (6000, 5000), (0, 5000)],
                area_sqm=30.0,
            )
            all_pts = [(0, 0), (6000, 5000)]

        minx, maxx = min(p[0] for p in all_pts), max(p[0] for p in all_pts)
        miny, maxy = min(p[1] for p in all_pts), max(p[1] for p in all_pts)
        site = SiteSpec(
            plot_polygon_mm=[(minx - 1500, miny - 1500), (maxx + 1500, miny - 1500), (maxx + 1500, maxy + 1500), (minx - 1500, maxy + 1500)],
            num_floors=len(levels),
        )
        bim = RealizedBIM(
            levels=levels,
            vertices=verts_by_lv,
            walls=walls_out,
            openings=ops_out,
            spaces=spaces,
            source_origin="ifc_3d",
        )
        bim = populate_interiors_and_shell(bim, site)
        return IngestOutcome(
            ok=True,
            source_kind="ifc_3d",
            scale_calibrated=True,
            bim=bim,
            site=site,
            summary=f"Ingested IFC '{filename}' -> {len(levels)} storeys, {len(spaces)} spaces, {len(walls_out)} walls, {len(ops_out)} openings.",
        )

    # 4. 3D Mesh GLB / GLTF / OBJ / STL -> Y-up/Z-up Normalization + Multi-Storey Z-Band Cross-Section Slicing
    if ext in {".glb", ".gltf", ".obj", ".stl"}:
        if len(raw_bytes) > MAX_CAD_BIM_PDF_BYTES:
            raise ValueError(f"3D Mesh exceeds {MAX_CAD_BIM_PDF_BYTES // (1024 * 1024)} MB quarantine cap")
        loaded = trimesh.load(io.BytesIO(raw_bytes), file_type=ext.lstrip("."), force="mesh")
        mesh = loaded.dump(concatenate=True) if isinstance(loaded, trimesh.Scene) else loaded

        # Detect Y-up vs Z-up from mesh extents and horizontal slab normals
        pre_bounds = mesh.bounds
        pre_ext = pre_bounds[1] - pre_bounds[0]
        ex, ey, ez = float(pre_ext[0]), float(pre_ext[1]), float(pre_ext[2])
        fn_abs = np.abs(mesh.face_normals) if len(mesh.faces) > 0 else np.zeros((0, 3))
        fa = mesh.area_faces if len(mesh.faces) > 0 else np.zeros((0,))
        y_slab_area = float(np.sum(fa[fn_abs[:, 1] > 0.92])) if len(fa) > 0 else 0.0
        z_slab_area = float(np.sum(fa[fn_abs[:, 2] > 0.92])) if len(fa) > 0 else 0.0

        if ext in {".glb", ".gltf"}:
            already_z_up = (
                (ez < ey * 0.85 and ey >= 4.0 and float(pre_bounds[0][2]) >= -0.5)
                or (z_slab_area > y_slab_area * 1.5 and float(pre_bounds[0][2]) >= -0.5 and float(pre_bounds[1][2]) > 2.0)
            )
            apply_yup_rot = not already_z_up
        else:
            apply_yup_rot = (ey < min(ex, ez) * 0.65) and (y_slab_area > z_slab_area * 1.5)

        if apply_yup_rot:
            rot_x90 = np.array([
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ])
            mesh.apply_transform(rot_x90)

        bounds = mesh.bounds
        min_pt, max_pt = bounds[0], bounds[1]
        dx_mm = max(3000, round(float(max_pt[0] - min_pt[0]) * 1000.0))
        dy_mm = max(3000, round(float(max_pt[1] - min_pt[1]) * 1000.0))
        dz_m = max(2.8, float(max_pt[2] - min_pt[2]))
        dz_mm = round(dz_m * 1000.0)

        # Detect floor Z-bands across multi-story heights (>= 5.2 m)
        z_min = float(min_pt[2])
        if dz_m >= 5.2:
            n_floors = max(2, min(6, round(dz_m / 3.15)))
            fl_h_m = dz_m / n_floors
            floor_z_bands = [z_min + i * fl_h_m for i in range(n_floors)]
        else:
            n_floors = 1
            fl_h_m = dz_m
            floor_z_bands = [z_min]

        reg = SemanticSlugRegistry()
        levels: dict[str, LevelBand] = {}
        all_spaces: dict[str, SpaceVolume] = {}
        all_verts: dict[str, dict[str, DCELVertex]] = {}
        all_walls: dict[str, WallSegment] = {}
        all_ops: dict[str, OpeningHost] = {}
        all_pts_mm: list[tuple[int, int]] = []

        for f_idx, z_fl in enumerate(floor_z_bands):
            lid = f"L{f_idx}"
            z0_mm = round((z_fl - z_min) * 1000.0)
            z1_mm = round((z_fl - z_min + fl_h_m) * 1000.0)
            lv = LevelBand(level_id=lid, label=f"Mesh Level {f_idx}", floor_index=f_idx, z_base_mm=z0_mm, z_top_mm=z1_mm)
            levels[lid] = lv

            floor_polys: list[list[tuple[int, int]]] = []
            slice_offsets = [min(2.35, fl_h_m * 0.78), min(1.1, fl_h_m * 0.35)]
            best_cycles_3d: list[list[tuple[int, int]]] = []
            for dz_off in slice_offsets:
                z_slice = z_fl + dz_off
                cand_polys: list[list[tuple[int, int]]] = []
                with contextlib.suppress(Exception):
                    sec = mesh.section(plane_origin=[0.0, 0.0, z_slice], plane_normal=[0.0, 0.0, 1.0])
                    if sec is not None:
                        p2d, to_3d = sec.to_2D()
                        lines_2d: list[LineString] = []
                        for ent in p2d.entities:
                            pts = ent.discrete(p2d.vertices)
                            if len(pts) >= 2:
                                lines_2d.append(LineString(pts))
                        if lines_2d:
                            cycles = [p for p in polygonize(unary_union(lines_2d)) if p.area >= 1.5]
                            # Filter out thin wall-section slivers (<0.9m inscribed width)
                            room_cycles = [p for p in cycles if not p.buffer(-0.45).is_empty]
                            chosen_2d = room_cycles or cycles
                            if len(chosen_2d) >= 2:
                                max_a = max(g.area for g in chosen_2d)
                                inner_c = [g for g in chosen_2d if g.area < max_a * 0.92]
                                if len(inner_c) >= 2:
                                    chosen_2d = inner_c
                            chosen_2d = sorted(chosen_2d, key=lambda g: g.area, reverse=True)
                            for pg in chosen_2d:
                                simp = pg.simplify(0.20, preserve_topology=True)
                                if simp.is_empty or not hasattr(simp, "exterior"):
                                    continue
                                pts_2d = np.array(list(simp.exterior.coords)[:-1], dtype=float)
                                if len(pts_2d) < 3:
                                    continue
                                pts_hom = np.column_stack([pts_2d, np.zeros(len(pts_2d)), np.ones(len(pts_2d))])
                                pts_3d = (to_3d @ pts_hom.T).T
                                poly_mm = [(round(float(p[0]) * 1000.0), round(float(p[1]) * 1000.0)) for p in pts_3d]
                                if len(poly_mm) >= 3:
                                    cand_polys.append(poly_mm)
                if len(cand_polys) > len(best_cycles_3d):
                    best_cycles_3d = cand_polys
                if len(best_cycles_3d) >= 2:
                    break
            floor_polys = best_cycles_3d

            if not floor_polys:
                floor_polys = [[(0, 0), (dx_mm, 0), (dx_mm, dy_mm), (0, dy_mm)]]

            f_specs: list[dict[str, Any]] = []
            for p_i, p_coords in enumerate(floor_polys[:12]):
                all_pts_mm.extend(p_coords)
                f_specs.append({
                    "space_id": f"mesh_{lid}_bay_{p_i + 1}",
                    "label": f"{sanitize_untrusted_label(Path(filename).stem)} F{f_idx}" if p_i == 0 else f"Bay {p_i + 1} F{f_idx}",
                    "room_type": "living" if p_i == 0 else "bedroom",
                    "polygon_mm": p_coords,
                })

            sp_l, v_l, w_l, op_l = compile_arrangement_level(level=lv, space_specs=f_specs, door_pairs=[], registry=reg)
            all_spaces.update(sp_l)
            all_verts[lid] = v_l
            all_walls.update(w_l)
            all_ops.update(op_l)

        mxs = [p[0] for p in all_pts_mm] or [0, dx_mm]
        mys = [p[1] for p in all_pts_mm] or [0, dy_mm]
        site = SiteSpec(
            plot_polygon_mm=[(min(mxs) - 1500, min(mys) - 1500), (max(mxs) + 1500, min(mys) - 1500), (max(mxs) + 1500, max(mys) + 1500), (min(mxs) - 1500, max(mys) + 1500)],
            num_floors=n_floors,
        )
        bim = RealizedBIM(
            levels=levels,
            spaces=all_spaces,
            vertices=all_verts,
            walls=all_walls,
            openings=all_ops,
            semantic_to_uuid=reg.export_map(),
            source_origin="mesh_3d",
        )
        bim = populate_interiors_and_shell(bim, site)
        return IngestOutcome(
            ok=True,
            source_kind="mesh_3d",
            scale_calibrated=True,
            bim=bim,
            site=site,
            summary=f"Sliced {n_floors}-storey 3D mesh '{filename}' ({dx_mm / 1000:.1f}m × {dy_mm / 1000:.1f}m × {dz_mm / 1000:.1f}m, {len(all_spaces)} zone(s)).",
        )

    raise ValueError(f"Unsupported upload extension: {ext}")
