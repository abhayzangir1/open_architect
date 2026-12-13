"""Universal Any-Input Architectural Reverse-Engineering: Images/Photos/PDFs, 2D DXF, 3D IFC, and 3D Meshes."""
from __future__ import annotations

import base64
import contextlib
import ctypes
import inspect
import io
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
    ColumnNode,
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
from PIL import Image, ImageDraw
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import polygonize, snap, unary_union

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
Reverse-engineer ALL rooms/zones (including bedrooms, living rooms, kitchens, bathrooms/toilets, balconies, passages/corridors, and staircases) or massing bays accurately in normalized [0..1] coordinates and estimate scale, floor level, compass orientation & style.
Return ONLY valid JSON:
{
  "input_type": "floorplan_2d|exterior_photo|interior_photo|sketch",
  "floor_label": "ground_floor|first_floor|second_floor|third_floor|typical",
  "compass_north_direction": "up|right|down|left|unknown",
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


def _infer_single_sheet_target_floor(filename: str, text: str = "") -> int:
    """Detect whether a single floorplan sheet represents an upper storey (1st/2nd/3rd floor)."""
    blob = f"{filename} {text[:1200]}".lower().replace("_", " ").replace("-", " ")
    if re.search(r"\b(?:third|3rd)\s*floor\b", blob):
        return 3
    if re.search(r"\b(?:second|2nd)\s*floor\b", blob):
        return 2
    if re.search(r"\b(?:first|1st)\s*floor\b", blob) and "ground" not in blob:
        return 1
    return 0


def _compass_dir_to_north_deg(direction: str) -> float:
    d = (direction or "").strip().lower()
    return {"up": 0.0, "north": 0.0, "right": 90.0, "east": 90.0, "down": 180.0, "south": 180.0, "left": 270.0, "west": 270.0}.get(d, 0.0)


def _detect_pdf_compass_north_deg(raw_texts: list[tuple[float, float, str]]) -> tuple[float, bool]:
    """Detect CAD compass rose cardinal labels N/S/E/W and compute SiteSpec north_angle_deg."""
    compass_pts: dict[str, list[tuple[float, float]]] = {}
    for tx, ty, tstr in raw_texts:
        tok = tstr.strip().upper()
        if tok in {"N", "S", "E", "W"}:
            compass_pts.setdefault(tok, []).append((tx, ty))
    if "N" not in compass_pts or "S" not in compass_pts:
        return 0.0, False
    best_pair = min(
        ((n_pt, s_pt) for n_pt in compass_pts["N"] for s_pt in compass_pts["S"]),
        key=lambda pr: math.hypot(pr[0][0] - pr[1][0], pr[0][1] - pr[1][1]),
    )
    d_ns = math.hypot(best_pair[0][0] - best_pair[1][0], best_pair[0][1] - best_pair[1][1])
    if not (12.0 <= d_ns <= 160.0):
        return 0.0, False
    nx = best_pair[0][0] - best_pair[1][0]
    ny = best_pair[0][1] - best_pair[1][1]
    return round((90.0 - math.degrees(math.atan2(ny, nx))) % 360.0, 1), True


def _cluster_coords_1d(vals: list[float], tol: float = 280.0) -> list[int]:
    if not vals:
        return []
    sv = sorted(vals)
    clusters: list[list[float]] = [[sv[0]]]
    for v in sv[1:]:
        if v - clusters[-1][-1] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    return [round(sum(c) / len(c) / 50.0) * 50 for c in clusters]


def _snap_coord_1d(v: float, grid: list[int], tol: float = 280.0) -> int:
    if not grid:
        return round(v / 50.0) * 50
    best = min(grid, key=lambda g: abs(g - v))
    return best if abs(best - v) <= tol else round(v / 50.0) * 50


def _mask_to_orthogonal_poly_mm(mask: np.ndarray, *, h_px: int, mm_per_px: float) -> Polygon | None:
    """Convert a 2D pixel mask (top-down) to an orthogonal CAD Polygon in mm (Y-up)."""
    ys, xs = np.where(mask)
    if len(xs) < 25:
        return None
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh = max(4, round(150.0 / max(1.0, mm_per_px)))
    rects: list[Polygon] = []
    for yb in range(y0, y1 + 1, bh):
        ye = min(y1 + 1, yb + bh)
        row_strip = mask[yb:ye, x0 : x1 + 1]
        col_cov = np.mean(row_strip, axis=0) >= 0.45
        col_cov = ndi.binary_closing(col_cov, structure=np.ones(5, dtype=bool))
        padded_c = np.concatenate([[False], col_cov, [False]])
        starts = np.where(padded_c[1:] & ~padded_c[:-1])[0]
        ends = np.where(~padded_c[1:] & padded_c[:-1])[0]
        cad_y0 = (h_px - ye) * mm_per_px
        cad_y1 = (h_px - yb) * mm_per_px
        for s, e in zip(starts, ends):
            if e - s < 3:
                continue
            cad_x0 = (x0 + s) * mm_per_px
            cad_x1 = (x0 + e) * mm_per_px
            if cad_x1 - cad_x0 >= 250 and cad_y1 - cad_y0 >= 50:
                rects.append(box(cad_x0, cad_y0, cad_x1, cad_y1))
    if not rects:
        return None
    u = unary_union(rects).buffer(0)
    if u.geom_type == "MultiPolygon":
        u = max(u.geoms, key=lambda g: g.area)
    if not isinstance(u, Polygon) or u.area < 400_000.0:
        return None
    u_clean = u.buffer(160.0, join_style=2).buffer(-160.0, join_style=2).simplify(80.0, preserve_topology=True)
    if u_clean.geom_type == "MultiPolygon":
        u_clean = max(u_clean.geoms, key=lambda g: g.area)
    return u_clean if isinstance(u_clean, Polygon) and not u_clean.is_empty else u


def _split_cc_ortho(
    sub_mask: np.ndarray,
    seeds_px: list[tuple[int, int]],
    labels_info: list[tuple[str, float | None]],
    start_rid: int,
) -> tuple[np.ndarray, dict[int, tuple[str, float | None]], int]:
    """Recursively split a multi-room component along H/V min-cut necks at partial wall stubs."""
    out_mask = np.zeros(sub_mask.shape, dtype=np.int32)
    meta: dict[int, tuple[str, float | None]] = {}
    rid_counter = start_rid

    def _rec(cur_mask: np.ndarray, grp: list[tuple[tuple[int, int], tuple[str, float | None]]]) -> None:
        nonlocal rid_counter
        if len(grp) == 1:
            rid = rid_counter
            rid_counter += 1
            out_mask[cur_mask] = rid
            meta[rid] = grp[0][1]
            return
        best_score = 10**12
        best_split: tuple[str, int, list[Any], list[Any]] | None = None
        by_x = sorted(grp, key=lambda g: g[0][0])
        for k in range(1, len(by_x)):
            x0_c, x1_c = by_x[k - 1][0][0], by_x[k][0][0]
            if x1_c - x0_c < 8:
                continue
            lo = x0_c + max(3, int((x1_c - x0_c) * 0.15))
            hi = x1_c - max(3, int((x1_c - x0_c) * 0.15))
            for xc in range(lo, max(lo + 1, hi + 1), 2):
                cut_w = int(np.sum(cur_mask[:, xc]))
                if 0 < cut_w < best_score:
                    best_score = cut_w
                    best_split = ("V", xc, by_x[:k], by_x[k:])
        by_y = sorted(grp, key=lambda g: g[0][1])
        for k in range(1, len(by_y)):
            y0_c, y1_c = by_y[k - 1][0][1], by_y[k][0][1]
            if y1_c - y0_c < 8:
                continue
            lo = y0_c + max(3, int((y1_c - y0_c) * 0.15))
            hi = y1_c - max(3, int((y1_c - y0_c) * 0.15))
            for yc in range(lo, max(lo + 1, hi + 1), 2):
                cut_w = int(np.sum(cur_mask[yc, :]))
                if 0 < cut_w < best_score:
                    best_score = cut_w
                    best_split = ("H", yc, by_y[:k], by_y[k:])
        if best_split is None:
            rid = rid_counter
            rid_counter += 1
            out_mask[cur_mask] = rid
            meta[rid] = grp[0][1]
            return
        axis, pos, g_a, g_b = best_split
        m_a = cur_mask.copy()
        m_b = cur_mask.copy()
        if axis == "V":
            m_a[:, pos:] = False
            m_b[:, :pos] = False
        else:
            m_a[pos:, :] = False
            m_b[:pos, :] = False
        _rec(m_a, g_a)
        _rec(m_b, g_b)

    _rec(sub_mask, list(zip(seeds_px, labels_info)))
    return out_mask, meta, rid_counter


def _segment_and_vectorize_cad_grid(
    *,
    fused_walls: np.ndarray,
    w_px: int,
    h_px: int,
    w_pg: float,
    room_labels: list[tuple[float, float, str, float | None]],
    stair_polys: list[Polygon],
    pt_px_fn: Callable[[float, float], tuple[int, int]],
    floor_index: int,
    default_width_m: float,
    auto_scale: bool,
    raw_doors: list[tuple[float, float, float]] | None = None,
    raw_wins: list[tuple[float, float, float]] | None = None,
    raw_cols: list[tuple[float, float, float, float]] | None = None,
    keep_unlabeled_pockets: bool = False,
) -> dict[str, Any]:
    """Segment closed CAD wall mask into zero-gap party-wall rooms, stairs, doors, windows & columns."""
    labeled, n_cc = ndi.label(~fused_walls)
    border_labels = (
        set(np.unique(labeled[0, :]).tolist())
        | set(np.unique(labeled[-1, :]).tolist())
        | set(np.unique(labeled[:, 0]).tolist())
        | set(np.unique(labeled[:, -1]).tolist())
    )
    border_labels.discard(0)

    cc_labels: dict[int, list[tuple[float, float, str, float | None]]] = {}
    for tx, ty, tstr, a_m2 in room_labels:
        px, py = pt_px_fn(tx, ty)
        cid = int(labeled[py, px])
        if (cid <= 0 or cid in border_labels) and n_cc > 0:
            # Scan immediate neighborhood in case a VLM label centroid grazed a partition line.
            for r_off in (2, 5, 9):
                sub = labeled[max(0, py - r_off) : min(h_px, py + r_off + 1), max(0, px - r_off) : min(w_px, px + r_off + 1)]
                cands = [int(v) for v in np.unique(sub) if int(v) > 0 and int(v) not in border_labels]
                if cands:
                    cid = cands[0]
                    break
        if cid > 0 and cid not in border_labels:
            cc_labels.setdefault(cid, []).append((tx, ty, tstr, a_m2))

    stair_ccs: dict[int, int] = {}
    min_stair_px = max(250, round((w_px * h_px) * 0.0008))
    for s_idx, sp_p in enumerate(stair_polys):
        gb = sp_p.bounds
        p0 = pt_px_fn(gb[0], gb[3])
        p1 = pt_px_fn(gb[2], gb[1])
        x0_s, x1_s = min(p0[0], p1[0]), max(p0[0], p1[0]) + 1
        y0_s, y1_s = min(p0[1], p1[1]), max(p0[1], p1[1]) + 1
        sub = labeled[y0_s:y1_s, x0_s:x1_s]
        vals, counts = np.unique(sub[sub > 0], return_counts=True)
        for v, cnt in zip(vals, counts):
            if int(v) not in border_labels and int(cnt) >= min_stair_px:
                stair_ccs[int(v)] = s_idx + 1

    final_seed_mask = np.zeros_like(labeled, dtype=np.int32)
    room_meta: dict[int, tuple[str, float | None]] = {}
    next_rid = 1

    for cid, lbls in sorted(cc_labels.items()):
        cc_mask = labeled == cid
        if len(lbls) == 1:
            final_seed_mask[cc_mask] = next_rid
            room_meta[next_rid] = (lbls[0][2], lbls[0][3])
            next_rid += 1
        else:
            ys_bb, xs_bb = np.where(cc_mask)
            y0b, y1b = int(ys_bb.min()), int(ys_bb.max()) + 1
            x0b, x1b = int(xs_bb.min()), int(xs_bb.max()) + 1
            sub_out, sub_meta, next_rid = _split_cc_ortho(
                cc_mask[y0b:y1b, x0b:x1b],
                [(pt_px_fn(l[0], l[1])[0] - x0b, pt_px_fn(l[0], l[1])[1] - y0b) for l in lbls],
                [(l[2], l[3]) for l in lbls],
                next_rid,
            )
            final_seed_mask[y0b:y1b, x0b:x1b] = np.where(sub_out > 0, sub_out, final_seed_mask[y0b:y1b, x0b:x1b])
            room_meta.update(sub_meta)

    stair_id_map: dict[int, int] = {}
    for cid, s_idx in stair_ccs.items():
        if cid in cc_labels:
            continue
        if s_idx not in stair_id_map:
            stair_id_map[s_idx] = next_rid
            room_meta[next_rid] = (f"Staircase Core {s_idx}", None)
            next_rid += 1
        final_seed_mask[labeled == cid] = stair_id_map[s_idx]

    # Merge split unlabeled sub-pockets (e.g. hatched balconies) inline with adjacent labeled balcony
    for cid_u in range(1, n_cc + 1):
        if cid_u in border_labels or cid_u in cc_labels or cid_u in stair_ccs:
            continue
        u_mask = labeled == cid_u
        a_u = int(np.sum(u_mask))
        if not (round(w_px * h_px * 0.0012) <= a_u <= round(w_px * h_px * 0.0065)):
            continue
        ys_u, _xs_u = np.where(u_mask)
        cy_u = float(ys_u.mean())
        dil = ndi.binary_dilation(u_mask, iterations=12)
        nbrs = np.unique(final_seed_mask[dil & (final_seed_mask > 0)])
        for nbr_id in nbrs:
            rid_n = int(nbr_id)
            if "balcon" in room_meta[rid_n][0].lower():
                ys_n = np.where(final_seed_mask == rid_n)[0]
                if len(ys_n) > 0 and abs(cy_u - float(ys_n.mean())) <= 20.0:
                    final_seed_mask[u_mask] = rid_n
                    break

    # Fill unlabeled enclosed wall pockets connected across walls inside dense CAD PNG sheets (zero missing-room holes)
    if keep_unlabeled_pockets and room_meta:
        min_adj_unlab = max(1200, round(w_px * h_px * 0.0010))
        wall_reach = max(14, round(w_px * 0.016))
        for _pass in range(3):
            added_any = False
            cur_dil = ndi.binary_dilation(final_seed_mask > 0, iterations=wall_reach)
            for cid_u in range(1, n_cc + 1):
                if cid_u in border_labels or cid_u in cc_labels or cid_u in stair_ccs:
                    continue
                u_mask = (labeled == cid_u) & (final_seed_mask == 0)
                a_u = int(np.sum(u_mask))
                if a_u < min_adj_unlab or not np.any(u_mask & cur_dil):
                    continue
                ys_u, xs_u = np.where(u_mask)
                bw_u = int(xs_u.max() - xs_u.min() + 1)
                bh_u = int(ys_u.max() - ys_u.min() + 1)
                fill_u = a_u / max(1, bw_u * bh_u)
                if fill_u < 0.25 or max(bw_u, bh_u) / max(1, min(bw_u, bh_u)) > 14.0:
                    continue
                area_est_sqm = (a_u / max(1.0, float(w_px * h_px))) * (default_width_m * default_width_m * 0.65)
                if max(bw_u, bh_u) / max(1, min(bw_u, bh_u)) >= 2.8 and ys_u.max() > h_px * 0.72:
                    u_lbl = "48\" Wide Balcony"
                elif area_est_sqm <= 4.5:
                    u_lbl = "Toilet"
                else:
                    u_lbl = f"Room {next_rid}"
                final_seed_mask[u_mask] = next_rid
                room_meta[next_rid] = (u_lbl, None)
                cc_labels[cid_u] = [(float(xs_u.mean()), float(h_px - ys_u.mean()), u_lbl, None)]
                next_rid += 1
                added_any = True
            if not added_any:
                break

    # Fallback: if image/PDF has unlabeled enclosed components (>= 2500px), keep them cleanly
    if not room_meta:
        min_unlab = max(500, round(w_px * h_px * 0.003))
        for cid_u in range(1, n_cc + 1):
            if cid_u in border_labels:
                continue
            u_mask = labeled == cid_u
            if int(np.sum(u_mask)) >= min_unlab:
                final_seed_mask[u_mask] = next_rid
                room_meta[next_rid] = (f"PDF Room {next_rid}", None)
                next_rid += 1

    if not room_meta:
        return {"rooms": [], "door_pts_mm": [], "win_pts_mm": [], "columns_mm": [], "width_m": default_width_m, "depth_m": default_width_m * 0.85, "scale_calibrated": False}

    # Expand room masks across interior CAD walls inside the building hull -> ZERO party-wall gaps!
    rooms_nz = final_seed_mask > 0
    dist_to_room, nearest_coords = ndi.distance_transform_edt(~rooms_nz, return_indices=True)
    bldg_filled = ndi.binary_fill_holes(rooms_nz | fused_walls)
    max_expand_px = max(6.0, w_px * 0.007)
    expand_mask = (~rooms_nz) & bldg_filled & (dist_to_room <= max_expand_px)
    expanded = final_seed_mask.copy()
    expanded[expand_mask] = final_seed_mask[nearest_coords[0][expand_mask], nearest_coords[1][expand_mask]]

    px_to_pt = w_pg / float(w_px)
    bldg_xs = np.where(np.any(rooms_nz, axis=0))[0]
    bldg_span_pt = max(1.0, float(int(bldg_xs.max()) - int(bldg_xs.min())) * px_to_pt) if len(bldg_xs) else w_pg
    scale_mm_pt = max(6000.0, default_width_m * 1000.0) / bldg_span_pt
    scale_calibrated = not auto_scale

    if auto_scale:
        scale_ests = [
            math.sqrt((a_m2 * 1_000_000.0) / (int(np.sum(final_seed_mask == rid)) * (px_to_pt**2)))
            for rid, (_lbl, a_m2) in room_meta.items()
            if a_m2 is not None and int(np.sum(final_seed_mask == rid)) >= max(300, round(w_px * h_px * 0.0005))
        ]
        if scale_ests:
            scale_ests.sort()
            cand_s = scale_ests[len(scale_ests) // 2]
            if 5.0 <= (bldg_span_pt * cand_s) / 1000.0 <= 120.0:
                scale_mm_pt = cand_s
                scale_calibrated = True

    mm_per_px = px_to_pt * scale_mm_pt

    raw_polys: dict[int, Polygon] = {}
    all_xs: list[float] = []
    all_ys: list[float] = []
    for rid in sorted(room_meta):
        p = _mask_to_orthogonal_poly_mm(expanded == rid, h_px=h_px, mm_per_px=mm_per_px)
        if p is not None and p.area >= 600_000.0:
            raw_polys[rid] = p
            for cx, cy in list(p.exterior.coords)[:-1]:
                all_xs.append(cx)
                all_ys.append(cy)

    if not raw_polys:
        return {"rooms": [], "door_pts_mm": [], "win_pts_mm": [], "columns_mm": [], "width_m": default_width_m, "depth_m": default_width_m * 0.85, "scale_calibrated": False}

    gx = _cluster_coords_1d(all_xs, tol=280.0)
    gy = _cluster_coords_1d(all_ys, tol=280.0)
    min_gx, min_gy = min(gx), min(gy)
    gx_norm = [x - min_gx for x in gx]
    gy_norm = [y - min_gy for y in gy]

    snapped_polys: dict[int, Polygon] = {}
    for rid, p in raw_polys.items():
        coords = [
            (_snap_coord_1d(cx - min_gx, gx_norm, tol=280.0), _snap_coord_1d(cy - min_gy, gy_norm, tol=280.0))
            for cx, cy in list(p.exterior.coords)[:-1]
        ]
        dedup: list[tuple[int, int]] = []
        for pt in coords:
            if not dedup or pt != dedup[-1]:
                dedup.append(pt)
        if len(dedup) >= 3 and dedup[0] == dedup[-1]:
            dedup = dedup[:-1]
        if len(dedup) >= 3:
            sp = Polygon(dedup).buffer(0)
            if sp.geom_type == "MultiPolygon":
                sp = max(sp.geoms, key=lambda g: g.area)
            if isinstance(sp, Polygon) and sp.area >= 600_000.0:
                snapped_polys[rid] = sp

    placed_union: Any = None
    clean_polys: dict[int, Polygon] = {}
    for rid, sp in sorted(snapped_polys.items(), key=lambda kv: -kv[1].area):
        cur: Any = sp
        if placed_union is not None and cur.intersects(placed_union):
            cur = cur.difference(placed_union).buffer(0)
        if cur.geom_type == "MultiPolygon":
            cur = max(cur.geoms, key=lambda g: g.area)
        if isinstance(cur, Polygon) and not cur.is_empty and cur.area >= 600_000.0:
            if placed_union is not None:
                cur = snap(cur, placed_union, 260.0).buffer(0)
                if cur.geom_type == "MultiPolygon":
                    cur = max(cur.geoms, key=lambda g: g.area)
                if cur.intersects(placed_union):
                    cur = cur.difference(placed_union).buffer(0)
                    if cur.geom_type == "MultiPolygon":
                        cur = max(cur.geoms, key=lambda g: g.area)
            if isinstance(cur, Polygon) and not cur.is_empty and cur.area >= 600_000.0:
                clean_polys[rid] = cur
                placed_union = cur if placed_union is None else unary_union([placed_union, cur]).buffer(0)

    specs: list[dict[str, Any]] = []
    for rid, poly in sorted(clean_polys.items()):
        lbl, _a = room_meta[rid]
        area_s = round(poly.area / 1_000_000.0, 2)
        rt = _infer_room_type(lbl, area_s)
        coords_out = [(round(cx), round(cy)) for cx, cy in list(poly.exterior.coords)[:-1]]
        if len(coords_out) >= 3:
            specs.append({
                "space_id": f"cad_f{floor_index}_{rt}_{rid}",
                "label": sanitize_untrusted_label(lbl) or f"Room {rid}",
                "room_type": rt,
                "floor_index": floor_index,
                "polygon_mm": coords_out,
            })

    door_pts_mm = [
        (round(dx * scale_mm_pt - min_gx), round(dy * scale_mm_pt - min_gy), max(650, min(1200, round(dw * scale_mm_pt))))
        for dx, dy, dw in (raw_doors or [])
    ]
    win_pts_mm = [
        (round(wx * scale_mm_pt - min_gx), round(wy * scale_mm_pt - min_gy), max(600, min(2400, round(ww * scale_mm_pt))))
        for wx, wy, ww in (raw_wins or [])
    ]
    columns_mm = [
        (
            round(((x0 + x1) * 0.5) * scale_mm_pt - min_gx),
            round(((y0 + y1) * 0.5) * scale_mm_pt - min_gy),
            max(230, min(600, round(abs(x1 - x0) * scale_mm_pt / 50.0) * 50)),
            max(230, min(600, round(abs(y1 - y0) * scale_mm_pt / 50.0) * 50)),
        )
        for x0, y0, x1, y1 in (raw_cols or [])
    ]

    all_x_mm = [p[0] for sp in specs for p in sp["polygon_mm"]]
    all_y_mm = [p[1] for sp in specs for p in sp["polygon_mm"]]
    bldg_w_m = round((max(all_x_mm) - min(all_x_mm)) / 1000.0, 2) if all_x_mm else default_width_m
    bldg_d_m = round((max(all_y_mm) - min(all_y_mm)) / 1000.0, 2) if all_y_mm else default_width_m * 0.85

    return {
        "rooms": specs,
        "door_pts_mm": door_pts_mm,
        "win_pts_mm": win_pts_mm,
        "columns_mm": columns_mm,
        "width_m": max(6.0, bldg_w_m),
        "depth_m": max(5.0, bldg_d_m),
        "scale_calibrated": scale_calibrated,
    }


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
) -> dict[str, Any]:
    """Extract CAD color-layered walls, stairs, doors, windows, columns, compass orientation & zero-gap rooms from a vector PDF page."""
    import pypdfium2.raw as pdf_raw

    w_pg, h_pg = page.get_size()
    rot = page.get_rotation()
    raw_w = h_pg if rot in (90, 270) else w_pg
    raw_h = w_pg if rot in (90, 270) else h_pg

    def _to_up(x: float, y: float) -> tuple[float, float]:
        if rot == 270:
            return (raw_h - y, x)
        if rot == 90:
            return (y, raw_w - x)
        if rot == 180:
            return (w_pg - x, h_pg - y)
        return (x, y)

    tp = page.get_textpage()
    raw_texts: list[tuple[float, float, str]] = []
    wall_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    win_lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    stair_segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    col_boxes: list[tuple[float, float, float, float]] = []
    door_arcs: list[tuple[float, float, float]] = []
    win_pts: list[tuple[float, float, float]] = []

    for obj in page.get_objects():
        if obj.type == pdf_raw.FPDF_PAGEOBJ_TEXT:
            with contextlib.suppress(Exception):
                x0, y0, x1, y1 = obj.get_bounds()
                txt = sanitize_untrusted_label(tp.get_text_bounded(x0, y0, x1, y1))
                if txt:
                    ux0, uy0 = _to_up(x0, y0)
                    ux1, uy1 = _to_up(x1, y1)
                    raw_texts.append(((ux0 + ux1) * 0.5, (uy0 + uy1) * 0.5, txt))
        elif obj.type == pdf_raw.FPDF_PAGEOBJ_PATH:
            sr, sg, sb, sa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
            fr, fg, fb, fa = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
            pdf_raw.FPDFPageObj_GetStrokeColor(obj.raw, ctypes.byref(sr), ctypes.byref(sg), ctypes.byref(sb), ctypes.byref(sa))
            pdf_raw.FPDFPageObj_GetFillColor(obj.raw, ctypes.byref(fr), ctypes.byref(fg), ctypes.byref(fb), ctypes.byref(fa))
            fill_mode, stroke_bool = ctypes.c_int(), ctypes.c_int()
            pdf_raw.FPDFPath_GetDrawMode(obj.raw, ctypes.byref(fill_mode), ctypes.byref(stroke_bool))
            col = (sr.value, sg.value, sb.value)
            fcol = (fr.value, fg.value, fb.value)

            bx0_r, by0_r, bx1_r, by1_r = obj.get_bounds()
            ux0, uy0 = _to_up(bx0_r, by0_r)
            ux1, uy1 = _to_up(bx1_r, by1_r)
            lx0, ly0, lx1, ly1 = min(ux0, ux1), min(uy0, uy1), max(ux0, ux1), max(uy0, uy1)
            bw, bh = lx1 - lx0, ly1 - ly0
            if (bw >= 0.92 * w_pg and (ly0 <= 0.05 * h_pg or ly1 >= 0.95 * h_pg)) or (
                bh >= 0.92 * h_pg and (lx0 <= 0.05 * w_pg or lx1 >= 0.95 * w_pg)
            ):
                continue
            if fill_mode.value != 0 and (
                (fcol[0] > 160 and fcol[1] < 80 and fcol[2] < 80) or max(fcol) <= 50
            ) and 3.0 <= max(bw, bh) <= 45.0:
                col_boxes.append((lx0, ly0, lx1, ly1))
                continue
            # Filter warm chromatic CAD furniture strokes (beds, sofas, stoves, WCs)
            if col[0] > col[2] + 35 and col[1] > col[2] + 20 and not (col[0] > 160 and col[1] < 80):
                continue

            n_seg = pdf_raw.FPDFPath_CountSegments(obj.raw)
            if n_seg < 2 or n_seg > 4000:
                continue
            mat = obj.get_matrix()
            pts_cur: list[tuple[float, float]] = []
            segs_this: list[tuple[tuple[float, float], tuple[float, float]]] = []
            start_pt: tuple[float, float] | None = None
            for i in range(n_seg):
                seg = pdf_raw.FPDFPath_GetPathSegment(obj.raw, i)
                px_c, py_c = ctypes.c_float(), ctypes.c_float()
                pdf_raw.FPDFPathSegment_GetPoint(seg, ctypes.byref(px_c), ctypes.byref(py_c))
                wx, wy = mat.on_point(float(px_c.value), float(py_c.value))
                ux, uy = _to_up(wx, wy)
                seg_type = pdf_raw.FPDFPathSegment_GetType(seg)
                is_close = bool(pdf_raw.FPDFPathSegment_GetClose(seg))
                if seg_type == pdf_raw.FPDF_SEGMENT_MOVETO:
                    pts_cur = [(ux, uy)]
                    start_pt = (ux, uy)
                else:
                    if pts_cur:
                        segs_this.append((pts_cur[-1], (ux, uy)))
                    pts_cur.append((ux, uy))
                    if is_close and start_pt is not None:
                        segs_this.append(((ux, uy), start_pt))

            is_dark_wall = max(col) <= 75
            is_red_rail = col[0] > 160 and col[1] < 80 and col[2] < 80 and fill_mode.value == 0 and max(bw, bh) >= 12.0
            is_blue_win = col[2] > 150 and col[0] < 80 and 0 < col[1] <= 120 or col == (0, 0, 221)
            is_blue_door = col == (0, 0, 255)
            # Detect steel-blue chromatic stair treads/strings while excluding neutral grey wardrobe/shelf hatching
            is_stair_tint = (col == (74, 112, 149)) or (col[2] >= col[0] + 25 and col[1] >= 75 and 15.0 <= max(bw, bh) <= 140.0)

            if is_dark_wall or is_red_rail:
                wall_lines.extend(segs_this)
            elif is_blue_win and not is_blue_door:
                win_lines.extend(segs_this)
                if max(bw, bh) >= 10.0:
                    win_pts.append(((lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5, max(bw, bh)))
            elif is_blue_door:
                if 14.0 <= max(bw, bh) <= 60.0 and n_seg >= 6:
                    door_arcs.append(((lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5, max(bw, bh)))
                elif max(bw, bh) >= 12.0:
                    win_lines.extend(segs_this)
                    win_pts.append(((lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5, max(bw, bh)))
            elif is_stair_tint:
                stair_segs.extend(segs_this)

    if len(wall_lines) < 4:
        return {"rooms": [], "door_pts_mm": [], "win_pts_mm": [], "columns_mm": [], "north_angle_deg": 0.0, "compass_found": False, "width_m": width_m, "depth_m": depth_m, "scale_calibrated": False}

    north_deg, compass_found = _detect_pdf_compass_north_deg(raw_texts)

    # Merge adjacent room titles + imperial dimension lines into enriched labels
    _dim_re = re.compile(r"(\d+)['′]\s*-?\s*(\d+)?[\"″]?\s*[xX×]\s*(\d+)['′]\s*-?\s*(\d+)?[\"″]?")
    _wide_re = re.compile(r"(\d+)\s*['′\"]{1,2}\s*WIDE", re.IGNORECASE)
    _room_kw_re = re.compile(r"\b(bedroom|living|kitchen|toilet|bath|wc|balcony|passage|corridor|stair|study|dining|foyer|ots|hall|lobby)\b", re.IGNORECASE)

    room_labels: list[tuple[float, float, str, float | None]] = []
    used_lbl: set[int] = set()
    skip_toks = {"N", "S", "E", "W", "NE", "NW", "EN", "ES", "SW", "SE", "FRIDGE"}
    for i, (tx, ty, tstr) in enumerate(raw_texts):
        if i in used_lbl or tstr.strip().upper() in skip_toks:
            continue
        if _room_kw_re.search(tstr):
            used_lbl.add(i)
            full_lbl = tstr
            area_est: float | None = None
            m_inline = _dim_re.search(tstr)
            if m_inline:
                area_est = (int(m_inline.group(1)) + int(m_inline.group(2) or 0) / 12.0) * (
                    int(m_inline.group(3)) + int(m_inline.group(4) or 0) / 12.0
                ) * (0.3048**2)
            else:
                for j, (ox, oy, ostr) in enumerate(raw_texts):
                    if j == i or j in used_lbl:
                        continue
                    if math.hypot(ox - tx, oy - ty) <= 24.0 and (_dim_re.search(ostr) or _wide_re.search(ostr)):
                        used_lbl.add(j)
                        full_lbl = f"{ostr} {full_lbl}" if _wide_re.search(ostr) else f"{full_lbl} {ostr}"
                        m = _dim_re.search(ostr)
                        if m:
                            area_est = (int(m.group(1)) + int(m.group(2) or 0) / 12.0) * (
                                int(m.group(3)) + int(m.group(4) or 0) / 12.0
                            ) * (0.3048**2)
                        break
            room_labels.append((tx, ty, re.sub(r"\s+", " ", full_lbl).strip(), area_est))

    # Cluster dense parallel stair treads into stairwell polygons + keep long enclosing rails
    tread_boxes = []
    for a, b in stair_segs:
        slen = math.hypot(b[0] - a[0], b[1] - a[1])
        if slen >= 55.0:
            wall_lines.append((a, b))
        elif 15.0 <= slen <= 55.0:
            tread_boxes.append(LineString([a, b]).buffer(8.0))
    stair_polys: list[Polygon] = []
    if tread_boxes:
        u_st = unary_union(tread_boxes)
        for g in (list(u_st.geoms) if hasattr(u_st, "geoms") else [u_st]):
            gb = g.bounds
            if isinstance(g, Polygon) and g.area >= 1200.0 and min(gb[2] - gb[0], gb[3] - gb[1]) >= 22.0 and max(gb[2] - gb[0], gb[3] - gb[1]) >= 45.0:
                stair_polys.append(
                    Polygon([(gb[0] + 6, gb[1] + 6), (gb[2] - 6, gb[1] + 6), (gb[2] - 6, gb[3] - 6), (gb[0] + 6, gb[3] - 6)])
                )

    # Bridge aligned collinear H/V wall gaps (doors & cased openings <= 65pt)
    h_walls: list[tuple[float, float, float]] = []
    v_walls: list[tuple[float, float, float]] = []
    for a, b in wall_lines:
        dx, dy = abs(b[0] - a[0]), abs(b[1] - a[1])
        if dx < 1.0 and dy >= 3.0:
            v_walls.append((round((a[0] + b[0]) * 0.5, 1), min(a[1], b[1]), max(a[1], b[1])))
        elif dy < 1.0 and dx >= 3.0:
            h_walls.append((round((a[1] + b[1]) * 0.5, 1), min(a[0], b[0]), max(a[0], b[0])))

    bridges: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for axes_list, is_h in ((h_walls, True), (v_walls, False)):
        clusters: list[list[tuple[float, float, float]]] = []
        for item in sorted(axes_list, key=lambda t: t[0]):
            if not clusters or abs(item[0] - clusters[-1][0][0]) > 3.5:
                clusters.append([item])
            else:
                clusters[-1].append(item)
        for cl in clusters:
            coord = sum(c[0] for c in cl) / len(cl)
            intervals = sorted((c[1], c[2]) for c in cl)
            _cur_s, cur_e = intervals[0]
            for s, e in intervals[1:]:
                if 1.0 < s - cur_e <= 65.0:
                    bridges.append(((cur_e, coord), (s, coord)) if is_h else ((coord, cur_e), (coord, s)))
                _cur_s, cur_e = s, max(cur_e, e)

    w_px = 1600
    h_px = max(400, round(w_px * h_pg / max(1.0, w_pg)))
    sx, sy = w_px / max(1.0, w_pg), h_px / max(1.0, h_pg)

    def _pt_px(x: float, y: float) -> tuple[int, int]:
        return (max(0, min(w_px - 1, round(x * sx))), max(0, min(h_px - 1, round((h_pg - y) * sy))))

    img = Image.new("L", (w_px, h_px), 0)
    dr = ImageDraw.Draw(img)
    for a, b in wall_lines:
        dr.line([_pt_px(*a), _pt_px(*b)], fill=255, width=3)
    for a, b in win_lines:
        dr.line([_pt_px(*a), _pt_px(*b)], fill=255, width=2)
    for a, b in bridges:
        dr.line([_pt_px(*a), _pt_px(*b)], fill=255, width=2)
    for x0, y0, x1, y1 in col_boxes:
        p0, p1 = _pt_px(x0, y1), _pt_px(x1, y0)
        dr.rectangle([min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])], fill=255)
    for sp_p in stair_polys:
        dr.line([_pt_px(px, py) for px, py in list(sp_p.exterior.coords)], fill=255, width=3)

    wall_mask = np.asarray(img) > 128
    fused_walls = ndi.binary_closing(wall_mask, structure=np.ones((7, 7), dtype=bool))

    out = _segment_and_vectorize_cad_grid(
        fused_walls=fused_walls,
        w_px=w_px,
        h_px=h_px,
        w_pg=w_pg,
        room_labels=room_labels,
        stair_polys=stair_polys,
        pt_px_fn=_pt_px,
        floor_index=floor_index,
        default_width_m=width_m,
        auto_scale=auto_scale,
        raw_doors=door_arcs,
        raw_wins=win_pts,
        raw_cols=col_boxes,
    )
    out["north_angle_deg"] = north_deg
    out["compass_found"] = compass_found
    return out


def _snap_normalized_rects_flush(specs: list[dict[str, Any]], *, tol_mm: float = 380.0) -> list[dict[str, Any]]:
    """Cluster nearby box edges across rooms so touching normalized rooms share exact party walls."""
    if len(specs) < 2:
        return specs
    xs: list[float] = []
    ys: list[float] = []
    for sp in specs:
        for px, py in sp.get("polygon_mm", []):
            xs.append(px)
            ys.append(py)
    if not xs or not ys:
        return specs
    gx = _cluster_coords_1d(xs, tol=tol_mm)
    gy = _cluster_coords_1d(ys, tol=tol_mm)
    out: list[dict[str, Any]] = []
    for sp in specs:
        pts = [(_snap_coord_1d(px, gx, tol=tol_mm), _snap_coord_1d(py, gy, tol=tol_mm)) for px, py in sp.get("polygon_mm", [])]
        nsp = dict(sp)
        if len(pts) >= 3 and Polygon(pts).is_valid and Polygon(pts).area >= 400_000.0:
            nsp["polygon_mm"] = pts
        out.append(nsp)
    return out


def _connect_and_fenestrate_level(
    sp_l: dict[str, SpaceVolume],
    v_l: dict[str, DCELVertex],
    w_l: dict[str, WallSegment],
    op_l: dict[str, OpeningHost],
    *,
    level_id: str,
    door_pts_mm: list[tuple[int, int, int]] | None = None,
    win_pts_mm: list[tuple[int, int, int]] | None = None,
) -> None:
    """Place CAD-matched & connectivity-guaranteed doors plus CAD-matched windows on a compiled level."""
    shared_w = [w for w in w_l.values() if w.left_space_id and w.right_space_id]
    ext_w = [w for w in w_l.values() if not (w.left_space_id and w.right_space_id)]
    placed_wall_ids: set[str] = {op.wall_id for op in op_l.values()}

    # 1. CAD-detected door arcs matched to nearest shared wall
    for dx, dy, dw in door_pts_mm or []:
        p_d = Point(dx, dy)
        best_w: WallSegment | None = None
        best_d = 950.0
        best_u = 0.5
        for w in shared_w:
            if w.wall_id in placed_wall_ids or w.length_mm < 750:
                continue
            va, vb = v_l.get(w.v_start), v_l.get(w.v_end)
            if not va or not vb:
                continue
            line = LineString([(va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm)])
            dist = line.distance(p_d)
            if dist < best_d:
                best_d = dist
                best_w = w
                best_u = max(0.18, min(0.82, line.project(p_d, normalized=True)))
        if best_w is not None and best_w.left_space_id and best_w.right_space_id:
            placed_wall_ids.add(best_w.wall_id)
            rts = {sp_l[best_w.left_space_id].room_type, sp_l[best_w.right_space_id].room_type}
            is_bath = "bathroom" in rts
            is_balc = "balcony" in rts
            otype = "bath_door" if is_bath else ("sliding_door" if is_balc else "room_door")
            bid = "D_BATH_750" if is_bath else ("D_SLIDING_1500" if is_balc else "D_ROOM_900")
            w_mm = 750 if is_bath else (min(1500, max(900, best_w.length_mm - 200)) if is_balc else min(900, max(750, dw)))
            oid = f"door_{level_id}_cad_{len(op_l) + 1}"
            op_l[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=best_w.wall_id,
                block_id=bid,
                opening_type=otype,
                u_pos=best_u,
                width_mm=w_mm,
                height_mm=2100,
                sill_mm=0,
                connects_spaces=[best_w.left_space_id, best_w.right_space_id],
            )

    # 2. Union-Find connectivity pass ensuring 100% of spaces connect across doors
    parent = {sid: sid for sid in sp_l}

    def _find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for op in op_l.values():
        if "door" in op.opening_type and len(op.connects_spaces) == 2:
            a, b = op.connects_spaces
            if a in parent and b in parent and _find(a) != _find(b):
                parent[_find(a)] = _find(b)

    for strict_pass in (True, False):
        for w in sorted(shared_w, key=lambda x: -x.length_mm):
            if w.wall_id in placed_wall_ids or w.length_mm < 750:
                continue
            a, b = w.left_space_id, w.right_space_id
            if not a or not b or _find(a) == _find(b):
                continue
            rts = {sp_l[a].room_type, sp_l[b].room_type}
            if strict_pass and ("bathroom" in rts and "kitchen" in rts or "bathroom" in rts and "staircase" in rts):
                continue
            parent[_find(a)] = _find(b)
            placed_wall_ids.add(w.wall_id)
            is_bath = "bathroom" in rts
            is_balc = "balcony" in rts
            is_parking_stair = "parking" in rts and "staircase" in rts
            otype = "bath_door" if is_bath else ("sliding_door" if is_balc else ("main_door" if is_parking_stair else "room_door"))
            bid = "D_BATH_750" if is_bath else ("D_SLIDING_1500" if is_balc else ("D_MAIN_1050" if is_parking_stair else "D_ROOM_900"))
            oid = f"door_{level_id}_{len(op_l) + 1}"
            op_l[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=w.wall_id,
                block_id=bid,
                opening_type=otype,
                u_pos=0.5,
                width_mm=750 if is_bath else min(900 if not is_balc else 1400, max(700, w.length_mm - 150)),
                height_mm=2100,
                sill_mm=0,
                connects_spaces=[a, b],
            )

    # 3. CAD-detected blue glazing strips matched to exterior walls
    for wx, wy, ww in win_pts_mm or []:
        p_w = Point(wx, wy)
        best_w = None
        best_d = 950.0
        best_u = 0.5
        for w in ext_w:
            if w.wall_id in placed_wall_ids or w.length_mm < 900 or w.wall_type in {"parapet", "open_bay"}:
                continue
            va, vb = v_l.get(w.v_start), v_l.get(w.v_end)
            if not va or not vb:
                continue
            line = LineString([(va.x_mm, va.y_mm), (vb.x_mm, vb.y_mm)])
            dist = line.distance(p_w)
            if dist < best_d:
                best_d = dist
                best_w = w
                best_u = max(0.20, min(0.80, line.project(p_w, normalized=True)))
        if best_w is not None:
            owner = best_w.left_space_id or best_w.right_space_id
            ort = sp_l[owner].room_type if owner and owner in sp_l else "bedroom"
            if ort in {"ots", "parking", "balcony"}:
                continue
            placed_wall_ids.add(best_w.wall_id)
            is_vent = ort == "bathroom"
            w_mm = 600 if is_vent else min(1500, max(900, min(ww, best_w.length_mm - 250)))
            oid = f"win_{level_id}_{len(op_l) + 1}"
            op_l[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=best_w.wall_id,
                block_id="V_600" if is_vent else "W_STD_1500",
                opening_type="ventilator" if is_vent else "window",
                u_pos=best_u,
                width_mm=w_mm,
                height_mm=600 if is_vent else 1200,
                sill_mm=1500 if is_vent else 900,
                connects_spaces=[owner] if owner else [],
            )


def _extract_cad_png_with_vlm_fusion(
    img_bytes: bytes,
    *,
    width_m: float,
    depth_m: float,
    vlm_rooms: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Fuse pixel-accurate CAD wall watershed segmentation with VLM semantic labels on crisp white-paper plan images."""
    with Image.open(io.BytesIO(img_bytes)) as im_raw:
        w0, h0 = im_raw.size
        if w0 < 500 or h0 < 350:
            return None
        if 1000 <= w0 <= 2400:
            w_px, h_px = w0, h0
            rgb = np.asarray(im_raw.convert("RGB"), dtype=np.uint8)
        else:
            w_px = min(2000, max(1100, w0))
            h_px = max(350, round(w_px * h0 / max(1.0, float(w0))))
            rgb = np.asarray(im_raw.convert("RGB").resize((w_px, h_px), Image.Resampling.NEAREST), dtype=np.uint8)

    gray = np.mean(rgb.astype(np.float32), axis=2)
    sat = np.max(rgb, axis=2).astype(np.float32) - np.min(rgb, axis=2).astype(np.float32)
    white_frac = float(np.mean((gray > 215.0) & (sat < 28.0)))
    if white_frac < 0.42:
        return None

    r, g, b = rgb[:, :, 0].astype(np.int32), rgb[:, :, 1].astype(np.int32), rgb[:, :, 2].astype(np.int32)
    is_red_feat = (r > 150) & (g < 115) & (b < 115)
    is_blue_feat = (b > 130) & (r < 115) & (g < 145)
    is_dark_wall = (gray <= 165.0) & (sat <= 55.0)
    is_warm_furn = (r > b + 30) & (g > b + 15) & ~is_red_feat

    # Suppress page border frame (>85% span) cleanly and heal 1px anti-aliased wall breaks
    mask = (is_dark_wall | is_red_feat | is_blue_feat) & ~is_warm_furn
    mask[np.mean(mask, axis=1) > 0.85, :] = False
    mask[:, np.mean(mask, axis=0) > 0.85] = False
    mask = ndi.binary_dilation(mask, iterations=1)

    # Close doorway/window breaks smoothly along H & V walls (~1.2m door opening scale)
    g_len = max(45, round(w_px * 0.036))
    closed = (
        ndi.binary_closing(mask, structure=np.ones((7, 7), dtype=bool))
        | ndi.binary_closing(mask, structure=np.ones((1, g_len), dtype=bool))
        | ndi.binary_closing(mask, structure=np.ones((g_len, 1), dtype=bool))
    )

    _dim_re = re.compile(r"(\d+)['′]\s*-?\s*(\d+)?[\"″]?\s*[xX×]\s*(\d+)['′]\s*-?\s*(\d+)?[\"″]?")
    room_labels: list[tuple[float, float, str, float | None]] = []
    for rm in vlm_rooms:
        if not isinstance(rm, dict) or "x_norm" not in rm:
            continue
        cx = (float(rm.get("x_norm", 0.0)) + float(rm.get("w_norm", 0.1)) * 0.5) * float(w_px)
        cy = (1.0 - float(rm.get("y_norm", 0.0)) - float(rm.get("h_norm", 0.1)) * 0.5) * float(h_px)
        lbl = sanitize_untrusted_label(str(rm.get("label") or rm.get("room_type") or "Room"))
        a_est: float | None = None
        m = _dim_re.search(lbl)
        if m:
            a_est = (int(m.group(1)) + int(m.group(2) or 0) / 12.0) * (
                int(m.group(3)) + int(m.group(4) or 0) / 12.0
            ) * (0.3048**2)
        room_labels.append((cx, cy, lbl, a_est))

    # Extract filled red column centroids from compact red blobs
    raw_cols: list[tuple[float, float, float, float]] = []
    col_lbl, n_col = ndi.label(is_red_feat)
    for k in range(1, n_col + 1):
        ys_c, xs_c = np.where(col_lbl == k)
        if 12 <= len(xs_c) <= 1800:
            bw, bh = int(xs_c.max() - xs_c.min() + 1), int(ys_c.max() - ys_c.min() + 1)
            if max(bw, bh) <= round(w_px * 0.04) and len(xs_c) / max(1, bw * bh) >= 0.55:
                raw_cols.append((float(xs_c.min()), float(h_px - 1 - ys_c.max()), float(xs_c.max()), float(h_px - 1 - ys_c.min())))

    # Extract staircase clusters from parallel steel-blue tread groups (ignoring pure desaturated blue fixtures r==g)
    is_stair_blue = (b >= 115) & (b <= 195) & (g - r >= 18) & (b - g >= 18) & (r <= 115)
    png_stair_polys: list[Polygon] = []
    min_tread_side = max(22, round(w_px * 0.014))
    stair_dil = ndi.binary_dilation(is_stair_blue, structure=np.ones((22, 22), dtype=bool))
    st_lbl, n_st = ndi.label(stair_dil)
    for k in range(1, n_st + 1):
        ys_s, xs_s = np.where(st_lbl == k)
        if len(xs_s) < max(2000, round(w_px * h_px * 0.001)):
            continue
        bw = int(xs_s.max() - xs_s.min() + 1)
        bh = int(ys_s.max() - ys_s.min() + 1)
        if min(bw, bh) >= min_tread_side and max(bw, bh) <= round(w_px * 0.25):
            raw_blue_in_box = int(np.sum(is_stair_blue[ys_s.min() : ys_s.max() + 1, xs_s.min() : xs_s.max() + 1]))
            if raw_blue_in_box >= 180:
                png_stair_polys.append(
                    box(
                        float(xs_s.min()),
                        float(h_px - 1 - ys_s.max()),
                        float(xs_s.max()),
                        float(h_px - 1 - ys_s.min()),
                    )
                )

    def _pt_px_img(x: float, y: float) -> tuple[int, int]:
        return (max(0, min(w_px - 1, round(x))), max(0, min(h_px - 1, round(h_px - y))))

    out = _segment_and_vectorize_cad_grid(
        fused_walls=closed,
        w_px=w_px,
        h_px=h_px,
        w_pg=float(w_px),
        room_labels=room_labels,
        stair_polys=png_stair_polys,
        pt_px_fn=_pt_px_img,
        floor_index=0,
        default_width_m=width_m,
        auto_scale=any(l[3] is not None for l in room_labels),
        raw_cols=raw_cols,
        keep_unlabeled_pockets=True,
    )
    return out if len(out.get("rooms", [])) >= max(4, int(len(vlm_rooms) * 0.45)) else None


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
    door_pts_mm: list[tuple[int, int, int]] | None = None,
    win_pts_mm: list[tuple[int, int, int]] | None = None,
    columns_mm: list[tuple[int, int, int, int]] | None = None,
    north_angle_deg: float = 0.0,
    target_floor_override: int | None = None,
    notes_out: list[str] | None = None,
) -> tuple[RealizedBIM, SiteSpec]:
    w_mm = max(6000, round(width_m * 1000.0))
    d_mm = max(6000, round(depth_m * 1000.0))

    by_floor: dict[int, list[dict[str, Any]]] = {}
    has_norm_only = False
    for i, r in enumerate(rooms):
        f_idx = max(0, int(r.get("floor_index", 0)))
        if "polygon_mm" in r and len(r["polygon_mm"]) >= 3:
            spec = dict(r)
            spec.setdefault("space_id", f"room_f{f_idx}_{i + 1}")
        else:
            has_norm_only = True
            x_n = max(0.0, min(0.98, float(r.get("x_norm", 0.0))))
            y_n = max(0.0, min(0.98, float(r.get("y_norm", 0.0))))
            w_n = max(0.02, min(1.0 - x_n, float(r.get("w_norm", 0.25))))
            h_n = max(0.02, min(1.0 - y_n, float(r.get("h_norm", 0.25))))
            x0 = round(x_n * w_mm / 50.0) * 50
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

    if has_norm_only:
        by_floor = {fi: _snap_normalized_rects_flush(fl_list) for fi, fl_list in by_floor.items()}

    # If a single-floor ingested plan depicts an explicit upper storey (1st/2nd/3rd floor) or staircases,
    # synthesize structurally grounded lower + upper storeys matching real architecture!
    max_f_idx = max(by_floor.keys(), default=0)
    has_stilt_podium = False
    single_sheet_target = max(0, int(target_floor_override or 0))
    has_extracted_stairs = any(sp.get("room_type") == "staircase" for sp in by_floor.get(0, []))

    if max_f_idx == 0 and num_floors <= 1 and by_floor.get(0):
        base_specs = by_floor[0]
        eff_target = max(single_sheet_target, 1 if has_extracted_stairs else 0)
        if eff_target >= 2:
            # Ground Stilt Podium + Stair Cores (L0), Typical First Floor (L1), Imported Upper Floor (L_eff)
            has_stilt_podium = True
            stair_specs = [dict(sp, space_id=f"{sp['space_id']}_f0", floor_index=0) for sp in base_specs if sp.get("room_type") == "staircase"]
            fp_polys = [Polygon(sp["polygon_mm"]) for sp in base_specs if len(sp.get("polygon_mm", [])) >= 3]
            st_polys = [Polygon(sp["polygon_mm"]) for sp in stair_specs]
            podium_specs = list(stair_specs)
            if fp_polys:
                fp_u = unary_union(fp_polys).buffer(0)
                st_u = unary_union(st_polys).buffer(0) if st_polys else None
                rem = fp_u.difference(st_u).buffer(0) if st_u is not None else fp_u
                if rem.geom_type == "MultiPolygon":
                    for k_p, sub_p in enumerate(rem.geoms):
                        if sub_p.area >= 4_000_000.0:
                            podium_specs.append({
                                "space_id": f"stilt_deck_{k_p + 1}",
                                "label": "Stilt Parking & Entrance Deck",
                                "room_type": "parking",
                                "floor_index": 0,
                                "polygon_mm": [(round(x), round(y)) for x, y in list(sub_p.exterior.coords)[:-1]],
                            })
                elif isinstance(rem, Polygon) and rem.area >= 4_000_000.0:
                    podium_specs.append({
                        "space_id": "stilt_deck_1",
                        "label": "Stilt Parking & Entrance Deck",
                        "room_type": "parking",
                        "floor_index": 0,
                        "polygon_mm": [(round(x), round(y)) for x, y in list(rem.exterior.coords)[:-1]],
                    })
            by_floor[0] = podium_specs
            for fi in range(1, eff_target + 1):
                by_floor[fi] = [
                    {**dict(sp), "space_id": f"{sp['space_id']}_f{fi}", "floor_index": fi}
                    for sp in base_specs
                ]
            if notes_out is not None:
                notes_out.append(
                    f"Detected upper-floor drawing (Level L{eff_target}) with {len(stair_specs)} staircase core(s); synthesized Stilt/Ground podium (L0) and intermediate typical level(s) for accurate multi-floor structure & stair cores."
                )
        elif eff_target >= 1:
            by_floor[1] = [
                {**dict(sp), "space_id": f"{sp['space_id']}_f1", "floor_index": 1}
                for sp in base_specs
            ]
            if notes_out is not None:
                notes_out.append(
                    "Detected upper-floor / staircase indicators on single-sheet drawing; built 2-storey stack (L0 + L1) with connected vertical stair core(s)."
                )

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
        if f_idx == 0:
            lbl_lv = "Stilt Parking Level" if has_stilt_podium else "Ground Floor"
        elif f_idx == 1:
            lbl_lv = "First Floor"
        elif f_idx == 2:
            lbl_lv = "Second Floor"
        else:
            lbl_lv = f"Level {f_idx}"
        lv = LevelBand(
            level_id=lid,
            label=lbl_lv,
            floor_index=f_idx,
            z_base_mm=z0,
            z_top_mm=z0 + 3150,
        )
        levels[lid] = lv
        f_specs = by_floor.get(f_idx, [])
        if not f_specs:
            continue
        sp_l, v_l, w_l, op_l = compile_arrangement_level(level=lv, space_specs=f_specs, door_pairs=[], registry=reg)
        use_cad_marks = f_idx > 0 or not has_stilt_podium
        _connect_and_fenestrate_level(
            sp_l,
            v_l,
            w_l,
            op_l,
            level_id=lid,
            door_pts_mm=door_pts_mm if use_cad_marks else None,
            win_pts_mm=win_pts_mm if use_cad_marks else None,
        )
        all_spaces.update(sp_l)
        all_verts[lid] = v_l
        all_walls.update(w_l)
        all_ops.update(op_l)

    all_x = [p[0] for sp in all_spaces.values() for p in sp.polygon_mm] or [0, w_mm]
    all_y = [p[1] for sp in all_spaces.values() for p in sp.polygon_mm] or [0, d_mm]
    site = SiteSpec(
        plot_polygon_mm=[
            (min(all_x) - 2200, min(all_y) - 3200),
            (max(all_x) + 2200, min(all_y) - 3200),
            (max(all_x) + 2200, max(all_y) + 2200),
            (min(all_x) - 2200, max(all_y) + 2200),
        ],
        num_floors=eff_floors,
        north_angle_deg=north_angle_deg,
        has_stilt_parking=has_stilt_podium,
    )

    pre_columns: dict[str, ColumnNode] = {}
    if columns_mm:
        all_fls = sorted(lv.floor_index for lv in levels.values()) or [0]
        z_top_all = max((lv.z_top_mm for lv in levels.values()), default=3150)
        for c_i, (cx, cy, cw, cd) in enumerate(columns_mm, start=1):
            cid = f"col_cad_{c_i}"
            pre_columns[cid] = ColumnNode(
                col_id=cid,
                semantic_slug=cid,
                x_mm=cx,
                y_mm=cy,
                width_mm=max(230, cw),
                depth_mm=max(230, cd),
                z_min_mm=0,
                z_max_mm=z_top_all,
                floors=all_fls,
            )

    bim = RealizedBIM(
        levels=levels,
        spaces=all_spaces,
        vertices=all_verts,
        walls=all_walls,
        openings=all_ops,
        columns=pre_columns,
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
            pdf_door_pts: list[tuple[int, int, int]] = []
            pdf_win_pts: list[tuple[int, int, int]] = []
            pdf_cols: list[tuple[int, int, int, int]] = []
            pdf_north_deg = 0.0
            theme_id = "warm_modern"
            vector_pages = 0
            all_ocr_txt = ""
            resolved_vis = resolve_target_for_role(workspace_dir, "vision_analyst")
            store_pdf = load_llm_settings(workspace_dir)
            prof_pdf = resolved_vis[0] if resolved_vis else store_pdf.profiles.get(store_pdf.active_profile_id)
            has_vlm_pdf = (vision_analyst is not None) or profile_is_usable(prof_pdf, workspace_dir)

            for fl_i, p_idx in enumerate(pages_sel):
                page = pdf_doc[p_idx]
                vec_res = _extract_vector_pdf_page(
                    page,
                    width_m=width_m,
                    depth_m=depth_m,
                    floor_index=fl_i,
                    auto_scale=not scale_ok,
                )
                vec_rooms = list(vec_res.get("rooms", []))
                max_vec_area_sqm = (
                    max((Polygon(r["polygon_mm"]).area / 1_000_000.0 for r in vec_rooms if r.get("polygon_mm")), default=0.0)
                    if vec_rooms
                    else 0.0
                )
                ocr_txt = ""
                with contextlib.suppress(Exception):
                    ocr_txt = page.get_textpage().get_text_bounded()[:3000]
                if fl_i == 0:
                    all_ocr_txt = ocr_txt
                ocr_room_mentions = len(
                    re.findall(r"\b(?:bedroom|kitchen|living|toilet|bath|balcony|passage|dining|study|stair)\b", ocr_txt, re.IGNORECASE)
                )

                has_crisp_vec = (
                    len(vec_rooms) >= 4
                    and max_vec_area_sqm <= 90.0
                    and (ocr_room_mentions == 0 or len(vec_rooms) >= max(4, int(ocr_room_mentions * 0.65)))
                )

                pg_png: bytes | None = None
                needs_vlm_fusion = not vec_rooms or (has_vlm_pdf and not has_crisp_vec)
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
                                    f"Reverse-engineer ALL architectural rooms, stairs, passages, balconies, toilets, compass & scale from PDF page {p_idx + 1} of '{filename}'.{ocr_note}"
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
                                    if not vec_res.get("compass_found") and vout.get("compass_north_direction"):
                                        pdf_north_deg = _compass_dir_to_north_deg(str(vout["compass_north_direction"]))
                            tid_v = str(vout.get("theme_id", theme_id))
                            if tid_v in THEME_PRESETS:
                                theme_id = tid_v
                    except Exception as exc:  # noqa: BLE001
                        warns.append(f"PDF VLM fallback ({exc})")

                if vec_rooms and (has_crisp_vec or not vlm_rooms):
                    all_pdf_rooms.extend(vec_rooms)
                    vector_pages += 1
                    if fl_i == 0:
                        pdf_door_pts = list(vec_res.get("door_pts_mm", []))
                        pdf_win_pts = list(vec_res.get("win_pts_mm", []))
                        pdf_cols = list(vec_res.get("columns_mm", []))
                        if vec_res.get("compass_found"):
                            pdf_north_deg = float(vec_res.get("north_angle_deg", 0.0))
                        if vec_res.get("scale_calibrated"):
                            width_m = float(vec_res.get("width_m", width_m))
                            depth_m = float(vec_res.get("depth_m", depth_m))
                            scale_ok = True
                elif vlm_rooms:
                    all_pdf_rooms.extend(vlm_rooms)
                    warns.append(f"Extracted {len(vlm_rooms)} semantic rooms from PDF page {p_idx + 1} via Vision + OCR fusion.")
                elif pg_png is not None:
                    pg_rooms, _pg_kind, pg_theme, _pg_ext_theme, pg_warns = _extract_true_cv_plan_from_image(
                        pg_png, width_m=width_m, depth_m=depth_m, floor_index_override=fl_i
                    )
                    all_pdf_rooms.extend(pg_rooms)
                    theme_id = pg_theme
                    warns.extend(pg_warns)

            if vector_pages:
                warns.append(f"Extracted vector CAD geometry from {vector_pages}/{len(pages_sel)} PDF page(s) (total {n_pages} page(s)).")
            if scale_ok:
                warns = [w for w in warns if "Scale defaulted to 14.0m" not in w]

            target_fl = _infer_single_sheet_target_floor(filename, all_ocr_txt) if len(pages_sel) == 1 else 0
            bim, site = _compile_normalized_rooms(
                all_pdf_rooms,
                width_m=width_m,
                depth_m=depth_m,
                num_floors=max(1, len(pages_sel)),
                theme_id=theme_id,
                source_origin="pdf_drawing",
                scale_calibrated=scale_ok,
                door_pts_mm=pdf_door_pts,
                win_pts_mm=pdf_win_pts,
                columns_mm=pdf_cols,
                north_angle_deg=pdf_north_deg,
                target_floor_override=target_fl if len(pages_sel) == 1 else None,
                notes_out=warns,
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
        img_north_deg = 0.0
        img_floor_lbl = ""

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
                    img_north_deg = _compass_dir_to_north_deg(str(vout.get("compass_north_direction", "")))
                    img_floor_lbl = str(vout.get("floor_label", ""))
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
                        user_prompt=f"Reverse-engineer architectural layout, stairs, passages, compass & style from '{filename}'.",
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
                    img_north_deg = _compass_dir_to_north_deg(str(vout.get("compass_north_direction", "")))
                    img_floor_lbl = str(vout.get("floor_label", ""))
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

        img_door_pts: list[tuple[int, int, int]] = []
        img_win_pts: list[tuple[int, int, int]] = []
        img_cols: list[tuple[int, int, int, int]] = []
        if rooms and source_kind == "floorplan_2d" and all("x_norm" in r for r in rooms if isinstance(r, dict)):
            cad_png_res = _extract_cad_png_with_vlm_fusion(
                clean_png, width_m=width_m, depth_m=depth_m, vlm_rooms=rooms
            )
            if cad_png_res is not None:
                rooms = list(cad_png_res["rooms"])
                img_cols = list(cad_png_res.get("columns_mm", []))
                width_m = float(cad_png_res.get("width_m", width_m))
                depth_m = float(cad_png_res.get("depth_m", depth_m))
                scale_ok = scale_ok or bool(cad_png_res.get("scale_calibrated", False))
                warns.append(f"Refined PNG floorplan via pixel CAD watershed + Vision fusion ({len(rooms)} rooms).")

        img_target_fl = _infer_single_sheet_target_floor(filename, img_floor_lbl)
        if scale_ok:
            warns = [w for w in warns if "Scale defaulted to 14.0m" not in w]
        bim, site = _compile_normalized_rooms(
            rooms,
            width_m=width_m,
            depth_m=depth_m,
            num_floors=num_floors,
            theme_id=theme_id,
            extracted_theme=extracted_theme,
            source_origin=source_kind,
            scale_calibrated=scale_ok,
            door_pts_mm=img_door_pts,
            win_pts_mm=img_win_pts,
            columns_mm=img_cols,
            north_angle_deg=img_north_deg,
            target_floor_override=img_target_fl,
            notes_out=warns,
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
