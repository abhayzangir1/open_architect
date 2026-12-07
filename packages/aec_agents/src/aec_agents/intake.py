"""Deterministic 0-Token Client Brief Parser & Reference Photo Palette Extractor."""
from __future__ import annotations

import base64
import io
import math
import re
from pathlib import Path
from typing import Literal

import numpy as np
from aec_core.ir.schema import (
    ArchitecturalTheme,
    CurrencyCode,
    IntentGraph,
    RoomIntent,
    SiteSpec,
    SoilType,
    VastuMode,
)
from aec_core.security.import_quarantine import quarantine_image
from aec_core.solver.theme_reasoner import assign_cohesive_theme, extract_theme_hint_from_text
from PIL import Image
from pydantic import BaseModel, Field

from aec_agents.llm_gateway import invoke_structured_agent


class PhotoStyleExtract(BaseModel):
    theme: ArchitecturalTheme
    roof_overhang_mm: int = 300
    confidence: float = 0.72
    extraction_method: Literal["vlm_vision", "center_crop_palette"]
    extracted_palette_hex: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ClientIntakeResult(BaseModel):
    project_name: str
    typology: str = "residential"
    bhk: int = 3
    include_courtyard: bool = False
    include_study: bool = False
    site: SiteSpec
    intent: IntentGraph
    unit_resolution_note: str | None = None
    ambiguous_dimensions: bool = False
    parsed_summary: list[str] = Field(default_factory=list)
    provenance: dict[str, str] = Field(default_factory=dict)


class _VLMPhotoThemeOutput(BaseModel):
    style_name: str
    roof_type: Literal["flat_parapet", "pitched_hip", "tropical_gable", "pergola_modern"]
    exterior_wall_color: str
    accent_cladding_color: str
    interior_wall_color: str
    floor_material: Literal["marble", "wood", "terrazzo", "tile"]
    trim_color: str = "#27272A"
    light_warmth_kelvin: int = 3000
    rationale: str = ""


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, int(r))):02x}{max(0, min(255, int(g))):02x}{max(0, min(255, int(b))):02x}"


def _deterministic_photo_palette(img_rgb: Image.Image) -> PhotoStyleExtract:
    """Foreground center-crop facade palette extractor masking sky blues and foliage greens."""
    arr = np.asarray(img_rgb, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    y0, y1 = int(h * 0.22), max(int(h * 0.22) + 2, int(h * 0.78))
    x0, x1 = int(w * 0.18), max(int(w * 0.18) + 2, int(w * 0.82))
    crop = arr[y0:y1, x0:x1].reshape(-1, 3)

    r, g, b = crop[:, 0], crop[:, 1], crop[:, 2]
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    sat = np.where(max_c > 1e-4, (max_c - min_c) / np.maximum(max_c, 1e-4), 0.0)

    is_sky = (b > r * 1.15) & (b > g * 1.05) & (sat > 0.18)
    is_foliage = (g > r * 1.12) & (g > b * 1.12) & (sat > 0.20)
    fg = crop[~(is_sky | is_foliage)]
    if len(fg) < 32:
        fg = crop

    lum = 0.2126 * fg[:, 0] + 0.7152 * fg[:, 1] + 0.0722 * fg[:, 2]
    warmth = float(np.mean(fg[:, 0] - fg[:, 2]))
    mean_lum = float(np.mean(lum))
    mean_sat = float(np.mean(sat[~(is_sky | is_foliage)])) if len(fg) > 0 else 0.15

    order = np.argsort(lum)
    fg_sorted = fg[order]
    n = len(fg_sorted)
    hi_rgb = np.median(fg_sorted[int(n * 0.70) : max(int(n * 0.70) + 1, int(n * 0.92))], axis=0) * 255.0
    mid_rgb = np.median(fg_sorted[int(n * 0.35) : max(int(n * 0.35) + 1, int(n * 0.65))], axis=0) * 255.0
    lo_rgb = np.median(fg_sorted[int(n * 0.08) : max(int(n * 0.08) + 1, int(n * 0.30))], axis=0) * 255.0

    wall_hex = _rgb_to_hex(int(hi_rgb[0]), int(hi_rgb[1]), int(hi_rgb[2]))
    accent_hex = _rgb_to_hex(int(mid_rgb[0]), int(mid_rgb[1]), int(mid_rgb[2]))
    trim_hex = _rgb_to_hex(int(lo_rgb[0]), int(lo_rgb[1]), int(lo_rgb[2]))
    if float(np.mean(hi_rgb)) < 120.0:
        wall_hex = "#EDE7DD" if warmth >= 0.0 else "#E8ECEF"

    if warmth > 0.07 and mean_sat > 0.18:
        theme = ArchitecturalTheme(
            theme_id="photo_tropical_warm",
            style_name="Extracted Warm Sloped & Timber",
            roof_type="pitched_hip",
            exterior_wall_color=wall_hex,
            accent_cladding_color=accent_hex,
            interior_wall_color="#F8F4EC",
            floor_material="wood",
            trim_color=trim_hex,
            light_warmth_kelvin=2800,
            rationale="Warm earth/terracotta foreground tone mapped to pitched roof and wood finish.",
            source="photo_extract",
        )
        overhang, conf = 600, 0.76
    elif warmth < -0.02 and mean_lum > 0.48:
        theme = ArchitecturalTheme(
            theme_id="photo_modern_minimal",
            style_name="Extracted Crisp Contemporary",
            roof_type="flat_parapet",
            exterior_wall_color=wall_hex,
            accent_cladding_color=accent_hex,
            interior_wall_color="#F8FAFC",
            floor_material="terrazzo",
            trim_color=trim_hex,
            light_warmth_kelvin=3500,
            rationale="Cool crisp mineral surfaces mapped to contemporary flat parapet geometry.",
            source="photo_extract",
        )
        overhang, conf = 200, 0.74
    else:
        theme = ArchitecturalTheme(
            theme_id="photo_warm_stone",
            style_name="Extracted Sandstone & Pergola",
            roof_type="pergola_modern",
            exterior_wall_color=wall_hex,
            accent_cladding_color=accent_hex,
            interior_wall_color="#FAF6EE",
            floor_material="marble",
            trim_color=trim_hex,
            light_warmth_kelvin=3000,
            rationale="Neutral stone and warm trim mapped to pergola shading and marble flooring.",
            source="photo_extract",
        )
        overhang, conf = 400, 0.70

    return PhotoStyleExtract(
        theme=theme,
        roof_overhang_mm=overhang,
        confidence=conf,
        extraction_method="center_crop_palette",
        extracted_palette_hex=[wall_hex, accent_hex, trim_hex],
    )


async def extract_style_from_photo(
    raw_bytes: bytes,
    *,
    workspace_dir: Path | None = None,
) -> PhotoStyleExtract:
    q = quarantine_image(raw_bytes)
    img_rgb = Image.open(io.BytesIO(q.clean_bytes)).convert("RGB")
    img_rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)

    if workspace_dir is not None:
        buf = io.BytesIO()
        img_rgb.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        vlm = await invoke_structured_agent(
            workspace_dir,
            "vision_analyst",
            "You inspect architectural facade reference photos and return ONLY valid JSON.",
            (
                "Inspect ONLY the architectural facade materials, colors, roof form, and warmth. "
                "Do NOT emit room counts or floor geometry."
            ),
            _VLMPhotoThemeOutput,
            image_b64=b64,
            temperature=0.1,
            max_tokens=4096,
        )
        if vlm is not None:

            def _hex(val: str, fb: str) -> str:
                return val if re.fullmatch(r"#[0-9a-fA-F]{6}", val.strip()) else fb

            wall = _hex(vlm.exterior_wall_color, "#EFEAE1")
            acc = _hex(vlm.accent_cladding_color, "#9E6B43")
            interior = _hex(vlm.interior_wall_color, "#F7F4EE")
            trim = _hex(vlm.trim_color, "#27272A")
            overhang = (
                650
                if vlm.roof_type in ("pitched_hip", "tropical_gable")
                else (450 if vlm.roof_type == "pergola_modern" else 200)
            )
            return PhotoStyleExtract(
                theme=ArchitecturalTheme(
                    theme_id=f"vlm_{vlm.roof_type}",
                    style_name=vlm.style_name[:60],
                    roof_type=vlm.roof_type,
                    exterior_wall_color=wall,
                    accent_cladding_color=acc,
                    interior_wall_color=interior,
                    floor_material=vlm.floor_material,
                    trim_color=trim,
                    light_warmth_kelvin=max(2400, min(5500, vlm.light_warmth_kelvin)),
                    rationale=vlm.rationale[:180],
                    source="photo_extract",
                ),
                roof_overhang_mm=overhang,
                confidence=0.90,
                extraction_method="vlm_vision",
                extracted_palette_hex=[wall, acc, trim],
            )

    return _deterministic_photo_palette(img_rgb)


# (currency, dcr_pack_id, climate_zone, city_index_key)
_CITY_LOOKUP: dict[str, tuple[CurrencyCode, str, str, str]] = {
    "bengaluru": ("INR", "in_bbmp_res", "temperate", "bengaluru"),
    "bangalore": ("INR", "in_bbmp_res", "temperate", "bengaluru"),
    "delhi": ("INR", "in_delhi_ubbl_res", "composite", "delhi_ncr"),
    "ncr": ("INR", "in_delhi_ubbl_res", "composite", "delhi_ncr"),
    "gurgaon": ("INR", "in_delhi_ubbl_res", "composite", "delhi_ncr"),
    "noida": ("INR", "in_delhi_ubbl_res", "composite", "delhi_ncr"),
    "mumbai": ("INR", "in_bbmp_res", "tropical_humid", "mumbai"),
    "chennai": ("INR", "in_bbmp_res", "tropical_humid", "chennai"),
    "hyderabad": ("INR", "in_bbmp_res", "hot_dry", "hyderabad"),
    "pune": ("INR", "in_bbmp_res", "temperate", "pune"),
    "austin": ("USD", "us_irc_res", "hot_dry", "us_moderate"),
    "texas": ("USD", "us_irc_res", "hot_dry", "us_moderate"),
    "phoenix": ("USD", "us_irc_res", "hot_dry", "us_hot_dry"),
    "seattle": ("USD", "us_irc_res", "temperate", "us_high_cost"),
    "california": ("USD", "us_irc_res", "temperate", "us_high_cost"),
    "chicago": ("USD", "us_irc_res", "cold_temperate", "us_cold_north"),
    "boston": ("USD", "us_irc_res", "cold_temperate", "us_cold_north"),
    "usa": ("USD", "us_irc_res", "composite", "us_national_avg"),
    "london": ("GBP", "us_irc_res", "cold_temperate", "us_high_cost"),
    "europe": ("EUR", "us_irc_res", "temperate", "us_high_cost"),
}

_WORD_NUM = {
    "one": 1,
    "single": 1,
    "two": 2,
    "double": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
}


def _extract_count(pattern: str, text: str) -> int | None:
    m = re.search(pattern, text)
    if not m:
        return None
    raw = m.group(1).lower()
    if raw.isdigit():
        return int(raw)
    return _WORD_NUM.get(raw)


def _extract_budget(low: str, default_currency: CurrencyCode) -> tuple[float | None, CurrencyCode]:
    currency = default_currency
    if any(k in low for k in ("usd", "$", "dollar")):
        currency = "USD"
    elif any(k in low for k in ("eur", "€", "euro")):
        currency = "EUR"
    elif any(k in low for k in ("gbp", "£", "pound")):
        currency = "GBP"
    elif any(k in low for k in ("inr", "₹", "rs", "rupee", "lakh", "lac", "crore", "cr")):
        currency = "INR"

    # Match Indian crore / lakh or Western k / m or raw budget number
    m_cr = re.search(r"(\d+(?:\.\d+)?)\s*(?:crores?|cr)\b", low)
    if m_cr:
        return round(float(m_cr.group(1)) * 10_000_000.0, 2), "INR"
    m_lac = re.search(r"(\d+(?:\.\d+)?)\s*(?:lakhs?|lacs?)\b", low)
    if m_lac:
        return round(float(m_lac.group(1)) * 100_000.0, 2), "INR"
    m_sym = re.search(r"[$€£]\s*(\d+(?:\.\d+)?)\s*([km])?\b", low)
    if m_sym:
        val = float(m_sym.group(1))
        suf = (m_sym.group(2) or "").lower()
        if suf == "m":
            val *= 1_000_000.0
        elif suf == "k":
            val *= 1_000.0
        return round(val, 2), currency
    m_b = re.search(r"(?:budget|cost|cap)\s*(?:of|:|is)?\s*(\d+(?:\.\d+)?)\s*([km])?\b", low)
    if m_b:
        val = float(m_b.group(1))
        suf = (m_b.group(2) or "").lower()
        if suf == "m":
            val *= 1_000_000.0
        elif suf == "k":
            val *= 1_000.0
        return round(val, 2), currency
    return None, currency


def parse_brief_to_intent_and_site(
    prompt: str,
    base_site: SiteSpec | None = None,
    existing_intent: IntentGraph | None = None,
    lock_plot_geometry: bool = False,
) -> ClientIntakeResult:
    """
    Deterministic 0-token client brief parser:
    Parses dimensions (m/ft/cents/gaj/guntha/acres/sqft/sqm), city/climate/code defaults,
    typology, BHK, floors, courtyard/study/stilt, Vastu, soil, finish tier, currency, and budget.
    """
    low = (prompt or "").lower().strip()
    site = (
        base_site.model_copy(deep=True)
        if base_site
        else SiteSpec(plot_polygon_mm=[(0, 0), (15000, 0), (15000, 12000), (0, 12000)])
    )
    summary: list[str] = []
    provenance: dict[str, str] = {"plot": "user" if lock_plot_geometry else "default"}
    ambiguous_dims = False
    unit_note: str | None = None

    # 1. City / Jurisdiction / Climate
    for token, (curr, pack_id, cz, ckey) in _CITY_LOOKUP.items():
        if re.search(rf"\b{re.escape(token)}\b", low):
            site.currency = curr
            site.dcr_pack_id = pack_id
            site.climate_zone = cz
            site.city_index_key = ckey
            site.unit_system = "imperial" if curr == "USD" else "metric"
            summary.append(f"Location: {token.title()} ({cz.replace('_', ' ')}, {pack_id})")
            break

    # Explicit code pack overrides
    if "bbmp" in low:
        site.dcr_pack_id = "in_bbmp_res"
    elif "ubbl" in low or "delhi" in low:
        site.dcr_pack_id = "in_delhi_ubbl_res"
    elif "irc" in low:
        site.dcr_pack_id = "us_irc_res"
    elif "ibc" in low:
        site.dcr_pack_id = "us_ibc_comm"

    # 2. Typology
    typology = "residential"
    if any(k in low for k in ("cafe", "coffee", "bakery", "restaurant", "bistro", "hospitality")):
        typology = "cafe"
    elif any(k in low for k in ("office", "workspace", "coworking", "clinic", "commercial")):
        typology = "office"

    if typology in ("cafe", "office") and "ibc" in low:
        site.dcr_pack_id = "us_ibc_comm"

    # 3. Plot Dimensions & Multi-Unit Conversion (m/ft/cents/gaj/guntha/acres/sqft/sqm)
    if not lock_plot_geometry:
        dim_m = re.search(
            r"(\d+(?:\.\d+)?)\s*(ft|feet|'|m|mtr|meter|meters)?\s*[x×*]\s*(\d+(?:\.\d+)?)\s*(ft|feet|'|m|mtr|meter|meters)?",
            low,
        )
        if dim_m:
            w_val = float(dim_m.group(1))
            d_val = float(dim_m.group(3))
            u1 = (dim_m.group(2) or "").strip()
            u2 = (dim_m.group(4) or "").strip()
            explicit_unit = u2 or u1
            if explicit_unit in ("ft", "feet", "'"):
                w_m, d_m = w_val * 0.3048, d_val * 0.3048
                site.unit_system = "imperial"
                unit_note = f"{w_val:g}×{d_val:g} ft -> {w_m:.2f}m × {d_m:.2f}m"
            elif explicit_unit in ("m", "mtr", "meter", "meters"):
                w_m, d_m = w_val, d_val
                site.unit_system = "metric"
                unit_note = f"{w_val:g}×{d_val:g} m"
            else:
                if max(w_val, d_val) >= 20.0 or site.unit_system == "imperial":
                    w_m, d_m = w_val * 0.3048, d_val * 0.3048
                    ambiguous_dims = True
                    unit_note = f"Interpreted '{w_val:g}×{d_val:g}' as ft ({w_m:.2f}m × {d_m:.2f}m)"
                else:
                    w_m, d_m = w_val, d_val
                    unit_note = f"Interpreted '{w_val:g}×{d_val:g}' as meters."
            w_mm = max(4000, min(1_000_000, round(w_m * 1000)))
            d_mm = max(4000, min(1_000_000, round(d_m * 1000)))
            site.plot_polygon_mm = [(0, 0), (w_mm, 0), (w_mm, d_mm), (0, d_mm)]
            provenance["plot"] = "prompt"
            summary.append(f"Plot: {unit_note}")
        else:
            area_m = re.search(
                r"(\d+(?:\.\d+)?)\s*(cents?|sq\.?\s*yd|gaj|guntha|ground|acres?|sq\.?\s*ft|sqft|sq\.?\s*m|sqm)",
                low,
            )
            if area_m:
                qty = float(area_m.group(1))
                u_str = re.sub(r"\s+", "", area_m.group(2))
                factors = {
                    "cent": 40.4686,
                    "cents": 40.4686,
                    "sq.yd": 0.836127,
                    "sqyd": 0.836127,
                    "gaj": 0.836127,
                    "guntha": 101.171,
                    "ground": 222.967,
                    "acre": 4046.86,
                    "acres": 4046.86,
                    "sq.ft": 0.092903,
                    "sqft": 0.092903,
                    "sq.m": 1.0,
                    "sqm": 1.0,
                }
                sqm = qty * factors.get(u_str, 1.0)
                sqm = max(24.0, min(500_000.0, sqm))
                w_mm = max(4000, round(math.sqrt(sqm / 1.25) * 1000))
                d_mm = max(4000, round((sqm / (w_mm / 1000.0)) * 1000))
                site.plot_polygon_mm = [(0, 0), (w_mm, 0), (w_mm, d_mm), (0, d_mm)]
                unit_note = f"{qty:g} {area_m.group(2)} ({sqm:.1f} m²) -> {w_mm/1000:.2f}m × {d_mm/1000:.2f}m"
                provenance["plot"] = "prompt"
                summary.append(f"Plot: {unit_note}")

    # 4. Orientation, Vastu, Soil, Finish Tier, Currency & Budget
    if re.search(r"\b(north\s*[-]?\s*east|ne)\s+(facing|plot|side|road)", low):
        site.north_angle_deg = 135.0
    elif re.search(r"\bnorth\b", low):
        site.north_angle_deg = 180.0
    elif re.search(r"\beast\b", low):
        site.north_angle_deg = 90.0
    elif re.search(r"\bwest\b", low):
        site.north_angle_deg = 270.0
    elif re.search(r"\bsouth\b", low):
        site.north_angle_deg = 0.0

    if ("corner" in low or "two road" in low or "2 road" in low) and 1 not in site.additional_road_edges:
        site.additional_road_edges = [1]

    if "no vastu" in low or "vastu off" in low or "without vastu" in low:
        site.vastu_mode = "off"
    elif "strict vastu" in low:
        site.vastu_mode = "strict"
    elif "vastu" in low:
        site.vastu_mode = "advisory"

    soil: SoilType = site.soil_type
    if "black cotton" in low or "black_cotton" in low or "expansive soil" in low:
        soil = "black_cotton"
    elif "rocky" in low or "hard rock" in low or "granite rock" in low:
        soil = "rocky"
    elif "soft clay" in low or "clay_soft" in low or "marshy" in low:
        soil = "clay_soft"
    site.soil_type = soil

    if any(k in low for k in ("luxury", "premium", "bespoke", "high-end", "high end")):
        site.finish_tier = "luxury"
    elif any(k in low for k in ("economy", "affordable", "low cost", "low-cost")):
        site.finish_tier = "economy"
    elif "standard" in low:
        site.finish_tier = "standard"

    budget_val, curr_val = _extract_budget(low, site.currency)
    site.currency = curr_val
    if budget_val is not None:
        site.target_budget = budget_val
        summary.append(f"Budget: {curr_val} {budget_val:,.0f}")

    # 5. Program Extraction: BHK, Floors, Stilt, Courtyard, Study
    bhk = (
        _extract_count(r"(\d+|one|two|three|four|five|six)\s*[-]?\s*bhk", low)
        or _extract_count(r"(\d+|one|two|three|four|five|six)\s*[-]?\s*bed(?:room)?s?", low)
        or (0 if typology != "residential" else 3)
    )
    if typology == "residential":
        bhk = max(1, min(6, bhk))

    has_stilt = any(k in low for k in ("stilt", "underneath parking", "ground parking"))
    if has_stilt:
        site.has_stilt_parking = True

    req_floors = (
        _extract_count(r"(\d+|one|single|two|three|four|five)[\s-]*(?:floors?|storeys?|stories|levels?)", low)
        or 0
    )
    if "g+4" in low:
        req_floors = 5
    elif "g+3" in low:
        req_floors = 4
    elif "g+2" in low or "triplex" in low:
        req_floors = 3
    elif "g+1" in low or "duplex" in low:
        req_floors = 2

    xs = [p[0] for p in site.plot_polygon_mm]
    ys = [p[1] for p in site.plot_polygon_mm]
    est_plate_sqm = max(12.0, ((max(xs) - min(xs)) / 1000.0 - 1.5) * ((max(ys) - min(ys)) / 1000.0 - 1.5))
    est_program_sqm = 28.0 + bhk * 15.0

    if site.has_stilt_parking:
        habitable_floors = max(1, req_floors or 2)
        if est_program_sqm / max(1, habitable_floors) > max(36.0, est_plate_sqm * 0.90):
            habitable_floors = max(habitable_floors, math.ceil(est_program_sqm / max(36.0, est_plate_sqm * 0.85)))
        site.num_floors = min(5, 1 + habitable_floors)
        site.floor_heights_mm = {0: 2500, **{i: 3000 for i in range(1, site.num_floors)}}
        summary.append(f"Structure: Stilt + {site.num_floors - 1} Habitable Floors")
    elif req_floors >= 1:
        site.num_floors = max(1, min(5, req_floors))
        summary.append(f"Structure: {site.num_floors} Floor(s)")

    include_courtyard = any(k in low for k in ("courtyard", "atrium", "ots", "sky court", "skycourt"))
    include_study = any(k in low for k in ("study", "home office", "library"))
    has_pooja = any(k in low for k in ("mandir", "pooja", "puja", "prayer"))
    has_balcony = any(k in low for k in ("balcony", "balconies", "sitout", "terrace"))
    has_utility = any(k in low for k in ("utility", "laundry", "wash area"))
    has_lift = any(k in low for k in ("lift", "elevator")) or site.num_floors >= 5

    if "garden" in low or "lawn" in low or "yard" in low:
        site.include_garden = True

    theme_hint = extract_theme_hint_from_text(low)
    if theme_hint:
        site.preferred_theme_hint = theme_hint

    # Build IntentGraph
    from aec_core.solver.zoning_cpsat import ZoningInfeasibleError, compute_site_envelope

    from aec_agents.orchestrator import build_program_intent

    xs = [p[0] for p in site.plot_polygon_mm]
    ys = [p[1] for p in site.plot_polygon_mm]
    plot_area_sqm = ((max(xs) - min(xs)) / 1000.0) * ((max(ys) - min(ys)) / 1000.0) if xs and ys else None
    plate_cap_sqm: float | None = None
    try:
        plate_cap_sqm = compute_site_envelope(site).buildable_area_sqm
    except (ZoningInfeasibleError, ValueError):
        plate_cap_sqm = None

    intent = build_program_intent(
        typology=typology,
        bhk=bhk,
        num_floors=site.num_floors,
        include_courtyard=include_courtyard,
        include_study=include_study,
        double_height=("no double" not in low) and ((plot_area_sqm is None) or (plot_area_sqm > 65.0)),
        has_stilt_parking=site.has_stilt_parking,
        plot_area_sqm=plot_area_sqm,
        plate_cap_sqm=plate_cap_sqm,
    )

    vastu: VastuMode = site.vastu_mode
    first_hab = 1 if site.has_stilt_parking else 0
    if site.has_stilt_parking and "park" not in intent.rooms:
        intent.rooms["stilt_parking"] = RoomIntent(
            room_id="stilt_parking",
            label="Stilt Car Parking",
            room_type="parking",
            floor_index=0,
            target_area_sqm=round(max(18.0, min(50.0, est_plate_sqm * 0.72)), 1),
            min_width_m=2.4,
            preferred_zone="NW" if vastu != "off" else None,
            requires_exterior_light=False,
        )
    if has_pooja and "pooja" not in intent.rooms:
        intent.rooms["pooja"] = RoomIntent(
            room_id="pooja",
            label="Pooja Mandir",
            room_type="pooja",
            floor_index=first_hab,
            target_area_sqm=2.5,
            min_width_m=1.2,
            preferred_zone="NE",
            requires_exterior_light=False,
        )
    if has_balcony and "balcony_1" not in intent.rooms:
        intent.rooms["balcony_1"] = RoomIntent(
            room_id="balcony_1",
            label="Sitout Balcony",
            room_type="balcony",
            floor_index=max(first_hab, site.num_floors - 1),
            target_area_sqm=4.5,
            min_width_m=1.3,
            preferred_zone="N" if vastu != "off" else None,
            requires_exterior_light=True,
        )
    if has_utility and "utility_1" not in intent.rooms:
        intent.rooms["utility_1"] = RoomIntent(
            room_id="utility_1",
            label="Utility Yard",
            room_type="utility",
            floor_index=first_hab,
            target_area_sqm=3.4,
            min_width_m=1.3,
            preferred_zone="NW" if vastu != "off" else None,
            requires_exterior_light=False,
        )
    if has_lift and site.num_floors > 1 and "elev_core_f0" not in intent.rooms:
        intent.rooms["elev_core_f0"] = RoomIntent(
            room_id="elev_core_f0",
            label="Passenger Lift",
            room_type="elevator",
            floor_index=0,
            target_area_sqm=2.6,
            min_width_m=1.5,
            requires_exterior_light=False,
        )

    if existing_intent:
        for rid, old_rm in existing_intent.rooms.items():
            if old_rm.pinned:
                intent.rooms[rid] = old_rm.model_copy(deep=True)

    lead_theme, _ = assign_cohesive_theme(site, "stepped_pavilion", site.preferred_theme_hint)
    proj_name = (
        f"{typology.title()} Studio"
        if typology != "residential"
        else f"{bhk}BHK {'Stilt ' if site.has_stilt_parking else ''}Residence"
    )
    intent.project_name = proj_name
    intent.notes = list(summary)
    if not summary:
        summary.append(f"{proj_name} • {lead_theme.style_name}")

    return ClientIntakeResult(
        project_name=proj_name,
        typology=typology,
        bhk=bhk,
        include_courtyard=include_courtyard,
        include_study=include_study,
        site=site,
        intent=intent,
        unit_resolution_note=unit_note,
        ambiguous_dimensions=ambiguous_dims,
        parsed_summary=summary,
        provenance=provenance,
    )


parse_client_brief = parse_brief_to_intent_and_site


__all__ = [
    "ClientIntakeResult",
    "PhotoStyleExtract",
    "extract_style_from_photo",
    "parse_brief_to_intent_and_site",
    "parse_client_brief",
]
