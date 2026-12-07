"""Climate-Adaptive Architectural Theme & Material Palette Reasoner."""
from __future__ import annotations

from aec_core.ir.schema import ArchitecturalTheme, SiteSpec
from aec_core.packs_loader import load_cost_rates

_CITY_CLIMATE_DEFAULT: dict[str, str] = {
    "bengaluru": "temperate",
    "pune": "temperate",
    "delhi_ncr": "composite",
    "tier2_baseline": "composite",
    "mumbai": "tropical_humid",
    "chennai": "tropical_humid",
    "hyderabad": "hot_dry",
    "us_national_avg": "composite",
    "us_high_cost": "temperate",
    "us_moderate": "tropical_humid",
    "us_hot_dry": "hot_dry",
    "us_cold_north": "cold_temperate",
}


def resolve_climate_zone(site: SiteSpec) -> str:
    if site.climate_zone and site.climate_zone != "tropical_moderate":
        return site.climate_zone
    try:
        rates = load_cost_rates()
        pack = rates.get("currency_packs", {}).get(site.currency, {})
        for item in pack.get("city_catalog", []):
            if item.get("key") == site.city_index_key and item.get("climate_zone"):
                return str(item["climate_zone"])
    except FileNotFoundError:
        pass
    return _CITY_CLIMATE_DEFAULT.get(site.city_index_key, site.climate_zone or "composite")


def extract_theme_hint_from_text(prompt: str) -> str | None:
    low = (prompt or "").lower()
    keywords = (
        "kerala",
        "sloped",
        "pitched",
        "gable",
        "hip roof",
        "flat roof",
        "pergola",
        "minimalist",
        "modern",
        "contemporary",
        "biophilic",
        "courtyard",
        "classical",
        "neo-classical",
        "mediterranean",
        "terracotta",
        "pastel sage",
        "sage green",
        "warm wood",
        "limestone",
        "cream",
        "charcoal",
    )
    matched = [kw for kw in keywords if kw in low]
    return ", ".join(matched) if matched else None


def assign_cohesive_theme(
    site: SiteSpec,
    preset: str = "stepped_pavilion",
    user_theme_hint: str | None = None,
    min_setback_m: float | None = None,
) -> tuple[ArchitecturalTheme, int]:
    """
    Autonomously select an architect-curated cohesive style adapted to local climate,
    option preset/typology, optional photo/prompt hint, and setback overhang safety.
    Returns (ArchitecturalTheme, roof_overhang_mm).
    """
    climate = resolve_climate_zone(site)
    hint_txt = (user_theme_hint or site.preferred_theme_hint or "").lower().strip()

    if preset in ("compact_core", "open_zero_waste"):
        theme = ArchitecturalTheme(
            theme_id="urban_compact",
            style_name="Urban Compact Contemporary",
            roof_type="flat_parapet",
            exterior_wall_color="#E8ECEF",
            accent_cladding_color="#475569",
            interior_wall_color="#F8FAFC",
            floor_material="terrazzo",
            trim_color="#1E293B",
            light_warmth_kelvin=3500,
            materialx_profile_id="matx_urban_plaster",
            rationale=f"Low-maintenance flat parapet & crisp plaster suited for compact {climate.replace('_', ' ')} lots.",
            source="architect_reasoner",
        )
        raw_overhang_mm = 150
    elif preset in ("courtyard_daylight", "courtyard_atrium"):
        if climate in ("tropical_humid", "tropical_moderate", "temperate", "cold_temperate"):
            theme = ArchitecturalTheme(
                theme_id="biophilic_sloped",
                style_name="Biophilic Pitched & Timber",
                roof_type="tropical_gable" if climate == "tropical_humid" else "pitched_hip",
                exterior_wall_color="#EFE8DC",
                accent_cladding_color="#8B5E3C",
                interior_wall_color="#F6F1E9",
                floor_material="wood",
                trim_color="#2D3748",
                light_warmth_kelvin=2700,
                materialx_profile_id="matx_biophilic_timber",
                rationale=f"Extended shaded eaves, natural timber accents, and pitched rainwater shedding for {climate.replace('_', ' ')} climate.",
                source="architect_reasoner",
            )
            raw_overhang_mm = 700
        else:
            theme = ArchitecturalTheme(
                theme_id="biophilic_pergola",
                style_name="Courtyard Pergola & Stone",
                roof_type="pergola_modern",
                exterior_wall_color="#F2E7D5",
                accent_cladding_color="#B4693E",
                interior_wall_color="#FAF5EC",
                floor_material="marble",
                trim_color="#3B2F2F",
                light_warmth_kelvin=2850,
                materialx_profile_id="matx_limestone_pergola",
                rationale=f"Deep pergola shading & reflective limestone mass to moderate {climate.replace('_', ' ')} solar heat.",
                source="architect_reasoner",
            )
            raw_overhang_mm = 600
    else:
        if climate in ("tropical_humid", "tropical_moderate"):
            theme = ArchitecturalTheme(
                theme_id="tropical_terracotta",
                style_name="Tropical Courtyard / Sloped Roof",
                roof_type="pitched_hip",
                exterior_wall_color="#F3EDE2",
                accent_cladding_color="#9C4D34",
                interior_wall_color="#FAF7F0",
                floor_material="marble",
                trim_color="#3E2B22",
                light_warmth_kelvin=2800,
                materialx_profile_id="matx_tropical_terracotta",
                rationale="Monsoon-resilient hipped roof, breathable lime-toned render, and marble thermal mass.",
                source="architect_reasoner",
            )
            raw_overhang_mm = 750
        elif climate == "cold_temperate":
            theme = ArchitecturalTheme(
                theme_id="alpine_gable",
                style_name="Crisp Gables & Warm Timber",
                roof_type="tropical_gable",
                exterior_wall_color="#EDE9E2",
                accent_cladding_color="#5B4636",
                interior_wall_color="#F7F4EE",
                floor_material="wood",
                trim_color="#1F2937",
                light_warmth_kelvin=2700,
                materialx_profile_id="matx_alpine_timber",
                rationale="Steep snow-shedding gable roof paired with insulated timber floors and warm interior light.",
                source="architect_reasoner",
            )
            raw_overhang_mm = 650
        elif climate in ("hot_dry", "hot_arid"):
            theme = ArchitecturalTheme(
                theme_id="desert_modern",
                style_name="Warm Sandstone Minimalist",
                roof_type="pergola_modern",
                exterior_wall_color="#EFE4D2",
                accent_cladding_color="#B7794B",
                interior_wall_color="#FAF6EF",
                floor_material="marble",
                trim_color="#2D2A26",
                light_warmth_kelvin=3000,
                materialx_profile_id="matx_sandstone_modern",
                rationale="High-albedo sandstone palette & deep pergola trellis reducing cooling load in arid climates.",
                source="architect_reasoner",
            )
            raw_overhang_mm = 500
        else:
            theme = ArchitecturalTheme(
                theme_id="warm_minimalist",
                style_name="Warm Modern Minimalist",
                roof_type="flat_parapet",
                exterior_wall_color="#EFEAE1",
                accent_cladding_color="#9E6B43",
                interior_wall_color="#F7F4EE",
                floor_material="marble",
                trim_color="#27272A",
                light_warmth_kelvin=3000,
                materialx_profile_id="matx_warm_limewash",
                rationale=f"Balanced timber-and-limestone modern facade calibrated for {climate.replace('_', ' ')} comfort.",
                source="architect_reasoner",
            )
            raw_overhang_mm = 300

    if hint_txt:
        updated = theme.model_copy()
        updated.source = "prompt_override"
        if any(k in hint_txt for k in ("kerala", "gable", "sloped")):
            updated.roof_type = "tropical_gable"
            updated.accent_cladding_color = "#9C4D34"
            updated.style_name = "Sloped Gable Heritage"
            raw_overhang_mm = max(raw_overhang_mm, 700)
        elif any(k in hint_txt for k in ("pitched", "hip roof")):
            updated.roof_type = "pitched_hip"
            raw_overhang_mm = max(raw_overhang_mm, 650)
        elif "pergola" in hint_txt:
            updated.roof_type = "pergola_modern"
            raw_overhang_mm = max(raw_overhang_mm, 500)
        elif "flat" in hint_txt:
            updated.roof_type = "flat_parapet"
            raw_overhang_mm = 150

        if "sage" in hint_txt:
            updated.exterior_wall_color = "#C9D6C8"
            updated.interior_wall_color = "#EDF2EC"
        elif "terracotta" in hint_txt or "warm clay" in hint_txt:
            updated.exterior_wall_color = "#EAD8C7"
            updated.accent_cladding_color = "#A95035"
        elif "charcoal" in hint_txt or "dark" in hint_txt:
            updated.accent_cladding_color = "#334155"
            updated.trim_color = "#0F172A"
        elif "classical" in hint_txt or "cream" in hint_txt:
            updated.exterior_wall_color = "#F4EBD9"
            updated.accent_cladding_color = "#C2A880"
            updated.floor_material = "marble"
        elif "wood" in hint_txt or "timber" in hint_txt:
            updated.accent_cladding_color = "#8E5B37"
            updated.floor_material = "wood"

        theme = updated

    if min_setback_m is not None:
        max_safe_eave = max(0, round((min_setback_m - 0.15) * 1000))
        if max_safe_eave < 250 and theme.roof_type in ("pitched_hip", "tropical_gable"):
            raw_overhang_mm = min(raw_overhang_mm, max_safe_eave)
            theme.rationale = (
                f"{theme.rationale} (Eave projection clipped to {raw_overhang_mm}mm to respect zero/tight side setbacks.)"
            )
        else:
            raw_overhang_mm = min(raw_overhang_mm, max(150, max_safe_eave))

    return theme, max(0, raw_overhang_mm)


__all__ = [
    "assign_cohesive_theme",
    "extract_theme_hint_from_text",
    "resolve_climate_zone",
]
