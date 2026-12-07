"""Tier-1/Tier-2 Parametric ROM + Quantity Take-Off BOQ & Embodied Carbon (A1-A3 ICE v3) Estimator (<15ms)."""
from __future__ import annotations

import time
from typing import Any

from aec_core.ir.schema import RealizedBIM, SiteSpec, ToolRecoveryError
from aec_core.packs_loader import load_cost_rates
from shapely.geometry import Polygon

from aec_verifiers.common import VerifierReport, make_recovery_error

_CITY_ALIASES: dict[str, str] = {
    "delhi": "delhi_ncr",
    "san_francisco": "us_high_cost",
    "new_york": "us_high_cost",
}

_SOIL_ALIASES: dict[str, str] = {
    "clay_soft": "black_cotton",
    "clay": "black_cotton",
    "sandy": "normal",
}

_SOIL_FOUNDATION_MULT: dict[str, float] = {
    "rocky": 0.88,
    "normal": 1.00,
    "unknown": 1.08,
    "clay_soft": 1.28,
    "black_cotton": 1.45,
}


def estimate_boq_and_carbon(
    bim: RealizedBIM,
    *,
    site: SiteSpec | None = None,
    currency: str | None = None,
    rate_per_sqm: float = 28500.0,
) -> VerifierReport:
    """Compute 2-tier ROM + deterministic Quantity Take-Off BOQ from packs/rates/cost_rates.json & ICE v3 carbon."""
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    rates = load_cost_rates()
    cur = (currency or (site.currency if site else "INR")).upper()
    city_key_raw = (site.city_index_key if site else "bengaluru").lower()
    finish_tier = (site.finish_tier if site else "standard").lower()
    soil_raw = (site.soil_type if site else "normal").lower()

    cpacks = rates["currency_packs"]
    if cur in cpacks:
        pack = cpacks[cur]
        fx_scale = 1.0
        symbol = str(pack["symbol"])
    else:
        pack = cpacks["USD"]
        fx_scale = 0.92 if cur == "EUR" else (0.79 if cur == "GBP" else 1.0)
        symbol = "€" if cur == "EUR" else ("£" if cur == "GBP" else "$")

    # Preserve caller rate_per_sqm calibration factor relative to 28500 INR baseline
    caller_scale = float(rate_per_sqm) / 28500.0
    city_key = _CITY_ALIASES.get(city_key_raw, city_key_raw)
    city_indices = pack.get("city_indices", {})
    if city_key in city_indices:
        city_mult = float(city_indices[city_key])
    elif city_key == "london":
        city_mult = 1.32
    else:
        # Cross-currency fallback if e.g. US site requests INR or vice versa
        other_pack = cpacks["USD"] if pack is cpacks.get("INR") else cpacks["INR"]
        city_mult = float(other_pack.get("city_indices", {}).get(city_key, 1.0))

    tier_cfg = pack["finish_tiers"].get(finish_tier, pack["finish_tiers"]["standard"])
    unit_rates = pack["unit_rates"]
    overheads = pack["overheads"]

    soil_pack_key = _SOIL_ALIASES.get(soil_raw, soil_raw)
    soil_info = pack["soil_multipliers"].get(soil_pack_key, pack["soil_multipliers"]["normal"])
    soil_adder = float(soil_info["substructure_adder_pct"])
    soil_mult = _SOIL_FOUNDATION_MULT.get(soil_raw, 1.0)

    floor_sqm = sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots")
    void_sqm = sum(
        Polygon(v.polygon_mm).area / 1_000_000.0
        for v in bim.slab_voids.values()
        if len(v.polygon_mm) >= 3
    )
    net_slab_sqm = max(0.0, floor_sqm - void_sqm)
    bua_sqft = net_slab_sqm * 10.7639

    # Tier-1 Parametric ROM range
    theme_roof_mult = {
        "flat_parapet": 1.0,
        "pergola_modern": 1.03,
        "pitched_hip": 1.06,
        "tropical_gable": 1.055,
    }.get(bim.theme.roof_type, 1.0)
    theme_floor_mult = {
        "terrazzo": 0.94,
        "tile": 1.0,
        "wood": 1.12,
        "marble": 1.18,
    }.get(bim.theme.floor_material, 1.0)
    rom_factor = (1.0 + 0.55 * (theme_roof_mult - 1.0) + 0.16 * (theme_floor_mult - 1.0)) * fx_scale * caller_scale
    rom_low = round(bua_sqft * float(tier_cfg["rom_min_per_sqft"]) * city_mult * (1.0 + soil_adder) * rom_factor, 2)
    rom_high = round(bua_sqft * float(tier_cfg["rom_max_per_sqft"]) * city_mult * (1.0 + soil_adder) * rom_factor, 2)

    # Opening cutouts & joinery counts
    door_area_m2 = 0.0
    win_area_m2 = 0.0
    door_count = 0
    win_count = 0
    joinery_counts: dict[str, int] = {}
    for op in bim.openings.values():
        a_m2 = (op.width_mm * op.height_mm) / 1_000_000.0
        tag = op.schedule_tag or op.opening_type
        joinery_counts[tag] = joinery_counts.get(tag, 0) + 1
        if "door" in op.opening_type:
            door_area_m2 += a_m2
            door_count += 1
        else:
            win_area_m2 += a_m2
            win_count += 1

    ext_wall_m2 = 0.0
    int_wall_m2 = 0.0
    for w in bim.walls.values():
        if w.wall_type == "open_bay":
            continue
        area_w = (w.length_mm / 1000.0) * max(2.4, (w.z_max_mm - w.z_min_mm) / 1000.0)
        if w.thickness_mm >= 200 or w.left_space_id is None or w.right_space_id is None:
            ext_wall_m2 += area_w
        else:
            int_wall_m2 += area_w
    gross_wall_m2 = ext_wall_m2 + int_wall_m2
    ext_share = ext_wall_m2 / max(1e-6, gross_wall_m2) if gross_wall_m2 > 0 else 0.5
    net_wall_m2 = max(0.0, gross_wall_m2 - door_area_m2 - win_area_m2)
    net_ext_m2 = net_wall_m2 * ext_share
    net_int_m2 = net_wall_m2 * (1.0 - ext_share)

    # Columns, Beams & Footings concrete volumes
    col_concrete_m3 = sum(
        (c.width_mm / 1000.0) * (c.depth_mm / 1000.0) * max(2.5, (c.z_max_mm - c.z_min_mm) / 1000.0)
        for c in bim.columns.values()
    )
    eng = bim.engineering_package
    if eng and eng.footings:
        footing_concrete_m3 = sum(
            (f.width_mm / 1000.0) * (f.depth_mm / 1000.0) * (f.thickness_mm / 1000.0)
            for f in eng.footings
        ) * soil_mult
    else:
        footing_concrete_m3 = (len(bim.columns) * 1.15 + max(2.0, net_slab_sqm * 0.035)) * soil_mult

    beam_concrete_m3 = (
        sum(
            (b.width_mm / 1000.0) * (b.depth_mm / 1000.0) * (b.span_mm / 1000.0)
            for b in eng.beams
        )
        if (eng and eng.beams)
        else net_slab_sqm * 0.035
    )

    slab_t_m = (
        sum(lv.slab_thickness_mm for lv in bim.levels.values()) / max(1, len(bim.levels))
    ) / 1000.0 if bim.levels else 0.150
    slab_concrete_m3 = net_slab_sqm * slab_t_m + len(bim.cores) * 2.4
    slab_beam_concrete_m3 = slab_concrete_m3 + beam_concrete_m3
    concrete_m3 = col_concrete_m3 + footing_concrete_m3 + slab_beam_concrete_m3
    rebar_kg = concrete_m3 * 125.0 + len(bim.columns) * 55.0
    formwork_sqm = net_slab_sqm * float(unit_rates.get("formwork_ratio_to_bua", 2.2))
    masonry_m3 = net_wall_m2 * 0.18

    roof_m2 = sum(
        Polygon(r.footprint_mm).area / 1_000_000.0
        for r in bim.roofs.values()
        if len(r.footprint_mm) >= 3
    )
    if roof_m2 <= 0 and bim.roof_assembly and len(bim.roof_assembly.footprint_polygon_mm) >= 3:
        roof_m2 = Polygon(bim.roof_assembly.footprint_polygon_mm).area / 1_000_000.0
    balcony_ext_m2 = sum(
        (ef.width_mm * ef.depth_mm) / 1_000_000.0
        for ef in bim.exterior_features.values()
    )

    mult = city_mult * fx_scale * caller_scale
    fin_mult = {"economy": 0.78, "standard": 1.00, "luxury": 1.52}.get(finish_tier, 1.0)

    r_conc = float(unit_rates["concrete_rcc_cum"]) * mult
    r_steel = float(unit_rates["rebar_steel_kg"]) * mult
    r_fw = float(unit_rates["formwork_shuttering_sqm"]) * mult
    r_mas_ext = float(unit_rates["masonry_230mm_sqm"]) * mult
    r_mas_int = float(unit_rates["masonry_115mm_sqm"]) * mult
    r_plaster = float(unit_rates["plaster_internal_external_sqm"]) * mult
    r_wp = float(unit_rates["waterproofing_bath_terrace_sqm"]) * mult
    r_floor = float(tier_cfg["flooring_rate_sqm"]) * theme_floor_mult * mult
    r_paint = float(tier_cfg["paint_rate_sqm"]) * mult
    r_door = float(tier_cfg["joinery_door_each"]) * mult
    r_win = float(tier_cfg["joinery_window_sqm"]) * mult

    plaster_sqm = net_wall_m2 * 2.0 + net_slab_sqm * 0.85
    mep_pts = len(bim.lighting) + len(bim.mep_runs)
    if eng:
        mep_pts += len(eng.plumbing_nodes) + len(eng.electrical_nodes) // 3

    line_items: list[dict[str, Any]] = [
        {"code": "SUB-00", "item": "Excavation & Footings", "qty": round(footing_concrete_m3, 2), "unit": "m3", "amount": round(footing_concrete_m3 * r_conc, 2)},
        {"code": "STR-01", "item": "RCC Frame (Columns, Beams & Slabs)", "qty": round(col_concrete_m3 + slab_beam_concrete_m3, 2), "unit": "m3", "amount": round((col_concrete_m3 + slab_beam_concrete_m3) * r_conc * 1.06, 2)},
        {"code": "STR-02", "item": "Fe550D TMT Reinforcement Steel", "qty": round(rebar_kg, 1), "unit": "kg", "amount": round(rebar_kg * r_steel, 2)},
        {"code": "STR-03", "item": "Formwork & Centering", "qty": round(formwork_sqm, 1), "unit": "m2", "amount": round(formwork_sqm * r_fw * 0.45, 2)},
        {"code": "MAS-01", "item": "230mm Exterior / Structural Masonry (Net Openings)", "qty": round(net_ext_m2, 2), "unit": "m2", "amount": round(net_ext_m2 * r_mas_ext, 2)},
        {"code": "MAS-02", "item": "115mm Interior Partition Masonry (Net Openings)", "qty": round(net_int_m2, 2), "unit": "m2", "amount": round(net_int_m2 * r_mas_int, 2)},
        {"code": "JNY-01", "item": "Timber/Fire Doors & Frames", "qty": door_count, "unit": "nos", "amount": round(door_count * r_door, 2)},
        {"code": "JNY-02", "item": "uPVC/Alu Double Glazed Windows & Ventilators", "qty": round(win_area_m2, 2), "unit": "m2", "amount": round(win_area_m2 * r_win, 2)},
        {"code": "ROOF-01", "item": "Roofing & Thermal Waterproofing", "qty": round(roof_m2, 2), "unit": "m2", "amount": round(roof_m2 * r_wp * 2.4 * theme_roof_mult, 2)},
        {"code": "FIN-01", "item": "Flooring, Plaster & Interior Paints", "qty": round(net_slab_sqm, 2), "unit": "m2", "amount": round(net_slab_sqm * r_floor + plaster_sqm * (r_plaster * 0.5 + r_paint * 0.65), 2)},
        {"code": "MEP-01", "item": "MEP (Plumbing Stacks, DBs, HVAC & Lights)", "qty": mep_pts, "unit": "pts", "amount": round(mep_pts * r_floor * 1.15, 2)},
        {"code": "EXT-01", "item": "Exterior Facades, Stair & Site Works", "qty": round(balcony_ext_m2 + len(bim.cores) * 4.0 + len(bim.landscape_features), 2), "unit": "m2", "amount": round((balcony_ext_m2 * r_mas_ext * 2.4 + len(bim.cores) * r_door * 6.0 + len(bim.landscape_features) * r_floor * 3.0) * fin_mult, 2)},
        {"code": "FFE-01", "item": "Modular Kitchen, Wardrobes & Furniture", "qty": len(bim.furniture), "unit": "pcs", "amount": round(sum((f.width_mm * f.depth_mm / 1_000_000.0) * r_floor * 8.5 for f in bim.furniture.values()), 2)},
    ]

    if soil_adder > 0:
        civil_sub = sum(float(li["amount"]) for li in line_items[:6])
        line_items.append(
            {
                "code": "SUB-01",
                "item": f"Substructure Risk Adder ({soil_info['label']})",
                "qty": 1,
                "unit": "LS",
                "amount": round(civil_sub * soil_adder, 2),
            }
        )

    soq_subtotal = round(sum(float(li["amount"]) for li in line_items), 2)
    overhead_pct = (
        float(overheads["wastage_material_pct"])
        + float(overheads["contractor_profit_overhead_pct"])
        + float(overheads["gst_works_contract_pct"])
        + float(overheads["contingency_pct"])
    )
    overheads_amt = round(soq_subtotal * overhead_pct, 2)
    total_cost = round(soq_subtotal + overheads_amt, 2)

    # Embodied carbon A1-A3 (ICE v3)
    embodied_tco2e = (
        concrete_m3 * 320.0
        + rebar_kg * 1.99
        + masonry_m3 * 210.0
        + win_area_m2 * 28.0
        + len(bim.furniture) * 35.0
    ) / 1000.0

    if site and site.target_budget is not None and total_cost > site.target_budget:
        errors.append(
            make_recovery_error(
                "BUDGET_EXCEEDED",
                blocking=True,
                measured_value=total_cost,
                required_value=site.target_budget,
                recovery_hint=f"Estimated cost {symbol}{total_cost:,.0f} exceeds target budget {symbol}{site.target_budget:,.0f}; adjust finish tier or floor area.",
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="boq_carbon_tier1",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        metrics={
            "currency": cur,
            "symbol": symbol,
            "city_index_key": city_key_raw,
            "finish_tier": finish_tier,
            "soil_type": soil_raw,
            "built_up_sqm": round(floor_sqm, 2),
            "net_slab_sqm": round(net_slab_sqm, 2),
            "wall_area_m2": round(net_wall_m2, 2),
            "concrete_m3": round(concrete_m3, 2),
            "rebar_kg": round(rebar_kg, 1),
            "door_count": door_count,
            "window_count": win_count,
            "joinery_counts": joinery_counts,
            "column_count": len(bim.columns),
            "furniture_count": len(bim.furniture),
            "rom_low": rom_low,
            "rom_high": rom_high,
            "soq_subtotal": soq_subtotal,
            "overheads_gst_contingency": overheads_amt,
            "estimated_cost": total_cost,
            "embodied_carbon_tco2e": round(embodied_tco2e, 2),
            "carbon_intensity_kg_per_sqm": round((embodied_tco2e * 1000.0) / max(1.0, floor_sqm), 1),
            "line_items": line_items,
            "exclusions": list(rates.get("explicit_exclusions", [])),
        },
        errors=errors,
    )
