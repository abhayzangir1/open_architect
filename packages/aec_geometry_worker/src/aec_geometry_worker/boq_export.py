"""
Pure-Python Enterprise OpenXML (.xlsx) & Hardened CSV BoQ + Engineering Schedule Exporter.
Zero C-extension dependencies: builds a compliant 6-sheet OOXML ZIP archive with:
- Required OOXML baseline fills (`none`, `gray125`) before custom style fills
- Worksheet names <= 31 characters
- Illegal XML 1.0 control character stripping
- Spreadsheet / CSV formula injection neutralization (=, +, -, @, TAB, CR)
- Live Excel formulas (<f>) with precomputed cached values (<v>) 100% reconciled with CostSummary
"""
from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from dataclasses import dataclass, field
from typing import Any
from xml.sax.saxutils import escape

from aec_core.ir.schema import EngineeringPackage, RealizedBIM, SiteSpec
from aec_core.packs_loader import load_cost_rates
from aec_core.solver.engineering_layers import ensure_engineering_package

_ILLEGAL_XML_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FORMULA_TRIGGER_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _clean_xml_text(val: Any) -> str:
    return _ILLEGAL_XML_RE.sub(" ", str(val or ""))


def _neutralize_formula_text(val: Any) -> str:
    txt = _clean_xml_text(val)
    if txt.startswith(_FORMULA_TRIGGER_PREFIXES):
        return "'" + txt
    return txt


def _col_letter(col_idx_1: int) -> str:
    chars: list[str] = []
    n = col_idx_1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


@dataclass
class CostLineItem:
    item_code: str
    category: str
    description: str
    quantity: float
    unit: str
    unit_rate: float
    amount: float
    basis: str


@dataclass
class TwoTierCostSummary:
    currency: str
    symbol: str
    finish_tier: str
    built_up_area_sqm: float
    built_up_area_sqft: float
    rom_low: float
    rom_high: float
    soq_subtotal: float
    overheads_gst_contingency: float
    total_estimated: float
    line_items: list[CostLineItem] = field(default_factory=list)
    exclusions: list[str] = field(default_factory=list)
    legal_disclaimer: str = (
        "PRELIMINARY CONCEPT ESTIMATE ONLY — NOT FOR TENDER OR CONSTRUCTION. "
        "Confirm quantities & rates via licensed QS, geotechnical investigation, and structural engineer GFC drawings."
    )


def _default_site_from_bim(bim: RealizedBIM) -> SiteSpec:
    pts = [p for sp in bim.spaces.values() for p in sp.polygon_mm] or [(0, 0), (12000, 10000)]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return SiteSpec(
        plot_polygon_mm=[
            (min(xs) - 1500, min(ys) - 1500),
            (max(xs) + 1500, min(ys) - 1500),
            (max(xs) + 1500, max(ys) + 1500),
            (min(xs) - 1500, max(ys) + 1500),
        ],
        num_floors=max(1, len(bim.levels)),
    )


def compute_finishes_ffe_schedule(site: SiteSpec, bim: RealizedBIM) -> dict[str, Any]:
    """Compute room-by-room finishes & FF&E quantities aligned with `cost_rates.json`."""
    cur_pack_key = "USD" if site.currency == "USD" else "INR"
    try:
        rates_doc = load_cost_rates()
        pack = rates_doc.get("currency_packs", {}).get(cur_pack_key, {})
        c_idx = float(pack.get("city_indices", {}).get(site.city_index_key, 1.0))
        ft_cfg = pack.get("finish_tiers", {}).get(site.finish_tier, {})
        floor_rate = float(ft_cfg.get("flooring_rate_sqm", 1650 if cur_pack_key == "INR" else 145)) * c_idx
    except FileNotFoundError:
        floor_rate = 1650.0 if cur_pack_key == "INR" else 145.0

    ffe_base = floor_rate * (0.45 if site.finish_tier == "economy" else (0.72 if site.finish_tier == "standard" else 1.15))
    room_rows: list[dict[str, Any]] = []
    tot_qty = 0.0
    tot_amt = 0.0
    for sid, sp in bim.spaces.items():
        if sp.room_type == "ots":
            continue
        ri = bim.room_interiors.get(sid)
        area = max(0.0, float(sp.area_sqm))
        mult = 1.15 if sp.room_type in ("living", "master_bedroom", "kitchen") else 0.85
        r_rate = round(ffe_base * mult, 2)
        amt = round(area * r_rate, 0)
        tot_qty += area
        tot_amt += amt
        room_rows.append(
            {
                "space_id": sid,
                "floor_index": sp.floor_index,
                "room_type": sp.room_type,
                "label": sp.label,
                "floor_finish": ri.floor_finish if ri else bim.theme.floor_material,
                "accent_wall": ri.accent_wall_treatment if ri else "none",
                "ceiling_design": ri.ceiling_design if ri else "flush",
                "area_sqm": round(area, 2),
                "ffe_rate": r_rate,
                "ffe_amount": amt,
            }
        )
    avg_rate = round(tot_amt / max(1.0, tot_qty), 2) if tot_qty > 0 else round(ffe_base, 2)
    return {
        "room_rows": room_rows,
        "ffe_qty": round(tot_qty, 1),
        "ffe_rate": avg_rate,
        "ffe_amt": round(tot_amt, 0),
    }


def compute_two_tier_cost(site: SiteSpec, bim: RealizedBIM) -> TwoTierCostSummary:
    """Compute Two-Tier (ROM Benchmark Band + Preliminary Civil/Finishes/MEP SoQ) CostSummary."""
    cur_pack_key = "USD" if site.currency == "USD" else "INR"
    fx_conv = {"INR": 1.0, "USD": 1.0, "EUR": 0.92, "GBP": 0.79}.get(site.currency, 1.0)
    sym_map = {"INR": "₹", "USD": "$", "EUR": "€", "GBP": "£"}

    try:
        rates_doc = load_cost_rates()
        exclusions = list(rates_doc.get("explicit_exclusions", []))
        pack = rates_doc.get("currency_packs", {}).get(cur_pack_key, {})
    except FileNotFoundError:
        exclusions = ["Geotechnical investigation, municipal fees, and loose appliances excluded."]
        pack = {}

    sym = sym_map.get(site.currency, str(pack.get("symbol", "₹")))
    c_idx = float(pack.get("city_indices", {}).get(site.city_index_key, 1.0)) * fx_conv
    ft_cfg = pack.get("finish_tiers", {}).get(site.finish_tier, {})
    ur = pack.get("unit_rates", {})
    oh_cfg = pack.get("overheads", {})
    soil_cfg = pack.get("soil_multipliers", {}).get(site.soil_type, {})
    soil_adder = float(soil_cfg.get("substructure_adder_pct", 0.0))

    bua_sqm = max(10.0, sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots"))
    bua_sqft = bua_sqm * 10.7639

    rom_min_sqft = float(ft_cfg.get("rom_min_per_sqft", 2150 if cur_pack_key == "INR" else 220)) * c_idx
    rom_max_sqft = float(ft_cfg.get("rom_max_per_sqft", 2850 if cur_pack_key == "INR" else 310)) * c_idx
    rom_low = round(bua_sqft * rom_min_sqft, 0)
    rom_high = round(bua_sqft * rom_max_sqft, 0)

    # Elemental physical quantities from RealizedBIM
    conc_rate = float(ur.get("concrete_rcc_cum", 7200 if cur_pack_key == "INR" else 210)) * c_idx
    rebar_rate = float(ur.get("rebar_steel_kg", 78 if cur_pack_key == "INR" else 2.4)) * c_idx
    form_rate = float(ur.get("formwork_shuttering_sqm", 580 if cur_pack_key == "INR" else 68)) * c_idx
    m230_rate = float(ur.get("masonry_230mm_sqm", 1480 if cur_pack_key == "INR" else 140)) * c_idx
    m115_rate = float(ur.get("masonry_115mm_sqm", 920 if cur_pack_key == "INR" else 95)) * c_idx
    plaster_rate = float(ur.get("plaster_internal_external_sqm", 360 if cur_pack_key == "INR" else 42)) * c_idx
    wp_rate = float(ur.get("waterproofing_bath_terrace_sqm", 780 if cur_pack_key == "INR" else 65)) * c_idx
    floor_rate = float(ft_cfg.get("flooring_rate_sqm", 1650 if cur_pack_key == "INR" else 145)) * c_idx
    paint_rate = float(ft_cfg.get("paint_rate_sqm", 320 if cur_pack_key == "INR" else 42)) * c_idx
    door_rate = float(ft_cfg.get("joinery_door_each", 22000 if cur_pack_key == "INR" else 1100)) * c_idx
    win_rate = float(ft_cfg.get("joinery_window_sqm", 6800 if cur_pack_key == "INR" else 780)) * c_idx
    mep_pct = float(ft_cfg.get("mep_pct", 0.14))

    col_vol = sum(
        (c.width_mm / 1000.0) * (c.depth_mm / 1000.0) * max(2.5, (c.z_max_mm - c.z_min_mm) / 1000.0)
        for c in bim.columns.values()
    )
    slab_vol = bua_sqm * 0.175 + len(bim.cores) * 2.2
    sub_vol = (len(bim.columns) * 1.15 + max(2.0, bua_sqm * 0.04)) * (1.0 + soil_adder)
    tot_conc = round(col_vol + slab_vol + sub_vol, 2)
    tot_rebar = round(tot_conc * 120.0, 1)
    form_sqm = round(bua_sqm * float(ur.get("formwork_ratio_to_bua", 2.35)), 1)

    ext_wall_m2 = 0.0
    int_wall_m2 = 0.0
    for w in bim.walls.values():
        if w.wall_type == "open_bay":
            continue
        va = bim.vertices.get(w.level_id, {}).get(w.v_start)
        vb = bim.vertices.get(w.level_id, {}).get(w.v_end)
        wlen = w.length_mm / 1000.0 if w.length_mm else (math.hypot(vb.x_mm - va.x_mm, vb.y_mm - va.y_mm) / 1000.0 if va and vb else 0.0)
        area_w = wlen * max(2.5, (w.z_max_mm - w.z_min_mm) / 1000.0)
        if w.thickness_mm >= 200:
            ext_wall_m2 += area_w
        else:
            int_wall_m2 += area_w

    door_count = sum(1 for op in bim.openings.values() if "door" in op.opening_type)
    win_sqm = max(1.0, sum((op.width_mm * op.height_mm) / 1_000_000.0 for op in bim.openings.values() if "door" not in op.opening_type))
    ext_wall_net = round(max(10.0, ext_wall_m2 - win_sqm), 1)
    int_wall_net = round(max(5.0, int_wall_m2 - door_count * 1.8), 1)
    plaster_sqm = round((ext_wall_net + int_wall_net) * 1.8 + bua_sqm * 0.85, 1)
    wp_sqm = round(bua_sqm * 0.55, 1)

    ffe_sched = compute_finishes_ffe_schedule(site, bim)

    items: list[CostLineItem] = [
        CostLineItem("STR-01", "Substructure & RCC", "Excavation, PCC, Footings, Columns, Beams & Slabs (M25)", tot_conc, "cum", round(conc_rate, 2), round(tot_conc * conc_rate, 0), "bim_geometry"),
        CostLineItem("STR-02", "Reinforcement", "Fe550D TMT Reinforcement Steel Supply & Fabrication", tot_rebar, "kg", round(rebar_rate, 2), round(tot_rebar * rebar_rate, 0), "bim_geometry"),
        CostLineItem("STR-03", "Formwork", "Centering, Shuttering & Propping for RCC Elements", form_sqm, "sqm", round(form_rate, 2), round(form_sqm * form_rate, 0), "area_ratio"),
        CostLineItem("MAS-01", "Masonry 230mm", "Exterior & Core 230mm AAC/Brickwork (Net Openings)", ext_wall_net, "sqm", round(m230_rate, 2), round(ext_wall_net * m230_rate, 0), "dcel_walls"),
        CostLineItem("MAS-02", "Masonry 115mm", "Internal 115mm Partition Masonry (Net Doors)", int_wall_net, "sqm", round(m115_rate, 2), round(int_wall_net * m115_rate, 0), "dcel_walls"),
        CostLineItem("FIN-01", "Plastering", "Internal & External Cement/Gypsum Plastering", plaster_sqm, "sqm", round(plaster_rate, 2), round(plaster_sqm * plaster_rate, 0), "dcel_walls"),
        CostLineItem("FIN-02", "Flooring", f"Floor Finishes ({bim.theme.floor_material.title()}) & Skirting", round(bua_sqm, 1), "sqm", round(floor_rate, 2), round(bua_sqm * floor_rate, 0), "space_areas"),
        CostLineItem("FIN-03", "Waterproofing", "Terrace, Sunken Bath & Wet-Zone Polymer Waterproofing", wp_sqm, "sqm", round(wp_rate, 2), round(wp_sqm * wp_rate, 0), "wet_zones"),
        CostLineItem("FIN-04", "Painting", "Interior Emulsion & Exterior Weathercoat (Primer + 2 Coats)", plaster_sqm, "sqm", round(paint_rate, 2), round(plaster_sqm * paint_rate, 0), "surface_area"),
        CostLineItem("FAC-01", "Facade Articulation", f"Exterior Cladding, Chajjas & Parapets ({bim.exterior_spec.architectural_style})", round(ext_wall_net * 0.25, 1), "sqm", round(floor_rate * 0.65, 2), round(ext_wall_net * 0.25 * floor_rate * 0.65, 0), "exterior_spec"),
        CostLineItem("JNY-01", "Doors & Frames", "Main Teak, Flush & WPC Waterproof Door Assemblies", max(1, door_count), "nos", round(door_rate, 2), round(max(1, door_count) * door_rate, 0), "joinery_schedule"),
        CostLineItem("JNY-02", "Windows & Glazing", "UPVC / Anodized Aluminum Windows w/ Toughened Glass", round(win_sqm, 1), "sqm", round(win_rate, 2), round(win_sqm * win_rate, 0), "joinery_schedule"),
        CostLineItem("FFE-01", "Interior Styling & FF&E", "Accent Walls, Gypsum Coves, Lighting & Fixed Cabinetry", float(ffe_sched["ffe_qty"]), "sqm", float(ffe_sched["ffe_rate"]), float(ffe_sched["ffe_amt"]), "room_interiors"),
    ]

    civil_sub = sum(li.amount for li in items)
    mep_amt = round(civil_sub * mep_pct, 0)
    items.append(
        CostLineItem("MEP-01", "MEP Services", "IS-2470 Plumbing Stacks/Drainage & IS-732 Electrical Wiring/DBs", 1.0, "lot", mep_amt, mep_amt, "mep_allowance")
    )

    soq_subtotal = round(sum(li.amount for li in items), 0)
    oh_pct = (
        float(oh_cfg.get("wastage_material_pct", 0.05))
        + float(oh_cfg.get("contractor_profit_overhead_pct", 0.15))
        + float(oh_cfg.get("gst_works_contract_pct", 0.12))
        + float(oh_cfg.get("contingency_pct", 0.10))
    )
    overheads = round(soq_subtotal * oh_pct, 0)
    total_est = round(soq_subtotal + overheads, 0)

    return TwoTierCostSummary(
        currency=site.currency,
        symbol=sym,
        finish_tier=site.finish_tier,
        built_up_area_sqm=round(bua_sqm, 2),
        built_up_area_sqft=round(bua_sqft, 1),
        rom_low=rom_low,
        rom_high=rom_high,
        soq_subtotal=soq_subtotal,
        overheads_gst_contingency=overheads,
        total_estimated=total_est,
        line_items=items,
        exclusions=exclusions,
    )


class _CellSpec:
    __slots__ = ("formula", "is_num", "style_id", "value")

    def __init__(self, value: Any, style_id: int = 0, formula: str | None = None):
        self.formula = formula
        self.style_id = style_id
        if (isinstance(value, (int, float)) and not isinstance(value, bool)) or formula is not None:
            self.value = value
            self.is_num = True
        else:
            self.value = _neutralize_formula_text(value)
            self.is_num = False


class _SheetBuilder:
    def __init__(self, title: str, col_widths: list[int]):
        self.title = _clean_xml_text(title)[:31]
        self.col_widths = col_widths
        self.rows: list[list[_CellSpec]] = []

    def add_row(self, cells: list[_CellSpec]) -> int:
        self.rows.append(cells)
        return len(self.rows)


def _render_styles_xml() -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<numFmts count="2">'
        '<numFmt numFmtId="164" formatCode="#,##0"/>'
        '<numFmt numFmtId="165" formatCode="#,##0.00"/>'
        "</numFmts>"
        '<fonts count="3">'
        '<font><sz val="10"/><color rgb="FF0F172A"/><name val="Calibri"/></font>'
        '<font><b/><sz val="10"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF0F172A"/><name val="Calibri"/></font>'
        "</fonts>"
        '<fills count="4">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1E293B"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFF1F5F9"/></patternFill></fill>'
        "</fills>"
        '<borders count="2">'
        "<border><left/><right/><top/><bottom/><diagonal/></border>"
        '<border><left style="thin"><color rgb="FFCBD5E1"/></left>'
        '<right style="thin"><color rgb="FFCBD5E1"/></right>'
        '<top style="thin"><color rgb="FFCBD5E1"/></top>'
        '<bottom style="thin"><color rgb="FFCBD5E1"/></bottom><diagonal/></border>'
        "</borders>"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="6">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        '<xf numFmtId="0" fontId="2" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        '<xf numFmtId="164" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>'
        '<xf numFmtId="164" fontId="2" fillId="3" borderId="1" xfId="0" applyNumberFormat="1" applyFont="1" applyFill="1" applyBorder="1"/>'
        '<xf numFmtId="165" fontId="0" fillId="0" borderId="1" xfId="0" applyNumberFormat="1" applyBorder="1"/>'
        "</cellXfs>"
        "</styleSheet>"
    )


def _render_sheet_xml(sheet: _SheetBuilder, sst: list[str], sst_map: dict[str, int]) -> str:
    def _str_idx(s: str) -> int:
        idx = sst_map.get(s)
        if idx is None:
            idx = len(sst)
            sst.append(s)
            sst_map[s] = idx
        return idx

    cols_xml = "".join(
        f'<col min="{i}" max="{i}" width="{w}" customWidth="1"/>'
        for i, w in enumerate(sheet.col_widths, start=1)
    )
    rows_parts: list[str] = []
    for r_idx, row in enumerate(sheet.rows, start=1):
        cells_parts: list[str] = []
        for c_idx, cell in enumerate(row, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if cell.formula is not None:
                f_clean = _clean_xml_text(cell.formula)
                v_txt = str(cell.value)
                cells_parts.append(f'<c r="{ref}" s="{cell.style_id}"><f>{escape(f_clean)}</f><v>{escape(v_txt)}</v></c>')
            elif cell.is_num:
                cells_parts.append(f'<c r="{ref}" s="{cell.style_id}"><v>{cell.value}</v></c>')
            else:
                idx = _str_idx(str(cell.value))
                cells_parts.append(f'<c r="{ref}" s="{cell.style_id}" t="s"><v>{idx}</v></c>')
        rows_parts.append(f'<row r="{r_idx}">{"".join(cells_parts)}</row>')

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<cols>{cols_xml}</cols>"
        f'<sheetData>{"".join(rows_parts)}</sheetData>'
        "</worksheet>"
    )


def _prepare_summary_and_eng(
    site: SiteSpec | None,
    bim: RealizedBIM,
    project_name: str,
) -> tuple[SiteSpec, EngineeringPackage, TwoTierCostSummary, str]:
    eff_site = site or _default_site_from_bim(bim)
    eng = ensure_engineering_package(eff_site, bim)
    cs = compute_two_tier_cost(eff_site, bim)
    return eff_site, eng, cs, _neutralize_formula_text(project_name or "Custom Residence")


def export_bim_to_xlsx_bytes(
    site: SiteSpec | None,
    bim: RealizedBIM,
    project_name: str = "Custom Residence",
) -> bytes:
    """Compile reconciled 6-sheet OpenXML .xlsx workbook cleanly using pure Python stdlib zipfile."""
    eff_site, eng, cs, safe_proj = _prepare_summary_and_eng(site, bim, project_name)
    ffe_sched = compute_finishes_ffe_schedule(eff_site, bim)

    # Sheet 6: Interior & Exterior Finishes
    fin_sh = _SheetBuilder("Interior & Exterior Finishes", [14, 24, 28, 22, 12, 16, 18])
    fin_sh.add_row([
        _CellSpec("Code / Floor", 1),
        _CellSpec("Space / Component", 1),
        _CellSpec("Material & Accent Wall Spec", 1),
        _CellSpec("Ceiling / Articulation", 1),
        _CellSpec("Qty (m²)", 1),
        _CellSpec(f"Rate ({cs.currency})", 1),
        _CellSpec(f"Amount ({cs.currency})", 1),
    ])
    fin_item_by_code: dict[str, int] = {}

    def _add_fin_summary(code: str, title: str, mat_spec: str, art_spec: str, qty: float, rate: float, amt: float) -> int:
        r_idx = len(fin_sh.rows) + 1
        fin_sh.add_row([
            _CellSpec(code, 2),
            _CellSpec(title, 0),
            _CellSpec(mat_spec, 0),
            _CellSpec(art_spec, 0),
            _CellSpec(qty, 5),
            _CellSpec(rate, 5),
            _CellSpec(amt, 3, formula=f"ROUND(E{r_idx}*F{r_idx},0)"),
        ])
        fin_item_by_code[code] = r_idx
        return r_idx

    by_code = {li.item_code: li for li in cs.line_items}
    ext = bim.exterior_spec
    if "FAC-01" in by_code:
        li = by_code["FAC-01"]
        _add_fin_summary(
            "FAC-01",
            "Exterior Facade Cladding & Chajjas",
            f"{ext.architectural_style.replace('_', ' ').title()} / {ext.cladding_material.replace('_', ' ').title()}",
            f"Wall {ext.wall_render_hex}, Chajja {ext.sunshade_chajja_mm}mm, {ext.parapet_style.replace('_', ' ')}",
            li.quantity,
            li.unit_rate,
            li.amount,
        )
    if "FIN-02" in by_code:
        li = by_code["FIN-02"]
        _add_fin_summary(
            "FIN-02",
            "Combined Floor Finishes & Skirting",
            li.description,
            "Aggregated from per-room floor schedules below",
            li.quantity,
            li.unit_rate,
            li.amount,
        )
    if "FIN-04" in by_code:
        li = by_code["FIN-04"]
        _add_fin_summary(
            "FIN-04",
            "Interior & Exterior Wall Painting",
            f"Primer + 2-Coat Emulsion / Weathercoat ({ext.wall_render_hex})",
            "Wall & Ceiling Plaster Surfaces",
            li.quantity,
            li.unit_rate,
            li.amount,
        )

    ffe_start = len(fin_sh.rows) + 1
    for rm_r in ffe_sched["room_rows"]:
        r_idx = len(fin_sh.rows) + 1
        fin_sh.add_row([
            _CellSpec(f"F{rm_r['floor_index']} • {rm_r['room_type'].replace('_', ' ').title()}", 0),
            _CellSpec(rm_r["label"], 0),
            _CellSpec(f"Floor: {rm_r['floor_finish'].replace('_', ' ')} | Accent: {rm_r['accent_wall'].replace('_', ' ')}", 0),
            _CellSpec(rm_r["ceiling_design"].replace("_", " "), 0),
            _CellSpec(rm_r["area_sqm"], 5),
            _CellSpec(rm_r["ffe_rate"], 5),
            _CellSpec(rm_r["ffe_amount"], 3, formula=f"ROUND(E{r_idx}*F{r_idx},0)"),
        ])
    ffe_end = len(fin_sh.rows)
    ffe_tot_row = fin_sh.add_row([
        _CellSpec("FFE-01", 2),
        _CellSpec("Total Interior Styling & FF&E Package", 2),
        _CellSpec("Accent walls, coves, lighting warmth, rugs & botanicals", 2),
        _CellSpec("", 2),
        _CellSpec(ffe_sched["ffe_qty"], 5, formula=f"ROUND(SUM(E{ffe_start}:E{ffe_end}),1)" if ffe_end >= ffe_start else "0"),
        _CellSpec(ffe_sched["ffe_rate"], 5),
        _CellSpec(ffe_sched["ffe_amt"], 4, formula=f"SUM(G{ffe_start}:G{ffe_end})" if ffe_end >= ffe_start else "0"),
    ])
    fin_item_by_code["FFE-01"] = ffe_tot_row

    # Sheet 2: Civil & Finishes SoQ
    soq_sh = _SheetBuilder("Civil & Finishes SoQ", [12, 22, 48, 12, 10, 14, 18, 22])
    soq_sh.add_row([
        _CellSpec("Item Code", 1),
        _CellSpec("Category", 1),
        _CellSpec("Description", 1),
        _CellSpec("Quantity", 1),
        _CellSpec("Unit", 1),
        _CellSpec(f"Unit Rate ({cs.currency})", 1),
        _CellSpec(f"Amount ({cs.currency})", 1),
        _CellSpec("Estimation Basis", 1),
    ])

    first_item_row = 2
    for li in cs.line_items:
        r_num = len(soq_sh.rows) + 1
        fin_ref = fin_item_by_code.get(li.item_code)
        if fin_ref is not None:
            amt_cell = _CellSpec(li.amount, 3, formula=f"'Interior & Exterior Finishes'!G{fin_ref}")
        else:
            amt_cell = _CellSpec(li.amount, 3, formula=f"ROUND(D{r_num}*F{r_num},0)")
        soq_sh.add_row([
            _CellSpec(li.item_code, 0),
            _CellSpec(li.category, 0),
            _CellSpec(li.description, 0),
            _CellSpec(li.quantity, 5),
            _CellSpec(li.unit, 0),
            _CellSpec(li.unit_rate, 5),
            amt_cell,
            _CellSpec(li.basis.replace("_", " ").title(), 0),
        ])
    last_item_row = len(soq_sh.rows)

    sub_row = soq_sh.add_row([
        _CellSpec("SUBTOTAL", 2),
        _CellSpec("", 2),
        _CellSpec("Preliminary Civil, Finishes & MEP SoQ Subtotal", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec(cs.soq_subtotal, 4, formula=f"SUM(G{first_item_row}:G{last_item_row})"),
        _CellSpec("", 2),
    ])
    oh_ratio = (cs.overheads_gst_contingency / cs.soq_subtotal) if cs.soq_subtotal > 0 else 0.0
    oh_row = soq_sh.add_row([
        _CellSpec("OH-GST", 0),
        _CellSpec("Overheads", 0),
        _CellSpec("Wastage (5%), Contractor OH&P (15%), GST & Contingency", 0),
        _CellSpec("", 0),
        _CellSpec("", 0),
        _CellSpec("", 0),
        _CellSpec(cs.overheads_gst_contingency, 3, formula=f"ROUND(G{sub_row}*{oh_ratio:.12f},0)"),
        _CellSpec("Percentage Allowance", 0),
    ])
    tot_row = soq_sh.add_row([
        _CellSpec("TOTAL", 2),
        _CellSpec("", 2),
        _CellSpec(f"Grand Total Estimated Construction Budget ({cs.currency})", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec(cs.total_estimated, 4, formula=f"G{sub_row}+G{oh_row}"),
        _CellSpec(cs.finish_tier.upper(), 2),
    ])

    # Sheet 3: Door & Window Schedule
    jny_sh = _SheetBuilder("Door & Window Schedule", [10, 16, 16, 12, 12, 10, 10, 14, 46, 28])
    jny_sh.add_row([
        _CellSpec("Tag", 1),
        _CellSpec("Opening Type", 1),
        _CellSpec("Block ID", 1),
        _CellSpec("Width (mm)", 1),
        _CellSpec("Height (mm)", 1),
        _CellSpec("Sill (mm)", 1),
        _CellSpec("Total Qty", 1),
        _CellSpec("Total Area (m²)", 1),
        _CellSpec("Material & Hardware Specification", 1),
        _CellSpec("Rooms Served", 1),
    ])
    j_first = 2
    tot_jny_qty = 0
    tot_jny_area = 0.0
    for row in eng.joinery_schedule:
        tot_jny_qty += row.total_count
        tot_jny_area += row.total_area_sqm
        jny_sh.add_row([
            _CellSpec(row.tag, 2),
            _CellSpec(row.opening_type.replace("_", " ").title(), 0),
            _CellSpec(row.block_id, 0),
            _CellSpec(row.width_mm, 3),
            _CellSpec(row.height_mm, 3),
            _CellSpec(row.sill_mm, 3),
            _CellSpec(row.total_count, 3),
            _CellSpec(row.total_area_sqm, 5),
            _CellSpec(row.material_spec, 0),
            _CellSpec(", ".join(row.rooms), 0),
        ])
    j_last = max(j_first, len(jny_sh.rows))
    jny_sh.add_row([
        _CellSpec("TOTAL", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec("", 2),
        _CellSpec(tot_jny_qty, 4, formula=f"SUM(G{j_first}:G{j_last})" if eng.joinery_schedule else "0"),
        _CellSpec(round(tot_jny_area, 2), 4, formula=f"ROUND(SUM(H{j_first}:H{j_last}),2)" if eng.joinery_schedule else "0"),
        _CellSpec("Reconciled with Floor DCEL Openings", 2),
        _CellSpec("", 2),
    ])

    # Sheet 4: Structural & MEP Summary
    mep_sh = _SheetBuilder("Structural & MEP", [28, 18, 48])
    mep_sh.add_row([_CellSpec("Discipline / Component", 1), _CellSpec("Count / Metric", 1), _CellSpec("Engineering Detail & Code Basis", 1)])
    es = eng.electrical_summary
    mep_rows = [
        ("Structural Grid Axes (S-GRID)", len(eng.structural_grids), f"{len([g for g in eng.structural_grids if g.axis == 'X'])} X-axes × {len([g for g in eng.structural_grids if g.axis == 'Y'])} Y-axes"),
        ("RCC Columns", len(bim.columns), "Aligned frame columns >= 300×300mm"),
        ("Structural Beams (S-BEAM)", len(eng.beams), f"{len([b for b in eng.beams if b.is_transfer])} long-span / stilt transfer beams (>4.8m @ 230×600mm)"),
        ("Foundation Pads (S-FOOTING)", len(eng.footings), eng.soil_advisory),
        ("Distribution Boards (DB)", es.db_count, "1 main MCB/RCCB distribution board per floor"),
        ("Latch-Side Switchboards (SB)", es.total_switchboards, "150-300mm past door latch jamb inside each room"),
        ("Ceiling Light & Fan Points", es.total_light_points + es.total_fan_points, f"{es.total_light_points} lights + {es.total_fan_points} ceiling fans (IS-732 bounded <= 10 pts/circuit)"),
        ("Power Sockets (6A / 16A / 20A AC)", es.total_socket_6a + es.total_socket_16a + es.total_ac_20a, f"{es.total_socket_6a}× 6A, {es.total_socket_16a}× 16A, {es.total_ac_20a}× dedicated 20A AC radials"),
        ("Electrical Circuits", es.total_circuits, "IS-732 partitioned lighting & dedicated heavy-load radials"),
        ("Plumbing Vertical Stacks & Site", len([n for n in eng.plumbing_nodes if n.kind == "soil_stack"]), f"IS-2470 drainage: {len(eng.sunken_transfer_rooms)} wet room(s) needing 250mm sunken slab 1:50 transfer"),
    ]
    for k_lbl, val, detail in mep_rows:
        mep_sh.add_row([_CellSpec(k_lbl, 0), _CellSpec(val, 3), _CellSpec(detail, 0)])

    # Sheet 5: Exclusions & Disclaimer
    exc_sh = _SheetBuilder("Exclusions", [8, 86])
    exc_sh.add_row([_CellSpec("#", 1), _CellSpec("Scope Exclusion / Mandatory Engineering Disclaimer", 1)])
    exc_sh.add_row([_CellSpec("LEGAL", 2), _CellSpec(cs.legal_disclaimer, 2)])
    for i, ex in enumerate(cs.exclusions, start=1):
        exc_sh.add_row([_CellSpec(i, 3), _CellSpec(ex, 0)])

    # Sheet 1: Executive Summary
    sum_sh = _SheetBuilder("Summary", [32, 26, 44])
    sum_sh.add_row([_CellSpec("Metric", 1), _CellSpec("Value", 1), _CellSpec("Notes", 1)])
    sum_sh.add_row([_CellSpec("Project Name", 0), _CellSpec(safe_proj, 0), _CellSpec(f"Branch {bim.branch_id.upper()} (Rev {bim.revision_id})", 0)])
    sum_sh.add_row([_CellSpec("Authority / DCR Pack", 0), _CellSpec(eff_site.dcr_pack_id, 0), _CellSpec(f"Vastu: {eff_site.vastu_mode.upper()} | Archetype: {bim.archetype}", 0)])
    sum_sh.add_row([_CellSpec("Built-Up Area (sq.m / sq.ft)", 0), _CellSpec(cs.built_up_area_sqm, 5), _CellSpec(f"{cs.built_up_area_sqft:.1f} sq.ft total across {len(bim.levels)} level(s)", 0)])
    sum_sh.add_row([_CellSpec("Architectural Theme", 0), _CellSpec(bim.theme.style_name, 0), _CellSpec(f"Roof: {bim.theme.roof_type} | Floor: {bim.theme.floor_material}", 0)])
    sum_sh.add_row([_CellSpec(f"Tier 1 ROM Low ({cs.currency})", 0), _CellSpec(cs.rom_low, 3), _CellSpec("Regional unit-area benchmark band", 0)])
    sum_sh.add_row([_CellSpec(f"Tier 1 ROM High ({cs.currency})", 0), _CellSpec(cs.rom_high, 3), _CellSpec("Upper contingency benchmark", 0)])
    sum_sh.add_row([
        _CellSpec(f"Tier 2 SoQ Subtotal ({cs.currency})", 0),
        _CellSpec(cs.soq_subtotal, 3, formula=f"'Civil & Finishes SoQ'!G{sub_row}"),
        _CellSpec("Linked directly to Civil & Finishes SoQ sheet", 0),
    ])
    sum_sh.add_row([
        _CellSpec(f"Grand Total Estimated ({cs.currency})", 2),
        _CellSpec(cs.total_estimated, 4, formula=f"'Civil & Finishes SoQ'!G{tot_row}"),
        _CellSpec("Includes overheads, GST, wastage & contingency", 2),
    ])
    sum_sh.add_row([
        _CellSpec("Total Openings (Doors & Windows)", 0),
        _CellSpec(tot_jny_qty, 3, formula=f"'Door & Window Schedule'!G{j_last + 1}" if eng.joinery_schedule else "0"),
        _CellSpec("Linked directly to Door & Window Schedule", 0),
    ])

    sheets = [sum_sh, soq_sh, jny_sh, mep_sh, exc_sh, fin_sh]
    sst: list[str] = []
    sst_map: dict[str, int] = {}
    sheet_xmls = [_render_sheet_xml(sh, sst, sst_map) for sh in sheets]

    sst_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" count="{len(sst)}" uniqueCount="{len(sst)}">'
        + "".join(f"<si><t>{escape(s)}</t></si>" for s in sst)
        + "</sst>"
    )

    wb_sheets = "".join(
        f'<sheet name="{escape(sh.title)}" sheetId="{i}" r:id="rId{i}"/>'
        for i, sh in enumerate(sheets, start=1)
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheets}</sheets>"
        "</workbook>"
    )

    wb_rels = "".join(
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    wb_rels += (
        f'<Relationship Id="rId{len(sheets) + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        f'<Relationship Id="rId{len(sheets) + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/sharedStrings" Target="sharedStrings.xml"/>'
    )
    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{wb_rels}</Relationships>"
    )

    ct_overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(sheets) + 1)
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        '<Override PartName="/xl/sharedStrings.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sharedStrings+xml"/>'
        f"{ct_overrides}</Types>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels_xml.encode("utf-8"))
        zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml.encode("utf-8"))
        zf.writestr("xl/styles.xml", _render_styles_xml().encode("utf-8"))
        zf.writestr("xl/sharedStrings.xml", sst_xml.encode("utf-8"))
        for i, xml_str in enumerate(sheet_xmls, start=1):
            zf.writestr(f"xl/worksheets/sheet{i}.xml", xml_str.encode("utf-8"))
    return out.getvalue()


def export_bim_to_csv_bytes(
    site: SiteSpec | None,
    bim: RealizedBIM,
    project_name: str = "Custom Residence",
) -> bytes:
    """Export formula-injection-hardened Civil SoQ & Joinery Schedule CSV."""
    _eff_site, eng, cs, safe_proj = _prepare_summary_and_eng(site, bim, project_name)
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([_neutralize_formula_text("Project"), safe_proj])
    writer.writerow([_neutralize_formula_text("Legal Notice"), _neutralize_formula_text(cs.legal_disclaimer)])
    writer.writerow([])
    writer.writerow(["Item Code", "Category", "Description", "Quantity", "Unit", f"Rate ({cs.currency})", f"Amount ({cs.currency})", "Basis"])
    for li in cs.line_items:
        writer.writerow([
            _neutralize_formula_text(li.item_code),
            _neutralize_formula_text(li.category),
            _neutralize_formula_text(li.description),
            f"{li.quantity:.2f}",
            _neutralize_formula_text(li.unit),
            f"{li.unit_rate:.2f}",
            f"{li.amount:.0f}",
            _neutralize_formula_text(li.basis),
        ])
    writer.writerow(["SUBTOTAL", "", "Preliminary SoQ Subtotal", "", "", "", f"{cs.soq_subtotal:.0f}", ""])
    writer.writerow(["OH-GST", "Overheads", "Wastage, Contractor Profit, GST & Contingency", "", "", "", f"{cs.overheads_gst_contingency:.0f}", ""])
    writer.writerow(["TOTAL", "", "Total Estimated Construction Cost", "", "", "", f"{cs.total_estimated:.0f}", cs.finish_tier])
    writer.writerow([])
    writer.writerow(["Tag", "Type", "Block ID", "Width mm", "Height mm", "Sill mm", "Total Qty", "Total Area sqm", "Specification", "Rooms"])
    for r in eng.joinery_schedule:
        writer.writerow([
            _neutralize_formula_text(r.tag),
            _neutralize_formula_text(r.opening_type),
            _neutralize_formula_text(r.block_id),
            r.width_mm,
            r.height_mm,
            r.sill_mm,
            r.total_count,
            f"{r.total_area_sqm:.2f}",
            _neutralize_formula_text(r.material_spec),
            _neutralize_formula_text(", ".join(r.rooms)),
        ])
    return buf.getvalue().encode("utf-8-sig")


__all__ = [
    "CostLineItem",
    "TwoTierCostSummary",
    "compute_finishes_ffe_schedule",
    "compute_two_tier_cost",
    "export_bim_to_csv_bytes",
    "export_bim_to_xlsx_bytes",
]
