"""Unified Building Code Pack, Vastu Rules, Cost Rates & Frozen Path Resolvers."""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel

from aec_core.ir.schema import SiteSpec


def _find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "packs").is_dir():
            return parent
    # Fallback to standard workspace depth: packages/aec_core/src/aec_core/packs_loader.py -> parents[4]
    return here.parents[min(4, len(here.parents) - 1)]


def resolve_packs_dir() -> Path:
    """Resolve packs/ directory across env override, PyInstaller --onedir/_MEIPASS, and repo root."""
    env_dir = os.environ.get("AEC_PACKS_DIR") or os.environ.get("AUTOMATE_ARCHITECT_PACKS_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.exists():
            return p

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cand = Path(meipass) / "packs"
            if cand.exists():
                return cand
        exe_dir = Path(sys.executable).resolve().parent
        for cand in (exe_dir / "packs", exe_dir / "_internal" / "packs"):
            if cand.exists():
                return cand

    return _find_repo_root() / "packs"


def resolve_web_dist_dir() -> Path:
    """Resolve apps/studio_web/dist across env override, PyInstaller --onedir/_MEIPASS, and repo root."""
    env_dir = os.environ.get("AEC_WEB_DIST")
    if env_dir:
        return Path(env_dir)

    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            mp = Path(meipass)
            for cand in (mp / "apps" / "studio_web" / "dist", mp / "studio_web" / "dist", mp / "web_dist"):
                if cand.exists():
                    return cand
        exe_dir = Path(sys.executable).resolve().parent
        for cand in (
            exe_dir / "studio_web" / "dist",
            exe_dir / "apps" / "studio_web" / "dist",
            exe_dir / "web_dist",
            exe_dir / "_internal" / "studio_web" / "dist",
        ):
            if cand.exists():
                return cand

    return _find_repo_root() / "apps" / "studio_web" / "dist"


class SetbackTable(BaseModel):
    front: float
    rear: float
    left: float
    right: float
    secondary_road: float = 1.5


class PlotTier(BaseModel):
    max_plot_area_sqm: float
    max_ground_coverage_pct: float
    base_far: float
    setbacks_m: SetbackTable


class RoadWidthCap(BaseModel):
    max_road_width_m: float
    max_far: float


class RoomMinimum(BaseModel):
    min_area_sqm: float
    min_width_m: float
    requires_exterior_light: bool = False


class NBCRules(BaseModel):
    habitable_min_ceiling_m: float = 2.75
    bath_min_ceiling_m: float = 2.4
    min_openable_window_ratio_pct: float = 10.0
    ots_shaft_min_area_sqm: float = 1.2
    ots_shaft_min_side_m: float = 0.9
    stair_min_flight_width_m: float = 1.0
    stair_max_riser_mm: int = 190
    stair_min_tread_mm: int = 250
    stair_min_headroom_m: float = 2.1
    min_rcc_column_mm: int = 300
    toilet_slab_drop_mm: int = 250


class DCRPack(BaseModel):
    pack_id: str
    name: str
    country: str
    jurisdiction: str
    effective_date: str
    schema_version: str
    default_unit_system: str
    max_height_m: float
    max_floors_label: str
    vastu_supported: bool = True
    advisory_note: str
    plot_tiers: list[PlotTier]
    road_width_far_caps: list[RoadWidthCap]
    room_minimums: dict[str, RoomMinimum]
    nbc_rules: NBCRules


class VastuPack(BaseModel):
    schema_version: str
    effective_date: str
    scope_guard: dict[str, Any]
    room_zone_weights: dict[str, dict[str, int]]
    entrance_32_padas: dict[str, list[str]]
    utilities_and_is2470: dict[str, float | str]


class ResolvedRegulationParams(BaseModel):
    pack_id: str
    pack_name: str
    jurisdiction: str
    advisory_note: str
    plot_area_sqm: float
    max_ground_coverage_pct: float
    max_far: float
    max_height_m: float
    front_setback_m: float
    rear_setback_m: float
    left_setback_m: float
    right_setback_m: float
    secondary_road_setback_m: float = 1.5
    room_minimums: dict[str, RoomMinimum]
    nbc_rules: NBCRules


JSON_PACK_ALIASES: dict[str, str] = {
    "in_bbmp_res": "in_bbmp_res",
    "bbmp_bangalore": "in_bbmp_res",
    "bbmp_bangalore_2020": "in_bbmp_res",
    "in_delhi_ubbl_res": "in_delhi_ubbl_res",
    "ubbl_delhi": "in_delhi_ubbl_res",
    "ubbl_delhi_2016": "in_delhi_ubbl_res",
    "us_irc_res": "us_irc_res",
    "irc_2024": "us_irc_res",
    "custom_bylaw": "custom_bylaw",
}

YAML_PACK_ALIASES: dict[str, str] = {
    "nbc_india_2016": "nbc_india_2016.yaml",
    "bbmp_bangalore": "bbmp_bangalore.yaml",
    "bbmp_bangalore_2020": "bbmp_bangalore.yaml",
    "in_bbmp_res": "bbmp_bangalore.yaml",
    "ubbl_delhi": "ubbl_delhi.yaml",
    "ubbl_delhi_2016": "ubbl_delhi.yaml",
    "in_delhi_ubbl_res": "ubbl_delhi.yaml",
    "irc_2024": "irc_2024.yaml",
    "us_irc_res": "irc_2024.yaml",
    "ibc_2024": "ibc_2024.yaml",
    "us_ibc_comm": "ibc_2024.yaml",
    "custom_bylaw": "nbc_india_2016.yaml",
}


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _yaml_dict_to_dcr_pack(pack_id: str, raw: dict[str, Any]) -> DCRPack:
    sb = raw.get("setbacks_mm", {})
    front_m = float(sb.get("front_min", 3000)) / 1000.0
    rear_m = float(sb.get("rear_min", 2000)) / 1000.0
    side_m = float(sb.get("side_min", 1500)) / 1000.0
    max_cov = float(sb.get("max_ground_coverage", 0.65)) * 100.0
    max_far = float(sb.get("max_far_residential", 2.25))

    hab = raw.get("habitable_room", {})
    kit = raw.get("kitchen", {})
    bath = raw.get("bathroom", {})
    corr = raw.get("corridor", {})
    stair = raw.get("staircase", {})
    vent = raw.get("ventilation", {})
    fire = raw.get("fire", {})

    hab_area = float(hab.get("min_area_sqm", 9.5))
    hab_w = float(hab.get("min_width_mm", 2400)) / 1000.0
    kit_area = float(kit.get("min_area_sqm", 5.0))
    kit_w = float(kit.get("min_width_mm", 1800)) / 1000.0
    bath_area = float(bath.get("min_area_sqm", 1.8))
    bath_w = float(bath.get("min_width_mm", 1200)) / 1000.0
    corr_w = float(corr.get("min_width_mm", 1000)) / 1000.0
    stair_w = float(stair.get("min_width_mm", 1000)) / 1000.0

    is_us = "usa" in str(raw.get("jurisdiction", "")).lower() or "ibc" in pack_id or "irc" in pack_id
    return DCRPack(
        pack_id=pack_id,
        name=str(raw.get("name", pack_id)),
        country="US" if is_us else "IN",
        jurisdiction=str(raw.get("jurisdiction", "")),
        effective_date="2026-01-01",
        schema_version="1.0.0",
        default_unit_system="imperial" if is_us else "metric",
        max_height_m=float(fire.get("sprinkler_threshold_height_m", 15.0)),
        max_floors_label="Code-Dependent",
        vastu_supported=True,
        advisory_note=f"Loaded from YAML code pack {raw.get('code_id', pack_id)}.",
        plot_tiers=[
            PlotTier(
                max_plot_area_sqm=999999.0,
                max_ground_coverage_pct=max_cov,
                base_far=max_far,
                setbacks_m=SetbackTable(
                    front=front_m,
                    rear=rear_m,
                    left=side_m,
                    right=side_m,
                    secondary_road=front_m,
                ),
            )
        ],
        road_width_far_caps=[RoadWidthCap(max_road_width_m=999.0, max_far=max_far)],
        room_minimums={
            "living": RoomMinimum(min_area_sqm=hab_area, min_width_m=hab_w, requires_exterior_light=True),
            "dining": RoomMinimum(min_area_sqm=max(6.5, hab_area * 0.78), min_width_m=max(2.0, hab_w * 0.85)),
            "master_bedroom": RoomMinimum(min_area_sqm=hab_area, min_width_m=hab_w, requires_exterior_light=True),
            "bedroom": RoomMinimum(min_area_sqm=hab_area, min_width_m=hab_w, requires_exterior_light=True),
            "study": RoomMinimum(min_area_sqm=6.5, min_width_m=2.1, requires_exterior_light=True),
            "kitchen": RoomMinimum(min_area_sqm=kit_area, min_width_m=kit_w, requires_exterior_light=True),
            "bathroom": RoomMinimum(min_area_sqm=bath_area, min_width_m=bath_w, requires_exterior_light=False),
            "wc": RoomMinimum(min_area_sqm=1.1, min_width_m=0.9, requires_exterior_light=False),
            "corridor": RoomMinimum(min_area_sqm=2.0, min_width_m=corr_w, requires_exterior_light=False),
            "staircase": RoomMinimum(min_area_sqm=4.8, min_width_m=stair_w * 1.9, requires_exterior_light=False),
        },
        nbc_rules=NBCRules(
            habitable_min_ceiling_m=float(hab.get("min_clear_height_mm", 2750)) / 1000.0,
            bath_min_ceiling_m=float(bath.get("min_clear_height_mm", 2100)) / 1000.0,
            min_openable_window_ratio_pct=float(vent.get("min_window_to_floor_ratio", 0.10)) * 100.0,
            stair_min_flight_width_m=stair_w,
            stair_max_riser_mm=int(stair.get("max_riser_mm", 190)),
            stair_min_tread_mm=int(stair.get("min_tread_mm", 250)),
            stair_min_headroom_m=float(stair.get("min_headroom_mm", 2100)) / 1000.0,
        ),
    )


def _dcr_pack_to_yaml_compat_dict(pack: DCRPack) -> dict[str, Any]:
    rm = pack.room_minimums
    nbc = pack.nbc_rules
    tier = pack.plot_tiers[-1] if pack.plot_tiers else None
    sb = tier.setbacks_m if tier else SetbackTable(front=3.0, rear=2.0, left=1.5, right=1.5)
    hab = rm.get("living") or rm.get("bedroom") or RoomMinimum(min_area_sqm=9.5, min_width_m=2.4)
    kit = rm.get("kitchen") or RoomMinimum(min_area_sqm=5.0, min_width_m=1.8)
    bath = rm.get("bathroom") or RoomMinimum(min_area_sqm=1.8, min_width_m=1.2)
    corr = rm.get("corridor") or RoomMinimum(min_area_sqm=2.0, min_width_m=1.0)
    return {
        "code_id": pack.pack_id.upper(),
        "pack_id": pack.pack_id,
        "name": pack.name,
        "country": pack.country,
        "jurisdiction": pack.jurisdiction,
        "habitable_room": {
            "min_area_sqm": hab.min_area_sqm,
            "min_width_mm": round(hab.min_width_m * 1000),
            "min_clear_height_mm": round(nbc.habitable_min_ceiling_m * 1000),
        },
        "kitchen": {
            "min_area_sqm": kit.min_area_sqm,
            "min_width_mm": round(kit.min_width_m * 1000),
            "min_clear_height_mm": round(nbc.habitable_min_ceiling_m * 1000),
        },
        "bathroom": {
            "min_area_sqm": bath.min_area_sqm,
            "min_width_mm": round(bath.min_width_m * 1000),
            "min_clear_height_mm": round(nbc.bath_min_ceiling_m * 1000),
        },
        "corridor": {
            "min_width_mm": round(corr.min_width_m * 1000),
        },
        "staircase": {
            "min_width_mm": round(nbc.stair_min_flight_width_m * 1000),
            "max_riser_mm": nbc.stair_max_riser_mm,
            "min_tread_mm": nbc.stair_min_tread_mm,
            "min_headroom_mm": round(nbc.stair_min_headroom_m * 1000),
        },
        "egress": {
            "max_travel_distance_m": 22.5 if pack.country != "US" else 30.0,
            "min_main_door_width_mm": 1000 if pack.country != "US" else 914,
            "min_habitable_door_width_mm": 900 if pack.country != "US" else 813,
            "min_bath_door_width_mm": 750 if pack.country != "US" else 711,
        },
        "ventilation": {
            "min_window_to_floor_ratio": round(nbc.min_openable_window_ratio_pct / 100.0, 4),
            "min_openable_ratio": 0.05,
            "glazing_u_max_w_m2k": 1.9 if pack.country == "US" else 3.0,
            "shgc_max": 0.35,
        },
        "setbacks_mm": {
            "front_min": round(sb.front * 1000),
            "rear_min": round(sb.rear * 1000),
            "side_min": round(min(sb.left, sb.right) * 1000),
            "max_far_residential": tier.base_far if tier else 2.25,
            "max_ground_coverage": (tier.max_ground_coverage_pct / 100.0) if tier else 0.65,
        },
        "fire": {
            "sprinkler_threshold_height_m": pack.max_height_m,
            "min_corridor_width_public_mm": 1500,
        },
        "plot_tiers": [t.model_dump(mode="json") for t in pack.plot_tiers],
        "road_width_far_caps": [c.model_dump(mode="json") for c in pack.road_width_far_caps],
        "room_minimums": {k: v.model_dump(mode="json") for k, v in pack.room_minimums.items()},
        "nbc_rules": nbc.model_dump(mode="json"),
    }


@lru_cache(maxsize=32)
def load_dcr_pack(pack_id: str) -> DCRPack:
    """Load a tiered DCRPack from JSON (preferred) or YAML fallback."""
    codes_dir = resolve_packs_dir() / "codes"
    key = str(pack_id or "").strip().lower()
    json_id = JSON_PACK_ALIASES.get(key, key)
    json_path = codes_dir / f"{json_id}.json"
    if json_path.exists():
        return DCRPack.model_validate_json(json_path.read_text(encoding="utf-8"))

    yaml_fname = YAML_PACK_ALIASES.get(key)
    if yaml_fname:
        yaml_path = codes_dir / yaml_fname
        if yaml_path.exists():
            raw = load_yaml_code_pack(yaml_path.stem)
            return _yaml_dict_to_dcr_pack(key, raw)

    # Direct stem match on YAML
    direct_yaml = codes_dir / f"{key}.yaml"
    if direct_yaml.exists():
        raw = load_yaml_code_pack(key)
        return _yaml_dict_to_dcr_pack(key, raw)

    raise FileNotFoundError(f"Unknown DCR pack: {pack_id} (searched {codes_dir})")


@lru_cache(maxsize=32)
def load_yaml_code_pack(code_id: str) -> dict[str, Any]:
    codes_dir = resolve_packs_dir() / "codes"
    key = str(code_id or "").strip().lower()
    fname = YAML_PACK_ALIASES.get(key, f"{key}.yaml")
    path = codes_dir / fname
    if not path.exists():
        raise FileNotFoundError(f"Unknown YAML code pack: {code_id} ({path})")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "extends" in raw:
        parent = load_yaml_code_pack(str(raw["extends"]))
        raw = _deep_merge(parent, raw)
    return raw


@lru_cache(maxsize=32)
def load_code_pack_dict(code_id: str) -> dict[str, Any]:
    """Load unified code pack dictionary supporting both YAML code IDs and JSON DCR packs."""
    codes_dir = resolve_packs_dir() / "codes"
    key = str(code_id or "").strip().lower()

    # Check if YAML exists first for legacy YAML pack IDs (like nbc_india_2016, ibc_2024, irc_2024)
    # while enriching with tiered JSON pack metadata if a JSON pack exists.
    json_id = JSON_PACK_ALIASES.get(key)
    json_path = (codes_dir / f"{json_id}.json") if json_id else (codes_dir / f"{key}.json")
    yaml_fname = YAML_PACK_ALIASES.get(key)
    yaml_path = (codes_dir / yaml_fname) if yaml_fname else (codes_dir / f"{key}.yaml")

    if json_path.exists() and (key in ("in_bbmp_res", "in_delhi_ubbl_res", "us_irc_res", "custom_bylaw") or not yaml_path.exists()):
        pack = DCRPack.model_validate_json(json_path.read_text(encoding="utf-8"))
        out = _dcr_pack_to_yaml_compat_dict(pack)
        if yaml_path.exists() and key != "custom_bylaw":
            yraw = load_yaml_code_pack(yaml_path.stem)
            out = _deep_merge(yraw, out)
        return out

    if yaml_path.exists():
        yraw = load_yaml_code_pack(yaml_path.stem)
        if json_path.exists():
            pack = DCRPack.model_validate_json(json_path.read_text(encoding="utf-8"))
            yraw["plot_tiers"] = [t.model_dump(mode="json") for t in pack.plot_tiers]
            yraw["road_width_far_caps"] = [c.model_dump(mode="json") for c in pack.road_width_far_caps]
            yraw["room_minimums"] = {k: v.model_dump(mode="json") for k, v in pack.room_minimums.items()}
            yraw["nbc_rules"] = pack.nbc_rules.model_dump(mode="json")
        return yraw

    raise ValueError(f"Unsupported building code pack: {code_id}")


@lru_cache(maxsize=4)
def load_vastu_pack() -> VastuPack:
    packs_dir = resolve_packs_dir()
    for cand in (packs_dir / "rates" / "vastu_rules.json", packs_dir / "vastu_rules.json"):
        if cand.exists():
            return VastuPack.model_validate_json(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"vastu_rules.json not found under {packs_dir}")


@lru_cache(maxsize=4)
def load_cost_rates() -> dict[str, Any]:
    packs_dir = resolve_packs_dir()
    for cand in (packs_dir / "rates" / "cost_rates.json", packs_dir / "cost_rates.json"):
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"cost_rates.json not found under {packs_dir}")


def list_dcr_packs() -> list[dict[str, Any]]:
    codes_dir = resolve_packs_dir() / "codes"
    packs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for p in sorted(codes_dir.glob("*.json")):
        pack = load_dcr_pack(p.stem)
        seen.add(pack.pack_id)
        packs.append(
            {
                "pack_id": pack.pack_id,
                "name": pack.name,
                "country": pack.country,
                "jurisdiction": pack.jurisdiction,
                "effective_date": pack.effective_date,
                "default_unit_system": pack.default_unit_system,
                "max_height_m": pack.max_height_m,
                "max_floors_label": pack.max_floors_label,
                "advisory_note": pack.advisory_note,
            }
        )
    return packs


def resolve_site_regulations(site: SiteSpec, plot_area_sqm: float) -> ResolvedRegulationParams:
    """Resolve plot-area-tiered setbacks, road-width FAR caps, and explicit site.custom_bylaws overrides."""
    pack = load_dcr_pack(site.dcr_pack_id)

    if site.dcr_pack_id.lower() in ("custom_bylaw",) and site.custom_bylaws is not None:
        cb = site.custom_bylaws
        return ResolvedRegulationParams(
            pack_id=pack.pack_id,
            pack_name=pack.name,
            jurisdiction=pack.jurisdiction,
            advisory_note=pack.advisory_note,
            plot_area_sqm=plot_area_sqm,
            max_ground_coverage_pct=cb.max_ground_coverage_pct,
            max_far=cb.max_far,
            max_height_m=min(cb.max_height_m, 15.0),
            front_setback_m=cb.setbacks.front_m,
            rear_setback_m=cb.setbacks.rear_m,
            left_setback_m=cb.setbacks.left_m,
            right_setback_m=cb.setbacks.right_m,
            secondary_road_setback_m=cb.setbacks.front_m,
            room_minimums=pack.room_minimums,
            nbc_rules=pack.nbc_rules,
        )

    selected_tier = pack.plot_tiers[-1]
    for tier in pack.plot_tiers:
        if plot_area_sqm <= tier.max_plot_area_sqm:
            selected_tier = tier
            break

    road_cap_far = pack.road_width_far_caps[-1].max_far
    for cap in pack.road_width_far_caps:
        if site.road_width_m <= cap.max_road_width_m:
            road_cap_far = cap.max_far
            break

    effective_far = min(selected_tier.base_far, road_cap_far)
    setbacks = selected_tier.setbacks_m
    if site.custom_bylaws is not None:
        cb = site.custom_bylaws
        setbacks = SetbackTable(
            front=cb.setbacks.front_m,
            rear=cb.setbacks.rear_m,
            left=cb.setbacks.left_m,
            right=cb.setbacks.right_m,
            secondary_road=cb.setbacks.front_m,
        )
        effective_far = cb.max_far
        coverage = cb.max_ground_coverage_pct
        max_h = min(cb.max_height_m, pack.max_height_m)
    else:
        coverage = selected_tier.max_ground_coverage_pct
        max_h = pack.max_height_m

    return ResolvedRegulationParams(
        pack_id=pack.pack_id,
        pack_name=pack.name,
        jurisdiction=pack.jurisdiction,
        advisory_note=pack.advisory_note,
        plot_area_sqm=plot_area_sqm,
        max_ground_coverage_pct=coverage,
        max_far=effective_far,
        max_height_m=max_h,
        front_setback_m=setbacks.front,
        rear_setback_m=setbacks.rear,
        left_setback_m=setbacks.left,
        right_setback_m=setbacks.right,
        secondary_road_setback_m=setbacks.secondary_road,
        room_minimums=pack.room_minimums,
        nbc_rules=pack.nbc_rules,
    )
