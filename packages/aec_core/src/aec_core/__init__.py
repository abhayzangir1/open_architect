"""Agentic AEC Studio — Core Semantic IR, Arrangement DCEL, Terrain, Zoning, Packs & Storage."""
from __future__ import annotations

from aec_core.packs_loader import (
    DCRPack,
    NBCRules,
    PlotTier,
    ResolvedRegulationParams,
    RoadWidthCap,
    RoomMinimum,
    SetbackTable,
    VastuPack,
    list_dcr_packs,
    load_code_pack_dict,
    load_cost_rates,
    load_dcr_pack,
    load_vastu_pack,
    resolve_packs_dir,
    resolve_site_regulations,
    resolve_web_dist_dir,
)

__version__ = "0.1.0"

__all__ = [
    "DCRPack",
    "NBCRules",
    "PlotTier",
    "ResolvedRegulationParams",
    "RoadWidthCap",
    "RoomMinimum",
    "SetbackTable",
    "VastuPack",
    "__version__",
    "list_dcr_packs",
    "load_code_pack_dict",
    "load_cost_rates",
    "load_dcr_pack",
    "load_vastu_pack",
    "resolve_packs_dir",
    "resolve_site_regulations",
    "resolve_web_dist_dir",
]
