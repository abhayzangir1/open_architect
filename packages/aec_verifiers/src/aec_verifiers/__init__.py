"""AEC Verifiers: Tier-1 (<400ms) & Tier-1.5 Multi-Discipline Engineering Verifiers (PEP 562 Lazy Loading)."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aec_verifiers.airflow_orifice import verify_airflow_and_acoustics  # noqa: F401
    from aec_verifiers.boq_tier1 import estimate_boq_and_carbon  # noqa: F401
    from aec_verifiers.clash_federation import (  # noqa: F401
        ClashingBox,
        route_mep_3d_astar,
        verify_federated_clashes,
    )
    from aec_verifiers.clearance_raycast import verify_clearance_raycast  # noqa: F401
    from aec_verifiers.common import VerifierReport, make_recovery_error  # noqa: F401
    from aec_verifiers.fiber_sections import evaluate_rc_fiber_section_pmm  # noqa: F401
    from aec_verifiers.foundation_winkler_piles import (  # noqa: F401
        verify_foundation_winkler_and_piles,
    )
    from aec_verifiers.hvac_duct_plenum import verify_hvac_duct_and_plenum  # noqa: F401
    from aec_verifiers.lateral_rsa_wind import verify_lateral_rsa_and_wind  # noqa: F401
    from aec_verifiers.mep_fire_tier1 import verify_mep_and_fire_tier1  # noqa: F401
    from aec_verifiers.solar_thermal_5r1c import (  # noqa: F401
        solve_iso13790_5r1c_hourly,
        verify_solar_thermal_5r1c,
    )
    from aec_verifiers.spatial_code import load_code_pack, verify_spatial_and_code  # noqa: F401
    from aec_verifiers.structural_tier1 import (  # noqa: F401
        CrackedQuad3D,
        cracked_effective_thickness_m,
        verify_structural_tier1,
    )
    from aec_verifiers.vastu_daylight_verifier import verify_vastu_and_daylight  # noqa: F401

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ClashingBox": ("aec_verifiers.clash_federation", "ClashingBox"),
    "CrackedQuad3D": ("aec_verifiers.structural_tier1", "CrackedQuad3D"),
    "VerifierReport": ("aec_verifiers.common", "VerifierReport"),
    "cracked_effective_thickness_m": ("aec_verifiers.structural_tier1", "cracked_effective_thickness_m"),
    "estimate_boq_and_carbon": ("aec_verifiers.boq_tier1", "estimate_boq_and_carbon"),
    "evaluate_rc_fiber_section_pmm": ("aec_verifiers.fiber_sections", "evaluate_rc_fiber_section_pmm"),
    "load_code_pack": ("aec_verifiers.spatial_code", "load_code_pack"),
    "make_recovery_error": ("aec_verifiers.common", "make_recovery_error"),
    "route_mep_3d_astar": ("aec_verifiers.clash_federation", "route_mep_3d_astar"),
    "solve_iso13790_5r1c_hourly": ("aec_verifiers.solar_thermal_5r1c", "solve_iso13790_5r1c_hourly"),
    "verify_airflow_and_acoustics": ("aec_verifiers.airflow_orifice", "verify_airflow_and_acoustics"),
    "verify_clearance_raycast": ("aec_verifiers.clearance_raycast", "verify_clearance_raycast"),
    "verify_federated_clashes": ("aec_verifiers.clash_federation", "verify_federated_clashes"),
    "verify_foundation_winkler_and_piles": ("aec_verifiers.foundation_winkler_piles", "verify_foundation_winkler_and_piles"),
    "verify_hvac_duct_and_plenum": ("aec_verifiers.hvac_duct_plenum", "verify_hvac_duct_and_plenum"),
    "verify_lateral_rsa_and_wind": ("aec_verifiers.lateral_rsa_wind", "verify_lateral_rsa_and_wind"),
    "verify_mep_and_fire_tier1": ("aec_verifiers.mep_fire_tier1", "verify_mep_and_fire_tier1"),
    "verify_solar_thermal_5r1c": ("aec_verifiers.solar_thermal_5r1c", "verify_solar_thermal_5r1c"),
    "verify_spatial_and_code": ("aec_verifiers.spatial_code", "verify_spatial_and_code"),
    "verify_structural_tier1": ("aec_verifiers.structural_tier1", "verify_structural_tier1"),
    "verify_vastu_and_daylight": ("aec_verifiers.vastu_daylight_verifier", "verify_vastu_and_daylight"),
}

__all__ = list(_LAZY_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
