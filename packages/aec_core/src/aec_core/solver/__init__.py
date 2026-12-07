"""Stage-A Deterministic CP-SAT Zoning, Theme Reasoner, Straight-Skeleton Roof & Engineering Compilers."""
from aec_core.solver.engineering_layers import (
    compile_engineering_package,
    ensure_engineering_package,
)
from aec_core.solver.roof_compiler import (
    build_landscape_features,
    compile_roof_assembly,
)
from aec_core.solver.theme_reasoner import (
    assign_cohesive_theme,
    extract_theme_hint_from_text,
    resolve_climate_zone,
)
from aec_core.solver.zoning_cpsat import (
    EnvelopeResult,
    ZoningInfeasibleError,
    compile_intent_to_bim,
    compute_site_envelope,
    generate_typology_options,
    solve_zoning_envelopes,
)

__all__ = [
    "EnvelopeResult",
    "ZoningInfeasibleError",
    "assign_cohesive_theme",
    "build_landscape_features",
    "compile_engineering_package",
    "compile_intent_to_bim",
    "compile_roof_assembly",
    "compute_site_envelope",
    "ensure_engineering_package",
    "extract_theme_hint_from_text",
    "generate_typology_options",
    "resolve_climate_zone",
    "solve_zoning_envelopes",
]
