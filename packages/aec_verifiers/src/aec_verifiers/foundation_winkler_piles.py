"""Tier-1.5 Geotechnical Foundation: Soil-Adapted Winkler Subgrade Pad/Mat + Stratified Pile Capacity."""
from __future__ import annotations

import math
import time

from aec_core.ir.schema import RealizedBIM, SiteSpec, ToolRecoveryError

from aec_verifiers.common import VerifierReport, make_recovery_error

_SOIL_GEOTECH: dict[str, dict[str, float | str]] = {
    "rocky": {"sbc": 450.0, "cu": 180.0, "pile_len_m": 6.0, "alpha": 0.65, "system": "rock_anchored_pad"},
    "normal": {"sbc": 180.0, "cu": 65.0, "pile_len_m": 12.0, "alpha": 0.55, "system": "isolated_pad"},
    "sandy": {"sbc": 160.0, "cu": 45.0, "pile_len_m": 12.0, "alpha": 0.50, "system": "isolated_pad"},
    "clay": {"sbc": 100.0, "cu": 35.0, "pile_len_m": 14.0, "alpha": 0.50, "system": "stiffened_raft_or_pile"},
    "clay_soft": {"sbc": 95.0, "cu": 32.0, "pile_len_m": 14.0, "alpha": 0.50, "system": "stiffened_raft_or_pile"},
    "black_cotton": {"sbc": 75.0, "cu": 28.0, "pile_len_m": 15.0, "alpha": 0.45, "system": "under_reamed_pile_or_raft"},
    "unknown": {"sbc": 130.0, "cu": 50.0, "pile_len_m": 12.0, "alpha": 0.50, "system": "isolated_pad"},
}


def verify_foundation_winkler_and_piles(
    bim: RealizedBIM,
    *,
    site: SiteSpec | None = None,
    safe_bearing_kpa: float | None = None,
    factor_of_safety: float = 2.5,
    max_settlement_mm: float = 25.0,
    pile_dia_mm: float = 450.0,
    pile_len_m: float | None = None,
    soil_cu_kpa: float | None = None,
) -> VerifierReport:
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    raw_soil = (site.soil_type if site else "normal").lower()
    props = _SOIL_GEOTECH.get(raw_soil, _SOIL_GEOTECH["normal"])

    eff_sbc = float(safe_bearing_kpa if safe_bearing_kpa is not None else props["sbc"])
    eff_cu = float(soil_cu_kpa if soil_cu_kpa is not None else props["cu"])
    eff_pile_len = float(pile_len_m if pile_len_m is not None else props["pile_len_m"])
    alpha = float(props["alpha"])
    foundation_system = str(props["system"])

    total_area_sqm = max(20.0, sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots"))
    n_floors = max(1, len(bim.levels))
    # Total building service load ~ 12 kN/m2 * floor area
    total_load_kn = total_area_sqm * 12.0
    footprint_sqm = max(20.0, total_area_sqm / n_floors)

    # Contact area from actual footings / columns when populated
    ground_cols = [c for c in bim.columns.values() if 0 in (c.floors or [0])] if bim.columns else []
    eng_footings = list(bim.engineering_package.footings) if bim.engineering_package else []
    has_pile_or_raft_pkg = any("pile" in f.soil_system or "raft" in f.soil_system for f in eng_footings)

    if eng_footings:
        contact_area_m2 = max(
            4.0,
            sum((f.width_mm / 1000.0) * (f.depth_mm / 1000.0) for f in eng_footings),
        )
        if raw_soil in {"black_cotton", "clay_soft", "clay"} and has_pile_or_raft_pkg:
            # Stiffened raft / pile-cap distributes load over effective mat band (~60% footprint)
            contact_area_m2 = max(contact_area_m2, footprint_sqm * 0.55)
    elif ground_cols:
        # Realistic pad size based on floor count
        pad_side = 1.2 if n_floors <= 2 else (1.5 if n_floors == 3 else 1.8)
        contact_area_m2 = max(4.0, len(ground_cols) * (pad_side**2))
    else:
        contact_area_m2 = footprint_sqm * 0.40

    # Winkler subgrade modulus k_s = 40 * q_a * FS (Bowles, kN/m3)
    ks_kn_m3 = 40.0 * eff_sbc * factor_of_safety
    q_applied_kpa = total_load_kn / contact_area_m2
    settlement_mm = (q_applied_kpa / ks_kn_m3) * 1000.0

    # Stratified bored / under-reamed pile axial capacity (alpha-method in cohesive soil)
    d_m = pile_dia_mm / 1000.0
    ap = math.pi * (d_m**2) / 4.0
    asurf = math.pi * d_m * eff_pile_len
    bulb_bonus = 1.35 if raw_soil == "black_cotton" else 1.0  # IS 2911 Part 1 Sec 3 under-reamed bulb
    q_ult_pile_kn = (9.0 * eff_cu * ap + alpha * eff_cu * asurf) * bulb_bonus
    q_safe_pile_kn = q_ult_pile_kn / factor_of_safety

    if raw_soil == "black_cotton":
        errors.append(
            make_recovery_error(
                "EXPANSIVE_SOIL_PILE_SYSTEM",
                blocking=False,
                measured_value=round(q_applied_kpa, 1),
                required_value=eff_sbc,
                recovery_hint=(
                    f"Expansive black cotton soil (SBC={eff_sbc:.0f} kPa, cu={eff_cu:.0f} kPa): "
                    f"use IS-2911 under-reamed piles (~{math.ceil(total_load_kn / max(1.0, q_safe_pile_kn))} nos @ "
                    f"{q_safe_pile_kn:.0f} kN/pile) or stiffened raft below active swelling zone."
                ),
            )
        )

    if q_applied_kpa > eff_sbc:
        errors.append(
            make_recovery_error(
                "SOIL_BEARING_EXCEEDED",
                blocking=not has_pile_or_raft_pkg,
                measured_value=round(q_applied_kpa, 1),
                required_value=eff_sbc,
                recovery_hint=(
                    f"Foundation bearing {q_applied_kpa:.1f} kPa > {raw_soil} SBC {eff_sbc:.1f} kPa; "
                    f"switch to stiffened raft or ~{math.ceil(total_load_kn / max(1.0, q_safe_pile_kn))} bored piles "
                    f"(safe capacity {q_safe_pile_kn:.0f} kN/pile)."
                ),
            )
        )

    if settlement_mm > max_settlement_mm:
        errors.append(
            make_recovery_error(
                "WINKLER_SETTLEMENT_EXCEEDED",
                blocking=True,
                measured_value=round(settlement_mm, 2),
                required_value=max_settlement_mm,
                recovery_hint=f"Winkler settlement {settlement_mm:.1f}mm > {max_settlement_mm:.1f}mm on {raw_soil} soil.",
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="foundation_winkler_piles",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        warning_count=len(errors) - blocking,
        metrics={
            "soil_type": raw_soil,
            "foundation_system": foundation_system,
            "safe_bearing_kpa": round(eff_sbc, 1),
            "soil_cu_kpa": round(eff_cu, 1),
            "column_count": len(ground_cols),
            "contact_area_m2": round(contact_area_m2, 2),
            "winkler_ks_kn_m3": round(ks_kn_m3, 1),
            "applied_bearing_kpa": round(q_applied_kpa, 2),
            "settlement_mm": round(settlement_mm, 2),
            "safe_pile_capacity_kn": round(q_safe_pile_kn, 1),
        },
        errors=errors,
    )
