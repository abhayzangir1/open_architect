"""Tier-1.5 HVAC Equal-Friction Duct Sizing & Plenum Headroom Verifier."""
from __future__ import annotations

import math
import time

from aec_core.ir.schema import RealizedBIM, ToolRecoveryError

from aec_verifiers.common import VerifierReport, make_recovery_error


def verify_hvac_duct_and_plenum(
    bim: RealizedBIM,
    *,
    ceiling_drop_mm: int = 450,
    target_friction_pa_per_m: float = 0.8,
) -> VerifierReport:
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    conditioned_types = {
        "living",
        "master_bedroom",
        "bedroom",
        "cafe",
        "office",
        "conference",
        "study",
        "dining",
        "reception",
        "workspace",
    }
    non_ots_spaces = [sp for sp in bim.spaces.values() if sp.room_type != "ots"]
    cond_spaces = [sp for sp in non_ots_spaces if sp.room_type in conditioned_types]
    total_floor_sqm = max(10.0, sum(sp.area_sqm for sp in non_ots_spaces))
    # Cooling load ~ 140 W/m2 -> ~ 0.009 m3/s per m2; distributed Split/VRF zones vs un-zoned central AHU trunk
    hvac_zones = sum(1 for m in bim.mep_runs.values() if m.kind == "hvac_cassette")
    n_levels = max(1, len(bim.levels))
    cond_level_ids = {sp.level_id for sp in cond_spaces} or {sp.level_id for sp in non_ots_spaces}
    n_cond_levels = max(1, len(cond_level_ids))

    cond_area_by_lv: dict[str, float] = {}
    for sp in (cond_spaces or non_ots_spaces):
        cond_area_by_lv[sp.level_id] = cond_area_by_lv.get(sp.level_id, 0.0) + sp.area_sqm

    if hvac_zones >= n_levels or (hvac_zones >= n_cond_levels and hvac_zones > 0):
        max_floor_sqm = max(10.0, max(cond_area_by_lv.values(), default=total_floor_sqm / n_cond_levels))
        floor_trunks = max(1, min(4, round(hvac_zones / n_cond_levels)))
        supply_airflow_m3s = (max_floor_sqm * 0.009) / floor_trunks
    else:
        trunks = max(1, min(3, hvac_zones))
        supply_airflow_m3s = (total_floor_sqm * 0.009) / trunks
    # Equal friction equivalent diameter d_eq (m) for 0.8 Pa/m (ASHRAE approximation)
    d_eq_m = (0.65 * (supply_airflow_m3s**0.37)) / (target_friction_pa_per_m**0.19)
    # Rectangular 2:1 aspect duct height (mm)
    duct_h_mm = math.ceil((d_eq_m * 1000.0) / 1.35)
    duct_w_mm = duct_h_mm * 2

    # Check ceiling plenum clearance (slab_soffit - beam_drop - insulation >= duct_h + 100mm)
    usable_plenum_mm = max(100, ceiling_drop_mm - 120)
    if duct_h_mm > usable_plenum_mm:
        errors.append(
            make_recovery_error(
                "HVAC_PLENUM_CLEARANCE_CLASH",
                blocking=True,
                measured_value=float(duct_h_mm),
                required_value=float(usable_plenum_mm),
                recovery_hint=(
                    f"Main trunk duct height {duct_h_mm}mm exceeds usable plenum {usable_plenum_mm}mm; "
                    "split into two parallel trunks or deepen floor-to-floor height."
                ),
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VerifierReport(
        verifier_name="hvac_duct_plenum",
        passed=len(errors) == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=len(errors),
        metrics={
            "supply_airflow_m3s": round(supply_airflow_m3s, 3),
            "main_duct_mm": f"{duct_w_mm}x{duct_h_mm}",
            "usable_plenum_mm": usable_plenum_mm,
        },
        errors=errors,
    )
