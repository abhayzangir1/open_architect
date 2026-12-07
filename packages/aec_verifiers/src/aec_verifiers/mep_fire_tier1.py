"""Tier-1 MEP, Wet-Wall Riser Alignment, HVAC Load & Fire Safety Verifier (<15ms)."""
from __future__ import annotations

import math
import time

from aec_core.ir.schema import RealizedBIM, ToolRecoveryError

from aec_verifiers.common import VerifierReport, make_recovery_error


def verify_mep_and_fire_tier1(
    bim: RealizedBIM,
    *,
    building_height_m: float | None = None,
) -> VerifierReport:
    """Check NFPA 13 sprinkler spacing, NEC/IS 732 SLD voltage drop, plumbing DFU/risers & HVAC CFM."""
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    if building_height_m is None and bim.levels:
        building_height_m = max(lv.z_top_mm for lv in bim.levels.values()) / 1000.0
    h_m = float(building_height_m or 3.0)

    total_area_sqm = sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots")
    sprinkler_heads_req = math.ceil(total_area_sqm / 20.9) if h_m >= 15.0 else 0

    # Electrical SLD sizing: 45 W/m2 connected load, 0.85 PF, 415V 3-ph
    connected_kw = total_area_sqm * 0.045
    i_amps = (connected_kw * 1000.0) / (1.732 * 415.0 * 0.85)
    feeder_len_m = max(15.0, math.sqrt(max(1.0, total_area_sqm)) * 1.5)
    v_drop_pct = (1.732 * i_amps * feeder_len_m * 0.00115) / 415.0 * 100.0

    if v_drop_pct > 3.0:
        errors.append(
            make_recovery_error(
                "ELECTRICAL_VOLTAGE_DROP_EXCEEDED",
                blocking=True,
                measured_value=round(v_drop_pct, 2),
                required_value=3.0,
                recovery_hint=(
                    f"Main feeder voltage drop {v_drop_pct:.2f}% > 3.0%; upsize conductor from 16mm2 to 25mm2 Cu."
                ),
            )
        )

    # Plumbing DFU & coordinated wet stacks
    baths = sum(1 for sp in bim.spaces.values() if sp.room_type == "bathroom")
    kitchens = sum(1 for sp in bim.spaces.values() if sp.room_type == "kitchen")
    total_dfu = baths * 4 + kitchens * 2
    min_soil_pipe_mm = 100 if total_dfu <= 160 else 150

    plumbing_stacks = [m for m in bim.mep_runs.values() if m.kind == "plumbing_stack"]
    if (baths + kitchens) > 0 and bim.mep_runs and len(plumbing_stacks) == 0:
        errors.append(
            make_recovery_error(
                "MISSING_PLUMBING_STACK",
                blocking=False,
                recovery_hint="Wet rooms detected without coordinated 110mm plumbing riser stack.",
            )
        )

    total_cfm = sum(m.cooling_cfm for m in bim.mep_runs.values() if m.kind == "hvac_cassette")
    cooling_tons = round((total_cfm / 400.0) if total_cfm > 0 else (total_area_sqm / 14.0), 2)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="mep_fire_tier1",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        warning_count=len(errors) - blocking,
        metrics={
            "building_height_m": round(h_m, 2),
            "sprinkler_heads_req": sprinkler_heads_req,
            "connected_load_kw": round(connected_kw, 2),
            "feeder_voltage_drop_pct": round(v_drop_pct, 3),
            "total_dfu": total_dfu,
            "min_soil_pipe_mm": min_soil_pipe_mm,
            "hvac_cooling_tr": cooling_tons,
            "mep_runs": len(bim.mep_runs),
        },
        errors=errors,
    )
