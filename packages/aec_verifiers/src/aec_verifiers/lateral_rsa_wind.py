"""Tier-1.5 Modal Analysis, CQC Response Spectrum (IS 1893 / ASCE 7), Wind & P-Delta Drift."""
from __future__ import annotations

import math
import time

import numpy as np
from aec_core.ir.schema import RealizedBIM, SiteSpec, ToolRecoveryError
from scipy.linalg import eigh

from aec_verifiers.common import VerifierReport, make_recovery_error

_IS1893_SOIL_MAP: dict[str, str] = {
    "rock": "rock",
    "rocky": "rock",
    "normal": "medium",
    "medium": "medium",
    "sandy": "medium",
    "unknown": "medium",
    "soft": "soft",
    "black_cotton": "soft",
    "clay": "soft",
    "clay_soft": "soft",
}


def _is1893_sa_g(t_sec: float, soil_class: str = "medium") -> float:
    """IS 1893:2016 Part 1 design acceleration spectrum Sa/g for 5% damping."""
    if t_sec <= 0.10:
        return 1.0 + 15.0 * t_sec
    if soil_class == "rock":
        return 2.5 if t_sec <= 0.40 else min(2.5, 1.00 / t_sec)
    if soil_class == "soft":
        return 2.5 if t_sec <= 0.67 else min(2.5, 1.67 / t_sec)
    return 2.5 if t_sec <= 0.55 else min(2.5, 1.36 / t_sec)


def _cqc_combine(modal_responses: np.ndarray, omega: np.ndarray, zeta: float = 0.05) -> float:
    """Der Kiureghian Complete Quadratic Combination (CQC) modal superposition."""
    m = len(omega)
    total = 0.0
    for i in range(m):
        for j in range(m):
            r = min(omega[i], omega[j]) / max(1e-9, max(omega[i], omega[j]))
            num = 8.0 * (zeta**2) * (1.0 + r) * (r**1.5)
            den = (1.0 - r**2) ** 2 + 4.0 * (zeta**2) * r * ((1.0 + r) ** 2)
            rho_ij = num / max(1e-12, den)
            total += rho_ij * float(modal_responses[i]) * float(modal_responses[j])
    return math.sqrt(max(0.0, total))


def verify_lateral_rsa_and_wind(
    bim: RealizedBIM,
    *,
    site: SiteSpec | None = None,
    seismic_zone_z: float = 0.24,
    importance_i: float = 1.0,
    response_r: float = 5.0,
    basic_wind_vb_ms: float = 39.0,
    soil_type: str | None = None,
) -> VerifierReport:
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    raw_soil = (soil_type or (site.soil_type if site else "normal")).lower()
    soil_class = _IS1893_SOIL_MAP.get(raw_soil, "medium")

    levels = sorted(bim.levels.values(), key=lambda lv: lv.z_base_mm)
    n_floors = max(1, len(levels))
    total_area_sqm = max(20.0, sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots"))
    floor_area = total_area_sqm / n_floors
    h_story_m = (
        sum(max(2.8, (lv.z_top_mm - lv.z_base_mm) / 1000.0) for lv in levels) / len(levels)
        if levels
        else 3.0
    )

    # Seismic weight per floor: ~10 kN/m2 (DL + 25% LL) -> mass in kg
    m_floor_kg = floor_area * 1000.0
    mass_vec = np.full(n_floors, m_floor_kg, dtype=np.float64)
    m_mat = np.diag(mass_vec)

    # Lateral story stiffness from actual bim.columns + shear walls + infill frame contribution
    shear_walls = [w for w in bim.walls.values() if w.wall_type == "shear"]
    ground_cols = [c for c in bim.columns.values() if 0 in (c.floors or [0])] if bim.columns else []
    if ground_cols:
        e_pa = 2.5e10  # M25 E ~ 25 GPa
        k_cols = 0.0
        for c in ground_cols:
            b_m = max(0.20, c.width_mm / 1000.0)
            d_m = max(0.20, c.depth_mm / 1000.0)
            i_cr = 0.70 * min(b_m * d_m**3, d_m * b_m**3) / 12.0
            k_cols += (12.0 * e_pa * i_cr) / (h_story_m**3)
        # Soil-structure interaction modifier: softer soil reduces effective base rotational/lateral restraint
        ssi_mod = 1.08 if soil_class == "rock" else (0.85 if soil_class == "soft" else 1.0)
        k_story = max(4.5e7, (k_cols + floor_area * 6.0e5) * ssi_mod + len(shear_walls) * 3.5e7)
    else:
        ssi_mod = 1.08 if soil_class == "rock" else (0.85 if soil_class == "soft" else 1.0)
        k_story = max(4.5e7, floor_area * 1.2e6 * ssi_mod + len(shear_walls) * 3.5e7)

    k_mat = np.zeros((n_floors, n_floors), dtype=np.float64)
    for i in range(n_floors):
        k_mat[i, i] = 2.0 * k_story if i < n_floors - 1 else k_story
        if i + 1 < n_floors:
            k_mat[i, i + 1] = -k_story
            k_mat[i + 1, i] = -k_story

    eigvals, eigvecs = eigh(k_mat, m_mat)
    eigvals = np.maximum(1e-6, eigvals)
    omega = np.sqrt(eigvals)
    periods_s = (2.0 * math.pi) / omega

    # Modal participation factors & CQC base shear + top drift
    # Site-soil amplification factor Fa/S (ASCE 7-22 / EC8 short-period site coefficient alongside IS 1893 corner periods)
    soil_site_factor = 0.94 if soil_class == "rock" else (1.16 if soil_class == "soft" else 1.0)
    ah_factor = (seismic_zone_z / 2.0) * (importance_i / response_r)
    modal_base_shears = np.zeros(n_floors, dtype=np.float64)
    modal_top_disps = np.zeros(n_floors, dtype=np.float64)
    ones = np.ones(n_floors, dtype=np.float64)

    for m_idx in range(n_floors):
        phi = eigvecs[:, m_idx]
        gen_mass = float(phi.T @ m_mat @ phi)
        gamma = float(phi.T @ m_mat @ ones) / max(1e-9, gen_mass)
        sa_g = _is1893_sa_g(float(periods_s[m_idx]), soil_class)
        sa_ms2 = ah_factor * sa_g * soil_site_factor * 9.81
        f_modal = gamma * (m_mat @ phi) * sa_ms2
        modal_base_shears[m_idx] = abs(float(np.sum(f_modal))) / 1000.0  # kN
        sd_m = sa_ms2 / max(1e-6, float(eigvals[m_idx]))
        modal_top_disps[m_idx] = abs(gamma * float(phi[-1]) * sd_m) * 1000.0  # mm

    cqc_base_shear_kn = _cqc_combine(modal_base_shears, omega)
    cqc_top_disp_mm = _cqc_combine(modal_top_disps, omega)

    # Wind pressure IS 875 Part 3: pz = 0.6 * Vz^2 (N/m2)
    h_total_m = sum(max(2.8, (lv.z_top_mm - lv.z_base_mm) / 1000.0) for lv in levels) if levels else 3.0
    vz = basic_wind_vb_ms * (1.0 if h_total_m <= 10.0 else min(1.25, (h_total_m / 10.0) ** 0.14))
    pz_kpa = 0.6 * (vz**2) / 1000.0

    # Drift ratio & P-Delta stability theta = P * Delta / (V * h)
    drift_ratio = cqc_top_disp_mm / (h_total_m * 1000.0)
    total_gravity_kn = float(np.sum(mass_vec)) * 9.81 / 1000.0
    theta_pdelta = (total_gravity_kn * (cqc_top_disp_mm / 1000.0)) / (
        max(1.0, cqc_base_shear_kn) * h_total_m
    )

    if drift_ratio > 0.004:
        errors.append(
            make_recovery_error(
                "SEISMIC_DRIFT_EXCEEDED",
                blocking=True,
                measured_value=round(drift_ratio, 5),
                required_value=0.004,
                recovery_hint=(
                    f"CQC lateral drift ratio {drift_ratio:.4f} > 0.004 (H/250) on {soil_class} soil. "
                    "Add shear walls or stiffer moment frames."
                ),
            )
        )
    if theta_pdelta > 0.10:
        errors.append(
            make_recovery_error(
                "PDELTA_INSTABILITY",
                blocking=True,
                measured_value=round(theta_pdelta, 4),
                required_value=0.10,
                recovery_hint=f"P-Delta stability index theta={theta_pdelta:.3f} > 0.10.",
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    blocking = sum(1 for e in errors if e.blocking)
    return VerifierReport(
        verifier_name="lateral_rsa_wind",
        passed=blocking == 0,
        elapsed_ms=elapsed_ms,
        blocking_count=blocking,
        warning_count=len(errors) - blocking,
        metrics={
            "soil_type": raw_soil,
            "is1893_soil_class": soil_class,
            "soil_site_factor": soil_site_factor,
            "column_count": len(ground_cols),
            "story_stiffness_kn_m": round(k_story / 1000.0, 1),
            "fundamental_period_s": round(float(periods_s[0]), 3),
            "cqc_base_shear_kn": round(cqc_base_shear_kn, 2),
            "cqc_top_disp_mm": round(cqc_top_disp_mm, 2),
            "drift_ratio": round(drift_ratio, 5),
            "theta_pdelta": round(theta_pdelta, 4),
            "wind_pressure_kpa": round(pz_kpa, 3),
        },
        errors=errors,
    )
