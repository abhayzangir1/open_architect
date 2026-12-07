"""Tier-1 Multi-City Solar Irradiance (pvlib), True-Azimuth Facade POA, ISO 13790 5R1C & Thermal Comfort (PMV/PPD)."""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
import pvlib
from aec_core.ir.schema import RealizedBIM, SiteSpec, ToolRecoveryError
from pythermalcomfort.models import pmv_ppd_iso
from shapely.geometry import Polygon

from aec_verifiers.common import VerifierReport, get_wall_endpoints, make_recovery_error

# Multi-city India / US / Global design-day weather & coordinates
_CITY_CLIMATE_TABLE: dict[str, dict[str, Any]] = {
    "bengaluru": {"lat": 12.9716, "lon": 77.5946, "tz": "Asia/Kolkata", "climate": "temperate", "t_mean": 26.5, "t_amp": 6.5, "date": "2026-05-15"},
    "delhi_ncr": {"lat": 28.6139, "lon": 77.2090, "tz": "Asia/Kolkata", "climate": "composite", "t_mean": 34.0, "t_amp": 8.5, "date": "2026-05-20"},
    "delhi": {"lat": 28.6139, "lon": 77.2090, "tz": "Asia/Kolkata", "climate": "composite", "t_mean": 34.0, "t_amp": 8.5, "date": "2026-05-20"},
    "mumbai": {"lat": 19.0760, "lon": 72.8777, "tz": "Asia/Kolkata", "climate": "tropical_humid", "t_mean": 30.0, "t_amp": 4.5, "date": "2026-05-15"},
    "chennai": {"lat": 13.0827, "lon": 80.2707, "tz": "Asia/Kolkata", "climate": "tropical_humid", "t_mean": 32.5, "t_amp": 5.5, "date": "2026-05-20"},
    "hyderabad": {"lat": 17.3850, "lon": 78.4867, "tz": "Asia/Kolkata", "climate": "hot_dry", "t_mean": 32.0, "t_amp": 7.5, "date": "2026-05-15"},
    "pune": {"lat": 18.5204, "lon": 73.8567, "tz": "Asia/Kolkata", "climate": "temperate", "t_mean": 28.0, "t_amp": 7.0, "date": "2026-05-15"},
    "tier2_baseline": {"lat": 23.2599, "lon": 77.4126, "tz": "Asia/Kolkata", "climate": "composite", "t_mean": 31.0, "t_amp": 7.5, "date": "2026-05-15"},
    "us_national_avg": {"lat": 39.8283, "lon": -98.5795, "tz": "America/Chicago", "climate": "composite", "t_mean": 24.5, "t_amp": 7.0, "date": "2026-07-15"},
    "us_high_cost": {"lat": 37.7749, "lon": -122.4194, "tz": "America/Los_Angeles", "climate": "temperate", "t_mean": 19.0, "t_amp": 5.0, "date": "2026-07-15"},
    "san_francisco": {"lat": 37.7749, "lon": -122.4194, "tz": "America/Los_Angeles", "climate": "temperate", "t_mean": 19.0, "t_amp": 5.0, "date": "2026-07-15"},
    "us_moderate": {"lat": 33.7490, "lon": -84.3880, "tz": "America/New_York", "climate": "tropical_humid", "t_mean": 27.5, "t_amp": 6.0, "date": "2026-07-15"},
    "us_hot_dry": {"lat": 33.4484, "lon": -112.0740, "tz": "America/Phoenix", "climate": "hot_dry", "t_mean": 35.5, "t_amp": 8.5, "date": "2026-07-15"},
    "us_cold_north": {"lat": 41.8781, "lon": -87.6298, "tz": "America/Chicago", "climate": "cold_temperate", "t_mean": 22.0, "t_amp": 6.0, "date": "2026-07-15"},
    "new_york": {"lat": 40.7128, "lon": -74.0060, "tz": "America/New_York", "climate": "cold_temperate", "t_mean": 24.0, "t_amp": 6.0, "date": "2026-07-15"},
    "london": {"lat": 51.5074, "lon": -0.1278, "tz": "Europe/London", "climate": "cold_temperate", "t_mean": 18.5, "t_amp": 5.0, "date": "2026-07-15"},
}

_CLIMATE_ZONE_FALLBACK: dict[str, dict[str, Any]] = {
    "hot_dry": {"lat": 26.9124, "lon": 75.7873, "tz": "Asia/Kolkata", "t_mean": 34.0, "t_amp": 8.5, "date": "2026-05-15"},
    "tropical_humid": {"lat": 13.0827, "lon": 80.2707, "tz": "Asia/Kolkata", "t_mean": 31.0, "t_amp": 5.0, "date": "2026-05-15"},
    "composite": {"lat": 28.6139, "lon": 77.2090, "tz": "Asia/Kolkata", "t_mean": 32.0, "t_amp": 7.5, "date": "2026-05-15"},
    "temperate": {"lat": 12.9716, "lon": 77.5946, "tz": "Asia/Kolkata", "t_mean": 26.0, "t_amp": 6.5, "date": "2026-05-15"},
    "tropical_moderate": {"lat": 12.9716, "lon": 77.5946, "tz": "Asia/Kolkata", "t_mean": 26.5, "t_amp": 6.5, "date": "2026-05-15"},
    "cold_temperate": {"lat": 41.8781, "lon": -87.6298, "tz": "America/Chicago", "t_mean": 21.0, "t_amp": 6.0, "date": "2026-07-15"},
}


def solve_iso13790_5r1c_hourly(
    *,
    t_ext_c: np.ndarray,
    solar_gain_w: np.ndarray,
    internal_gain_w: np.ndarray,
    floor_area_m2: float,
    h_tr_w: float = 25.0,
    h_tr_em: float = 60.0,
    h_tr_is: float = 345.0,
    h_tr_ms: float = 910.0,
    h_ve: float = 40.0,
    cm_j_per_k: float = 165_000.0,
    t_init_c: float = 24.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean-room NumPy ISO 13790 5R1C transient hourly RC solver (zero GPL dependencies)."""
    n = len(t_ext_c)
    t_air = np.zeros(n, dtype=np.float64)
    t_op = np.zeros(n, dtype=np.float64)
    t_mass = np.zeros(n, dtype=np.float64)

    dt = 3600.0
    a_m = max(10.0, floor_area_m2 * 2.5)
    a_t = max(20.0, floor_area_m2 * 4.5)
    h_tr_ms_eff = max(h_tr_ms, 9.1 * a_m)
    h_tr_is_eff = max(h_tr_is, 3.45 * a_t)

    h_tr_1 = 1.0 / (1.0 / max(1e-3, h_ve) + 1.0 / h_tr_is_eff)
    h_tr_2 = h_tr_1 + h_tr_w
    h_tr_3 = 1.0 / (1.0 / h_tr_2 + 1.0 / h_tr_ms_eff)

    tm_prev = t_init_c
    for h in range(n):
        phi_ia = 0.5 * internal_gain_w[h]
        phi_m = (a_m / a_t) * (0.5 * internal_gain_w[h] + solar_gain_w[h])
        phi_st = (1.0 - a_m / a_t - h_tr_w / (9.1 * a_t)) * (
            0.5 * internal_gain_w[h] + solar_gain_w[h]
        )

        te = float(t_ext_c[h])
        phi_m_tot = (
            phi_m
            + h_tr_em * te
            + h_tr_3 * (phi_st + h_tr_w * te + h_tr_1 * (phi_ia / max(1e-3, h_ve) + te)) / h_tr_2
        )
        tm_next = (
            tm_prev * (cm_j_per_k / dt - 0.5 * (h_tr_3 + h_tr_em)) + phi_m_tot
        ) / (cm_j_per_k / dt + 0.5 * (h_tr_3 + h_tr_em))
        tm = 0.5 * (tm_prev + tm_next)
        tm_prev = tm_next

        ts = (h_tr_ms_eff * tm + phi_st + h_tr_w * te + h_tr_1 * (te + phi_ia / max(1e-3, h_ve))) / (
            h_tr_ms_eff + h_tr_w + h_tr_1
        )
        ta = (h_tr_is_eff * ts + h_ve * te + phi_ia) / (h_tr_is_eff + h_ve)
        top = 0.3 * ta + 0.7 * ts

        t_air[h] = ta
        t_op[h] = top
        t_mass[h] = tm

    return t_air, t_op, t_mass


def _resolve_location_and_weather(
    site: SiteSpec | None,
    latitude: float | None,
    longitude: float | None,
) -> tuple[float, float, str, str, str, float, float, str]:
    city_key = (site.city_index_key if site else "bengaluru").lower()
    climate_key = (site.climate_zone if site else "temperate").lower()

    if city_key in _CITY_CLIMATE_TABLE:
        cfg = _CITY_CLIMATE_TABLE[city_key]
        eff_climate = site.climate_zone if (site and site.climate_zone != "tropical_moderate") else str(cfg["climate"])
    else:
        cfg = _CLIMATE_ZONE_FALLBACK.get(climate_key, _CITY_CLIMATE_TABLE["bengaluru"])
        eff_climate = climate_key

    lat = float(latitude if latitude is not None else cfg["lat"])
    lon = float(longitude if longitude is not None else cfg["lon"])
    tz = str(cfg["tz"])
    t_mean = float(cfg["t_mean"])
    t_amp = float(cfg["t_amp"])
    design_date = str(cfg["date"])
    return lat, lon, tz, city_key, eff_climate, t_mean, t_amp, design_date


def verify_solar_thermal_5r1c(
    bim: RealizedBIM,
    *,
    site: SiteSpec | None = None,
    latitude: float | None = None,
    longitude: float | None = None,
    shgc: float = 0.35,
    glazing_u: float = 2.8,
) -> VerifierReport:
    t0 = time.perf_counter()
    errors: list[ToolRecoveryError] = []

    lat, lon, tz_name, city_key, climate_zone, t_mean, t_amp, design_date = _resolve_location_and_weather(
        site, latitude, longitude
    )
    north_deg = float(site.north_angle_deg) if site else 0.0

    loc = pvlib.location.Location(latitude=lat, longitude=lon, tz=tz_name)
    times = pd.date_range(f"{design_date} 00:00:00", periods=24, freq="1h", tz=tz_name)
    solpos = loc.get_solarposition(times)
    cs = loc.get_clearsky(times, model="ineichen")
    ghi = cs["ghi"].to_numpy(dtype=np.float64)

    # Space centroids for outward wall normal orientation
    space_centroids: dict[str, tuple[float, float]] = {}
    for sid, sp in bim.spaces.items():
        if len(sp.polygon_mm) >= 3:
            c = Polygon(sp.polygon_mm).centroid
            space_centroids[sid] = (float(c.x), float(c.y))

    chajja_mm = float(bim.exterior_spec.sunshade_chajja_mm) if bim.exterior_spec else 450.0
    direct_shade_mult = max(0.50, 1.0 - 0.35 * (chajja_mm / 1000.0))

    solar_gain = np.zeros(24, dtype=np.float64)
    total_win_m2 = 0.0
    win_azimuths: list[float] = []
    peak_poa_wm2 = 0.0

    for op in bim.openings.values():
        if op.opening_type not in {"window", "ventilator", "sliding_door"}:
            continue
        w = bim.walls.get(op.wall_id)
        if op.opening_type == "sliding_door" and w and w.left_space_id is not None and w.right_space_id is not None:
            continue
        a_m2 = (op.width_mm * op.height_mm) / 1_000_000.0
        total_win_m2 += a_m2

        surf_az = 180.0 - north_deg
        if w is not None:
            va, vb = get_wall_endpoints(bim, w)
            owner = w.left_space_id or w.right_space_id
            if owner and owner in bim.spaces and bim.spaces[owner].room_type == "ots":
                owner = w.right_space_id if owner == w.left_space_id else w.left_space_id
            if va and vb:
                dx, dy = float(vb.x_mm - va.x_mm), float(vb.y_mm - va.y_mm)
                elen = max(1.0, math.hypot(dx, dy))
                nx, ny = -dy / elen, dx / elen
                if owner and owner in space_centroids:
                    mx, my = (va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5
                    scx, scy = space_centroids[owner]
                    if (mx - scx) * nx + (my - scy) * ny < 0:
                        nx, ny = -nx, -ny
                # Clockwise from North (+Y): 0=N, 90=E, 180=S, 270=W
                az_plot = (90.0 - math.degrees(math.atan2(ny, nx))) % 360.0
                surf_az = (az_plot - north_deg) % 360.0

        win_azimuths.append(surf_az)
        poa = pvlib.irradiance.get_total_irradiance(
            surface_tilt=90.0,
            surface_azimuth=surf_az,
            solar_zenith=solpos["apparent_zenith"],
            solar_azimuth=solpos["azimuth"],
            dni=cs["dni"],
            ghi=cs["ghi"],
            dhi=cs["dhi"],
        )
        poa_dir = poa["poa_direct"].fillna(0.0).to_numpy(dtype=np.float64) * direct_shade_mult
        poa_diff = poa["poa_diffuse"].fillna(0.0).to_numpy(dtype=np.float64)
        poa_tot = poa_dir + poa_diff
        peak_poa_wm2 = max(peak_poa_wm2, float(np.max(poa_tot)))
        solar_gain += poa_tot * a_m2 * shgc

    total_floor_m2 = max(
        10.0, sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots")
    )
    if total_win_m2 <= 0.01:
        solar_gain = ghi * max(1.0, total_floor_m2 * 0.10) * shgc * 0.45
        peak_poa_wm2 = float(np.max(ghi)) * 0.45

    hrs = np.arange(24, dtype=np.float64)
    t_ext = t_mean + t_amp * np.sin((hrs - 9.0) * math.pi / 12.0)
    internal_gain = np.full(24, total_floor_m2 * 6.0, dtype=np.float64)

    t_air, t_op, _ = solve_iso13790_5r1c_hourly(
        t_ext_c=t_ext,
        solar_gain_w=solar_gain,
        internal_gain_w=internal_gain,
        floor_area_m2=total_floor_m2,
        h_tr_w=max(5.0, total_win_m2 * glazing_u),
        t_init_c=max(18.0, t_mean - 2.0),
    )

    peak_op = float(np.max(t_op))
    res = pmv_ppd_iso(tdb=peak_op, tr=peak_op, vr=0.25, rh=50.0, met=1.1, clo=0.5, limit_inputs=False)
    pmv_val = float(res.pmv)
    ppd_val = float(res.ppd)

    if abs(pmv_val) > 1.5:
        errors.append(
            make_recovery_error(
                "THERMAL_OVERHEATING_PMV",
                blocking=False,
                measured_value=round(pmv_val, 2),
                required_value=1.5,
                recovery_hint=(
                    f"Peak operative temp {peak_op:.1f}C in {city_key} yields PMV={pmv_val:.2f}. "
                    "Add exterior shading, lower glazing SHGC, or increase night-purge ventilation."
                ),
            )
        )

    mean_az = round(sum(win_azimuths) / len(win_azimuths), 1) if win_azimuths else round((180.0 - north_deg) % 360.0, 1)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return VerifierReport(
        verifier_name="solar_thermal_5r1c",
        passed=True,
        elapsed_ms=elapsed_ms,
        blocking_count=0,
        warning_count=len(errors),
        metrics={
            "city_index_key": city_key,
            "climate_zone": climate_zone,
            "latitude": round(lat, 4),
            "longitude": round(lon, 4),
            "north_angle_deg": round(north_deg, 1),
            "mean_window_azimuth_deg": mean_az,
            "peak_solar_elevation_deg": round(float(solpos["apparent_elevation"].max()), 1),
            "peak_ghi_wm2": round(float(ghi.max()), 1),
            "peak_poa_wm2": round(peak_poa_wm2, 1),
            "peak_operative_temp_c": round(peak_op, 2),
            "peak_air_temp_c": round(float(np.max(t_air)), 2),
            "pmv": round(pmv_val, 2),
            "ppd_pct": round(ppd_val, 1),
        },
        errors=errors,
    )
