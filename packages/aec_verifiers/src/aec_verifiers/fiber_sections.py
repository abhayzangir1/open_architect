"""Tier-1.5 Arbitrary Polygonal RC Fiber Section P-Mx-My Analyzer via mapbox-earcut 2.1.0."""
from __future__ import annotations

import math
import time

import mapbox_earcut as earcut
import numpy as np

from aec_verifiers.common import VerifierReport, make_recovery_error


def evaluate_rc_fiber_section_pmm(
    polygon_mm: list[tuple[float, float]],
    rebar_bars_mm: list[tuple[float, float, float]],  # (x_mm, y_mm, dia_mm)
    *,
    fck_mpa: float = 25.0,
    fy_mpa: float = 500.0,
    p_applied_kn: float = 800.0,
    mx_applied_knm: float = 45.0,
    my_applied_knm: float = 25.0,
    neutral_axis_angle_rad: float = 0.0,
    c_depth_mm: float = 160.0,
) -> VerifierReport:
    """Triangulate arbitrary polygonal concrete cross-section with mapbox-earcut and integrate Whitney/fiber P-Mx-My."""
    t0 = time.perf_counter()
    pts = np.asarray(polygon_mm, dtype=np.float64)
    rings = np.array([len(pts)], dtype=np.uint32)
    tri_idx = earcut.triangulate_float64(pts, rings)
    tris = tri_idx.reshape(-1, 3)

    cx0 = float(np.mean(pts[:, 0]))
    cy0 = float(np.mean(pts[:, 1]))
    ux, uy = math.cos(neutral_axis_angle_rad), math.sin(neutral_axis_angle_rad)

    # Rotate coordinates so bending axis is aligned with local depth
    proj = (pts[:, 0] - cx0) * ux + (pts[:, 1] - cy0) * uy
    y_max = float(np.max(proj))

    # Integrate concrete triangles in compression zone (depth <= 0.8 * c_depth_mm)
    fc_design = 0.446 * fck_mpa  # IS 456 design stress block (0.67 * fck / 1.5)
    a_limit = 0.8 * c_depth_mm
    p_conc_n = 0.0
    mx_conc_nmm = 0.0
    my_conc_nmm = 0.0

    for i0, i1, i2 in tris:
        p0, p1, p2 = pts[i0], pts[i1], pts[i2]
        area = 0.5 * abs(
            (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1])
        )
        xc = (p0[0] + p1[0] + p2[0]) / 3.0 - cx0
        yc = (p0[1] + p1[1] + p2[1]) / 3.0 - cy0
        depth = y_max - (xc * ux + yc * uy)
        if depth <= a_limit:
            f_n = fc_design * area
            p_conc_n += f_n
            mx_conc_nmm += f_n * yc
            my_conc_nmm += f_n * xc

    # Rebar fibers (Es = 200,000 MPa, eps_cu = 0.0035, fyd = 0.87 * fy)
    fyd = 0.87 * fy_mpa
    p_st_n = 0.0
    mx_st_nmm = 0.0
    my_st_nmm = 0.0
    for bx, by, dia in rebar_bars_mm:
        dx = bx - cx0
        dy = by - cy0
        d_i = y_max - (dx * ux + dy * uy)
        eps = 0.0035 * (c_depth_mm - d_i) / max(1.0, c_depth_mm)
        sig = max(-fyd, min(fyd, eps * 200_000.0))
        a_bar = math.pi * ((dia * 0.5) ** 2)
        f_bar = sig * a_bar
        p_st_n += f_bar
        mx_st_nmm += f_bar * dy
        my_st_nmm += f_bar * dx

    p_cap_kn = (p_conc_n + p_st_n) / 1000.0
    mx_cap_knm = abs(mx_conc_nmm + mx_st_nmm) / 1_000_000.0
    my_cap_knm = abs(my_conc_nmm + my_st_nmm) / 1_000_000.0

    # Bresler-style biaxial interaction utilization ratio
    util = (
        (abs(mx_applied_knm) / max(1.0, mx_cap_knm)) ** 1.15
        + (abs(my_applied_knm) / max(1.0, my_cap_knm)) ** 1.15
        + (0.15 * max(0.0, p_applied_kn - p_cap_kn) / max(1.0, p_cap_kn))
    )
    errors = []
    if util > 1.0:
        errors.append(
            make_recovery_error(
                "BIAXIAL_PMM_OVERSTRESS",
                blocking=True,
                measured_value=round(util, 3),
                required_value=1.0,
                recovery_hint=f"Fiber P-Mx-My utilization {util:.2f} > 1.0; increase section size or rebar.",
            )
        )

    return VerifierReport(
        verifier_name="fiber_sections",
        passed=len(errors) == 0,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        blocking_count=len(errors),
        metrics={
            "triangles": len(tris),
            "p_cap_kn": round(float(p_cap_kn), 2),
            "mx_cap_knm": round(float(mx_cap_knm), 2),
            "my_cap_knm": round(float(my_cap_knm), 2),
            "utilization": round(float(util), 3),
        },
        errors=errors,
    )
