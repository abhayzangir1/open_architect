"""Stress Suite, Open Client-Brief Suite, Independent Agent-as-Judge Rubric & Static Zero-Stub Audit."""
from __future__ import annotations

import asyncio
import math
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from aec_agents import StudioCrew
from aec_core.ir.arrangement_dcel import (
    verify_level_connectivity,
    verify_multifloor_stair_connectivity,
)
from aec_core.ir.schema import RealizedBIM, SiteSpec
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from aec_verifiers import (
    estimate_boq_and_carbon,
    verify_airflow_and_acoustics,
    verify_clearance_raycast,
    verify_mep_and_fire_tier1,
    verify_spatial_and_code,
    verify_structural_tier1,
    verify_vastu_and_daylight,
)
from shapely.geometry import Polygon, box
from starlette.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent


def evaluate_independent_judge_rubric(bim: RealizedBIM, site: SiteSpec) -> dict[str, Any]:
    """Independent black-box Agent-as-Judge evaluator scoring 5 architectural quality dimensions (0-100 each)."""
    rep_sc = verify_spatial_and_code(bim, site=site)
    rep_cl = verify_clearance_raycast(bim)
    rep_st = verify_structural_tier1(bim)
    rep_mp = verify_mep_and_fire_tier1(bim)
    rep_vd = verify_vastu_and_daylight(bim, site=site)
    rep_air = verify_airflow_and_acoustics(bim)
    rep_boq = estimate_boq_and_carbon(bim, site=site)

    all_reports = [rep_sc, rep_cl, rep_st, rep_mp, rep_vd, rep_air, rep_boq]
    blocking_errors = [f"{r.verifier_name}:{e.code}" for r in all_reports for e in r.errors if e.blocking]

    # 1. Room Proportions (area, min inscribed width, aspect ratio <= 3.5)
    prop_score = 100.0
    habitable_types = {"living", "dining", "master_bedroom", "bedroom", "study", "kitchen"}
    for sp in bim.spaces.values():
        if sp.room_type == "ots":
            continue
        if sp.room_type in habitable_types and len(sp.polygon_mm) >= 3:
            poly = Polygon(sp.polygon_mm)
            mrr = poly.minimum_rotated_rectangle
            mcoords = list(mrr.exterior.coords)[:-1] if hasattr(mrr, "exterior") and not mrr.is_empty else []
            if len(mcoords) >= 4:
                e1 = math.hypot(mcoords[1][0] - mcoords[0][0], mcoords[1][1] - mcoords[0][1])
                e2 = math.hypot(mcoords[2][0] - mcoords[1][0], mcoords[2][1] - mcoords[1][1])
                max_span = max(e1, e2)
                eff_w = float(sp.min_inscribed_width_mm or min(e1, e2))
            else:
                b = poly.bounds
                max_span = max(b[2] - b[0], b[3] - b[1])
                eff_w = float(sp.min_inscribed_width_mm or min(b[2] - b[0], b[3] - b[1]))
            ar = max_span / max(1.0, eff_w)
            if ar > 4.0:
                prop_score -= 25.0
            elif ar > 3.5:
                prop_score -= 10.0
    for e in rep_sc.errors:
        if e.code in {"MIN_ROOM_AREA", "MIN_KITCHEN_AREA", "MIN_BATH_AREA", "MIN_ROOM_WIDTH", "MIN_CORRIDOR_WIDTH", "HABITABLE_ROOM_PROPORTION_SKEWED"}:
            prop_score -= 20.0 if e.blocking else 5.0

    # 2. Stair Connectivity
    stair_score = 100.0
    for lv_id in bim.levels:
        lv_sp = {sid: sp for sid, sp in bim.spaces.items() if sp.level_id == lv_id}
        lv_w = {wid: w for wid, w in bim.walls.items() if w.level_id == lv_id}
        lv_op = {oid: op for oid, op in bim.openings.items() if op.wall_id in lv_w}
        ok_c, bad = verify_level_connectivity(lv_sp, lv_w, lv_op, cores=bim.cores or None)
        if not ok_c:
            stair_score -= 25.0 * len(bad)
    if len(bim.levels) >= 2:
        if not bim.cores:
            stair_score -= 50.0
        else:
            mf_errs = verify_multifloor_stair_connectivity(bim)
            stair_score -= 25.0 * len(mf_errs)
            for core in bim.cores.values():
                cpoly = box(
                    core.x_mm - core.width_mm * 0.5,
                    core.y_mm - core.length_mm * 0.5,
                    core.x_mm + core.width_mm * 0.5,
                    core.y_mm + core.length_mm * 0.5,
                )
                for lv in bim.levels.values():
                    if lv.floor_index > 0:
                        has_cov = any(
                            sv.level_id == lv.level_id
                            and sv.reason == "stairwell"
                            and len(sv.polygon_mm) >= 3
                            and (cpoly.intersection(Polygon(sv.polygon_mm)).area / max(1.0, cpoly.area)) >= 0.70
                            for sv in bim.slab_voids.values()
                        )
                        if not has_cov:
                            stair_score -= 20.0
    for e in rep_sc.errors:
        if e.code.startswith("STAIR_") or e.code == "DOOR_STAIR_CLASH":
            stair_score -= 20.0

    # 3. Windows & Airflow
    air_score = 100.0
    ots_ids = {sid for sid, sp in bim.spaces.items() if sp.room_type == "ots"}
    for op in bim.openings.values():
        if op.opening_type in {"window", "ventilator"} and op.wall_id in bim.walls:
            w = bim.walls[op.wall_id]
            is_ext_or_ots = (
                w.left_space_id is None
                or w.right_space_id is None
                or w.left_space_id in ots_ids
                or w.right_space_id in ots_ids
            )
            if not is_ext_or_ots:
                air_score -= 30.0
    for e in rep_air.errors:
        if e.blocking:
            air_score -= 25.0
        elif e.code == "LOW_NATURAL_VENTILATION_ACH":
            air_score -= 8.0
    if float(rep_air.metrics.get("mean_ach", 0.0)) < 1.5:
        air_score -= 10.0

    # 4. Parcel Fit
    parcel_score = 100.0
    plot_poly = Polygon(site.plot_polygon_mm) if len(site.plot_polygon_mm) >= 3 else Polygon()
    if plot_poly.is_valid and plot_poly.area > 0:
        for sp in bim.spaces.values():
            if sp.room_type != "ots" and len(sp.polygon_mm) >= 3 and not plot_poly.buffer(50.0).covers(Polygon(sp.polygon_mm)):
                parcel_score -= 35.0
        if plot_poly.area / 1_000_000.0 >= 1000.0 and not any(lf.kind == "tree" for lf in bim.landscape_features):
            parcel_score -= 15.0
    for e in rep_sc.errors:
        if e.code in {"PLOT_BOUNDARY_EXCEEDED", "SETBACK_VIOLATION", "FAR_EXCEEDED", "GROUND_COVERAGE_EXCEEDED"}:
            parcel_score -= 30.0

    # 5. Code & Cost Readiness
    code_score = 100.0 - 25.0 * len(blocking_errors)
    if float(rep_boq.metrics.get("estimated_cost", 0.0)) <= 0.0:
        code_score -= 20.0

    scores = {
        "room_proportions": max(0.0, round(prop_score, 1)),
        "stair_connectivity": max(0.0, round(stair_score, 1)),
        "windows_airflow": max(0.0, round(air_score, 1)),
        "parcel_fit": max(0.0, round(parcel_score, 1)),
        "code_cost_readiness": max(0.0, round(code_score, 1)),
    }
    return {
        "scores": scores,
        "blocking_errors": blocking_errors,
        "mean_ach": rep_air.metrics.get("mean_ach"),
        "cross_ventilation_pct": rep_air.metrics.get("cross_ventilation_pct"),
    }


@pytest.mark.asyncio
async def test_stress_concurrent_http_cas_bursts_5floor_and_extreme_aspect_plots(tmp_path: Path):
    """Stress test: concurrent HTTP reads, rapid CAS edit/undo/redo bursts, 5-floor complex program, and extreme plot ratios."""
    ws = tmp_path / "stress_ws"
    rt = await create_studio_runtime(ws)
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)

        # 1. 5-floor complex program (staying within height cap & HVAC plenum limits)
        with TestClient(app) as tc:
            g5 = tc.post(
                "/api/generate",
                json={
                    "plot_width_m": 12.0,
                    "plot_depth_m": 11.0,
                    "num_floors": 5,
                    "bhk": 3,
                    "has_stilt_parking": True,
                    "floor_to_floor_mm": 2950,
                    "dcr_pack_id": "in_delhi_ubbl_res",
                },
            )
            assert g5.status_code == 200 and g5.json()["ok"] is True
            st5 = tc.get("/api/state").json()
            assert len(st5["levels"]) == 5
            assert len(st5["slab_voids"]) >= 4
            ver5 = tc.get("/api/verifiers").json()["reports"]
            assert sum(r["blocking_count"] for r in ver5) == 0, f"5-floor blockers: {ver5}"
            assert tc.get("/api/export/glb").content[:4] == b"glTF"
            assert b"IFC4X3" in tc.get("/api/export/ifc").content

            # 2. Rapid CAS edit / undo / redo burst (8 rounds)
            themes = ["warm_modern", "minimalist_nordic", "tropical_courtyard", "luxury_dark"]
            for idx in range(8):
                r_patch = tc.post(
                    "/api/edit/patch",
                    json={"op": "update_style", "payload": {"theme_id": themes[idx % len(themes)]}},
                )
                assert r_patch.status_code == 200 and r_patch.json()["ok"] is True
                rev_after = r_patch.json()["rev_sha256"]
                r_undo = tc.post("/api/edit/undo")
                assert r_undo.status_code == 200 and r_undo.json()["rev_sha256"] != rev_after
                r_redo = tc.post("/api/edit/redo")
                assert r_redo.status_code == 200 and r_redo.json()["rev_sha256"] == rev_after

            aud = tc.get("/api/audit").json()
            assert aud["audit_chain_valid"] is True and aud["event_count"] >= 10

            # 3. Extreme plot aspect ratios (6m x 22m & 55m x 35m)
            for pw, pd, nfl, bhk in ((6.0, 22.0, 2, 2), (55.0, 35.0, 2, 4)):
                gx = tc.post("/api/generate", json={"plot_width_m": pw, "plot_depth_m": pd, "num_floors": nfl, "bhk": bhk})
                assert gx.status_code == 200 and gx.json()["ok"] is True, f"Extreme ratio {pw}x{pd} failed: {gx.text}"
                vx = tc.get("/api/verifiers").json()["reports"]
                assert sum(r["blocking_count"] for r in vx) == 0, f"Blockers on {pw}x{pd}: {vx}"

        # 4. Concurrent async HTTP requests
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as ac:
            endpoints = [
                "/api/state",
                "/api/verifiers",
                "/api/audit",
                "/api/connectors",
                "/api/model.glb",
                "/api/branches",
            ]
            responses = await asyncio.gather(*(ac.get(ep) for ep in endpoints * 3))
            assert all(r.status_code == 200 for r in responses)
    finally:
        rt.geom_worker.close()
        rt.db.close()


@pytest.mark.asyncio
async def test_open_suite_10_unseen_briefs_and_independent_judge_rubric(tmp_path: Path):
    """Open Test Suite + Independent Agent-as-Judge Rubric across 10 diverse unseen client briefs (>=80/100 each, 0 blockers)."""
    briefs = [
        ("constrained_tiny_lot", "Design a 2BHK 3-storey home on a compact 5.5m x 9m urban plot"),
        ("oversized_estate", "Design a 4BHK luxury courtyard villa on a 180m x 120m estate plot, 2 floors"),
        ("multigen_3storey", "Design a 3-storey 4BHK multi-generational home with study and stilt parking on 15m x 14m plot"),
        ("courtyard_villa", "Design a 2-floor 3BHK tropical courtyard villa on 16m x 14m plot"),
        ("specialty_cafe", "Design a specialty coffee shop and bakery cafe on 14m x 11m commercial plot, 1 floor"),
        ("clinic_office", "Design a modern medical clinic and coworking office on 16m x 12m plot, 2 floors"),
        ("cross_vent_home", "Design a naturally cross-ventilated 3BHK single-storey residence on 16m x 12m plot"),
        ("narrow_deep_lot", "Design a 2BHK 2-floor home on narrow deep 6m x 22m plot"),
        ("large_nordic_villa", "Design a 4BHK 2-floor villa with pitched roof and Nordic minimalist theme on 55m x 35m plot"),
        ("compact_stilt_duplex", "Design a compact 2BHK 2-storey home with stilt parking on 9m x 12m plot"),
    ]

    for slug, prompt in briefs:
        ws = tmp_path / f"open_{slug}"
        rt = await create_studio_runtime(ws)
        try:
            crew = StudioCrew(workspace_dir=ws, bus=rt.bus, monty=rt.monty)
            bstate = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            init_bim = rt.scene_dag.get_bim(bstate.head_rev_sha256)  # type: ignore[union-attr]
            out = await crew.run_cycle(
                branch_id=rt.branch_id,
                rev_sha256=bstate.head_rev_sha256,
                current_bim=init_bim,
                site=rt.site,
                update_site_cb=lambda s, _rt=rt: setattr(_rt, "site", s),
                user_prompt=prompt,
                include_som_vision=False,
            )
            assert out.ok is True, f"Brief '{slug}' StudioCrew failed: {out.reply}"
            head = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            final_bim = rt.scene_dag.get_bim(head.head_rev_sha256)  # type: ignore[union-attr]
            assert len(final_bim.spaces) >= 2, f"Brief '{slug}' produced too few spaces"

            judgement = evaluate_independent_judge_rubric(final_bim, rt.site)
            assert judgement["blocking_errors"] == [], (
                f"Brief '{slug}' had blocking violations: {judgement['blocking_errors']}"
            )
            for dim, val in judgement["scores"].items():
                assert val >= 80.0, f"Brief '{slug}' failed rubric dimension '{dim}' ({val} < 80): {judgement}"
        finally:
            rt.geom_worker.close()
            rt.db.close()


def test_static_zero_stub_audit():
    """Static Zero-Stub Audit: scan packages/, apps/studio_web/src/, and apps/desktop_tauri/src/ for stub/placeholder markers."""
    scan_roots = [
        (REPO_ROOT / "packages", {".py"}),
        (REPO_ROOT / "apps" / "studio_web" / "src", {".ts", ".tsx"}),
        (REPO_ROOT / "apps" / "desktop_tauri" / "src", {".rs"}),
    ]
    pattern = re.compile(r"\bcoming\s+soon\b|\bNotImplementedError\b", re.IGNORECASE)
    hits: list[str] = []

    for root, exts in scan_roots:
        assert root.exists(), f"Expected production directory missing: {root}"
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix not in exts:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), 1):
                if pattern.search(line):
                    hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}")

    assert not hits, "Production stub/placeholder markers detected:\n" + "\n".join(hits)
