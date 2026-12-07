"""Phase 4 Verification Tests: Tier-2 Real-BIM Physics Decks, Honest Solver Status, Blender Companion & 260-Scenario Benchmark."""
from __future__ import annotations

import shutil
from pathlib import Path

from aec_core.ir import IntentGraph, LevelBand, RealizedBIM, RoomIntent, SiteSpec, SpaceVolume
from aec_core.solver import compile_intent_to_bim
from aec_rlvr import run_benchmark_260
from aec_tier2 import (
    Tier2JobJournal,
    generate_calculix_inp,
    generate_contam_prj,
    generate_energyplus_idf,
    render_glb_via_blender_or_fallback,
)


def test_tier2_physics_pack_and_blender_companion(tmp_path: Path):
    bim = RealizedBIM(
        levels={"L0": LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3100)},
        spaces={
            "living": SpaceVolume(
                space_id="living",
                label="Living",
                room_type="living",
                level_id="L0",
                polygon_mm=[(0, 0), (5000, 0), (5000, 4000), (0, 4000)],
                area_sqm=20.0,
            )
        },
    )
    idf = generate_energyplus_idf(bim, tmp_path / "in.idf")
    idf_txt = idf.read_text(encoding="utf-8")
    assert "Building,AgenticAECStudio" in idf_txt
    assert "BuildingSurface:Detailed" in idf_txt

    inp = generate_calculix_inp(bim, tmp_path / "model.inp")
    assert "*SHELL SECTION" in inp.read_text(encoding="utf-8")

    journal = Tier2JobJournal(tmp_path / "tier2_jobs")
    j_ep = journal.submit_and_run(bim, "energyplus")
    expected_ep = "completed" if shutil.which("energyplus") else "deck_generated_native_unavailable"
    assert j_ep.status == expected_ep and (tmp_path / "tier2_jobs" / j_ep.job_id / "job.json").exists()

    j_ccx = journal.submit_and_run(bim, "calculix")
    expected_ccx = "completed" if shutil.which("ccx") else "deck_generated_native_unavailable"
    assert j_ccx.status == expected_ccx

    j_rad = journal.submit_and_run(bim, "radiance")
    expected_rad = "completed" if shutil.which("rtrace") else "deck_generated_native_unavailable"
    assert j_rad.status == expected_rad and (tmp_path / "tier2_jobs" / j_rad.job_id / "scene.rad").exists()

    j_cnt = journal.submit_and_run(bim, "contam")
    expected_cnt = "completed" if shutil.which("contamx3") else "deck_generated_native_unavailable"
    assert j_cnt.status == expected_cnt and (tmp_path / "tier2_jobs" / j_cnt.job_id / "airflow.prj").exists()

    render_res = render_glb_via_blender_or_fallback(tmp_path / "fake.glb", tmp_path / "out.png")
    assert render_res["ok"] is True


def test_tier2_real_bim_calculix_idf_contam_decks(tmp_path: Path):
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (14000, 0), (14000, 16000), (0, 16000)],
        num_floors=2,
        city_index_key="delhi_ncr",
        north_angle_deg=30.0,
    )
    intent = IntentGraph(
        project_name="RealBIM Tier2 Deck Check",
        rooms={
            "living": RoomIntent(room_id="living", label="Living", room_type="living", floor_index=0, target_area_sqm=20.0, min_width_m=3.2, adjacent_to=["kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=9.0, min_width_m=2.2, adjacent_to=["living"]),
            "bed1": RoomIntent(room_id="bed1", label="Master", room_type="master_bedroom", floor_index=1, target_area_sqm=16.0, min_width_m=3.0, adjacent_to=["bath1"]),
            "bath1": RoomIntent(room_id="bath1", label="Bath", room_type="bathroom", floor_index=1, target_area_sqm=3.6, min_width_m=1.4, adjacent_to=["bed1"], requires_exterior_light=False),
        },
    )
    bim = compile_intent_to_bim(intent, site)

    inp_txt = generate_calculix_inp(bim, tmp_path / "real.inp").read_text(encoding="utf-8")
    assert "*ELEMENT, TYPE=S4, ELSET=SLAB" in inp_txt
    assert "*ELEMENT, TYPE=B31, ELSET=COLS" in inp_txt
    assert "*ELEMENT, TYPE=B31, ELSET=BEAMS" in inp_txt
    assert "0.150" in inp_txt or "0.175" in inp_txt

    idf_txt = generate_energyplus_idf(bim, tmp_path / "real.idf", site=site).read_text(encoding="utf-8")
    assert "Site:Location,Delhi_IND" in idf_txt
    assert "Building,AgenticAECStudio,30.0" in idf_txt
    assert "FenestrationSurface:Detailed" in idf_txt

    prj_txt = generate_contam_prj(bim, tmp_path / "real.prj").read_text(encoding="utf-8")
    assert "! airflow elements" in prj_txt
    assert "! airflow paths" in prj_txt
    assert "window_opening" in prj_txt


def test_benchmark_260_scenarios():
    summary = run_benchmark_260()
    assert summary.total_scenarios == 260
    assert summary.passed_scenarios == 260
    assert summary.anti_hack_blocked == 1
    assert summary.adversarial_checks_total >= 8
    assert summary.adversarial_checks_caught == summary.adversarial_checks_total
