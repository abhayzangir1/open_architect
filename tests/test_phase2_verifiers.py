"""Phase 2 Verification Tests: Tier-1 (<400ms), Tier-1.5 Multi-Discipline, and Out-of-Process CAD/BIM Worker."""
from __future__ import annotations

from pathlib import Path

from aec_core.ir import LevelBand, OpeningHost, RealizedBIM, SiteSpec
from aec_core.ir.arrangement_dcel import compile_arrangement_level
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_geometry_worker import (
    GeometryWorkerClient,
    assert_occt_only_ifcopenshell,
    validate_ifc_against_ids,
)
from aec_verifiers import (
    ClashingBox,
    cracked_effective_thickness_m,
    estimate_boq_and_carbon,
    evaluate_rc_fiber_section_pmm,
    load_code_pack,
    route_mep_3d_astar,
    verify_airflow_and_acoustics,
    verify_clearance_raycast,
    verify_federated_clashes,
    verify_foundation_winkler_and_piles,
    verify_hvac_duct_and_plenum,
    verify_lateral_rsa_and_wind,
    verify_mep_and_fire_tier1,
    verify_solar_thermal_5r1c,
    verify_spatial_and_code,
    verify_structural_tier1,
)


def _sample_compliant_bim() -> tuple[RealizedBIM, SiteSpec]:
    reg = SemanticSlugRegistry()
    lv = LevelBand(level_id="L0", label="Ground Floor", floor_index=0, z_base_mm=0, z_top_mm=3100)
    specs = [
        {
            "space_id": "living",
            "label": "Living Room",
            "room_type": "living",
            "polygon_mm": [(0, 0), (5000, 0), (5000, 4000), (0, 4000)],
        },
        {
            "space_id": "kitchen",
            "label": "Kitchen",
            "room_type": "kitchen",
            "polygon_mm": [(5000, 0), (8000, 0), (8000, 3000), (5000, 3000)],
        },
        {
            "space_id": "bed1",
            "label": "Bedroom 1",
            "room_type": "bedroom",
            "polygon_mm": [(0, 4000), (4000, 4000), (4000, 7500), (0, 7500)],
        },
        {
            "space_id": "bath1",
            "label": "Bathroom 1",
            "room_type": "bathroom",
            "polygon_mm": [(4000, 4000), (6200, 4000), (6200, 6200), (4000, 6200)],
        },
    ]
    spaces, verts, walls, ops = compile_arrangement_level(
        level=lv,
        space_specs=specs,
        door_pairs=[
            ("living", "kitchen", "room_door"),
            ("living", "bed1", "room_door"),
            ("bed1", "bath1", "bath_door"),
        ],
        registry=reg,
    )
    # Add exterior windows on living & bed1 so daylight WFR >= 10%
    ext_walls = [w for w in walls.values() if w.left_space_id == "living" and w.right_space_id is None]
    if ext_walls:
        w = ext_walls[0]
        ops["win_living_1"] = OpeningHost(
            opening_id="win_living_1",
            semantic_slug="win_l0_living_1",
            wall_id=w.wall_id,
            block_id="W_1800x1200",
            opening_type="window",
            u_pos=0.5,
            width_mm=1800,
            height_mm=1300,
            sill_mm=900,
        )
    bed_ext = [w for w in walls.values() if w.left_space_id == "bed1" and w.right_space_id is None]
    if bed_ext:
        w = bed_ext[0]
        ops["win_bed_1"] = OpeningHost(
            opening_id="win_bed_1",
            semantic_slug="win_l0_bed_1",
            wall_id=w.wall_id,
            block_id="W_1500x1200",
            opening_type="window",
            u_pos=0.5,
            width_mm=1500,
            height_mm=1200,
            sill_mm=900,
        )

    site = SiteSpec(
        plot_polygon_mm=[(-3000, -3000), (14000, -3000), (14000, 12000), (-3000, 12000)],
        dcr_pack_id="in_bbmp_res",
    )
    bim = RealizedBIM(
        levels={"L0": lv},
        vertices={"L0": verts},
        walls=walls,
        spaces=spaces,
        openings=ops,
    )
    return bim, site


def test_tier1_verifiers_and_code_packs():
    for cid in ("NBC_INDIA_2016", "BBMP_BANGALORE_2020", "UBBL_DELHI_2016", "IRC_2024", "IBC_2024"):
        pack = load_code_pack(cid)
        assert "habitable_room" in pack and "egress" in pack

    bim, site = _sample_compliant_bim()
    r_code = verify_spatial_and_code(bim, site=site)
    assert r_code.passed, r_code.errors

    r_clr = verify_clearance_raycast(bim)
    assert r_clr.passed, r_clr.errors

    # Verify cracked-thickness formula: t_eff = t * (0.25)^(1/3)
    assert abs(cracked_effective_thickness_m(0.15, 0.25) - 0.15 * (0.25 ** (1 / 3))) < 1e-6
    r_str = verify_structural_tier1(bim)
    assert r_str.passed, r_str.errors
    assert r_str.metrics["max_deflection_mm"] >= 0.0

    r_sol = verify_solar_thermal_5r1c(bim, site=site)
    assert r_sol.passed
    assert r_sol.metrics["peak_ghi_wm2"] > 500.0

    r_air = verify_airflow_and_acoustics(bim)
    assert r_air.passed
    assert r_air.metrics["mean_rt60_s"] > 0.0

    r_mep = verify_mep_and_fire_tier1(bim)
    assert r_mep.passed, r_mep.errors

    r_boq = estimate_boq_and_carbon(bim)
    assert r_boq.passed
    assert r_boq.metrics["embodied_carbon_tco2e"] > 0.0


def test_tier15_lateral_fiber_winkler_hvac_and_clash_astar():
    bim, _site = _sample_compliant_bim()
    r_lat = verify_lateral_rsa_and_wind(bim)
    assert r_lat.passed, r_lat.errors
    assert r_lat.metrics["cqc_base_shear_kn"] > 0.0

    # Fiber P-Mx-My 350x350mm RC column with 4x20mm corner bars
    poly = [(0.0, 0.0), (350.0, 0.0), (350.0, 350.0), (0.0, 350.0)]
    bars = [(45.0, 45.0, 20.0), (305.0, 45.0, 20.0), (305.0, 305.0, 20.0), (45.0, 305.0, 20.0)]
    r_fib = evaluate_rc_fiber_section_pmm(poly, bars, p_applied_kn=500.0, mx_applied_knm=30.0, my_applied_knm=15.0)
    assert r_fib.passed, r_fib.errors
    assert r_fib.metrics["triangles"] == 2

    r_geo = verify_foundation_winkler_and_piles(bim)
    assert r_geo.passed, r_geo.errors
    assert r_geo.metrics["safe_pile_capacity_kn"] > 100.0

    r_hvac = verify_hvac_duct_and_plenum(bim, ceiling_drop_mm=500)
    assert r_hvac.passed, r_hvac.errors

    # 3D Clash & A* rerouter
    beam = ClashingBox("BM_1", "STR", (1000, 1000, 2400), (5000, 1300, 2900), is_beam=True)
    duct_clash = ClashingBox("DUCT_1", "MEP", (2500, 500, 2550), (2900, 2000, 2700))
    r_clash = verify_federated_clashes([beam, duct_clash])
    assert not r_clash.passed
    assert r_clash.errors[0].code == "DISCIPLINE_3D_CLASH"
    assert "middle-third" in r_clash.errors[0].recovery_hint

    path = route_mep_3d_astar((2700, 300, 2550), (2700, 2400, 2550), [beam])
    assert len(path) >= 3


def test_geometry_worker_ifc_glb_step_dxf_typst_and_ids(tmp_path: Path):
    assert_occt_only_ifcopenshell()
    bim, _site = _sample_compliant_bim()
    bim_dict = bim.model_dump(mode="json")

    client = GeometryWorkerClient()
    try:
        ping = client.call({"op": "ping"})
        assert ping["ok"] is True

        ifc_glb = client.call(
            {"op": "export_ifc_and_glb", "bim": bim_dict, "out_path": str(tmp_path / "model.ifc")}
        )
        assert ifc_glb["ok"] is True
        ifc_path = Path(ifc_glb["ifc_path"])
        glb_path = Path(ifc_glb["glb_path"])
        assert ifc_path.exists() and ifc_path.stat().st_size > 500
        assert glb_path.exists() and glb_path.read_bytes()[:4] == b"glTF"

        # Clean-room IDS 1.0 check with ifctester
        ids_xml = """<?xml version="1.0" encoding="UTF-8"?>
<ids:ids xmlns:ids="http://standards.buildingsmart.org/IDS" xmlns:xs="http://www.w3.org/2001/XMLSchema">
  <ids:info><ids:title>Studio Walls IDS</ids:title></ids:info>
  <ids:specifications>
    <ids:specification name="Walls must be IfcWall" ifcVersion="IFC4X3_ADD2">
      <ids:applicability minOccurs="1"><ids:entity><ids:name><ids:simpleValue>IFCWALL</ids:simpleValue></ids:name></ids:entity></ids:applicability>
      <ids:requirements/>
    </ids:specification>
  </ids:specifications>
</ids:ids>"""
        ids_res = validate_ifc_against_ids(ifc_path, ids_xml)
        assert ids_res["passed"] is True

        step_res = client.call(
            {"op": "export_step", "bim": bim_dict, "out_path": str(tmp_path / "model.step")}
        )
        assert step_res["ok"] is True and Path(step_res["path"]).stat().st_size > 200

        dxf_res = client.call(
            {"op": "export_dxf", "bim": bim_dict, "out_path": str(tmp_path / "plan.dxf")}
        )
        assert dxf_res["ok"] is True and Path(dxf_res["path"]).stat().st_size > 1000

        rep = verify_spatial_and_code(bim).to_dict()
        pdf_res = client.call(
            {
                "op": "compile_pdf",
                "bim": bim_dict,
                "title": "Agentic AEC Studio Calculation Dossier",
                "reports": [rep],
                "out_path": str(tmp_path / "calc_dossier.pdf"),
            }
        )
        assert pdf_res["ok"] is True
        assert Path(pdf_res["path"]).read_bytes()[:5] == b"%PDF-"
    finally:
        client.close()


def test_aec_verifiers_lazy_import_under_0_5s():
    import subprocess
    import sys

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import time; t0=time.perf_counter(); import aec_verifiers; dt=time.perf_counter()-t0; print(f'{dt:.4f}')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import_s = float(proc.stdout.strip().splitlines()[-1])
    assert import_s < 0.5, f"Cold import aec_verifiers took {import_s:.3f}s >= 0.5s"


def test_spatial_code_setbacks_custom_bylaws_and_stair_rules():
    from aec_core.ir import CoreAssembly, CustomBylawParams, SetbackOverride

    bim, site = _sample_compliant_bim()

    # 1. Setback breach via tight custom_bylaws (front_m=5.0 vs 3.0 available)
    strict_site = site.model_copy(
        update={
            "custom_bylaws": CustomBylawParams(
                max_ground_coverage_pct=65.0,
                max_far=2.0,
                max_height_m=15.0,
                setbacks=SetbackOverride(front_m=5.0, rear_m=2.0, left_m=1.5, right_m=1.5),
            )
        }
    )
    r_sb = verify_spatial_and_code(bim, site=strict_site)
    assert not r_sb.passed
    assert any(e.code == "SETBACK_VIOLATION" for e in r_sb.errors)

    # 2. Plot boundary overhang
    tiny_plot = site.model_copy(update={"plot_polygon_mm": [(0, 0), (6000, 0), (6000, 6000), (0, 6000)]})
    r_pb = verify_spatial_and_code(bim, site=tiny_plot)
    assert not r_pb.passed
    assert any(e.code == "PLOT_BOUNDARY_EXCEEDED" for e in r_pb.errors)

    # 3. Staircase riser / tread / flight-width violations
    bad_stair_bim = bim.model_copy(deep=True)
    bad_stair_bim.cores["st_bad"] = CoreAssembly(
        core_id="st_bad",
        kind="stair",
        stair_kind="dog_legged",
        x_mm=2000,
        y_mm=2000,
        width_mm=1400,  # flight width ~650mm < 1000mm
        length_mm=2400,
        floors=[0],
        riser_mm=230,   # > 190mm
        tread_mm=200,   # < 250mm
        num_risers=14,
    )
    r_st = verify_spatial_and_code(bad_stair_bim, site=site)
    assert not r_st.passed
    st_codes = {e.code for e in r_st.errors}
    assert {"STAIR_RISER_EXCEEDED", "STAIR_TREAD_TOO_NARROW", "STAIR_FLIGHT_WIDTH_NARROW"}.issubset(st_codes)


def test_vastu_readonly_proportional_center_and_diagonal_policy():
    from aec_core.ir import SpaceVolume
    from aec_verifiers import verify_vastu_and_daylight

    bim, site = _sample_compliant_bim()
    for sp in bim.spaces.values():
        sp.vastu_zone = "CENTER"  # sentinel value to verify pure read-only behavior

    r_vd = verify_vastu_and_daylight(bim, site=site)
    assert all(sp.vastu_zone == "CENTER" for sp in bim.spaces.values()), "Verifier must never mutate SpaceVolume!"
    assert r_vd.metrics["center_tolerance_mm"] >= 1200.0

    # Proportional CENTER scaling on 60x80m estate
    estate_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (60000, 0), (60000, 80000), (0, 80000)],
        north_angle_deg=45.0,
        diagonal_vastu_policy="align_north",
        vastu_mode="advisory",
    )
    estate_bim = RealizedBIM(
        spaces={
            "living": SpaceVolume(
                space_id="living",
                label="Living",
                room_type="living",
                polygon_mm=[(0, 0), (50000, 0), (50000, 60000), (0, 60000)],
                area_sqm=3000.0,
            ),
            "bath_inner": SpaceVolume(
                space_id="bath_inner",
                label="Inner Bath",
                room_type="bathroom",
                polygon_mm=[(28000, 31000), (31000, 31000), (31000, 34000), (28000, 34000)],
                area_sqm=9.0,
            ),
        }
    )
    r_est_north = verify_vastu_and_daylight(estate_bim, site=estate_site)
    assert r_est_north.metrics["center_tolerance_mm"] >= 7000.0
    assert r_est_north.metrics["space_sectors"]["bath_inner"] == "CENTER"

    r_est_plot = verify_vastu_and_daylight(
        estate_bim,
        site=estate_site.model_copy(update={"diagonal_vastu_policy": "align_plot"}),
    )
    assert r_est_north.metrics["effective_north_deg"] != r_est_plot.metrics["effective_north_deg"]


def test_airflow_windowless_habitable_blocks_and_cross_vent_and_aspect():
    bim, _site = _sample_compliant_bim()
    # Removing bedroom window must strictly FAIL airflow_orifice (no auto-pass facade!)
    bad = bim.model_copy(deep=True)
    bad.openings.pop("win_bed_1")
    r_bad = verify_airflow_and_acoustics(bad)
    assert not r_bad.passed
    assert any(e.code == "WINDOWLESS_HABITABLE_SPACE" and e.element_id == "bed1" for e in r_bad.errors)

    # Cross-ventilation with perpendicular window on living room
    cross = bim.model_copy(deep=True)
    ext_living = [
        w for w in cross.walls.values()
        if (w.left_space_id == "living" or w.right_space_id == "living")
        and (w.left_space_id is None or w.right_space_id is None)
        and w.wall_id != cross.openings["win_living_1"].wall_id
    ]
    if ext_living:
        cross.openings["win_living_2"] = OpeningHost(
            opening_id="win_living_2",
            wall_id=ext_living[0].wall_id,
            block_id="W_1200",
            opening_type="window",
            u_pos=0.5,
            width_mm=1200,
            height_mm=1200,
            sill_mm=900,
        )
    r_cross = verify_airflow_and_acoustics(cross)
    assert r_cross.passed
    assert r_cross.metrics["cross_ventilated_rooms"] >= 1


def test_clearance_swing_sign_stair_and_tight_furniture_overlap():
    from aec_core.ir import CoreAssembly, FurnitureItem

    bim, _site = _sample_compliant_bim()
    # Tight 55x55mm (3025 mm2) furniture overlap must be caught (>1500 mm2, no 8000 mm2 loophole)
    tight_ov = bim.model_copy(deep=True)
    tight_ov.furniture["f1"] = FurnitureItem(
        item_id="f1", space_id="living", level_id="L0", category="sofa", x_mm=2000, y_mm=2000, width_mm=1000, depth_mm=600
    )
    tight_ov.furniture["f2"] = FurnitureItem(
        item_id="f2", space_id="living", level_id="L0", category="coffee_table", x_mm=2000, y_mm=2545, width_mm=600, depth_mm=600
    )
    r_ov = verify_clearance_raycast(tight_ov)
    assert not r_ov.passed
    assert any(e.code == "FURNITURE_OVERLAP" for e in r_ov.errors)

    # Door swing_sign sensitivity + stair clash
    door_id = next(k for k, v in bim.openings.items() if v.opening_type == "room_door")
    stair_bim = bim.model_copy(deep=True)
    w_door = stair_bim.walls[stair_bim.openings[door_id].wall_id]
    va = stair_bim.vertices["L0"][w_door.v_start]
    vb = stair_bim.vertices["L0"][w_door.v_end]
    mx, my = (va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5
    dx, dy = vb.x_mm - va.x_mm, vb.y_mm - va.y_mm
    elen = (dx * dx + dy * dy) ** 0.5
    nx, ny = -dy / elen, dx / elen
    # Place stair core strictly on the +norm side of the door
    stair_bim.cores["st1"] = CoreAssembly(
        core_id="st1",
        kind="stair",
        x_mm=round(mx + nx * 700),
        y_mm=round(my + ny * 700),
        width_mm=1400,
        length_mm=1400,
        floors=[0],
    )
    stair_bim.openings[door_id].swing_sign = 1
    assert any(e.code == "DOOR_STAIR_CLASH" for e in verify_clearance_raycast(stair_bim).errors)
    stair_bim.openings[door_id].swing_sign = -1
    assert not any(e.code == "DOOR_STAIR_CLASH" for e in verify_clearance_raycast(stair_bim).errors)


def test_structural_real_columns_slab_voids_soil_city_north_and_boq_2tier():
    from aec_core.ir import IntentGraph, RoomIntent
    from aec_core.solver import compile_intent_to_bim

    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (14000, 0), (14000, 16000), (0, 16000)],
        num_floors=2,
        soil_type="normal",
        city_index_key="bengaluru",
        north_angle_deg=0.0,
    )
    intent = IntentGraph(
        project_name="M3 Structural & Physics Check",
        rooms={
            "living": RoomIntent(room_id="living", label="Living", room_type="living", floor_index=0, target_area_sqm=20.0, min_width_m=3.2, adjacent_to=["kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=9.0, min_width_m=2.2, adjacent_to=["living"]),
            "bed1": RoomIntent(room_id="bed1", label="Master", room_type="master_bedroom", floor_index=1, target_area_sqm=16.0, min_width_m=3.0, adjacent_to=["bath1"]),
            "bath1": RoomIntent(room_id="bath1", label="Bath", room_type="bathroom", floor_index=1, target_area_sqm=3.6, min_width_m=1.4, adjacent_to=["bed1"], requires_exterior_light=False),
        },
    )
    bim = compile_intent_to_bim(intent, site)

    r_str = verify_structural_tier1(bim)
    assert r_str.passed, r_str.errors
    assert r_str.metrics["used_real_columns"] is True
    assert r_str.metrics["slab_voids_modeled"] >= 1
    assert r_str.metrics["critical_col_pmm_util"] > 0.0

    # Soil-type sensitivity in lateral RSA & Winkler foundation
    r_geo_rock = verify_foundation_winkler_and_piles(bim, site=site.model_copy(update={"soil_type": "rocky"}))
    r_geo_bc = verify_foundation_winkler_and_piles(bim, site=site.model_copy(update={"soil_type": "black_cotton"}))
    assert r_geo_rock.metrics["winkler_ks_kn_m3"] > r_geo_bc.metrics["winkler_ks_kn_m3"] * 4.0
    assert r_geo_rock.metrics["safe_pile_capacity_kn"] > r_geo_bc.metrics["safe_pile_capacity_kn"] * 2.5
    assert r_geo_rock.metrics["settlement_mm"] < r_geo_bc.metrics["settlement_mm"]

    r_lat_rock = verify_lateral_rsa_and_wind(bim, site=site.model_copy(update={"soil_type": "rocky"}))
    r_lat_bc = verify_lateral_rsa_and_wind(bim, site=site.model_copy(update={"soil_type": "black_cotton"}))
    assert r_lat_rock.metrics["is1893_soil_class"] == "rock"
    assert r_lat_bc.metrics["is1893_soil_class"] == "soft"
    assert r_lat_bc.metrics["cqc_base_shear_kn"] != r_lat_rock.metrics["cqc_base_shear_kn"]

    # City & North-angle sensitivity in solar_thermal_5r1c
    r_sol_blr = verify_solar_thermal_5r1c(bim, site=site)
    r_sol_del = verify_solar_thermal_5r1c(bim, site=site.model_copy(update={"city_index_key": "delhi_ncr", "north_angle_deg": 90.0}))
    assert r_sol_blr.metrics["latitude"] != r_sol_del.metrics["latitude"]
    assert r_sol_blr.metrics["mean_window_azimuth_deg"] != r_sol_del.metrics["mean_window_azimuth_deg"]
    assert r_sol_del.metrics["peak_operative_temp_c"] > r_sol_blr.metrics["peak_operative_temp_c"]

    # 2-Tier BOQ metrics
    r_boq = estimate_boq_and_carbon(bim, site=site)
    assert r_boq.passed
    assert 0 < r_boq.metrics["rom_low"] < r_boq.metrics["rom_high"]
    assert r_boq.metrics["soq_subtotal"] > 0
    assert len(r_boq.metrics["exclusions"]) >= 3

