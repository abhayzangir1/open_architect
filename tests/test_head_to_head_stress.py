"""M8 Head-to-Head Stress Suite: End-to-End Spatial, Mid-Task Edit, Export, Ingest, AI & Sidecar Verification."""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import logging
import os
import queue
import secrets
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

import ezdxf
import httpx
import ifcopenshell
import pytest
import trimesh
from aec_agents import (
    SecretRedactingFilter,
    build_program_intent,
    discover_ollama_models,
    invoke_llm_json,
    probe_and_discover_models,
    save_llm_profile,
)
from aec_agents.orchestrator import _run_deterministic_repairs
from aec_core.geometry import build_rich_architectural_glb
from aec_core.interop.bcf_zip import read_bcfzip
from aec_core.ir import IntentGraph, RoomIntent, SiteSpec
from aec_core.ir.architectural_enricher import compute_stair_geometry
from aec_core.packs_loader import NBCRules
from aec_core.solver import compile_intent_to_bim, compute_site_envelope
from aec_geometry_worker import (
    build_ifc4x3_from_bim,
    export_bim_to_dxf_bytes,
    export_bim_to_pdf_bytes,
)
from aec_ingest import ingest_architectural_file
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from aec_verifiers import (
    estimate_boq_and_carbon,
    verify_airflow_and_acoustics,
    verify_clearance_raycast,
    verify_foundation_winkler_and_piles,
    verify_lateral_rsa_and_wind,
    verify_mep_and_fire_tier1,
    verify_solar_thermal_5r1c,
    verify_spatial_and_code,
    verify_structural_tier1,
    verify_vastu_and_daylight,
)
from PIL import Image, ImageDraw
from pypdf import PdfReader
from reportlab.pdfgen import canvas as rl_canvas
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from starlette.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Scenario A: Constrained Urban Plot (6m x 9m, 54 m2, Stilt+1 / G+1)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scenario_a_constrained_urban_plot_6x9m_stilt_g1(tmp_path: Path):
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (6000, 0), (6000, 9000), (0, 9000)],
        frontage_edge_index=0,
        road_width_m=6.0,
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        floor_to_floor_mm=3150,
        has_stilt_parking=True,
        vastu_mode="advisory",
        include_garden=True,
    )
    env = compute_site_envelope(site)
    # Compact <=60 m2 tier must honor tight setbacks (not bloated multi-meter villa setbacks)
    assert env.regs.front_setback_m <= 1.5
    assert env.regs.rear_setback_m <= 1.5
    assert env.regs.left_setback_m <= 1.0
    assert env.regs.right_setback_m <= 1.0

    intent = IntentGraph(
        project_name="Scenario A 6x9m Urban Stilt+1",
        stair_preference="dog_legged",
        rooms={
            "park": RoomIntent(
                room_id="park",
                label="Stilt Parking",
                room_type="parking",
                floor_index=0,
                target_area_sqm=18.0,
                min_width_m=2.6,
                requires_exterior_light=False,
            ),
            "foyer": RoomIntent(
                room_id="foyer",
                label="Entry Lobby",
                room_type="foyer",
                floor_index=0,
                target_area_sqm=6.0,
                min_width_m=1.5,
                adjacent_to=["park"],
            ),
            "living": RoomIntent(
                room_id="living",
                label="Living Room",
                room_type="living",
                floor_index=1,
                target_area_sqm=14.0,
                min_width_m=2.5,
                adjacent_to=["kitchen", "bed1"],
            ),
            "kitchen": RoomIntent(
                room_id="kitchen",
                label="Kitchen",
                room_type="kitchen",
                floor_index=1,
                target_area_sqm=6.0,
                min_width_m=1.8,
                adjacent_to=["living"],
            ),
            "bed1": RoomIntent(
                room_id="bed1",
                label="Bedroom 1",
                room_type="bedroom",
                floor_index=1,
                target_area_sqm=10.0,
                min_width_m=2.2,
                adjacent_to=["living", "bath1"],
            ),
            "bath1": RoomIntent(
                room_id="bath1",
                label="Bathroom",
                room_type="bathroom",
                floor_index=1,
                target_area_sqm=3.0,
                min_width_m=1.2,
                adjacent_to=["bed1"],
                requires_exterior_light=False,
            ),
        },
    )

    bim = _run_deterministic_repairs(compile_intent_to_bim(intent, site), site)

    plot_poly = Polygon(site.plot_polygon_mm)
    env_poly = Polygon(bim.buildable_envelope_mm)
    for fidx in (0, 1):
        fl_polys = [Polygon(sp.polygon_mm) for sp in bim.spaces.values() if sp.floor_index == fidx and sp.room_type != "ots"]
        assert fl_polys, f"Missing spaces on floor {fidx}"
        bldg_f = unary_union(fl_polys)
        assert plot_poly.buffer(5.0).covers(bldg_f), f"Floor {fidx} overflows plot boundary"
        assert env_poly.buffer(150.0).covers(bldg_f), f"Floor {fidx} overflows setback envelope"

    bldg0 = unary_union([Polygon(sp.polygon_mm) for sp in bim.spaces.values() if sp.floor_index == 0 and sp.room_type != "ots"])

    # Stilt WALL_OPEN_BAY on L0
    assert any(w.wall_type == "open_bay" and w.assembly_id == "WALL_OPEN_BAY" for w in bim.walls.values())

    # Dynamic compliant stair geometry & SlabVoid on L1
    assert "stair_main" in bim.cores
    core = bim.cores["stair_main"]
    stilt_h_mm = bim.levels["L0"].z_top_mm - bim.levels["L0"].z_base_mm
    expected_st = compute_stair_geometry(stilt_h_mm, NBCRules(), "dog_legged")
    assert core.num_risers == expected_st["num_risers"]
    assert core.riser_mm <= 190
    assert core.tread_mm >= 250
    assert "void_stair_L1" in bim.slab_voids
    assert any(v.level_id == "L1" for v in bim.slab_voids.values())

    # Non-colliding landscape inside plot and outside building footprint
    for lf in bim.landscape_features:
        pt = Point(lf.x_mm, lf.y_mm)
        assert plot_poly.contains(pt), f"Landscape {lf.feature_id} outside plot"
        assert not bldg0.buffer(-20).contains(pt), f"Landscape {lf.feature_id} collides with building"

    # Zero clashes, zero windowless habitable rooms, and Tier-1 verifiers pass
    clr = verify_clearance_raycast(bim)
    assert clr.passed is True, f"Scenario A clearance errors: {clr.errors}"

    air = verify_airflow_and_acoustics(bim)
    assert air.passed is True, f"Scenario A airflow errors: {air.errors}"
    assert not any(e.code == "WINDOWLESS_HABITABLE_SPACE" for e in air.errors)

    code_rep = verify_spatial_and_code(bim, site=site)
    assert code_rep.passed is True, f"Scenario A spatial_code errors: {code_rep.errors}"

    str_rep = verify_structural_tier1(bim)
    assert str_rep.passed is True, f"Scenario A structural errors: {str_rep.errors}"

    mep_rep = verify_mep_and_fire_tier1(bim)
    assert mep_rep.passed is True, f"Scenario A MEP errors: {mep_rep.errors}"

    # Also verify HTTP /api/generate on 6x9m Stilt+1
    rt = await create_studio_runtime(tmp_path / "scen_a_ws")
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            g = tc.post(
                "/api/generate",
                json={
                    "plot_width_m": 6.0,
                    "plot_depth_m": 9.0,
                    "num_floors": 2,
                    "bhk": 2,
                    "has_stilt_parking": True,
                    "vastu_mode": "advisory",
                },
            )
            assert g.status_code == 200 and g.json()["ok"] is True
            st = tc.get("/api/state").json()
            assert st["slab_voids"]
            assert any(w["assembly_id"] == "WALL_OPEN_BAY" for w in st["walls"].values())
            http_reps = {r["verifier_name"]: r for r in tc.get("/api/verifiers").json()["reports"]}
            for vn in ("spatial_code", "clearance_raycast", "structural_tier1", "airflow_acoustics", "mep_fire_tier1"):
                assert http_reps[vn]["passed"] is True, f"HTTP Scenario A {vn} failed: {http_reps[vn]}"
    finally:
        rt.geom_worker.close()
        rt.db.close()


# ---------------------------------------------------------------------------
# Scenario B: Standard G+1 Residence + Mid-Task Interactive Edits & All Exports
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scenario_b_12x18m_duplex_auth_pins_wall_drag_chat_and_all_exports(tmp_path: Path):
    auth_token = "stress-token-" + secrets.token_hex(12)
    rt = await create_studio_runtime(tmp_path / "scen_b_ws")
    try:
        mcp = build_aec_mcp_server(rt, auth_token=auth_token)
        app = create_http_app(mcp, desktop_mode=True, auth_token=auth_token)
        hdr_x = {"X-Architect-Token": auth_token}
        hdr_bearer = {"Authorization": f"Bearer {auth_token}"}

        with TestClient(app) as tc:
            # 1. Auth enforcement on /api/* (except /api/health)
            assert tc.get("/api/health").status_code == 200
            assert tc.get("/api/state").status_code == 401
            assert tc.post("/api/generate", json={"plot_width_m": 12, "plot_depth_m": 18}).status_code == 401

            # 2. Generate 12m x 18m 3BHK duplex + strict Vastu using Bearer auth
            gen = tc.post(
                "/api/generate",
                headers=hdr_bearer,
                json={
                    "plot_width_m": 12.0,
                    "plot_depth_m": 18.0,
                    "num_floors": 2,
                    "bhk": 3,
                    "vastu_mode": "strict",
                    "double_height": False,
                },
            )
            assert gen.status_code == 200 and gen.json()["ok"] is True
            rev0 = gen.json()["rev_sha256"]

            st0 = tc.get("/api/state", headers=hdr_x).json()
            assert "kitchen" in st0["spaces"] and "bed1" in st0["spaces"]

            # 3. Pin 'kitchen' and 'bed1' via /api/edit/pin and /api/edit/patch (toggle_pin)
            p_k = tc.post("/api/edit/pin", headers=hdr_x, json={"target_id": "kitchen", "pinned": True})
            assert p_k.status_code == 200 and p_k.json()["ok"] is True

            p_b = tc.post(
                "/api/edit/patch",
                headers=hdr_bearer,
                json={"op": "toggle_pin", "target_id": "bed1", "payload": {"pinned": True}},
            )
            assert p_b.status_code == 200 and p_b.json()["ok"] is True
            rev_pinned = p_b.json()["rev_sha256"]
            assert rev_pinned != rev0

            # 4. Live wall drag: stale rev -> 409 Conflict; current rev -> 200 & incremented rev
            st_pre_drag = tc.get("/api/state", headers=hdr_x).json()
            l0_walls = [w for w in st_pre_drag["walls"].values() if w["level_id"] == "L0"]
            # Prefer a partition wall not bounding kitchen/bed1 so pinned rooms don't shift on drag
            drag_wall = next(
                (
                    w
                    for w in l0_walls
                    if w["wall_type"] == "partition"
                    and w.get("left_space_id") not in {"kitchen", "bed1"}
                    and w.get("right_space_id") not in {"kitchen", "bed1"}
                ),
                next(w for w in l0_walls if w["wall_type"] == "partition"),
            )
            va = st_pre_drag["vertices"]["L0"][drag_wall["v_start"]]
            vb = st_pre_drag["vertices"]["L0"][drag_wall["v_end"]]
            is_vert = abs(va["x_mm"] - vb["x_mm"]) < abs(va["y_mm"] - vb["y_mm"])
            dx_drag, dy_drag = (100, 0) if is_vert else (0, 100)

            stale_mv = tc.post(
                "/api/edit/move_wall",
                headers=hdr_x,
                json={
                    "wall_id": drag_wall["wall_id"],
                    "dx_mm": dx_drag,
                    "dy_mm": dy_drag,
                    "expected_rev_sha256": "0" * 64,
                },
            )
            assert stale_mv.status_code == 409

            ok_mv = tc.post(
                "/api/edit/move_wall",
                headers=hdr_x,
                json={
                    "wall_id": drag_wall["wall_id"],
                    "dx_mm": dx_drag,
                    "dy_mm": dy_drag,
                    "expected_rev_sha256": rev_pinned,
                },
            )
            assert ok_mv.status_code == 200 and ok_mv.json()["ok"] is True
            rev_dragged = ok_mv.json()["rev_sha256"]
            assert rev_dragged != rev_pinned

            st_after_drag = tc.get("/api/state", headers=hdr_x).json()
            pinned_kitchen_poly = st_after_drag["spaces"]["kitchen"]["polygon_mm"]
            pinned_bed1_poly = st_after_drag["spaces"]["bed1"]["polygon_mm"]

            # 5. Add a study via mid-task /api/edit/patch (or /api/chat) without moving pinned rooms
            ch = tc.post(
                "/api/chat",
                headers=hdr_bearer,
                json={"prompt": "Add a 10 sqm home study without moving pinned rooms"},
            )
            assert ch.status_code == 200 and ch.json()["ok"] is True
            rev_study = ch.json()["rev_sha256"]
            assert rev_study != rev_dragged

            st_final = tc.get("/api/state", headers=hdr_x).json()
            assert any(sp["room_type"] == "study" for sp in st_final["spaces"].values()), "Study was not added!"
            assert st_final["spaces"]["kitchen"]["polygon_mm"] == pinned_kitchen_poly, "Pinned kitchen moved!"
            assert st_final["spaces"]["bed1"]["polygon_mm"] == pinned_bed1_poly, "Pinned bed1 moved!"
            assert st_final["site"]["plot_polygon_mm"][1][0] == 12000

            # 6. Verify Ed25519 audit chain
            aud = tc.get("/api/audit", headers=hdr_x)
            assert aud.status_code == 200
            aud_j = aud.json()
            assert aud_j["audit_chain_valid"] is True
            assert aud_j["event_count"] >= 5
            assert aud_j["rev_sha256"] == rev_study

            # 7. Validate ALL construction-ready exports
            # 7a. Multi-sheet A3 GFC PDF
            pdf_r = tc.get("/api/export/pdf", headers=hdr_x)
            assert pdf_r.status_code == 200 and pdf_r.content[:5] == b"%PDF-"
            pdf_reader = PdfReader(io.BytesIO(pdf_r.content))
            assert len(pdf_reader.pages) >= 2
            pdf_txt = "\n".join(pg.extract_text() or "" for pg in pdf_reader.pages)
            assert "Architectural Floorplan Plates" in pdf_txt
            assert "Elemental Cost Takeoff" in pdf_txt

            # 7b. 21-layer ISO/AIA DXF
            dxf_r = tc.get("/api/export/dxf", headers=hdr_x)
            assert dxf_r.status_code == 200
            dxf_tmp = tmp_path / "scen_b.dxf"
            dxf_tmp.write_bytes(dxf_r.content)
            dxf_doc = ezdxf.readfile(str(dxf_tmp))
            assert len(list(dxf_doc.layers)) >= 21

            # 7c. IFC4X3 with IfcRelVoidsElement / IfcOpeningElement / IfcRelFillsElement
            ifc_r = tc.get("/api/export/ifc", headers=hdr_x)
            assert ifc_r.status_code == 200
            ifc_txt = ifc_r.content.decode("utf-8", errors="ignore")
            assert "IFC4X3" in ifc_txt
            assert "IFCRELVOIDSELEMENT" in ifc_txt.upper()
            assert "IFCOPENINGELEMENT" in ifc_txt.upper()
            assert "IFCRELFILLSELEMENT" in ifc_txt.upper()
            ifc_tmp = tmp_path / "scen_b.ifc"
            ifc_tmp.write_bytes(ifc_r.content)
            ifc_model = ifcopenshell.open(str(ifc_tmp))
            assert len(ifc_model.by_type("IfcRelVoidsElement")) >= 1
            assert len(ifc_model.by_type("IfcOpeningElement")) >= 1
            assert len(ifc_model.by_type("IfcRelFillsElement")) >= 1

            # 7d. Detailed GLB
            glb_r = tc.get("/api/export/glb", headers=hdr_x)
            assert glb_r.status_code == 200
            assert glb_r.content[:4] == b"glTF" and len(glb_r.content) > 5000

            # 7e. B-Rep STEP
            step_r = tc.get("/api/export/step", headers=hdr_x)
            assert step_r.status_code == 200
            assert b"ISO-10303-21" in step_r.content

            # 7f. 6-sheet formula XLSX & formula-hardened CSV
            xlsx_r = tc.get("/api/export/xlsx", headers=hdr_x)
            assert xlsx_r.status_code == 200 and xlsx_r.content[:2] == b"PK"
            with zipfile.ZipFile(io.BytesIO(xlsx_r.content), "r") as zf:
                names = set(zf.namelist())
                assert "xl/workbook.xml" in names
                sheets = [n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")]
                assert len(sheets) == 6
                assert any("<f>" in zf.read(s).decode("utf-8", errors="ignore") for s in sheets)

            csv_r = tc.get("/api/export/csv", headers=hdr_x)
            assert csv_r.status_code == 200
            csv_rows = list(csv.reader(io.StringIO(csv_r.content.decode("utf-8-sig"))))
            assert len(csv_rows) >= 5

            # 7g. Elevation / Section SVGs
            svg_r = tc.get("/api/export/elevations_svg?view=all", headers=hdr_x)
            assert svg_r.status_code == 200
            views = svg_r.json()["views"]
            for vname in ("front", "right", "rear", "left", "section"):
                assert vname in views
                assert views[vname].startswith("<svg") and "</svg>" in views[vname]

            # 7h. BCF 3.0 ZIP & .archproj archive roundtrip
            bcf_r = tc.get("/api/export/bcf", headers=hdr_x)
            assert bcf_r.status_code == 200 and bcf_r.content[:2] == b"PK"
            topics = read_bcfzip(bcf_r.content)
            assert len(topics) >= 1

            arch_r = tc.get(f"/api/projects/{rt.project_id}/export.archproj", headers=hdr_x)
            assert arch_r.status_code == 200 and arch_r.content[:2] == b"PK"
            arch_imp = tc.post(
                "/api/projects/import.archproj",
                headers=hdr_bearer,
                json={"data_b64": base64.b64encode(arch_r.content).decode("ascii"), "activate": False},
            )
            assert arch_imp.status_code == 200 and arch_imp.json()["ok"] is True
    finally:
        rt.geom_worker.close()
        rt.db.close()


# ---------------------------------------------------------------------------
# Scenario C: Non-Rectangular Corner Dual-Road Site (16m x 14m Trapezoid & L-Shape)
# ---------------------------------------------------------------------------


def test_scenario_c_non_rectangular_corner_dual_road_site():
    sites = [
        (
            "Trapezoidal Corner",
            SiteSpec(
                plot_polygon_mm=[(0, 0), (16000, 0), (14000, 14000), (2000, 14000)],
                frontage_edge_index=0,
                additional_road_edges=[1],
                dcr_pack_id="in_bbmp_res",
                num_floors=2,
                climate_zone="tropical_humid",
                city_index_key="chennai",
                preferred_theme_hint="pitched hip roof",
            ),
        ),
        (
            "L-Shaped Corner",
            SiteSpec(
                plot_polygon_mm=[(0, 0), (16000, 0), (16000, 8000), (10000, 8000), (10000, 14000), (0, 14000)],
                frontage_edge_index=0,
                additional_road_edges=[1],
                dcr_pack_id="in_bbmp_res",
                num_floors=2,
                climate_zone="tropical_humid",
                city_index_key="mumbai",
                preferred_theme_hint="pitched hip roof",
            ),
        ),
    ]

    for name, site in sites:
        env = compute_site_envelope(site)
        assert len(env.additional_road_dirs_world) == 1, f"{name}: secondary road edge not captured"
        plot_poly = Polygon(site.plot_polygon_mm)
        env_poly = Polygon(env.buildable_world_mm)
        assert plot_poly.buffer(5.0).covers(env_poly), f"{name}: envelope escaped plot"

        intent = IntentGraph(
            project_name=f"Scenario C {name}",
            rooms={
                "living": RoomIntent(
                    room_id="living",
                    label="Living",
                    room_type="living",
                    floor_index=0,
                    target_area_sqm=20.0,
                    min_width_m=3.2,
                    adjacent_to=["dining", "kitchen"],
                ),
                "dining": RoomIntent(
                    room_id="dining",
                    label="Dining",
                    room_type="dining",
                    floor_index=0,
                    target_area_sqm=11.0,
                    min_width_m=2.5,
                    adjacent_to=["living", "kitchen"],
                ),
                "kitchen": RoomIntent(
                    room_id="kitchen",
                    label="Kitchen",
                    room_type="kitchen",
                    floor_index=0,
                    target_area_sqm=9.0,
                    min_width_m=2.4,
                    adjacent_to=["dining"],
                ),
                "ots": RoomIntent(
                    room_id="ots",
                    label="Daylight OTS Shaft",
                    room_type="ots",
                    floor_index=0,
                    target_area_sqm=4.0,
                    min_width_m=1.5,
                    requires_exterior_light=False,
                ),
                "bed1": RoomIntent(
                    room_id="bed1",
                    label="Master Bedroom",
                    room_type="master_bedroom",
                    floor_index=1,
                    target_area_sqm=15.0,
                    min_width_m=3.0,
                    adjacent_to=["bath1"],
                ),
                "bath1": RoomIntent(
                    room_id="bath1",
                    label="Ensuite Bath",
                    room_type="bathroom",
                    floor_index=1,
                    target_area_sqm=4.0,
                    min_width_m=1.5,
                    adjacent_to=["bed1"],
                    requires_exterior_light=False,
                ),
            },
        )
        bim = _run_deterministic_repairs(compile_intent_to_bim(intent, site), site)

        # Building footprint clipped strictly inside multi-edge setback envelope
        bldg0 = unary_union([Polygon(sp.polygon_mm) for sp in bim.spaces.values() if sp.floor_index == 0 and sp.room_type != "ots"])
        assert plot_poly.buffer(5.0).covers(bldg0), f"{name}: building outside plot"
        assert env_poly.buffer(150.0).covers(bldg0), f"{name}: building outside dual-road setback envelope"

        # Straight-skeleton sloped RoofAssembly
        assert bim.roof_assembly is not None
        assert bim.roof_assembly.roof_type == "pitched_hip"
        assert len(bim.roof_assembly.faces) >= 4
        assert plot_poly.buffer(5.0).covers(Polygon(bim.roof_assembly.footprint_polygon_mm))

        # OTS daylight shaft present
        assert any(sp.room_type == "ots" for sp in bim.spaces.values())

        # Solar / 5R1C azimuths & location-aware check
        sol = verify_solar_thermal_5r1c(bim, site=site)
        assert sol.passed is True, f"{name} solar_thermal_5r1c failed: {sol.errors}"
        assert "peak_poa_wm2" in sol.metrics or "total_window_area_m2" in sol.metrics

        # Code, clearance & structural verifiers pass
        code_rep = verify_spatial_and_code(bim, site=site)
        assert code_rep.passed is True, f"{name} spatial_code failed: {code_rep.errors}"

        clr_rep = verify_clearance_raycast(bim)
        assert clr_rep.passed is True, f"{name} clearance failed: {clr_rep.errors}"

        str_rep = verify_structural_tier1(bim)
        assert str_rep.passed is True, f"{name} structural failed: {str_rep.errors}"


# ---------------------------------------------------------------------------
# Scenario D: Oversized Estate (60m x 80m, 4,800 m2 Luxury Courtyard Villa)
# ---------------------------------------------------------------------------


def test_scenario_d_oversized_estate_60x80m_courtyard_villa():
    estate_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (60000, 0), (60000, 80000), (0, 80000)],
        frontage_edge_index=0,
        road_width_m=18.0,
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        soil_type="black_cotton",
        finish_tier="luxury",
        climate_zone="hot_dry",
        city_index_key="hyderabad",
        vastu_mode="advisory",
        include_garden=True,
    )
    intent = IntentGraph(
        project_name="Scenario D 60x80m Luxury Courtyard Estate",
        rooms={
            "foyer": RoomIntent(room_id="foyer", label="Grand Foyer", room_type="foyer", floor_index=0, target_area_sqm=14.0, min_width_m=2.8, adjacent_to=["living"]),
            "living": RoomIntent(room_id="living", label="Drawing Room", room_type="living", floor_index=0, target_area_sqm=36.0, min_width_m=4.5, adjacent_to=["foyer", "dining"]),
            "dining": RoomIntent(room_id="dining", label="Dining Hall", room_type="dining", floor_index=0, target_area_sqm=20.0, min_width_m=3.6, adjacent_to=["living", "kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Show Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=16.0, min_width_m=3.2, adjacent_to=["dining"]),
            "master": RoomIntent(room_id="master", label="Master Suite", room_type="master_bedroom", floor_index=1, target_area_sqm=28.0, min_width_m=4.2, adjacent_to=["bath_m"]),
            "bed2": RoomIntent(room_id="bed2", label="Guest Suite", room_type="bedroom", floor_index=1, target_area_sqm=20.0, min_width_m=3.6, adjacent_to=["master"]),
            "bath_m": RoomIntent(room_id="bath_m", label="Master Bath", room_type="bathroom", floor_index=1, target_area_sqm=7.0, min_width_m=2.2, adjacent_to=["master"], requires_exterior_light=False),
        },
    )
    bim = _run_deterministic_repairs(compile_intent_to_bim(intent, estate_site, preset="courtyard_atrium"), estate_site)

    # 1. Proportional Brahma-Sthana CENTER tolerance (> 1200mm fixed cap) & read-only Vastu
    bim_snap = bim.model_copy(deep=True)
    vd = verify_vastu_and_daylight(bim, site=estate_site)
    assert vd.passed is True, f"Estate Vastu/Daylight failed: {vd.errors}"
    assert vd.metrics["center_tolerance_mm"] > 1200.0
    assert bim.model_dump() == bim_snap.model_dump(), "verify_vastu_and_daylight must be strictly read-only"

    # 2. Multi-zone estate landscape
    plot_poly = Polygon(estate_site.plot_polygon_mm)
    bldg0 = unary_union([Polygon(sp.polygon_mm) for sp in bim.spaces.values() if sp.floor_index == 0 and sp.room_type != "ots"])
    kinds = {lf.kind for lf in bim.landscape_features}
    assert {"compound_gate", "paver_driveway", "lawn", "tree"}.issubset(kinds)
    for lf in bim.landscape_features:
        pt = Point(lf.x_mm, lf.y_mm)
        assert plot_poly.buffer(5.0).covers(pt)
        if lf.kind == "tree":
            assert bldg0.distance(pt) >= 4400.0
        elif lf.kind == "paver_driveway":
            assert min(lf.width_mm, lf.depth_mm) <= 4600

    # 3. Realistic room aspect ratios (<= 3.0) and bounded spans (no 40m bedrooms)
    for sid, sp in bim.spaces.items():
        if sp.room_type in ("corridor", "staircase", "ots"):
            continue
        b = Polygon(sp.polygon_mm).bounds
        w_m = (b[2] - b[0]) / 1000.0
        d_m = (b[3] - b[1]) / 1000.0
        assert max(w_m, d_m) < 16.0, f"Estate room {sid} stretched to {w_m:.1f}x{d_m:.1f}m"
        assert max(w_m / d_m, d_m / w_m) <= 3.0, f"Estate room {sid} aspect ratio too high: {w_m:.1f}x{d_m:.1f}"

    # 4. Pynite structural frame + fiber section PMM + soil-adapted lateral/Winkler
    str_rep = verify_structural_tier1(bim)
    assert str_rep.passed is True, f"Estate structural failed: {str_rep.errors}"
    assert str_rep.metrics["critical_col_pmm_util"] > 0.0

    lat_rep = verify_lateral_rsa_and_wind(bim, site=estate_site)
    assert lat_rep.passed is True, f"Estate lateral RSA failed: {lat_rep.errors}"

    fnd_rep = verify_foundation_winkler_and_piles(bim, site=estate_site)
    assert fnd_rep.passed is True, f"Estate foundation Winkler failed: {fnd_rep.errors}"
    assert "under_reamed_pile" in str(fnd_rep.metrics.get("foundation_system", ""))

    # 5. 2-tier BOQ (ROM + SoQ) reflecting luxury finish & black_cotton soil
    boq_rep = estimate_boq_and_carbon(bim, site=estate_site)
    assert boq_rep.passed is True, f"Estate BOQ failed: {boq_rep.errors}"
    assert boq_rep.metrics["rom_high"] >= boq_rep.metrics["rom_low"] > 0
    assert boq_rep.metrics["estimated_cost"] > 0
    assert len(boq_rep.metrics["line_items"]) >= 7
    assert boq_rep.metrics["soil_type"] == "black_cotton"
    assert boq_rep.metrics["finish_tier"] == "luxury"


# ---------------------------------------------------------------------------
# Scenario E: Universal Ingest Roundtrip (PNG, Vector PDF, DXF, IFC, 3D Mesh)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scenario_e_universal_ingest_roundtrip_all_5_modalities(tmp_path: Path):
    ws = tmp_path / "scen_e_ws"
    ws.mkdir(parents=True, exist_ok=True)

    # Quarantine checks: oversized image & SVG disguised as PNG must be blocked
    with pytest.raises(ValueError, match="10 MB"):
        await ingest_architectural_file(filename="bomb.png", raw_bytes=b"X" * (10 * 1024 * 1024 + 10), workspace_dir=ws)
    with pytest.raises(ValueError, match="SVG"):
        await ingest_architectural_file(filename="xss.png", raw_bytes=b"<svg xmlns='http://www.w3.org/2000/svg'><script/></svg>", workspace_dir=ws)

    # 1. PNG Sketch (4-room crisp floorplan)
    img = Image.new("RGB", (360, 280), (252, 252, 252))
    dr = ImageDraw.Draw(img)
    dr.rectangle([24, 24, 336, 256], outline=(10, 10, 10), width=6)
    dr.line([180, 24, 180, 256], fill=(10, 10, 10), width=6)
    dr.line([24, 140, 336, 140], fill=(10, 10, 10), width=6)
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    # 2. Multi-page Vector PDF (2 floors)
    pdf_buf = io.BytesIO()
    c = rl_canvas.Canvas(pdf_buf, pagesize=(520, 420))
    c.rect(50, 50, 420, 320)
    c.line(260, 50, 260, 370)
    c.drawString(120, 200, "Living Room")
    c.drawString(330, 200, "Kitchen")
    c.showPage()
    c.rect(50, 50, 420, 320)
    c.line(50, 210, 470, 210)
    c.drawString(180, 120, "Master Bedroom")
    c.drawString(180, 280, "Study")
    c.showPage()
    c.save()
    pdf_bytes = pdf_buf.getvalue()

    # 3. 2D DXF (multi-floor closed room polylines in meters)
    dxf_doc = ezdxf.new("R2010")
    dxf_doc.header["$INSUNITS"] = 6
    msp = dxf_doc.modelspace()
    msp.add_lwpolyline([(0, 0), (14, 0), (14, 12), (0, 12)], close=True, dxfattribs={"layer": "PLOT_BOUNDARY"})
    msp.add_lwpolyline([(2, 2), (8, 2), (8, 7), (2, 7)], close=True, dxfattribs={"layer": "A-ROOM-F0"})
    msp.add_text("Living Hall", height=0.3).set_placement((5, 4.5))
    msp.add_lwpolyline([(8, 2), (12, 2), (12, 7), (8, 7)], close=True, dxfattribs={"layer": "A-ROOM-F0"})
    msp.add_text("Kitchen", height=0.3).set_placement((10, 4.5))
    msp.add_lwpolyline([(2, 2), (8, 2), (8, 9), (2, 9)], close=True, dxfattribs={"layer": "A-ROOM-F1"})
    msp.add_text("Master Bedroom", height=0.3).set_placement((5, 5.5))
    dxf_sio = io.StringIO()
    dxf_doc.write(dxf_sio)
    dxf_bytes = dxf_sio.getvalue().encode("utf-8")

    # 4. Multi-storey IFC & 5. 3D GLB/OBJ/STL meshes generated from a real 2-storey BIM
    seed_site = SiteSpec(plot_polygon_mm=[(0, 0), (14000, 0), (14000, 12000), (0, 12000)], num_floors=2)
    seed_bim = compile_intent_to_bim(build_program_intent(typology="residential", bhk=2, num_floors=2), seed_site)
    ifc_bytes = build_ifc4x3_from_bim(seed_bim, tmp_path / "seed.ifc").read_bytes()
    glb_bytes = build_rich_architectural_glb(seed_bim, site=seed_site)

    box_mesh = trimesh.creation.box(extents=[10.0, 8.0, 6.3])
    box_mesh.apply_translation([5.0, 4.0, 3.15])
    obj_bytes = box_mesh.export(file_type="obj").encode("utf-8")
    stl_bytes = box_mesh.export(file_type="stl")

    inputs: list[tuple[str, bytes, float | None]] = [
        ("sketch_4room.png", png_bytes, 14.0),
        ("multipage_plan.pdf", pdf_bytes, 16.0),
        ("multifloor_plan.dxf", dxf_bytes, None),
        ("two_storey.ifc", ifc_bytes, None),
        ("building.glb", glb_bytes, None),
        ("building.obj", obj_bytes, None),
        ("building.stl", stl_bytes, None),
    ]

    for fname, raw_b, ref_w in inputs:
        res = await ingest_architectural_file(
            filename=fname,
            raw_bytes=raw_b,
            workspace_dir=ws,
            reference_width_m=ref_w,
        )
        assert res.ok is True, f"Ingest failed for {fname}"
        assert len(res.bim.spaces) >= 1, f"No spaces extracted from {fname}"

        repaired = _run_deterministic_repairs(res.bim, res.site)
        stem = Path(fname).stem + "_" + Path(fname).suffix.lstrip(".")
        out_dir = tmp_path / "exports" / stem
        out_dir.mkdir(parents=True, exist_ok=True)

        # Roundtrip exports: IFC, GLB, DXF, PDF
        exp_ifc = build_ifc4x3_from_bim(repaired, out_dir / "out.ifc")
        assert exp_ifc.exists() and "IFC4X3" in exp_ifc.read_text(encoding="utf-8", errors="ignore")

        exp_glb = build_rich_architectural_glb(repaired, site=res.site)
        assert exp_glb[:4] == b"glTF" and len(exp_glb) > 1000

        exp_dxf_bytes = export_bim_to_dxf_bytes(res.site, repaired, project_id=stem)
        dxf_out = out_dir / "out.dxf"
        dxf_out.write_bytes(exp_dxf_bytes)
        assert len(list(ezdxf.readfile(str(dxf_out)).layers)) >= 21

        exp_pdf_bytes = export_bim_to_pdf_bytes(
            res.site,
            repaired,
            project_name=f"Roundtrip {fname}",
            verifier_reports=[verify_spatial_and_code(repaired, site=res.site).to_dict()],
        )
        assert exp_pdf_bytes[:5] == b"%PDF-"
        assert len(PdfReader(io.BytesIO(exp_pdf_bytes)).pages) >= 2


# ---------------------------------------------------------------------------
# Live Hybrid AI Keyring, Ollama No-Auto-Pull & Desktop Sidecar Smoke Check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_hybrid_ai_keyring_ollama_no_pull_and_desktop_sidecar_smoke(tmp_path: Path):
    # 1. Cold import time of aec_verifiers in a fresh subprocess (< 0.5 s)
    t_proc = await asyncio.to_thread(
        subprocess.run,
        [
            sys.executable,
            "-c",
            "import time; t0=time.perf_counter(); import aec_verifiers; print(f'{time.perf_counter()-t0:.4f}')",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    import_secs = float(t_proc.stdout.strip())
    assert import_secs < 0.5, f"aec_verifiers cold import too slow: {import_secs:.3f}s"

    # 2. Live OS keyring probe (nvidia_nim if present) + SecretRedactingFilter non-leakage
    import keyring

    ai_ws = tmp_path / "ai_probe_ws"
    ai_ws.mkdir(parents=True, exist_ok=True)
    log_records: list[str] = []

    class _CaptureHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            log_records.append(self.format(record))

    cap_handler = _CaptureHandler()
    cap_handler.addFilter(SecretRedactingFilter())
    root_lg = logging.getLogger()
    root_lg.addHandler(cap_handler)

    try:
        try:
            nim_key = keyring.get_password("agentic-aec-studio", "nvidia_nim")
        except Exception:  # noqa: BLE001
            nim_key = None

        if nim_key:
            save_llm_profile(
                ai_ws,
                profile_id="nvidia_nim",
                provider="nvidia_nim",
                display_name="NVIDIA NIM",
                base_url="https://integrate.api.nvidia.com/v1",
                model_id="meta/llama-3.3-70b-instruct",
            )
            probe_res = await probe_and_discover_models(ai_ws, "nvidia_nim")
            assert nim_key not in str(probe_res)
            if probe_res.ok and probe_res.models:
                _non_chat_tokens = ("embed", "rerank", "pii", "detector", "safety", "guard", "nvclip", "starcoder")
                if "meta/llama-3.3-70b-instruct" in probe_res.models:
                    chosen_model = "meta/llama-3.3-70b-instruct"
                else:
                    chat_models = [
                        m for m in probe_res.models
                        if not any(tok in m.lower() for tok in _non_chat_tokens)
                    ]
                    chosen_model = chat_models[0] if chat_models else probe_res.models[0]
                save_llm_profile(
                    ai_ws,
                    profile_id="nvidia_nim",
                    provider="nvidia_nim",
                    display_name="NVIDIA NIM",
                    base_url="https://integrate.api.nvidia.com/v1",
                    model_id=chosen_model,
                )
                try:
                    out_json = await invoke_llm_json(
                        ai_ws,
                        system_prompt="Return strict JSON with keys ok (boolean) and note (string).",
                        user_prompt='Reply with {"ok": true, "note": "pong"}',
                        profile_id="nvidia_nim",
                        response_schema={
                            "type": "object",
                            "properties": {"ok": {"type": "boolean"}, "note": {"type": "string"}},
                            "required": ["ok", "note"],
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    redacted = str(exc).replace(nim_key, "[REDACTED]")
                    pytest.fail(f"Configured nvidia_nim invoke_llm_json failed: {type(exc).__name__}: {redacted}")
                assert isinstance(out_json, dict)
                assert nim_key not in json.dumps(out_json)

            # Explicit SecretRedactingFilter check on raw logger emission
            logging.getLogger("aec_agents.llm_gateway").info("Probe auth header Bearer %s", nim_key)
            assert all(nim_key not in msg for msg in log_records), "Secret leaked into logs!"
        else:
            pr_empty = await probe_and_discover_models(ai_ws, "nvidia_nim")
            assert pr_empty.ok is False

        # 3. Ollama installed-only probe (NO auto-pull!)
        ol_res = await discover_ollama_models("http://127.0.0.1:11434/v1")
        assert ol_res["pull_disabled"] is True
        assert isinstance(ol_res["models"], list)
        if ol_res["online"] and ol_res["models"]:
            first_model = ol_res["models"][0]["model_id"]
            save_llm_profile(
                ai_ws,
                profile_id="ollama_local",
                provider="ollama_local",
                display_name="Local Ollama",
                base_url="http://127.0.0.1:11434/v1",
                model_id=first_model,
            )
            ol_json = await invoke_llm_json(
                ai_ws,
                system_prompt="Return strict JSON with key status.",
                user_prompt='Reply with {"status": "ok"}',
                profile_id="ollama_local",
            )
            assert isinstance(ol_json, dict)
        else:
            assert ol_res["online"] is False or len(ol_res["models"]) == 0
    finally:
        root_lg.removeHandler(cap_handler)

    # 4. Desktop Release Binary & Frozen Sidecar Smoke Check
    desktop_exe = REPO_ROOT / "apps" / "desktop_tauri" / "target" / "release" / "open_architect.exe"
    sidecar_exe = REPO_ROOT / "apps" / "desktop_tauri" / "resources" / "aec_sidecar" / "aec_sidecar.exe"
    assert desktop_exe.exists(), f"Missing release desktop binary: {desktop_exe}"
    assert sidecar_exe.exists(), f"Missing frozen sidecar binary: {sidecar_exe}"

    sidecar_ws = tmp_path / "frozen_sidecar_ws"
    sidecar_ws.mkdir(parents=True, exist_ok=True)
    ipc_token = "smoke-" + secrets.token_hex(16)
    await asyncio.to_thread(_run_sidecar_smoke, sidecar_exe, sidecar_ws, ipc_token)


def _run_sidecar_smoke(sidecar_exe: Path, sidecar_ws: Path, ipc_token: str) -> None:
    env = os.environ.copy()
    env["AEC_IPC_TOKEN"] = ipc_token
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        [
            str(sidecar_exe),
            "serve",
            "--workspace",
            str(sidecar_ws),
            "--transport",
            "streamable-http",
            "--port",
            "0",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=str(sidecar_exe.parent),
    )
    stderr_lines: list[str] = []
    stdout_q: queue.Queue[str | None] = queue.Queue()

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        stderr_lines.extend(proc.stderr)

    def _read_stdout() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            stdout_q.put(ln)
        stdout_q.put(None)

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_out = threading.Thread(target=_read_stdout, daemon=True)
    t_err.start()
    t_out.start()

    try:
        ready_info: dict[str, Any] | None = None
        deadline = time.monotonic() + 45.0
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                line = stdout_q.get(timeout=remaining)
            except queue.Empty:
                break
            if line is None:
                break
            s = line.strip()
            if s.startswith("AEC_READY:"):
                ready_info = json.loads(s[len("AEC_READY:") :])
                break

        if ready_info is None:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
            t_err.join(timeout=2)
            pytest.fail(f"Frozen sidecar failed to emit AEC_READY (rc={proc.poll()}, err={''.join(stderr_lines)})")
        port = int(ready_info["port"])
        assert port > 0

        with httpx.Client(timeout=10.0) as client:
            h: httpx.Response | None = None
            for _ in range(10):
                try:
                    h = client.get(f"http://127.0.0.1:{port}/api/health")
                    break
                except httpx.ConnectError:
                    time.sleep(0.15)
            assert h is not None and h.status_code == 200
            hj = h.json()
            assert hj["status"] == "ok" and hj["desktop_auth"] is True

            # Token guard enforced on /api/state
            unauth = client.get(f"http://127.0.0.1:{port}/api/state")
            assert unauth.status_code == 401
            auth_st = client.get(
                f"http://127.0.0.1:{port}/api/state",
                headers={"X-Architect-Token": ipc_token},
            )
            assert auth_st.status_code == 200

            # Graceful shutdown via /api/internal/shutdown
            sd = client.post(
                f"http://127.0.0.1:{port}/api/internal/shutdown",
                headers={"X-Architect-Token": ipc_token},
            )
            assert sd.status_code == 200 and sd.json()["ok"] is True

        rc = proc.wait(timeout=15)
        assert rc == 0, f"Frozen sidecar exited with code {rc}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
        t_err.join(timeout=2)
        t_out.join(timeout=2)


# ---------------------------------------------------------------------------
# Gate 2 Regression Tests: Site Persistence, Branch Persistence & Concepts Plot
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_regression_generate_preserves_bylaws_frontage_garden_units_and_branch_persistence(tmp_path: Path):
    ws = tmp_path / "reg_ws"
    rt = await create_studio_runtime(ws)
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            # 1. /api/generate must preserve custom_bylaws, frontage_edge_index, include_garden, unit_system
            gen = tc.post(
                "/api/generate",
                json={
                    "plot_width_m": 14.0,
                    "plot_depth_m": 16.0,
                    "num_floors": 2,
                    "bhk": 3,
                    "dcr_pack_id": "custom_bylaw",
                    "custom_bylaws": {
                        "max_ground_coverage_pct": 55.0,
                        "max_far": 1.75,
                        "max_height_m": 12.0,
                        "setbacks": {"front_m": 3.5, "rear_m": 2.5, "left_m": 2.0, "right_m": 2.0},
                    },
                    "frontage_edge_index": 2,
                    "include_garden": False,
                    "unit_system": "imperial",
                },
            )
            assert gen.status_code == 200 and gen.json()["ok"] is True
            st = tc.get("/api/state").json()
            site_st = st["site"]
            assert site_st["dcr_pack_id"] == "custom_bylaw"
            assert site_st["custom_bylaws"]["max_ground_coverage_pct"] == 55.0
            assert site_st["custom_bylaws"]["setbacks"]["front_m"] == 3.5
            assert site_st["frontage_edge_index"] == 2
            assert site_st["include_garden"] is False
            assert site_st["unit_system"] == "imperial"

            # 2. POST /api/branches must persist branch to SQLite and work with /api/state?branch_id=...
            br_create = tc.post("/api/branches", json={"branch_id": "alt_courtyard", "from_branch": "main"})
            assert br_create.status_code == 200 and br_create.json()["ok"] is True
            br_list = tc.get("/api/branches")
            assert br_list.status_code == 200 and "alt_courtyard" in br_list.json()["branches"]
            alt_state = tc.get("/api/state?branch_id=alt_courtyard")
            assert alt_state.status_code == 200
            assert alt_state.json()["branch_id"] == "alt_courtyard"
            assert len(alt_state.json()["spaces"]) >= 4
    finally:
        rt.geom_worker.close()
        rt.db.close()

    # Reopen runtime from disk and verify both site_json and persisted branch survived restart
    rt2 = await create_studio_runtime(ws)
    try:
        assert rt2.site.custom_bylaws is not None
        assert rt2.site.custom_bylaws.max_ground_coverage_pct == 55.0
        assert rt2.site.custom_bylaws.setbacks.front_m == 3.5
        assert rt2.site.frontage_edge_index == 2
        assert rt2.site.include_garden is False
        assert rt2.site.unit_system == "imperial"

        mcp2 = build_aec_mcp_server(rt2)
        app2 = create_http_app(mcp2, desktop_mode=True)
        with TestClient(app2) as tc2:
            br2 = tc2.get("/api/branches")
            assert br2.status_code == 200 and "alt_courtyard" in br2.json()["branches"]
            alt_state2 = tc2.get("/api/state?branch_id=alt_courtyard")
            assert alt_state2.status_code == 200 and alt_state2.json()["branch_id"] == "alt_courtyard"
            assert len(alt_state2.json()["spaces"]) >= 4
    finally:
        rt2.geom_worker.close()
        rt2.db.close()


@pytest.mark.asyncio
async def test_regression_concepts_preserve_compact_plot_polygon_never_inflates(tmp_path: Path):
    rt = await create_studio_runtime(tmp_path / "concepts_ws")
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            gen = tc.post(
                "/api/generate",
                json={"plot_width_m": 12.0, "plot_depth_m": 18.0, "num_floors": 2, "bhk": 3},
            )
            assert gen.status_code == 200 and gen.json()["ok"] is True
            orig_poly = tc.get("/api/state").json()["site"]["plot_polygon_mm"]
            assert orig_poly == [[0, 0], [12000, 0], [12000, 18000], [0, 18000]]

            comp = tc.post("/api/concepts", json={"typology": "residential", "bhk": 3})
            assert comp.status_code == 200
            cids = [c["concept_id"] for c in comp.json()["concepts"]]
            assert "courtyard_passive" in cids

            ap = tc.post("/api/concepts/apply", json={"concept_id": "courtyard_passive"})
            assert ap.status_code == 200 and ap.json()["ok"] is True

            st_after = tc.get("/api/state").json()
            assert st_after["site"]["plot_polygon_mm"] == orig_poly, (
                f"Plot inflated on courtyard_passive apply: {st_after['site']['plot_polygon_mm']}"
            )
            plot_poly = Polygon(orig_poly)
            for sp in st_after["spaces"].values():
                if sp["room_type"] != "ots":
                    assert plot_poly.buffer(5.0).covers(Polygon(sp["polygon_mm"]))
    finally:
        rt.geom_worker.close()
        rt.db.close()
