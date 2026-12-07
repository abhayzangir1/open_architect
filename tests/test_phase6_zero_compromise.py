"""Phase 6 Zero-Compromise Strict Audit & Verification Suite."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
import pytest
from aec_agents import build_program_intent
from aec_core.ir import SiteSpec
from aec_core.solver.zoning_cpsat import compile_intent_to_bim
from aec_ingest import ingest_architectural_file
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from aec_verifiers import (
    estimate_boq_and_carbon,
    verify_clearance_raycast,
    verify_spatial_and_code,
    verify_vastu_and_daylight,
)
from PIL import Image, ImageDraw
from pypdf import PdfReader
from shapely.geometry import box
from starlette.testclient import TestClient


@pytest.mark.asyncio
async def test_honest_image_photo_and_l_shape_extraction(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    # 1. Blank image MUST NOT fabricate 4 rooms
    blank = Image.new("RGB", (240, 240), (250, 250, 250))
    b_buf = io.BytesIO()
    blank.save(b_buf, format="PNG")
    out_blank = await ingest_architectural_file(
        filename="blank.png", raw_bytes=b_buf.getvalue(), workspace_dir=ws, reference_width_m=12.0
    )
    assert out_blank.source_kind == "sketch_unpartitioned"
    assert len(out_blank.bim.spaces) == 1

    # 2. Vivid exterior photo MUST be flagged as photographic reference, not a 4-room plan
    arr = np.zeros((200, 260, 3), dtype=np.uint8)
    arr[:90, :, :] = [65, 135, 225]  # bright sky
    arr[90:, :, :] = [45, 125, 55]   # lawn
    arr[70:150, 80:180, :] = [195, 110, 60]  # facade mass
    p_buf = io.BytesIO()
    Image.fromarray(arr).save(p_buf, format="PNG")
    out_photo = await ingest_architectural_file(
        filename="house_front.jpg", raw_bytes=p_buf.getvalue(), workspace_dir=ws
    )
    assert out_photo.source_kind in {"exterior_photo", "interior_reference"}
    assert len(out_photo.bim.spaces) == 1

    # 3. Genuine L-shaped multi-room floorplan PNG preserves actual non-rectangular room contour
    l_img = Image.new("RGB", (360, 360), (255, 255, 255))
    dr = ImageDraw.Draw(l_img)
    # L-shaped living wing + upper bedroom wing + bath wing
    dr.polygon([(30, 30), (330, 30), (330, 180), (190, 180), (190, 330), (30, 330)], outline=(0, 0, 0), width=6)
    dr.line([190, 30, 190, 180], fill=(0, 0, 0), width=6)
    dr.line([30, 180, 190, 180], fill=(0, 0, 0), width=6)
    l_buf = io.BytesIO()
    l_img.save(l_buf, format="PNG")
    out_l = await ingest_architectural_file(
        filename="l_plan.png", raw_bytes=l_buf.getvalue(), workspace_dir=ws, reference_width_m=18.0
    )
    assert out_l.source_kind == "floorplan_cv"
    assert len(out_l.bim.spaces) == 3


def test_zero_clash_sa_interiors_boq_sensitivity_and_strict_blockers():
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (18000, 0), (18000, 15000), (0, 15000)],
        num_floors=2,
        vastu_mode="advisory",
        finish_tier="standard",
        soil_type="normal",
    )

    for typology, bhk, has_ots in [("residential", 4, True), ("cafe", 0, True), ("office", 0, False)]:
        intent = build_program_intent(typology=typology, bhk=bhk, num_floors=2, include_courtyard=has_ots)
        bim = compile_intent_to_bim(intent, site)
        assert len(bim.furniture) >= 4
        assert len(bim.lighting) >= 4
        assert len(bim.mep_runs) >= 2
        assert len(bim.exterior_features) >= 3

        # Zero stair-vs-furniture & furniture-vs-furniture clashes strictly enforced
        clr = verify_clearance_raycast(bim)
        assert clr.passed is True, f"Typology {typology} failed clearance: {clr.errors}"
        if has_ots:
            assert any(sp.room_type == "ots" for sp in bim.spaces.values())

        # Elemental BOQ sensitivity: deleting doors/windows/columns/furniture/roof MUST drop cost sharply
        full_boq = estimate_boq_and_carbon(bim, site=site).metrics["estimated_cost"]
        stripped = bim.model_copy(deep=True)
        stripped.openings.clear()
        stripped.columns.clear()
        stripped.furniture.clear()
        stripped.roofs.clear()
        stripped.exterior_features.clear()
        stripped_boq = estimate_boq_and_carbon(stripped, site=site).metrics["estimated_cost"]
        assert stripped_boq < full_boq * 0.85

        # Inject a deliberate stair-vs-furniture collision and verify strict blocker triggers!
        bad = bim.model_copy(deep=True)
        if bad.cores and bad.furniture:
            c = next(iter(bad.cores.values()))
            f = next(iter(bad.furniture.values()))
            f.x_mm = c.x_mm
            f.y_mm = c.y_mm
            f.level_id = "L0"
            rep_bad = verify_clearance_raycast(bad)
            assert rep_bad.passed is False and rep_bad.blocking_count >= 1
            assert any(e.code == "STAIR_FURNITURE_CLASH" for e in rep_bad.errors)

    # Budget ceiling & soil/finish sensitivity checks
    res_bim = compile_intent_to_bim(build_program_intent(typology="residential", bhk=3, num_floors=2), site)
    site_lux = site.model_copy(update={"finish_tier": "luxury", "soil_type": "black_cotton"})
    site_eco = site.model_copy(update={"finish_tier": "economy", "soil_type": "rocky"})
    cost_lux = estimate_boq_and_carbon(res_bim, site=site_lux).metrics["estimated_cost"]
    cost_eco = estimate_boq_and_carbon(res_bim, site=site_eco).metrics["estimated_cost"]
    assert cost_lux > cost_eco * 1.35

    site_tight = site.model_copy(update={"target_budget": 100000.0})
    rep_budget = estimate_boq_and_carbon(res_bim, site=site_tight)
    assert rep_budget.passed is False and any(e.code == "BUDGET_EXCEEDED" for e in rep_budget.errors)

    vd = verify_vastu_and_daylight(res_bim, site=site)
    assert vd.metrics["lighting_fixtures"] >= 4
    assert verify_spatial_and_code(res_bim, site=site).passed is True
    # Ensure box import sanity check never leaves unused geometric assumptions
    assert box(0, 0, 10, 10).area == 100.0


@pytest.mark.asyncio
async def test_multi_typology_chat_concepts_pdf_drawing_book_and_furniture_edit(tmp_path: Path):
    rt = await create_studio_runtime(tmp_path / "rt")
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            # 1. Courtyard 4BHK architectural prompt creates real OTS courtyard & passes checks
            ch1 = tc.post(
                "/api/chat",
                json={"prompt": "Design a 4BHK 2 floor courtyard villa with tropical theme"},
            )
            assert ch1.status_code == 200 and ch1.json()["ok"] is True
            st1 = tc.get("/api/state").json()
            assert any(sp["room_type"] == "ots" for sp in st1["spaces"].values())
            assert len(st1["spaces"]) >= 7

            # 2. Commercial Specialty Cafe prompt switches typology cleanly
            ch2 = tc.post(
                "/api/chat",
                json={"prompt": "Design a specialty cafe with commercial kitchen and seating lounge"},
            )
            assert ch2.status_code == 200 and ch2.json()["ok"] is True
            st2 = tc.get("/api/state").json()
            assert any(sp["room_type"] == "cafe" for sp in st2["spaces"].values())

            # 3. 3-Concept Optioneering + Apply Scheme
            cp = tc.post("/api/concepts", json={"typology": "residential", "bhk": 3})
            assert cp.status_code == 200
            comp = cp.json()
            assert len(comp["concepts"]) == 3
            rec_id = comp["recommended_id"]
            ap = tc.post("/api/concepts/apply", json={"concept_id": rec_id})
            assert ap.status_code == 200 and ap.json()["ok"] is True

            # 4. Interactive furniture nudge & GLB / Drawing Book PDF export (multi-page w/ SVG plans!)
            st3 = tc.get("/api/state").json()
            fid = next(iter(st3["furniture"]))
            mvf = tc.post("/api/edit/move_furniture", json={"item_id": fid, "dx_mm": 100, "dy_mm": 0})
            assert mvf.status_code == 200

            pdf_resp = tc.get("/api/export/pdf")
            assert pdf_resp.status_code == 200 and pdf_resp.content[:4] == b"%PDF"
            reader = PdfReader(io.BytesIO(pdf_resp.content))
            assert len(reader.pages) >= 2
            pdf_text = "\n".join(pg.extract_text() or "" for pg in reader.pages)
            assert "Architectural Floorplan Plates" in pdf_text
            assert "Elemental Cost Takeoff" in pdf_text

            glb_resp = tc.get("/api/export/glb")
            assert glb_resp.status_code == 200 and glb_resp.content[:4] == b"glTF" and len(glb_resp.content) > 3000
    finally:
        rt.geom_worker.close()
        rt.db.close()


@pytest.mark.asyncio
async def test_mid_task_patch_preserves_pinned_room_and_all_http_exports(tmp_path: Path):
    rt = await create_studio_runtime(tmp_path / "m5_rt")
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            g = tc.post(
                "/api/generate",
                json={"plot_width_m": 12.0, "plot_depth_m": 18.0, "num_floors": 2, "bhk": 3},
            )
            assert g.status_code == 200 and g.json()["ok"] is True

            st0 = tc.get("/api/state").json()
            assert st0["site"]["plot_polygon_mm"][1][0] == 12000
            pin_sid = "bed1" if "bed1" in st0["spaces"] else next(iter(st0["spaces"]))
            orig_poly = st0["spaces"][pin_sid]["polygon_mm"]

            # Pin room
            pin_r = tc.post("/api/edit/pin", json={"target_id": pin_sid, "pinned": True})
            assert pin_r.status_code == 200

            # Mid-task chat patch must NOT wipe plot to 15x12.5 and MUST preserve pinned room
            ch = tc.post("/api/chat", json={"prompt": "Add a home study and widen doors"})
            assert ch.status_code == 200 and ch.json()["ok"] is True
            st1 = tc.get("/api/state").json()
            assert st1["site"]["plot_polygon_mm"][1][0] == 12000
            assert st1["spaces"][pin_sid]["polygon_mm"] == orig_poly

            # Undo & Redo
            un = tc.post("/api/edit/undo", json={})
            assert un.status_code == 200
            re_ = tc.post("/api/edit/redo", json={})
            assert re_.status_code == 200

            # SSE design-stream
            sse = tc.get("/api/projects/studio_default/branches/main/design-stream?prompt=Switch+to+nordic+theme")
            assert sse.status_code == 200
            assert "event: step" in sse.text and "event: complete" in sse.text

            # Full HTTP exports: xlsx, csv, elevations_svg, bcf + import/bcf, .archproj roundtrip
            xlsx_r = tc.get("/api/export/xlsx")
            assert xlsx_r.status_code == 200 and xlsx_r.content[:2] == b"PK"

            csv_r = tc.get("/api/export/csv")
            assert csv_r.status_code == 200 and b"Total" in csv_r.content

            svg_r = tc.get("/api/export/elevations_svg?view=all")
            assert svg_r.status_code == 200 and "front" in svg_r.json()["views"]

            bcf_r = tc.get("/api/export/bcf")
            assert bcf_r.status_code == 200 and bcf_r.content[:2] == b"PK"
            bcf_imp = tc.post(
                "/api/import/bcf",
                json={"data_b64": base64.b64encode(bcf_r.content).decode("ascii")},
            )
            assert bcf_imp.status_code == 200 and len(bcf_imp.json()["topics"]) >= 1

            arch_r = tc.get("/api/projects/studio_default/export.archproj")
            assert arch_r.status_code == 200 and arch_r.content[:2] == b"PK"
            arch_imp = tc.post(
                "/api/projects/import.archproj",
                json={"data_b64": base64.b64encode(arch_r.content).decode("ascii"), "activate": False},
            )
            assert arch_imp.status_code == 200 and arch_imp.json()["ok"] is True

            # Tier-2 generation HTTP route
            t2 = tc.post("/api/tier2/generate", json={"engines": ["energyplus", "calculix"]})
            assert t2.status_code == 200 and len(t2.json()["jobs"]) == 2
    finally:
        rt.geom_worker.close()
        rt.db.close()


@pytest.mark.asyncio
async def test_hybrid_ai_security_dpapi_ssrf_intake_and_live_keyring_ollama(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import logging
    import sys

    import keyring
    from aec_agents import (
        SecretRedactingFilter,
        SSRFBlockedError,
        discover_ollama_models,
        get_profile_api_key,
        parse_brief_to_intent_and_site,
        probe_and_discover_models,
        redact_secrets,
        save_llm_profile,
        set_profile_api_key,
        validate_and_pin_url,
    )
    from keyring.errors import KeyringError

    # 1. Secret redaction
    sample = "Authorization: Bearer tok123456 nvapi-abcdef12345 sk-secretkey99 AIzaSyAbCdEf12345 X-Architect-Token=xyz999"
    masked = redact_secrets(sample)
    assert "nvapi-" not in masked and "sk-secretkey99" not in masked and "AIzaSyAbCdEf" not in masked and "tok123456" not in masked
    flt = SecretRedactingFilter()
    rec = logging.LogRecord("test", logging.INFO, __file__, 1, sample, (), None)
    flt.filter(rec)
    assert "nvapi-" not in rec.getMessage()

    # 2. SSRF IPv6-mapped IPv4 & metadata rejection
    with pytest.raises(SSRFBlockedError):
        validate_and_pin_url("http://[::ffff:169.254.169.254]/latest/meta-data")
    with pytest.raises(SSRFBlockedError):
        validate_and_pin_url("https://10.0.0.5/v1", allow_lan=False)
    ep_lan = validate_and_pin_url("http://192.168.1.50:11434", allow_lan=True, has_secret=False)
    assert ep_lan.pinned_base_url == "http://192.168.1.50:11434"

    # 3. Win32 DPAPI encrypted fallback & legacy 'automate-architect' keyring fallback
    ws = tmp_path / "ai_ws"
    ws.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        def _fail_set(*_a, **_k):
            raise KeyringError("No keyring")

        def _fail_get(*_a, **_k):
            raise KeyringError("No keyring")

        monkeypatch.setattr(keyring, "set_password", _fail_set)
        monkeypatch.setattr(keyring, "get_password", _fail_get)
        mode = set_profile_api_key("openai", "sk-dpapi-test-key-12345", workspace_dir=ws)
        assert mode == "dpapi"
        raw_fb = (ws / ".provider_secrets.json").read_text(encoding="utf-8")
        assert "sk-dpapi-test-key" not in raw_fb and "dpapi:" in raw_fb
        assert get_profile_api_key("openai", workspace_dir=ws) == "sk-dpapi-test-key-12345"
        monkeypatch.undo()

    # Legacy keyring fallback check
    def _legacy_get(service: str, user: str):
        if service == "automate-architect" and user == "openrouter":
            return "sk-legacy-or-9876"
        return None

    monkeypatch.setattr(keyring, "get_password", _legacy_get)
    assert get_profile_api_key("openrouter", workspace_dir=tmp_path / "empty_ws") == "sk-legacy-or-9876"
    monkeypatch.undo()

    # 4. Intake parser across imperial/Indian land units, budget, soil & city
    in1 = parse_brief_to_intent_and_site(
        "Design a 3BHK duplex with courtyard and stilt parking on 30x40 ft plot in Bengaluru, strict vastu, black cotton soil, luxury finish, budget 95 lakhs"
    )
    assert in1.site.dcr_pack_id == "in_bbmp_res"
    assert in1.site.has_stilt_parking is True
    assert in1.site.vastu_mode == "strict"
    assert in1.site.soil_type == "black_cotton"
    assert in1.site.finish_tier == "luxury"
    assert in1.site.target_budget == 9_500_000.0
    assert abs(in1.site.plot_polygon_mm[1][0] - 9144) < 20

    in2 = parse_brief_to_intent_and_site("4BHK villa on 5 cents in Chennai with study")
    assert in2.site.city_index_key == "chennai"
    assert in2.include_study is True

    # 5. Ollama installed-only discovery (NO pull!)
    ol = await discover_ollama_models("http://127.0.0.1:11434")
    assert ol["pull_disabled"] is True
    assert isinstance(ol["models"], list)

    # 6. Live keyring probe for nvidia_nim if configured on this machine
    try:
        nim_key = keyring.get_password("agentic-aec-studio", "nvidia_nim")
    except Exception:  # noqa: BLE001
        nim_key = None
    if nim_key:
        save_llm_profile(
            ws,
            profile_id="nvidia_nim",
            provider="nvidia_nim",
            display_name="NVIDIA NIM",
            base_url="https://integrate.api.nvidia.com/v1",
            model_id="meta/llama-3.3-70b-instruct",
        )
        pr = await probe_and_discover_models(ws, "nvidia_nim")
        assert pr.ok is True and len(pr.models) >= 1
        assert nim_key not in str(pr)
