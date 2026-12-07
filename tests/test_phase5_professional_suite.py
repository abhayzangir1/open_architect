"""Phase 5 Tests: Furniture/Shell Enrichment, Rich PBR GLB, Hybrid LLM Gateway, Multi-Agent Critique & Any-File Ingestion."""
from __future__ import annotations

import base64
import io
from pathlib import Path

import keyring
import pytest
from aec_agents import load_llm_settings, save_llm_profile
from aec_agents.llm_gateway import validate_endpoint_url
from aec_core.geometry.rich_bim_glb import build_rich_architectural_glb
from aec_core.ir import LevelBand, RealizedBIM, SiteSpec
from aec_core.ir.architectural_enricher import populate_interiors_and_shell
from aec_core.ir.arrangement_dcel import compile_arrangement_level
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_geometry_worker.cad_ifc_engine import build_ifc4x3_from_bim
from aec_geometry_worker.drawings_and_docs import export_iso19650_dxf
from aec_ingest import ingest_architectural_file
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from keyring.errors import PasswordDeleteError
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from starlette.testclient import TestClient


@pytest.fixture(autouse=True)
def _isolate_os_keyring(monkeypatch: pytest.MonkeyPatch):
    """Prevent test dummy API keys from reading/polluting the real OS Credential Manager."""
    store: dict[tuple[str, str], str] = {}

    def _get(service: str, username: str) -> str | None:
        return store.get((service, username))

    def _set(service: str, username: str, password: str) -> None:
        store[(service, username)] = password

    def _delete(service: str, username: str) -> None:
        if (service, username) not in store:
            raise PasswordDeleteError(f"No entry for {service}/{username}")
        del store[(service, username)]

    monkeypatch.setattr(keyring, "get_password", _get)
    monkeypatch.setattr(keyring, "set_password", _set)
    monkeypatch.setattr(keyring, "delete_password", _delete)
    return store


def test_enrichment_rich_pbr_glb_and_ssrf_llm_gateway(tmp_path: Path):
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3150)
    l1 = LevelBand(level_id="L1", label="First", floor_index=1, z_base_mm=3150, z_top_mm=6300)
    sp, v, w, op = compile_arrangement_level(
        level=l0,
        space_specs=[
            {"space_id": "living", "label": "Living", "room_type": "living", "polygon_mm": [(0, 0), (5000, 0), (5000, 4200), (0, 4200)]},
            {"space_id": "kitchen", "label": "Kitchen", "room_type": "kitchen", "polygon_mm": [(5000, 0), (8500, 0), (8500, 3200), (5000, 3200)]},
            {"space_id": "bed1", "label": "Master", "room_type": "bedroom", "polygon_mm": [(0, 4200), (4200, 4200), (4200, 7800), (0, 7800)]},
            {"space_id": "bath1", "label": "Bath", "room_type": "bathroom", "polygon_mm": [(4200, 4200), (6400, 4200), (6400, 6400), (4200, 6400)]},
        ],
        door_pairs=[("living", "kitchen", "room_door"), ("living", "bed1", "room_door"), ("bed1", "bath1", "bath_door")],
        registry=reg,
    )
    site = SiteSpec(plot_polygon_mm=[(-1500, -1500), (12000, -1500), (12000, 10000), (-1500, 10000)], num_floors=2)
    bim = RealizedBIM(levels={"L0": l0, "L1": l1}, spaces=sp, vertices={"L0": v}, walls=w, openings=op)
    bim = populate_interiors_and_shell(bim, site, theme_id="tropical_courtyard")

    assert len(bim.furniture) >= 6
    assert len(bim.columns) >= 4
    assert "stair_main" in bim.cores
    assert "void_stair_L1" in bim.slab_voids
    assert "roof_main" in bim.roofs
    assert bim.theme.theme_id == "tropical_courtyard"

    glb = build_rich_architectural_glb(bim, site=site)
    assert glb[:4] == b"glTF" and len(glb) > 2000

    # SSRF validation on LLM URLs
    with pytest.raises(ValueError, match="SSRF|HTTPS"):
        validate_endpoint_url("http://169.254.169.254/latest/meta-data")
    with pytest.raises(ValueError, match="HTTPS"):
        validate_endpoint_url("http://integrate.api.nvidia.com/v1")
    clean_local, is_loop = validate_endpoint_url("http://127.0.0.1:11434/v1")
    assert clean_local == "http://127.0.0.1:11434/v1" and is_loop is True

    # Profile save does NOT persist plaintext secret to llm_profiles.json
    ws = tmp_path / "ws"
    save_llm_profile(
        ws,
        profile_id="nvidia_nim",
        provider="nvidia_nim",
        display_name="NVIDIA NIM",
        base_url="https://integrate.api.nvidia.com/v1",
        model_id="meta/llama-3.3-70b-instruct",
        api_key="nvapi-super-secret-do-not-write-to-disk",
    )
    raw_cfg = (ws / "llm_profiles.json").read_text(encoding="utf-8")
    assert "nvapi-super-secret" not in raw_cfg
    st = load_llm_settings(ws)
    assert st.active_profile_id == "nvidia_nim"


@pytest.mark.asyncio
async def test_unified_ingest_all_formats_and_agent_http_endpoints(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    # 1. PNG Sketch Ingest (draw real crisp 4-room plan walls so CV polygon extractor discovers real rooms)
    img = Image.new("RGB", (320, 260), color=(252, 252, 252))
    dr = ImageDraw.Draw(img)
    dr.rectangle([24, 24, 296, 236], outline=(10, 10, 10), width=6)
    dr.line([170, 24, 170, 236], fill=(10, 10, 10), width=6)
    dr.line([24, 132, 296, 132], fill=(10, 10, 10), width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    out_png = await ingest_architectural_file(
        filename="sketch.png",
        raw_bytes=buf.getvalue(),
        workspace_dir=ws,
        reference_width_m=14.0,
    )
    assert out_png.ok and out_png.scale_calibrated is True and len(out_png.bim.spaces) >= 4

    # 2. PDF Drawing Ingest
    pw = PdfWriter()
    pw.add_blank_page(width=400, height=400)
    pbuf = io.BytesIO()
    pw.write(pbuf)
    out_pdf = await ingest_architectural_file(filename="plan.pdf", raw_bytes=pbuf.getvalue(), workspace_dir=ws)
    assert out_pdf.ok and out_pdf.source_kind == "pdf_drawing"

    # 3. 2D DXF + 3D IFC + 3D GLB Ingest
    dxf_path = export_iso19650_dxf(out_png.bim, tmp_path / "src.dxf")
    out_dxf = await ingest_architectural_file(filename="src.dxf", raw_bytes=dxf_path.read_bytes(), workspace_dir=ws)
    assert out_dxf.ok and out_dxf.source_kind == "dxf_2d" and len(out_dxf.bim.walls) >= 4

    ifc_path = build_ifc4x3_from_bim(out_png.bim, tmp_path / "src.ifc")
    out_ifc = await ingest_architectural_file(filename="src.ifc", raw_bytes=ifc_path.read_bytes(), workspace_dir=ws)
    assert out_ifc.ok and out_ifc.source_kind == "ifc_3d" and len(out_ifc.bim.spaces) >= 1

    glb_bytes = build_rich_architectural_glb(out_png.bim, site=out_png.site)
    out_glb = await ingest_architectural_file(filename="src.glb", raw_bytes=glb_bytes, workspace_dir=ws)
    assert out_glb.ok and out_glb.source_kind == "mesh_3d" and len(out_glb.bim.spaces) >= 2

    # 4. Full End-to-End Multi-Agent Chat, Theme, Wall Nudge & Ingest via FastMCP HTTP API
    rt = await create_studio_runtime(tmp_path / "rt_ws")
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            g = tc.post("/api/generate", json={"plot_width_m": 15, "plot_depth_m": 12, "num_floors": 2, "bhk": 3})
            assert g.status_code == 200 and g.json()["ok"] is True

            chat = tc.post("/api/chat", json={"prompt": "Switch facade to luxury dark architectural theme and widen doors"})
            assert chat.status_code == 200
            cd = chat.json()
            assert cd["ok"] is True and cd["verifiers_passed"] is True

            ing = tc.post(
                "/api/ingest",
                json={"filename": "client_sketch.png", "data_b64": base64.b64encode(buf.getvalue()).decode("ascii"), "reference_width_m": 13.5},
            )
            assert ing.status_code == 200 and ing.json()["ok"] is True

            st = tc.get("/api/state").json()
            wid = next(iter(st["walls"]))
            mv = tc.post("/api/edit/move_wall", json={"wall_id": wid, "dx_mm": 100, "dy_mm": 0})
            assert mv.status_code == 200 and mv.json()["ok"] is True

            dxf_dl = tc.get("/api/export/dxf")
            assert dxf_dl.status_code == 200 and len(dxf_dl.content) > 1000
    finally:
        rt.geom_worker.close()
        rt.db.close()
