"""End-to-End Intake Modalities, 2D/3D Outputs, Mid-Task Continuity & External Connectors Suite."""
from __future__ import annotations

import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import ezdxf
import ifcopenshell
import ifcopenshell.api
import keyring
import numpy as np
import pytest
import trimesh
from aec_agents import save_llm_profile
from aec_cli.main import app as cli_app
from aec_core.geometry.rich_bim_glb import build_rich_architectural_glb
from aec_core.ir import LevelBand, RealizedBIM, SiteSpec
from aec_core.ir.architectural_enricher import populate_interiors_and_shell
from aec_core.ir.arrangement_dcel import compile_arrangement_level
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_geometry_worker.drawings_and_docs import export_iso19650_dxf
from aec_ingest import ingest_architectural_file
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from aec_mcp.server import ALWAYS_VISIBLE_TOOLS
from fastmcp import Client
from keyring.errors import PasswordDeleteError
from PIL import Image, ImageDraw
from pypdf import PdfWriter
from starlette.testclient import TestClient
from typer.testing import CliRunner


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


def _make_colored_2d_plan_png() -> bytes:
    """Create a color-zoned 2D architectural floorplan (low white_paper_frac, high color_std, orthogonal walls)."""
    img = Image.new("RGB", (360, 280), color=(215, 220, 210))
    dr = ImageDraw.Draw(img)
    # 4 colored room fills (no pure white background)
    dr.rectangle([28, 28, 180, 140], fill=(242, 216, 182))  # Warm Living
    dr.rectangle([180, 28, 332, 140], fill=(192, 228, 204))  # Mint Kitchen
    dr.rectangle([28, 140, 180, 252], fill=(188, 212, 238))  # Sky Bedroom 1
    dr.rectangle([180, 140, 332, 252], fill=(224, 198, 234))  # Lavender Bedroom 2
    # Crisp dark orthogonal architectural walls
    dr.rectangle([28, 28, 332, 252], outline=(18, 22, 28), width=7)
    dr.line([180, 28, 180, 252], fill=(18, 22, 28), width=7)
    dr.line([28, 140, 332, 140], fill=(18, 22, 28), width=7)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_exterior_photo_png() -> bytes:
    """Create a synthetic exterior house photo with sky-blue top, green lawn bottom, and facade block."""
    img = Image.new("RGB", (320, 240), color=(110, 175, 235))
    dr = ImageDraw.Draw(img)
    dr.rectangle([0, 0, 320, 110], fill=(100, 170, 235))  # Sky
    dr.rectangle([0, 155, 320, 240], fill=(65, 145, 70))  # Lawn
    dr.rectangle([75, 85, 245, 185], fill=(210, 180, 145), outline=(90, 70, 55), width=3)  # House mass
    dr.polygon([(65, 85), (160, 40), (255, 85)], fill=(150, 65, 50))  # Pitched roof
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_crisp_bw_plan_png() -> bytes:
    img = Image.new("RGB", (320, 260), color=(252, 252, 252))
    dr = ImageDraw.Draw(img)
    dr.rectangle([24, 24, 296, 236], outline=(10, 10, 10), width=6)
    dr.line([170, 24, 170, 236], fill=(10, 10, 10), width=6)
    dr.line([24, 132, 296, 132], fill=(10, 10, 10), width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_ifc_walls_only_bytes(out_path: Path) -> bytes:
    """Build a valid IFC4 file containing enclosed IfcWall segments on Storey 0 and NO IfcSpace."""
    f = ifcopenshell.api.run("project.create_file", version="IFC4")
    proj = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcProject", name="WallsOnly")
    ifcopenshell.api.run("unit.assign_unit", f, length={"is_metric": True, "raw": "METRES"})
    ctx = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    body = ifcopenshell.api.run("context.add_context", f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx)
    site = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSite", name="Site")
    bldg = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuilding", name="Bldg")
    st = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name="Level 0")
    st.Elevation = 0.0
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=proj, products=[site])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=site, products=[bldg])
    ifcopenshell.api.run("aggregate.assign_object", f, relating_object=bldg, products=[st])

    # Two adjacent 4m x 4m bays formed by walls: x in [0, 4, 8], y in [0, 4]
    segs = [
        ((0.0, 0.0), (4.0, 0.0)),
        ((4.0, 0.0), (8.0, 0.0)),
        ((8.0, 0.0), (8.0, 4.0)),
        ((8.0, 4.0), (4.0, 4.0)),
        ((4.0, 4.0), (0.0, 4.0)),
        ((0.0, 4.0), (0.0, 0.0)),
        ((4.0, 0.0), (4.0, 4.0)),
    ]
    for idx, ((x0, y0), (x1, y1)) in enumerate(segs):
        w = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcWall", name=f"W_{idx}")
        ifcopenshell.api.run("spatial.assign_container", f, relating_structure=st, products=[w])
        rep = ifcopenshell.api.run(
            "geometry.add_wall_representation",
            f,
            context=body,
            length=((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5,
            height=3.0,
            thickness=0.2,
        )
        ifcopenshell.api.run("geometry.assign_representation", f, product=w, representation=rep)
        ang = float(np.arctan2(y1 - y0, x1 - x0))
        mat = np.eye(4)
        mat[0, 0], mat[0, 1] = np.cos(ang), -np.sin(ang)
        mat[1, 0], mat[1, 1] = np.sin(ang), np.cos(ang)
        mat[0, 3], mat[1, 3] = x0, y0
        ifcopenshell.api.run("geometry.edit_object_placement", f, product=w, matrix=mat)
    f.write(str(out_path))
    return out_path.read_bytes()


def _make_multistorey_obj_bytes() -> bytes:
    """Create a 2-storey Z-up OBJ mesh with two partitioned bays per floor."""
    parts = []
    for z0 in (0.0, 3.15):
        for x0, x1 in ((0.0, 4.5), (4.7, 9.0)):
            # Hollow perimeter walls for each bay so Z-slice yields closed cycles
            for bx0, bx1, by0, by1 in (
                (x0, x1, 0.0, 0.2),
                (x0, x1, 4.8, 5.0),
                (x0, x0 + 0.2, 0.0, 5.0),
                (x1 - 0.2, x1, 0.0, 5.0),
            ):
                b = trimesh.creation.box(extents=[bx1 - bx0, by1 - by0, 3.0])
                b.apply_translation([(bx0 + bx1) * 0.5, (by0 + by1) * 0.5, z0 + 1.5])
                parts.append(b)
    scene = trimesh.util.concatenate(parts)
    return scene.export(file_type="obj").encode("utf-8")


@pytest.mark.asyncio
async def test_all_intake_modalities_and_2d_3d_outputs(tmp_path: Path):
    ws = tmp_path / "ingest_ws"
    ws.mkdir(parents=True, exist_ok=True)

    # 1. Exterior house photo
    out_photo = await ingest_architectural_file(
        filename="house_front.png",
        raw_bytes=_make_exterior_photo_png(),
        workspace_dir=ws,
    )
    assert out_photo.ok and out_photo.source_kind == "exterior_photo"

    # 2. Colored 2D architectural plan (must NOT collapse to exterior_photo single bay!)
    out_colored = await ingest_architectural_file(
        filename="colored_plan.png",
        raw_bytes=_make_colored_2d_plan_png(),
        workspace_dir=ws,
        reference_width_m=14.0,
    )
    assert out_colored.ok
    assert out_colored.source_kind != "exterior_photo"
    assert len(out_colored.bim.spaces) >= 4

    # 3. Crisp B/W floorplan image
    out_bw = await ingest_architectural_file(
        filename="bw_plan.png",
        raw_bytes=_make_crisp_bw_plan_png(),
        workspace_dir=ws,
        reference_width_m=14.0,
    )
    assert out_bw.ok and out_bw.scale_calibrated is True and len(out_bw.bim.spaces) >= 4

    # 4. 2D DXF
    dxf_path = export_iso19650_dxf(out_bw.bim, tmp_path / "in_plan.dxf")
    out_dxf = await ingest_architectural_file(filename="in_plan.dxf", raw_bytes=dxf_path.read_bytes(), workspace_dir=ws)
    assert out_dxf.ok and out_dxf.source_kind == "dxf_2d" and len(out_dxf.bim.walls) >= 4

    # 5. PDF drawing
    pw = PdfWriter()
    pw.add_blank_page(width=500, height=400)
    pbuf = io.BytesIO()
    pw.write(pbuf)
    out_pdf = await ingest_architectural_file(filename="plan.pdf", raw_bytes=pbuf.getvalue(), workspace_dir=ws)
    assert out_pdf.ok and out_pdf.source_kind == "pdf_drawing"

    # 6. IFC with wall-derived space fallback (no IfcSpace in IFC!)
    ifc_bytes = _make_ifc_walls_only_bytes(tmp_path / "walls_only.ifc")
    out_ifc = await ingest_architectural_file(filename="walls_only.ifc", raw_bytes=ifc_bytes, workspace_dir=ws)
    assert out_ifc.ok and out_ifc.source_kind == "ifc_3d"
    assert len(out_ifc.bim.spaces) >= 2

    # 7. 1-storey partitioned 3D GLB & multi-storey 3D GLB + OBJ
    glb_1f = build_rich_architectural_glb(out_bw.bim, site=out_bw.site)
    out_glb_1f = await ingest_architectural_file(filename="one_floor.glb", raw_bytes=glb_1f, workspace_dir=ws)
    assert out_glb_1f.ok and out_glb_1f.source_kind == "mesh_3d" and len(out_glb_1f.bim.spaces) >= 2

    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="G", floor_index=0, z_base_mm=0, z_top_mm=3150)
    l1 = LevelBand(level_id="L1", label="F1", floor_index=1, z_base_mm=3150, z_top_mm=6300)
    sp0, v0, w0, op0 = compile_arrangement_level(
        level=l0,
        space_specs=[
            {"space_id": "s0a", "label": "Liv", "room_type": "living", "polygon_mm": [(0, 0), (5000, 0), (5000, 4500), (0, 4500)]},
            {"space_id": "s0b", "label": "Bed", "room_type": "bedroom", "polygon_mm": [(5000, 0), (9000, 0), (9000, 4500), (5000, 4500)]},
        ],
        door_pairs=[("s0a", "s0b", "room_door")],
        registry=reg,
    )
    sp1, v1, w1, op1 = compile_arrangement_level(
        level=l1,
        space_specs=[
            {"space_id": "s1a", "label": "L1A", "room_type": "bedroom", "polygon_mm": [(0, 0), (5000, 0), (5000, 4500), (0, 4500)]},
            {"space_id": "s1b", "label": "L1B", "room_type": "bedroom", "polygon_mm": [(5000, 0), (9000, 0), (9000, 4500), (5000, 4500)]},
        ],
        door_pairs=[("s1a", "s1b", "room_door")],
        registry=reg,
    )
    site_2f = SiteSpec(plot_polygon_mm=[(-1500, -1500), (11000, -1500), (11000, 7000), (-1500, 7000)], num_floors=2)
    bim_2f = populate_interiors_and_shell(
        RealizedBIM(levels={"L0": l0, "L1": l1}, spaces={**sp0, **sp1}, vertices={"L0": v0, "L1": v1}, walls={**w0, **w1}, openings={**op0, **op1}),
        site_2f,
    )
    glb_2f = build_rich_architectural_glb(bim_2f, site=site_2f)
    out_glb_2f = await ingest_architectural_file(filename="two_floor.glb", raw_bytes=glb_2f, workspace_dir=ws)
    assert out_glb_2f.ok and len(out_glb_2f.bim.levels) >= 2 and len(out_glb_2f.bim.spaces) >= 2

    out_obj_2f = await ingest_architectural_file(filename="two_floor.obj", raw_bytes=_make_multistorey_obj_bytes(), workspace_dir=ws)
    assert out_obj_2f.ok and len(out_obj_2f.bim.levels) >= 2 and len(out_obj_2f.bim.spaces) >= 2

    # 8. HTTP 2D + 3D exports & .archproj roundtrip + brief parsing
    rt = await create_studio_runtime(tmp_path / "rt_exports")
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            pb = tc.post("/api/parse-brief", json={"prompt": "3BHK 2-floor modern villa on 14m x 12m plot"})
            assert pb.status_code == 200 and pb.json()["bhk"] == 3

            g = tc.post("/api/generate", json={"plot_width_m": 14, "plot_depth_m": 12, "num_floors": 2, "bhk": 3})
            assert g.status_code == 200 and g.json()["ok"] is True

            # 2D exports
            r_dxf = tc.get("/api/export/dxf")
            assert r_dxf.status_code == 200 and len(r_dxf.content) > 1000
            doc = ezdxf.read(io.StringIO(r_dxf.content.decode("utf-8", errors="ignore")))
            assert len(doc.layers) >= 21

            r_svg = tc.get("/api/export/elevations_svg?view=all")
            assert r_svg.status_code == 200
            views = r_svg.json()["views"]
            assert {"front", "right", "rear", "left", "section"}.issubset(views.keys())

            r_pdf = tc.get("/api/export/pdf")
            assert r_pdf.status_code == 200 and r_pdf.content[:5] == b"%PDF-"

            r_xlsx = tc.get("/api/export/xlsx")
            assert r_xlsx.status_code == 200 and r_xlsx.content[:2] == b"PK"

            r_csv = tc.get("/api/export/csv")
            assert r_csv.status_code == 200 and len(r_csv.content) > 50

            # 3D exports
            r_glb = tc.get("/api/export/glb")
            assert r_glb.status_code == 200 and r_glb.content[:4] == b"glTF"

            r_ifc = tc.get("/api/export/ifc")
            assert r_ifc.status_code == 200 and b"IFC4X3" in r_ifc.content

            r_step = tc.get("/api/export/step")
            assert r_step.status_code == 200 and b"ISO-10303-21" in r_step.content

            # .archproj export & import
            arch_dl = tc.get(f"/api/projects/{rt.project_id}/export.archproj")
            assert arch_dl.status_code == 200 and arch_dl.content[:2] == b"PK"
            arch_imp = tc.post(
                "/api/projects/import.archproj",
                json={"data_b64": base64.b64encode(arch_dl.content).decode("ascii"), "activate": True},
            )
            assert arch_imp.status_code == 200 and arch_imp.json()["ok"] is True
    finally:
        rt.geom_worker.close()
        rt.db.close()


@pytest.mark.asyncio
async def test_midtask_branches_site_preservation_chat_history_pins_undo_cas(tmp_path: Path):
    """Verify branch switching across all endpoints, api_generate site preservation, SSE+chat_history injection, pins, undo/redo & CAS 409."""
    recorded_bodies: list[dict[str, Any]] = []

    class _ChatCaptureHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            ln = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
            recorded_bodies.append(body)
            reply_obj = {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"summary": f"Follow-up acknowledged (msgs={len(body.get('messages', []))})."}),
                        }
                    }
                ]
            }
            # Execute a harmless tool call so StudioCrew uses llm_hybrid path cleanly
            msgs = body.get("messages", [])
            if not any(m.get("role") == "tool" for m in msgs):
                reply_obj = {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c_ver", "type": "function", "function": {"name": "run_verifiers", "arguments": "{}"}}
                                ],
                            }
                        }
                    ]
                }
            raw = json.dumps(reply_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _ChatCaptureHandler)
    port = int(httpd.server_address[1])
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()

    ws = tmp_path / "midtask_ws"
    rt = await create_studio_runtime(ws)
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            # 1. api_generate preserves advanced rt.site fields across subsequent calls
            g1 = tc.post(
                "/api/generate",
                json={
                    "plot_width_m": 15.0,
                    "plot_depth_m": 12.0,
                    "num_floors": 2,
                    "bhk": 3,
                    "preferred_theme_hint": "tropical_courtyard",
                    "climate_zone": "hot_humid",
                    "exterior_style": "vernacular_courtyard",
                    "floor_to_floor_mm": 3300,
                    "terrain": {
                        "points_mm": [[0, 0, 0], [15000, 0, 200], [15000, 12000, 400], [0, 12000, 100]],
                        "triangles": [[0, 1, 2], [0, 2, 3]],
                    },
                },
            )
            assert g1.status_code == 200 and g1.json()["ok"] is True

            # Subsequent partial /api/generate omits advanced fields -> must preserve them!
            g2 = tc.post("/api/generate", json={"plot_width_m": 15.0, "plot_depth_m": 12.0, "num_floors": 2, "bhk": 2})
            assert g2.status_code == 200
            st_site = tc.get("/api/state").json()["site"]
            assert st_site["preferred_theme_hint"] == "tropical_courtyard"
            assert st_site["climate_zone"] == "hot_humid"
            assert st_site["exterior_style"] == "vernacular_courtyard"
            assert st_site["floor_to_floor_mm"] == 3300
            assert st_site["terrain"] is not None and len(st_site["terrain"]["triangles"]) == 2

            # 2. Branch create + theme mutation on alt branch + POST /api/branches/switch + branch-scoped endpoints
            br_new = tc.post("/api/branches", json={"branch_id": "dark_alt", "from_branch": "main"})
            assert br_new.status_code == 200
            sw_alt = tc.post("/api/branches/switch", json={"branch_id": "dark_alt"})
            assert sw_alt.status_code == 200 and sw_alt.json()["branch_id"] == "dark_alt"

            th_alt = tc.post("/api/edit/theme", json={"theme_id": "luxury_dark"})
            assert th_alt.status_code == 200 and th_alt.json()["branch_id"] == "dark_alt"

            # Verify active branch endpoints reflect dark_alt, while ?branch_id=main still reflects main
            assert tc.get("/api/state").json()["theme"]["theme_id"] == "luxury_dark"
            assert tc.get("/api/state?branch_id=main").json()["theme"]["theme_id"] != "luxury_dark"
            assert tc.get("/api/verifiers").json()["branch_id"] == "dark_alt"
            assert tc.get("/api/audit").json()["branch_id"] == "dark_alt"
            assert tc.get("/api/model.glb").content[:4] == b"glTF"
            assert tc.get("/api/export/dxf").status_code == 200

            # Switch back to main and verify
            sw_main = tc.post("/api/branches/switch", json={"branch_id": "main"})
            assert sw_main.status_code == 200 and sw_main.json()["branch_id"] == "main"
            assert tc.get("/api/state").json()["theme"]["theme_id"] != "luxury_dark"

            # 3. Pin preservation + CAS 409 + Undo/Redo
            st0 = tc.get("/api/state").json()
            pin_sid = next(sid for sid, sp in st0["spaces"].items() if sp["room_type"] != "ots")
            orig_poly = st0["spaces"][pin_sid]["polygon_mm"]
            assert tc.post("/api/edit/pin", json={"target_id": pin_sid, "pinned": True}).json()["ok"] is True

            ins = tc.post(
                "/api/edit/patch",
                json={"op": "insert_room", "payload": {"room_id": "extra_study", "room_type": "study", "target_area_sqm": 9.0, "floor_index": 0}},
            )
            assert ins.status_code == 200
            st_after_ins = tc.get("/api/state").json()
            assert st_after_ins["spaces"][pin_sid]["pinned_by_user"] is True
            assert st_after_ins["spaces"][pin_sid]["polygon_mm"] == orig_poly

            # CAS 409 on stale revision
            wid = next(iter(st_after_ins["walls"]))
            assert tc.post("/api/edit/move_wall", json={"wall_id": wid, "dx_mm": 50, "dy_mm": 0, "expected_rev_sha256": "deadbeef" * 8}).status_code == 409
            assert tc.post("/api/edit/patch", json={"op": "update_style", "expected_revision_id": 999999, "payload": {"theme_id": "warm_modern"}}).status_code == 409

            # Undo & Redo
            rev_before_undo = st_after_ins["rev_sha256"]
            u_res = tc.post("/api/edit/undo")
            assert u_res.status_code == 200 and u_res.json()["rev_sha256"] != rev_before_undo
            r_res = tc.post("/api/edit/redo")
            assert r_res.status_code == 200 and r_res.json()["rev_sha256"] == rev_before_undo

            # 4. SSE design-stream persistence + GET /api/chat + multi-turn chat_history injection into StudioCrew
            sse = tc.post(
                f"/api/projects/{rt.project_id}/branches/main/design-stream",
                json={"prompt": "Remember our target aesthetic is minimalist scandi wood"},
            )
            assert sse.status_code == 200 and "event: complete" in sse.text

            hist_resp = tc.get(f"/api/chat?project_id={rt.project_id}")
            assert hist_resp.status_code == 200
            msgs = hist_resp.json()["messages"]
            assert any(m["role"] == "user" and "minimalist scandi wood" in m["content"] for m in msgs)
            assert any(m["role"] == "assistant" for m in msgs)

            # Configure local HTTP LLM profile so next /api/chat proves chat_history is injected into StudioCrew LLM messages
            save_llm_profile(
                ws,
                profile_id="openai",
                provider="openai",
                display_name="History Capture",
                base_url=f"http://127.0.0.1:{port}/v1",
                model_id="gpt-4.1-mini",
                api_key="sk-history-check-000",
                allow_lan=True,
                allow_insecure_http_auth=True,
            )
            chat2 = tc.post("/api/chat", json={"prompt": "Apply that aesthetic now"})
            assert chat2.status_code == 200 and chat2.json()["ok"] is True
            assert recorded_bodies, "LLM endpoint was not called"
            sent_msgs = recorded_bodies[0]["messages"]
            assert any("minimalist scandi wood" in str(m.get("content", "")) for m in sent_msgs), (
                "Prior SSE chat turn was NOT injected as chat_history into StudioCrew!"
            )
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=3)
        rt.geom_worker.close()
        rt.db.close()


@pytest.mark.asyncio
async def test_external_connectors_http_mcp_and_cli(tmp_path: Path):
    """Verify GET/POST /api/connectors*, Radiance sky.rad/sensors.pts, FastMCP ALWAYS_VISIBLE_TOOLS, and `aec connectors` CLI."""
    assert "aec_discover_connectors" in ALWAYS_VISIBLE_TOOLS
    assert "aec_run_connector" in ALWAYS_VISIBLE_TOOLS

    ws = tmp_path / "conn_ws"
    rt = await create_studio_runtime(ws)
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        expected_ids = {"blender", "freecad", "librecad", "energyplus", "calculix", "radiance", "contam"}

        with TestClient(app) as tc:
            assert tc.post("/api/generate", json={"plot_width_m": 14, "plot_depth_m": 12, "num_floors": 2, "bhk": 3}).status_code == 200

            disc = tc.get("/api/connectors")
            assert disc.status_code == 200
            conn_list = disc.json()["connectors"]
            assert {c["id"] for c in conn_list} == expected_ids
            for c in conn_list:
                assert {"id", "name", "category", "available", "executable", "builtin_fallback", "capabilities"}.issubset(c.keys())

            for cid in sorted(expected_ids):
                r = tc.post("/api/connectors/run", json={"connector_id": cid})
                assert r.status_code == 200, f"Connector {cid} failed: {r.text}"
                d = r.json()
                assert d["ok"] is True and d["connector_id"] == cid
                assert d["mode"] in {"native_executed", "builtin_engine_fallback"}
                assert isinstance(d["output_metrics"], dict)
                assert isinstance(d["summary"], str) and len(d["summary"]) > 5
                assert isinstance(d["warnings"], list)
                assert d["deck_path"] and Path(d["deck_path"]).exists()
                assert d["artifact_path"] and Path(d["artifact_path"]).exists()
                if cid == "radiance":
                    assert Path(d["output_metrics"]["sky_path"]).exists()
                    assert Path(d["output_metrics"]["sensors_path"]).exists()

        # FastMCP tool surface & execution
        async with Client(mcp) as client:
            tools = await client.list_tools()
            tnames = {t.name for t in tools}
            assert "aec_discover_connectors" in tnames
            assert "aec_run_connector" in tnames

            mcp_disc = json.loads((await client.call_tool("aec_discover_connectors", {})).content[0].text)
            assert mcp_disc["ok"] is True and {c["id"] for c in mcp_disc["connectors"]} == expected_ids

            mcp_run = json.loads((await client.call_tool("aec_run_connector", {"connector_id": "freecad"})).content[0].text)
            assert mcp_run["ok"] is True and mcp_run["connector_id"] == "freecad"
            assert Path(mcp_run["artifact_path"]).exists()
    finally:
        rt.geom_worker.close()
        rt.db.close()


def test_external_connectors_cli(tmp_path: Path):
    """Verify `aec connectors list` and `aec connectors run` CLI subcommands cleanly."""
    import asyncio

    ws = tmp_path / "conn_cli_ws"
    rt = asyncio.run(create_studio_runtime(ws))
    rt.geom_worker.close()
    rt.db.close()

    expected_ids = {"blender", "freecad", "librecad", "energyplus", "calculix", "radiance", "contam"}
    runner = CliRunner()
    res_list = runner.invoke(cli_app, ["connectors", "list"])
    assert res_list.exit_code == 0, res_list.output
    cli_conns = json.loads(res_list.output)["connectors"]
    assert {c["id"] for c in cli_conns} == expected_ids

    res_run = runner.invoke(cli_app, ["connectors", "run", "radiance", "--workspace", str(ws)])
    assert res_run.exit_code == 0, res_run.output
    cli_rad = json.loads(res_run.output)
    assert cli_rad["ok"] is True and cli_rad["connector_id"] == "radiance"
    assert Path(cli_rad["output_metrics"]["sky_path"]).exists()


@pytest.mark.asyncio
async def test_stage5_update_style_preserves_custom_colors_and_updates_room_interiors(tmp_path: Path):
    """Verify Stage-5 update_style preserves custom exterior/accent colors with theme_id and updates bim.room_interiors[space_id]."""
    ws = tmp_path / "style_ws"
    rt = await create_studio_runtime(ws)
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            gen = tc.post("/api/generate", json={"plot_width_m": 14, "plot_depth_m": 12, "num_floors": 2, "bhk": 3})
            assert gen.status_code == 200 and gen.json()["ok"] is True

            # 1. Passing theme_id together with custom exterior/accent colors must apply theme AND preserve custom colors
            p1 = tc.post(
                "/api/edit/patch",
                json={
                    "op": "update_style",
                    "payload": {
                        "theme_id": "luxury_dark",
                        "exterior_wall_color": "#3A4F6A",
                        "accent_cladding_color": "#C98A4B",
                    },
                },
            )
            assert p1.status_code == 200 and p1.json()["ok"] is True
            st1 = tc.get("/api/state").json()
            assert st1["theme"]["theme_id"] == "luxury_dark"
            assert st1["theme"]["exterior_wall_color"] == "#3A4F6A"
            assert st1["theme"]["accent_cladding_color"] == "#C98A4B"

            # Subsequent update_style passing the same theme_id without color overrides must preserve custom colors
            p2 = tc.post(
                "/api/edit/patch",
                json={
                    "op": "update_style",
                    "payload": {
                        "theme_id": "luxury_dark",
                        "interior_wall_color": "#EAE6DF",
                    },
                },
            )
            assert p2.status_code == 200 and p2.json()["ok"] is True
            st2 = tc.get("/api/state").json()
            assert st2["theme"]["theme_id"] == "luxury_dark"
            assert st2["theme"]["exterior_wall_color"] == "#3A4F6A"
            assert st2["theme"]["accent_cladding_color"] == "#C98A4B"
            assert st2["theme"]["interior_wall_color"] == "#EAE6DF"

            # Switching to a different theme_id with custom colors preserves those custom colors
            p3 = tc.post(
                "/api/edit/patch",
                json={
                    "op": "update_style",
                    "payload": {
                        "theme_id": "tropical_courtyard",
                        "exterior_wall_color": "#2B3D2F",
                        "accent_cladding_color": "#D49B54",
                    },
                },
            )
            assert p3.status_code == 200 and p3.json()["ok"] is True
            st3 = tc.get("/api/state").json()
            assert st3["theme"]["theme_id"] == "tropical_courtyard"
            assert st3["theme"]["exterior_wall_color"] == "#2B3D2F"
            assert st3["theme"]["accent_cladding_color"] == "#D49B54"

            # 2. Per-room interior style patch updates bim.room_interiors[space_id]
            target_sid = next(sid for sid, sp in st3["spaces"].items() if sp["room_type"] != "ots")
            p_room = tc.post(
                "/api/edit/patch",
                json={
                    "op": "update_style",
                    "target_id": target_sid,
                    "payload": {
                        "space_id": target_sid,
                        "floor_finish": "herringbone_oak",
                        "accent_wall_treatment": "fluted_oak",
                        "ceiling_design": "timber_rafters",
                        "wall_paint_hex": "#EFE9DF",
                        "lighting_temp_k": 3200,
                    },
                },
            )
            assert p_room.status_code == 200 and p_room.json()["ok"] is True

            st4 = tc.get("/api/state").json()
            ri = st4["room_interiors"][target_sid]
            assert ri["floor_finish"] == "herringbone_oak"
            assert ri["accent_wall_treatment"] == "fluted_oak"
            assert ri["ceiling_design"] == "timber_rafters"
            assert ri["wall_paint_hex"] == "#EFE9DF"
            assert ri["lighting_temp_k"] == 3200
            assert ri["source"] == "user_edit"
            # Global theme custom colors remain intact after per-room interior patch
            assert st4["theme"]["exterior_wall_color"] == "#2B3D2F"
            assert st4["theme"]["accent_cladding_color"] == "#D49B54"
    finally:
        rt.geom_worker.close()
        rt.db.close()
