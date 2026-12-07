"""Phase 3 Verification Tests: CommandBus, Schema Transpiler, AsyncMonty, SoM PNG, OTel/RLVR & FastMCP."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import zstandard as zstd
from aec_core.ir.schema import RealizedBIM, SpaceVolume
from aec_harness import (
    CostBudgetTracker,
    MontySandboxPool,
    RLVRDatasetLogger,
    RLVRStepRecord,
    render_plan_som_png,
    transpile_schema_for_provider,
)
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from fastmcp import Client
from PIL import Image


def test_schema_transpiler_and_cost_rlvr(tmp_path: Path):
    raw = {
        "$defs": {
            "Node": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "next": {"$ref": "#/$defs/Node"},
                    "tag": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                },
            }
        },
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/Node"}},
    }
    oai = transpile_schema_for_provider(raw, "openai")
    assert oai["additionalProperties"] is False
    assert oai["required"] == ["root"]
    assert "$defs" not in json.dumps(oai)

    gem = transpile_schema_for_provider(raw, "gemini")
    assert "additionalProperties" not in gem
    assert "anyOf" not in json.dumps(gem)

    budget = CostBudgetTracker(max_tokens=1000, max_usd=1.0)
    budget.record_usage(400, 0.25)
    with pytest.raises(RuntimeError, match="COST_CAP_EXCEEDED"):
        budget.record_usage(700, 0.1)

    rlvr = RLVRDatasetLogger(tmp_path / "rlvr.jsonl")
    tid, sid, tp = rlvr.new_traceparent()
    assert tp.startswith("00-") and len(tid) == 32 and len(sid) == 16
    rlvr.append(
        RLVRStepRecord(
            trace_id=tid,
            span_id=sid,
            prompt_sha256="a" * 64,
            state_rev_sha256="b" * 64,
            action_name="aec_compile_dcel_level",
            action_args={"level_id": "L0"},
            verifier_score_tuple=[0.0, 0.0, 2.0],
            reward=1.0,
            elapsed_ms=12.4,
        )
    )
    lines = (tmp_path / "rlvr.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


@pytest.mark.asyncio
async def test_command_bus_locks_dnh_monty_som_and_fastmcp(tmp_path: Path):
    rt = await create_studio_runtime(tmp_path / "ws")
    try:
        mcp = build_aec_mcp_server(rt)
        http_app = create_http_app(mcp, desktop_mode=True)
        assert http_app is not None

        async with Client(mcp) as client:
            tools = await client.list_tools()
            tool_names = {t.name for t in tools}
            # BM25SearchTransform exposes always_visible + search_tools + call_tool
            assert "search_tools" in tool_names
            assert "call_tool" in tool_names
            assert "aec_project_info" in tool_names

            info_res = await client.call_tool("aec_project_info", {})
            info = json.loads(info_res.content[0].text)
            rev0 = info["rev_sha256"]

            # Compile a compliant DCEL level
            specs = [
                {
                    "space_id": "living",
                    "label": "Living Room",
                    "room_type": "living",
                    "polygon_mm": [(0, 0), (5000, 0), (5000, 4000), (0, 4000)],
                },
                {
                    "space_id": "bed1",
                    "label": "Bedroom 1",
                    "room_type": "bedroom",
                    "polygon_mm": [(5000, 0), (9000, 0), (9000, 4000), (5000, 4000)],
                },
            ]
            comp_res = await client.call_tool(
                "aec_compile_dcel_level",
                {
                    "expected_rev_sha256": rev0,
                    "level_id": "L0",
                    "space_specs": specs,
                    "door_pairs": [("living", "bed1", "room_door")],
                    "request_id": "req-1",
                },
            )
            comp = json.loads(comp_res.content[0].text)
            assert comp["ok"] is True
            rev1 = comp["rev_sha256"]
            assert rev1 != rev0

            # Idempotency check (same request_id returns deduplicated result even with stale rev0)
            dedup_res = await client.call_tool(
                "aec_compile_dcel_level",
                {
                    "expected_rev_sha256": rev0,
                    "level_id": "L0",
                    "space_specs": specs,
                    "request_id": "req-1",
                },
            )
            assert json.loads(dedup_res.content[0].text)["rev_sha256"] == rev1

            # Verify code via FastMCP
            code_res = await client.call_tool("aec_verify_code", {})
            assert json.loads(code_res.content[0].text)["passed"] is True

            # Render 1536x1536 SoM PNG via FastMCP
            som_res = await client.call_tool("aec_render_som_plan", {"size_px": 1536})
            som = json.loads(som_res.content[0].text)
            assert "M1" in som["som_map"]

            # Exercise remaining MCP tools: zoning, terrain, clashes, monty batch, export artifacts
            zone_res = await client.call_tool(
                "aec_solve_zoning",
                {
                    "plot_w_mm": 12000,
                    "plot_d_mm": 10000,
                    "rooms": [
                        {"room_id": "r1", "label": "Living", "room_type": "living", "target_area_sqm": 20.0},
                        {"room_id": "r2", "label": "Bed", "room_type": "bedroom", "target_area_sqm": 14.0},
                    ],
                },
            )
            assert json.loads(zone_res.content[0].text)["ok"] is True

            tin_res = await client.call_tool(
                "aec_build_terrain_tin",
                {"points_mm": [[0, 0, 0], [5000, 0, 100], [5000, 5000, 200], [0, 5000, 0]]},
            )
            assert json.loads(tin_res.content[0].text)["triangle_count"] >= 2

            clash_res = await client.call_tool("aec_verify_clashes", {})
            assert json.loads(clash_res.content[0].text)["passed"] is True

            exp_res = await client.call_tool("aec_export_artifacts", {"out_dir": str(tmp_path / "exp")})
            exp = json.loads(exp_res.content[0].text)
            assert exp["ifc_glb"]["ok"] is True and exp["step"]["ok"] is True and exp["dxf"]["ok"] is True and exp["pdf"]["ok"] is True

            monty_mcp = await client.call_tool("aec_run_monty_batch", {"code": "21 * 2"})
            assert json.loads(monty_mcp.content[0].text)["result"] == 42

            # Verify HTTP /api/* endpoints via Starlette TestClient
            from starlette.testclient import TestClient

            with TestClient(http_app) as tc:
                st = tc.get("/api/state")
                assert st.status_code == 200 and st.json()["rev_sha256"] == rev1
                ver = tc.get("/api/verifiers")
                assert ver.status_code == 200 and len(ver.json()["reports"]) >= 8
                som_http = tc.get("/api/som.png")
                assert som_http.status_code == 200 and som_http.content[:4] == b"\x89PNG"
                glb_http = tc.get("/api/model.glb")
                assert glb_http.status_code == 200 and glb_http.content[:4] == b"glTF"
                aud = tc.get("/api/audit")
                assert aud.status_code == 200 and aud.json()["audit_chain_valid"] is True
                m_http = tc.post("/api/monty", json={"code": "6 * 7"})
                assert m_http.status_code == 200 and m_http.json()["result"] == 42
                ifc_exp = tc.get("/api/export/ifc")
                assert ifc_exp.status_code == 200 and b"IFC4X3" in ifc_exp.content
                pdf_exp = tc.get("/api/export/pdf")
                assert pdf_exp.status_code == 200 and pdf_exp.content[:5] == b"%PDF-"

        # Direct SoM PNG dimensions check
        payload_zstd = await rt.db.get_commit_payload(rev1)
        assert payload_zstd is not None
        raw = zstd.ZstdDecompressor().decompress(payload_zstd)
        bim = RealizedBIM.model_validate_json(raw.decode("utf-8"))
        png_bytes, _ = render_plan_som_png(bim, size_px=1536)
        assert png_bytes[:4] == b"\x89PNG"
        with Image.open(io.BytesIO(png_bytes)) as im:
            assert im.size == (1536, 1536)

        # Human pin lock + Do-No-Harm check directly on CommandBus
        wid = next(iter(bim.walls))
        lock_res = await rt.bus.execute(
            branch_id="main",
            expected_rev_sha256=rev1,
            tool_name="pin",
            args={"wid": wid},
            mutator=lambda b: _set_wall_lock(b, wid),
            actor_type="human",
        )
        assert lock_res.ok is True
        rev2 = lock_res.rev_sha256

        pin_fail = await rt.bus.execute(
            branch_id="main",
            expected_rev_sha256=rev2,
            tool_name="move_wall",
            args={"wid": wid},
            mutator=lambda b: b,
            target_element_ids=[wid],
            mutation_category="geometry",
            actor_type="agent",
        )
        assert not pin_fail.ok and pin_fail.decision == "pin_conflict"

        # Do-No-Harm check: adding tiny 1 sqm habitable space must be rejected
        dnh_fail = await rt.bus.execute(
            branch_id="main",
            expected_rev_sha256=rev2,
            tool_name="bad_room",
            args={},
            mutator=lambda b: _add_tiny_room(b),
        )
        assert not dnh_fail.ok and dnh_fail.decision == "rejected_dnh"

        # Verify Ed25519 audit chain
        ok_chain, count = await rt.db.verify_audit_chain("studio_default")
        assert ok_chain is True and count >= 3

        # Interactive POST /api/generate multi-story curved BIM synthesis
        with TestClient(http_app) as tc2:
            gen = tc2.post(
                "/api/generate",
                json={
                    "plot_width_m": 15,
                    "plot_depth_m": 12,
                    "num_floors": 2,
                    "bhk": 3,
                    "dcr_pack_id": "in_bbmp_res",
                    "double_height": True,
                    "curved_bay": True,
                },
            )
            assert gen.status_code == 200
            gd = gen.json()
            assert gd["ok"] is True and gd["space_count"] >= 6 and gd["slab_voids"] >= 1

        # AsyncMonty sandbox + 2-strike downgrade
        pool = MontySandboxPool(max_duration_secs=3.0)
        try:
            m_ok = await pool.run_batch("x = 6 * 7\nx", agent_session_id="s1")
            assert m_ok.ok is True and m_ok.result == 42

            m_err1 = await pool.run_batch("1 / 0", agent_session_id="s1")
            assert not m_err1.ok and not m_err1.downgraded_to_json_tools
            m_err2 = await pool.run_batch("1 / 0", agent_session_id="s1")
            assert not m_err2.ok and m_err2.downgraded_to_json_tools
            m_blocked = await pool.run_batch("1 + 1", agent_session_id="s1")
            assert not m_blocked.ok and "MONTY_2STRIKE_DOWNGRADE" in (m_blocked.error or "")
        finally:
            await pool.close()
    finally:
        rt.geom_worker.close()
        rt.db.close()


def _set_wall_lock(b: RealizedBIM, wid: str) -> RealizedBIM:
    b.walls[wid].lock.lock_owner = "human"
    b.walls[wid].lock.lock_mask = ["geometry"]
    return b


def _add_tiny_room(b: RealizedBIM) -> RealizedBIM:
    b.spaces["tiny"] = SpaceVolume(
        space_id="tiny",
        label="Tiny",
        room_type="bedroom",
        level_id="L0",
        polygon_mm=[(0, 0), (1000, 0), (1000, 1000), (0, 1000)],
        area_sqm=1.0,
        min_inscribed_width_mm=1000,
    )
    return b


@pytest.mark.asyncio
async def test_command_bus_protected_main_and_rlvr_logging(tmp_path: Path):
    from aec_core.ir.scene_dag import compute_rev_sha256
    from aec_core.ir.schema import LevelBand, SiteSpec
    from aec_core.storage import CasBlobStore, ProtectedBranchError, SqliteDbActor
    from aec_harness import CommandBus

    ws = tmp_path / "prot_ws"
    ws.mkdir(parents=True, exist_ok=True)
    db = SqliteDbActor(ws / "studio.sqlite3")
    cas = CasBlobStore(ws / "cas")
    try:
        bim0 = RealizedBIM(levels={"L0": LevelBand(level_id="L0", label="G", floor_index=0, z_base_mm=0, z_top_mm=3150)})
        raw = bim0.model_dump_json().encode("utf-8")
        cas.put_bytes(raw)
        rev0 = compute_rev_sha256(bim0)
        await db.create_project_and_branch(
            tenant_id="local",
            project_id="p_prot",
            name="Protected Test",
            site_json=SiteSpec(plot_polygon_mm=[(0, 0), (12000, 0), (12000, 12000), (0, 12000)]).model_dump_json().encode("utf-8"),
            branch_id="main",
            rev_sha256=rev0,
            payload_zstd=zstd.ZstdCompressor(level=3).compress(raw),
            protected_main=True,
        )
        bus = CommandBus(db, cas, project_id="p_prot", workspace_dir=ws)

        # Agent mutation on protected_main=True MUST be rejected
        with pytest.raises(ProtectedBranchError):
            await bus.execute(
                branch_id="main",
                expected_rev_sha256=rev0,
                tool_name="agent_edit",
                args={},
                mutator=lambda b: b,
                actor_type="agent",
            )

        # Human mutation on protected_main=True succeeds and logs RLVR trace
        res = await bus.execute(
            branch_id="main",
            expected_rev_sha256=rev0,
            tool_name="human_approve",
            args={"note": "PE approved"},
            mutator=lambda b: b,
            actor_type="human",
        )
        assert res.ok is True
        rlvr_file = ws / "rlvr_traces.jsonl"
        assert rlvr_file.exists()
        assert len(rlvr_file.read_text(encoding="utf-8").strip().splitlines()) >= 1
    finally:
        db.close()


@pytest.mark.asyncio
async def test_site_persistence_token_guard_and_move_wall_409(tmp_path: Path):
    from starlette.testclient import TestClient

    ws = tmp_path / "persist_ws"
    rt1 = await create_studio_runtime(ws)
    try:
        mcp1 = build_aec_mcp_server(rt1)
        app1 = create_http_app(mcp1, desktop_mode=True)
        with TestClient(app1) as tc1:
            # Constrained 6m x 9m urban plot MUST work (no 8000mm clamp!)
            gen = tc1.post(
                "/api/generate",
                json={
                    "plot_width_m": 6.0,
                    "plot_depth_m": 9.0,
                    "num_floors": 2,
                    "bhk": 2,
                    "city_index_key": "mumbai",
                    "dcr_pack_id": "in_bbmp_res",
                },
            )
            assert gen.status_code == 200, gen.text
            assert gen.json()["ok"] is True
    finally:
        rt1.geom_worker.close()
        rt1.db.close()

    # Reopen runtime from disk and verify site_json persisted across restart
    rt2 = await create_studio_runtime(ws)
    try:
        xs = [p[0] for p in rt2.site.plot_polygon_mm]
        assert max(xs) - min(xs) == 6000
        assert rt2.site.city_index_key == "mumbai"

        # Token guard middleware check
        mcp2 = build_aec_mcp_server(rt2, auth_token="strict-ipc-token-42")
        app2 = create_http_app(mcp2, desktop_mode=True)
        with TestClient(app2) as tc2:
            assert tc2.get("/api/health").status_code == 200
            assert tc2.get("/api/state").status_code == 401
            assert tc2.get("/api/export/pdf").status_code == 401

            hdr = {"X-Architect-Token": "strict-ipc-token-42"}
            st = tc2.get("/api/state", headers=hdr)
            assert st.status_code == 200
            head_rev = st.json()["rev_sha256"]

            # Stale expected_rev_sha256 on move_wall MUST return 409 Conflict
            wid = next(iter(st.json()["walls"]))
            stale = tc2.post(
                "/api/edit/move_wall",
                headers=hdr,
                json={"wall_id": wid, "dx_mm": 100, "dy_mm": 0, "expected_rev_sha256": "0" * 64},
            )
            assert stale.status_code == 409

            # Valid move_wall updates head via apply_wall_drag
            ok_mv = tc2.post(
                "/api/edit/move_wall",
                headers={"Authorization": "Bearer strict-ipc-token-42"},
                json={"wall_id": wid, "dx_mm": 100, "dy_mm": 0, "expected_rev_sha256": head_rev},
            )
            assert ok_mv.status_code == 200 and ok_mv.json()["ok"] is True

        # Also exercise aec_move_wall MCP tool directly
        async with Client(mcp2) as client:
            info = json.loads((await client.call_tool("aec_project_info", {})).content[0].text)
            st_data = json.loads((await client.call_tool("aec_get_state", {})).content[0].text)
            any_wid = next(iter(st_data["walls"]))
            mv_mcp = await client.call_tool(
                "aec_move_wall",
                {
                    "expected_rev_sha256": info["rev_sha256"],
                    "wall_id": any_wid,
                    "dx_mm": 50,
                    "dy_mm": 0,
                },
            )
            mv_res = json.loads(mv_mcp.content[0].text)
            assert "rev_sha256" in mv_res
    finally:
        rt2.geom_worker.close()
        rt2.db.close()


def test_cli_verify_export_ingest_and_serve_aec_ready(tmp_path: Path):
    import os
    import subprocess
    import sys

    import httpx

    aec_exe = Path(sys.executable).parent / "aec.exe"
    assert aec_exe.exists()
    ws = tmp_path / "cli_ws"

    # Create a crisp 4-room sketch PNG to ingest via CLI
    img = Image.new("RGB", (320, 260), color=(252, 252, 252))
    from PIL import ImageDraw

    dr = ImageDraw.Draw(img)
    dr.rectangle([24, 24, 296, 236], outline=(10, 10, 10), width=6)
    dr.line([170, 24, 170, 236], fill=(10, 10, 10), width=6)
    dr.line([24, 132, 296, 132], fill=(10, 10, 10), width=6)
    png_in = tmp_path / "cli_sketch.png"
    img.save(png_in, format="PNG")

    p_ing = subprocess.run(
        [str(aec_exe), "ingest", "--file", str(png_in), "--workspace", str(ws), "--reference-width-m", "14.0"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ing.returncode == 0, p_ing.stderr
    assert json.loads(p_ing.stdout)["space_count"] >= 4

    p_ver = subprocess.run(
        [str(aec_exe), "verify", "--workspace", str(ws)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ver.returncode == 0, p_ver.stderr
    assert len(json.loads(p_ver.stdout)["reports"]) >= 8

    out_xlsx = tmp_path / "boq.xlsx"
    p_exp = subprocess.run(
        [str(aec_exe), "export", "--workspace", str(ws), "--format", "xlsx", "--out", str(out_xlsx)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_exp.returncode == 0, p_exp.stderr
    assert out_xlsx.exists() and out_xlsx.read_bytes()[:2] == b"PK"

    # Spawn aec serve --transport streamable-http --port 0 and test AEC_READY + token guard + shutdown
    env = os.environ.copy()
    env["AEC_IPC_TOKEN"] = "cli-serve-token-777"
    proc = subprocess.Popen(
        [str(aec_exe), "serve", "--workspace", str(ws), "--transport", "streamable-http", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert proc.stdout is not None
        ready_line = ""
        for _ in range(40):
            line = proc.stdout.readline().strip()
            if line.startswith("AEC_READY:"):
                ready_line = line
                break
        assert ready_line.startswith("AEC_READY:")
        meta = json.loads(ready_line.split("AEC_READY:", 1)[1])
        port = int(meta["port"])
        assert port > 0 and meta["token_required"] is True

        base = f"http://127.0.0.1:{port}"
        assert httpx.get(f"{base}/api/health", timeout=5.0).status_code == 200
        assert httpx.get(f"{base}/api/state", timeout=5.0).status_code == 401
        assert httpx.get(f"{base}/api/state", headers={"X-Architect-Token": "cli-serve-token-777"}, timeout=5.0).status_code == 200

        shut = httpx.post(
            f"{base}/api/internal/shutdown",
            headers={"X-Architect-Token": "cli-serve-token-777"},
            timeout=5.0,
        )
        assert shut.status_code == 200
        rc = proc.wait(timeout=10)
        assert rc == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3)


@pytest.mark.asyncio
async def test_custom_bylaws_branch_persistence_and_no_concept_plot_inflation(tmp_path: Path):
    from aec_agents import generate_design_concepts
    from aec_core.ir import SiteSpec
    from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
    from starlette.testclient import TestClient

    ws = tmp_path / "gate2_fixes_ws"
    rt = await create_studio_runtime(ws)
    try:
        mcp = build_aec_mcp_server(rt)
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            # Bug 1: custom_bylaws, frontage_edge_index, include_garden, unit_system preserved
            gen = tc.post(
                "/api/generate",
                json={
                    "plot_width_m": 12.0,
                    "plot_depth_m": 16.0,
                    "num_floors": 2,
                    "bhk": 2,
                    "dcr_pack_id": "custom_bylaw",
                    "frontage_edge_index": 2,
                    "additional_road_edges": [1],
                    "include_garden": False,
                    "unit_system": "imperial",
                    "custom_bylaws": {
                        "max_ground_coverage_pct": 55.0,
                        "max_far": 1.8,
                        "max_height_m": 12.0,
                        "setbacks": {"front_m": 2.0, "rear_m": 1.5, "left_m": 1.2, "right_m": 1.2},
                    },
                },
            )
            assert gen.status_code == 200 and gen.json()["ok"] is True
            st = tc.get("/api/state").json()
            assert st["site"]["frontage_edge_index"] == 2
            assert st["site"]["additional_road_edges"] == [1]
            assert st["site"]["include_garden"] is False
            assert st["site"]["unit_system"] == "imperial"
            assert st["site"]["custom_bylaws"]["max_ground_coverage_pct"] == 55.0
            assert st["site"]["custom_bylaws"]["setbacks"]["front_m"] == 2.0

            # Bug 2: POST /api/branches persists to SQLite so GET /api/state?branch_id=<new> works
            br_post = tc.post("/api/branches", json={"branch_id": "option_b", "from_branch": "main"})
            assert br_post.status_code == 200 and br_post.json()["branch_id"] == "option_b"
            assert tc.post("/api/branches", json={"branch_id": "option_b", "from_branch": "main"}).status_code == 409

            st_opt = tc.get("/api/state?branch_id=option_b")
            assert st_opt.status_code == 200
            assert st_opt.json()["branch_id"] == "option_b"
            assert tc.get("/api/state?branch_id=nonexistent").status_code == 404

            br_list = tc.get("/api/branches").json()
            assert "main" in br_list["branches"] and "option_b" in br_list["branches"]
    finally:
        rt.geom_worker.close()
        rt.db.close()

    # Verify forked branch & custom site survive full runtime reopen
    rt2 = await create_studio_runtime(ws)
    try:
        assert rt2.site.frontage_edge_index == 2
        assert rt2.site.unit_system == "imperial"
        assert rt2.site.include_garden is False
        assert rt2.site.custom_bylaws is not None
        assert rt2.site.custom_bylaws.setbacks.front_m == 2.0
        assert rt2.scene_dag is not None and "option_b" in rt2.scene_dag.branches
        mcp2 = build_aec_mcp_server(rt2)
        app2 = create_http_app(mcp2, desktop_mode=True)
        with TestClient(app2) as tc2:
            assert tc2.get("/api/state?branch_id=option_b").status_code == 200
            assert "option_b" in tc2.get("/api/branches").json()["branches"]
    finally:
        rt2.geom_worker.close()
        rt2.db.close()

    # Bug 3: generate_design_concepts NEVER inflates plot_polygon_mm
    compact_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (6000, 0), (6000, 9000), (0, 9000)],
        num_floors=2,
        has_stilt_parking=True,
    )
    comp, bundles = generate_design_concepts(site=compact_site, bhk=2, typology="residential")
    assert len(comp.concepts) == 3
    for cid, (_bim, c_site) in bundles.items():
        assert c_site.plot_polygon_mm == compact_site.plot_polygon_mm, f"{cid} inflated plot polygon!"

