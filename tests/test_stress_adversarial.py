"""Strict Adversarial, Concurrency, Security & Physics Stress Tests (Zero Compromises)."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import apsw
import numpy as np
import pytest
from aec_core.ir import (
    LevelBand,
    RealizedBIM,
    SiteSpec,
    SpaceVolume,
)
from aec_core.ir.arrangement_dcel import compile_arrangement_level
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.security import quarantine_xml_or_ids
from aec_core.storage import RevisionConflictError, SqliteDbActor
from aec_harness import MontySandboxPool
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from aec_verifiers import (
    ClashingBox,
    verify_federated_clashes,
    verify_spatial_and_code,
    verify_structural_tier1,
)
from aec_verifiers.structural_tier1 import CrackedQuad3D
from starlette.testclient import TestClient


@pytest.mark.asyncio
async def test_cas_concurrency_20_writers_tamper_detection_and_wrong_key(tmp_path: Path):
    db_path = tmp_path / "enc_stress.sqlite3"
    rt = await create_studio_runtime(tmp_path / "ws")
    try:
        bstate = await rt.db.get_branch_state("local", rt.project_id, "main")
        head_rev = bstate.head_rev_sha256

        # 20 concurrent agents race on the exact same expected_rev_sha256
        async def _race(i: int) -> str:
            try:
                res = await rt.bus.execute(
                    branch_id="main",
                    expected_rev_sha256=head_rev,
                    tool_name=f"race_{i}",
                    args={"i": i},
                    mutator=lambda b: _add_valid_room(b, f"r_{i}"),
                )
                return "ok" if res.ok else res.decision
            except (ValueError, RevisionConflictError) as exc:
                msg = str(exc)
                return "cas_conflict" if ("CAS_CONFLICT" in msg or isinstance(exc, RevisionConflictError)) else f"err:{exc}"

        outcomes = await asyncio.gather(*[_race(i) for i in range(20)])
        assert outcomes.count("ok") == 1, f"Expected exactly 1 CAS winner, got {outcomes}"
        assert outcomes.count("cas_conflict") == 19, f"Expected 19 CAS conflicts, got {outcomes}"

        ok_chain, count = await rt.db.verify_audit_chain(rt.project_id)
        assert ok_chain is True and count >= 2
    finally:
        rt.geom_worker.close()
        rt.db.close()

    # Tamper detection: SQLite append-only trigger MUST block UPDATE/DELETE on audit_events
    raw_conn = apsw.Connection(str(tmp_path / "ws" / "studio.sqlite3"))
    try:
        with pytest.raises(apsw.ConstraintError, match="append-only"):
            raw_conn.execute("UPDATE audit_events SET tool_name = 'tampered_tool' WHERE seq_no = 1")
        with pytest.raises(apsw.ConstraintError, match="append-only"):
            raw_conn.execute("DELETE FROM audit_events WHERE seq_no = 1")
    finally:
        raw_conn.close()

    # Wrong-key rejection on encrypted SQLite
    enc_actor = SqliteDbActor(db_path, encryption_key="correct-horse-battery-staple")
    enc_actor.close()
    with pytest.raises(apsw.Error):
        bad_actor = SqliteDbActor(db_path, encryption_key="wrong-key")
        try:
            await bad_actor.read(lambda c: c.execute("SELECT count(*) FROM projects").fetchall())
        finally:
            bad_actor.close()


def _add_valid_room(b: RealizedBIM, rid: str) -> RealizedBIM:
    b.spaces[rid] = SpaceVolume(
        space_id=rid,
        label=rid,
        room_type="living",
        level_id="L0",
        polygon_mm=[(0, 0), (4000, 0), (4000, 4000), (0, 4000)],
        area_sqm=16.0,
        min_inscribed_width_mm=4000,
    )
    return b


def test_adversarial_verifier_rejections_and_cracked_hb():
    # 1. Undersized + disconnected rooms MUST fail spatial_code strictly
    reg = SemanticSlugRegistry()
    lv = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3100)
    spaces, verts, walls, ops = compile_arrangement_level(
        level=lv,
        space_specs=[
            {"space_id": "living", "label": "Living", "room_type": "living", "polygon_mm": [(0, 0), (4000, 0), (4000, 3500), (0, 3500)]},
            {"space_id": "tiny_bed", "label": "Tiny", "room_type": "bedroom", "polygon_mm": [(4000, 0), (6000, 0), (6000, 2200), (4000, 2200)]},
        ],
        door_pairs=[],  # intentionally disconnected
        registry=reg,
    )
    bad_bim = RealizedBIM(levels={"L0": lv}, vertices={"L0": verts}, walls=walls, spaces=spaces, openings=ops)
    rep_code = verify_spatial_and_code(bad_bim, site=SiteSpec(plot_polygon_mm=[(0, 0), (15000, 0), (15000, 12000), (0, 12000)]))
    assert rep_code.passed is False
    codes = {e.code for e in rep_code.errors}
    assert "MIN_ROOM_AREA" in codes
    assert "DISCONNECTED_SPACE" in codes

    # 2. CrackedQuad3D.Hb() MUST strictly equal bending_mod * Quad3D.Hb()
    from Pynite import FEModel3D
    from Pynite.Quad3D import Quad3D

    m = FEModel3D()
    m.add_material("M25", E=2.5e7, G=1.04e7, nu=0.2, rho=25.0)
    for nid, (x, y) in [("N1", (0, 0)), ("N2", (1, 0)), ("N3", (1, 1)), ("N4", (0, 1))]:
        m.add_node(nid, x, y, 0)
    q_gross = Quad3D("Q1", m.nodes["N1"], m.nodes["N2"], m.nodes["N3"], m.nodes["N4"], 0.15, "M25", m)
    q_crack = CrackedQuad3D("Q2", m.nodes["N1"], m.nodes["N2"], m.nodes["N3"], m.nodes["N4"], 0.15, "M25", m, bending_mod=0.25)
    assert np.allclose(q_crack.Hb(), 0.25 * q_gross.Hb(), atol=1e-9)

    # 3. Over-spanned heavy live-load frame MUST fail structural_tier1
    big_sp = SpaceVolume(
        space_id="hall",
        label="Hall",
        room_type="living",
        level_id="L0",
        polygon_mm=[(0, 0), (24000, 0), (24000, 24000), (0, 24000)],
        area_sqm=576.0,
    )
    heavy_bim = RealizedBIM(levels={"L0": lv}, spaces={"hall": big_sp})
    rep_str = verify_structural_tier1(heavy_bim, live_load_kpa=15.0)
    assert rep_str.passed is False
    assert any(e.code == "SLAB_BEAM_DEFLECTION_EXCEEDED" for e in rep_str.errors)

    # 4. 3D Clash MUST fail strictly
    rep_clash = verify_federated_clashes(
        [
            ClashingBox("C1", "STR", (0, 0, 0), (400, 400, 3000)),
            ClashingBox("P1", "MEP", (100, 100, 1000), (300, 300, 1500)),
        ]
    )
    assert rep_clash.passed is False and rep_clash.blocking_count == 1


@pytest.mark.asyncio
async def test_monty_infinite_loop_timeout_xxe_and_bearer_auth(tmp_path: Path):
    # XXE rejection
    from defusedxml.common import DefusedXmlException

    with pytest.raises(DefusedXmlException):
        quarantine_xml_or_ids(b'<!DOCTYPE x [<!ENTITY e SYSTEM "file:///etc/passwd">]><r>&e;</r>')

    # AsyncMonty infinite loop must be aborted by max_feed_duration_secs
    pool = MontySandboxPool(max_duration_secs=0.6)
    try:
        res = await pool.run_batch("while True:\n    pass", agent_session_id="inf_test")
        assert res.ok is False and res.error is not None
    finally:
        await pool.close()

    # Protected FastMCP HTTP endpoint auth enforcement
    rt = await create_studio_runtime(tmp_path / "auth_ws")
    try:
        mcp = build_aec_mcp_server(rt, auth_token="strict-token-999")
        app = create_http_app(mcp, desktop_mode=True)
        with TestClient(app) as tc:
            # Unauthenticated MCP POST must be rejected (401/403)
            unauth = tc.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert unauth.status_code in {401, 403}
    finally:
        rt.geom_worker.close()
        rt.db.close()


def test_cli_binaries_real_subprocess(tmp_path: Path):
    aec_exe = Path(sys.executable).parent / "aec.exe"
    assert aec_exe.exists()

    p_info = subprocess.run(
        [str(aec_exe), "info", "--workspace", str(tmp_path / "cli_ws")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_info.returncode == 0, p_info.stderr
    info_json = json.loads(p_info.stdout)
    assert info_json["branch"] == "main" and len(info_json["rev_sha256"]) == 64

    p_bench = subprocess.run(
        [str(aec_exe), "benchmark"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bench.returncode == 0, p_bench.stderr
    bench_json = json.loads(p_bench.stdout)
    assert bench_json["total_scenarios"] == 260
    assert bench_json["passed_scenarios"] == 260
