"""FastMCP 4.2.6 Server for Agentic AEC Studio (Unified MCP Tools, Guarded REST/SSE API, DAG & Persistence)."""
from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import zstandard as zstd
from aec_agents import (
    AGENT_ROLE_IDS,
    PROVIDER_DEFAULTS,
    AgentRoutingConfig,
    SSRFBlockedError,
    apply_patch_action,
    build_program_intent,
    discover_ollama_models,
    generate_design_concepts,
    get_profile_api_key,
    install_secret_redacting_filter,
    load_agent_routing,
    load_llm_settings,
    parse_brief_to_intent_and_site,
    probe_and_discover_models,
    redact_secrets,
    resolve_endpoint_relpath,
    run_multi_agent_design_cycle,
    save_agent_routing,
    save_llm_profile,
    stream_multi_agent_design_cycle,
    validate_and_pin_url,
)
from aec_agents.llm_gateway import _infer_supports_vision, _is_loopback_hostname, _pinned_request
from aec_agents.orchestrator import _run_deterministic_repairs
from aec_core.geometry.rich_bim_glb import build_rich_architectural_glb
from aec_core.interop.archproj import export_project_archproj_bytes, import_project_archproj_bytes
from aec_core.interop.bcf_zip import BcfTopic, read_bcfzip, write_bcfzip
from aec_core.ir.architectural_enricher import THEME_PRESETS, populate_interiors_and_shell
from aec_core.ir.arrangement_dcel import apply_wall_drag, compile_arrangement_level
from aec_core.ir.scene_dag import InMemorySceneDAG, compute_rev_sha256
from aec_core.ir.schema import (
    BranchState,
    CustomBylawParams,
    LevelBand,
    OpeningHost,
    PatchAction,
    RealizedBIM,
    SiteSpec,
    SiteTerrainTIN,
)
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.packs_loader import resolve_web_dist_dir
from aec_core.solver.zoning_cpsat import (
    ZoningInfeasibleError,
    compile_intent_to_bim,
    solve_zoning_envelopes,
)
from aec_core.storage.cas_blobs import CasBlobStore
from aec_core.storage.sqlite_actor import ProtectedBranchError, RevisionConflictError, SqliteDbActor
from aec_core.terrain.site_tin import build_tin_from_points_and_breaklines
from aec_geometry_worker.boq_export import export_bim_to_csv_bytes, export_bim_to_xlsx_bytes
from aec_geometry_worker.drawings_and_docs import export_bim_to_dxf_bytes, export_bim_to_pdf_bytes
from aec_geometry_worker.sections_svg import export_elevation_and_section_svg
from aec_geometry_worker.worker_ipc import GeometryWorkerClient
from aec_harness.command_bus import CommandBus
from aec_harness.monty_sandbox import MontySandboxPool
from aec_harness.som_rasterizer import render_plan_som_png
from aec_ingest import ingest_architectural_file
from aec_tier2 import Tier2JobJournal, discover_connectors, run_external_connector
from aec_verifiers import (
    ClashingBox,
    estimate_boq_and_carbon,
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
    verify_vastu_and_daylight,
)
from fastmcp import FastMCP
from fastmcp.server.auth.providers.jwt import StaticTokenVerifier
from fastmcp.server.transforms.search import BM25SearchTransform
from pydantic import ValidationError
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

ALWAYS_VISIBLE_TOOLS = [
    "aec_project_info",
    "aec_get_state",
    "aec_compile_dcel_level",
    "aec_add_opening",
    "aec_move_wall",
    "aec_verify_code",
    "aec_verify_structural",
    "aec_render_som_plan",
    "aec_export_artifacts",
    "aec_discover_connectors",
    "aec_run_connector",
]


@dataclass
class StudioRuntime:
    db: SqliteDbActor
    cas: CasBlobStore
    bus: CommandBus
    monty: MontySandboxPool
    geom_worker: GeometryWorkerClient
    site: SiteSpec
    workspace_dir: Path
    project_id: str = "studio_default"
    branch_id: str = "main"
    scene_dag: InMemorySceneDAG | None = None
    server_controller: Any = None
    cached_concepts: dict[str, tuple[RealizedBIM, SiteSpec]] = field(default_factory=dict)


async def _load_head_bim(rt: StudioRuntime, branch_id: str | None = None) -> tuple[str, RealizedBIM]:
    bid = branch_id or rt.branch_id
    bstate = await rt.db.get_branch_state("local", rt.project_id, bid)
    rev = bstate.head_rev_sha256
    payload_zstd = await rt.db.get_commit_payload(rev)
    assert payload_zstd is not None
    raw = zstd.ZstdDecompressor().decompress(payload_zstd)
    bim = RealizedBIM.model_validate_json(raw.decode("utf-8"))
    bim.rev_sha256 = rev
    return rev, bim


async def _persist_site(rt: StudioRuntime) -> None:
    rt.bus.site = rt.site
    await rt.db.save_site(rt.project_id, rt.site)


async def _db_list_branches(
    db: SqliteDbActor,
    project_id: str,
    tenant_id: str = "local",
) -> list[dict[str, Any]]:
    if hasattr(db, "list_branches"):
        raw = await db.list_branches(tenant_id, project_id)
        out: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                out.append(
                    {
                        "branch_id": str(item["branch_id"]),
                        "head_rev_sha256": str(item["head_rev_sha256"]),
                        "protected": bool(item.get("protected", False)),
                    }
                )
            else:
                out.append(
                    {
                        "branch_id": str(item.branch_id),
                        "head_rev_sha256": str(item.head_rev_sha256),
                        "protected": bool(getattr(item, "protected", False)),
                    }
                )
        return out

    def _q(conn: Any) -> list[dict[str, Any]]:
        rows = conn.execute(
            "SELECT branch_id, head_rev_sha256, protected FROM branches WHERE tenant_id = ? AND project_id = ? ORDER BY branch_id ASC",
            (tenant_id, project_id),
        ).fetchall()
        return [
            {"branch_id": str(r[0]), "head_rev_sha256": str(r[1]), "protected": bool(r[2])}
            for r in rows
        ]

    return await db.read(_q)


async def _db_create_branch(
    db: SqliteDbActor,
    *,
    tenant_id: str = "local",
    project_id: str,
    branch_id: str,
    base_rev_sha256: str,
    base_bim: RealizedBIM,
    protected: bool = False,
) -> None:
    existing = await _db_list_branches(db, project_id, tenant_id)
    if any(b["branch_id"] == branch_id for b in existing):
        raise ValueError(f"Branch already exists: {branch_id}")

    if hasattr(db, "create_branch"):
        await db.create_branch(
            tenant_id,
            project_id,
            branch_id,
            base_rev_sha256,
            protected_main=protected,
        )
        return

    now = datetime.now(UTC).isoformat()
    payload_zstd = zstd.ZstdCompressor(level=3).compress(base_bim.model_dump_json().encode("utf-8"))

    def _op(conn: Any) -> None:
        with conn:
            conn.execute(
                "INSERT OR IGNORE INTO dag_commits VALUES (?, '', NULL, ?, ?, ?, 1, ?, ?)",
                (base_rev_sha256, tenant_id, project_id, branch_id, payload_zstd, now),
            )
            conn.execute(
                """
                INSERT INTO branches (
                    tenant_id, project_id, branch_id, head_rev_sha256, protected,
                    lease_owner, lease_expires_at_utc, label, preset_used, intent_json, revision_id, preview_svg
                ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, '')
                """,
                (
                    tenant_id,
                    project_id,
                    branch_id,
                    base_rev_sha256,
                    1 if protected else 0,
                    branch_id,
                    base_bim.preset_used or "",
                    b"{}",
                    base_bim.revision_id,
                ),
            )
            proj_site_row = conn.execute(
                "SELECT site_json FROM projects WHERE tenant_id = ? AND project_id = ?",
                (tenant_id, project_id),
            ).fetchone()
            site_blob = bytes(proj_site_row[0]) if proj_site_row else b"{}"
            conn.execute(
                """
                INSERT INTO snapshots (
                    tenant_id, project_id, branch_id, revision_id, rev_sha256, summary,
                    intent_json, bim_zstd, site_json, is_undone, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    tenant_id,
                    project_id,
                    branch_id,
                    base_bim.revision_id,
                    base_rev_sha256,
                    "Forked branch",
                    b"{}",
                    payload_zstd,
                    site_blob,
                    now,
                ),
            )

    await db.write(_op)


async def _hydrate_scene_dag(
    db: SqliteDbActor,
    project_id: str,
    active_branch_id: str,
    head_bim: RealizedBIM,
    tenant_id: str = "local",
) -> InMemorySceneDAG:
    branches = await _db_list_branches(db, project_id, tenant_id)
    active_meta = next((b for b in branches if b["branch_id"] == active_branch_id), None)
    dag = InMemorySceneDAG(
        head_bim,
        branch_id=active_branch_id,
        protected=bool(active_meta["protected"]) if active_meta else False,
    )

    def _q_commits(conn: Any) -> list[tuple[str, str, str | None, bool, bytes]]:
        rows = conn.execute(
            """
            SELECT rev_sha256, parent_rev_sha256, second_parent_rev_sha256, is_keyframe, payload_zstd
            FROM dag_commits
            WHERE tenant_id = ? AND project_id = ?
            ORDER BY rowid ASC
            """,
            (tenant_id, project_id),
        ).fetchall()
        return [
            (str(r[0]), str(r[1] or ""), str(r[2]) if r[2] else None, bool(r[3]), bytes(r[4]))
            for r in rows
        ]

    commits = await db.read(_q_commits)
    for rev, parent, sec_parent, is_kf, payload_zstd in commits:
        if rev not in dag._commits and is_kf:
            dag._commits[rev] = (parent, sec_parent, True, payload_zstd)
            dag._depths[rev] = dag._depths.get(parent, 0) + 1 if parent else 0

    for b in branches:
        bid = b["branch_id"]
        b_rev = b["head_rev_sha256"]
        if b_rev not in dag._commits:
            p_zstd = await db.get_commit_payload(b_rev)
            if p_zstd is not None:
                dag._commits[b_rev] = ("", None, True, p_zstd)
                dag._depths[b_rev] = 0
        if b_rev in dag._commits:
            dag.branches[bid] = BranchState(
                branch_id=bid,
                head_rev_sha256=b_rev,
                protected=bool(b["protected"]),
            )
    return dag


async def create_studio_runtime(workspace_dir: Path, *, encryption_key: str | None = None) -> StudioRuntime:
    install_secret_redacting_filter()
    workspace_dir.mkdir(parents=True, exist_ok=True)
    db = SqliteDbActor(workspace_dir / "studio.sqlite3", encryption_key=encryption_key)
    cas = CasBlobStore(workspace_dir / "cas")
    default_site = SiteSpec(plot_polygon_mm=[(0, 0), (15000, 0), (15000, 12000), (0, 12000)])

    project_id = "studio_default"
    branch_id = "main"

    # Reload persisted active project/branch & site_json across restarts
    ws_state = await db.get_workspace_state()
    projects = await db.list_projects()
    proj_map = {p["project_id"]: p for p in projects}
    if ws_state and isinstance(ws_state.get("active_project_id"), str) and ws_state["active_project_id"] in proj_map:
        project_id = ws_state["active_project_id"]
    elif projects and project_id not in proj_map:
        project_id = projects[0]["project_id"]

    if project_id in proj_map:
        branch_id = str(proj_map[project_id].get("active_branch_id") or "main")
        loaded_site = await db.get_site(project_id)
        site = loaded_site if loaded_site is not None else default_site
        try:
            bstate = await db.get_branch_state("local", project_id, branch_id)
            p_zstd = await db.get_commit_payload(bstate.head_rev_sha256)
            if p_zstd is not None:
                head_bim = RealizedBIM.model_validate_json(zstd.ZstdDecompressor().decompress(p_zstd).decode("utf-8"))
                head_bim.rev_sha256 = bstate.head_rev_sha256
            else:
                head_bim = RealizedBIM()
        except KeyError:
            head_bim = RealizedBIM()
        dag = await _hydrate_scene_dag(db, project_id, branch_id, head_bim)
    else:
        site = default_site
        init_bim = RealizedBIM(
            levels={"L0": LevelBand(level_id="L0", label="Ground Floor", floor_index=0, z_base_mm=0, z_top_mm=3150)}
        )
        raw_bytes = init_bim.model_dump_json().encode("utf-8")
        cas.put_bytes(raw_bytes)
        payload_zstd = zstd.ZstdCompressor(level=3).compress(raw_bytes)
        rev = compute_rev_sha256(init_bim)
        await db.create_project_and_branch(
            tenant_id="local",
            project_id=project_id,
            name="Open Architect Project",
            site_json=site.model_dump_json().encode("utf-8"),
            branch_id=branch_id,
            rev_sha256=rev,
            payload_zstd=payload_zstd,
            protected_main=False,
        )
        dag = InMemorySceneDAG(init_bim, branch_id=branch_id)

    bus = CommandBus(
        db,
        cas,
        project_id=project_id,
        site=site,
        workspace_dir=workspace_dir,
        scene_dag=dag,
    )
    return StudioRuntime(
        db=db,
        cas=cas,
        bus=bus,
        monty=MontySandboxPool(),
        geom_worker=GeometryWorkerClient(),
        site=site,
        workspace_dir=workspace_dir,
        project_id=project_id,
        branch_id=branch_id,
        scene_dag=dag,
    )


def _collect_verifiers_list(bim: RealizedBIM, site: SiteSpec) -> list[dict[str, Any]]:
    return [
        verify_spatial_and_code(bim, site=site).to_dict(),
        verify_clearance_raycast(bim).to_dict(),
        verify_structural_tier1(bim).to_dict(),
        verify_solar_thermal_5r1c(bim, site=site).to_dict(),
        verify_airflow_and_acoustics(bim).to_dict(),
        verify_mep_and_fire_tier1(bim).to_dict(),
        verify_vastu_and_daylight(bim, site=site).to_dict(),
        estimate_boq_and_carbon(bim, site=site).to_dict(),
        verify_lateral_rsa_and_wind(bim).to_dict(),
        verify_foundation_winkler_and_piles(bim).to_dict(),
        verify_hvac_duct_and_plenum(bim).to_dict(),
    ]


def _topics_from_bim(bim: RealizedBIM, site: SiteSpec) -> list[BcfTopic]:
    topics: list[BcfTopic] = []
    for rep in (
        verify_spatial_and_code(bim, site=site),
        verify_clearance_raycast(bim),
        verify_structural_tier1(bim),
    ):
        for err in rep.errors:
            topics.append(
                BcfTopic(
                    title=f"{rep.verifier_name}: {err.code}",
                    description=err.recovery_hint,
                    topic_type="Error" if err.blocking else "Warning",
                    priority="High" if err.blocking else "Normal",
                    ifc_guids=[err.element_id] if err.element_id else [],
                )
            )
    if not topics:
        topics.append(
            BcfTopic(
                title="Design Review Sign-Off",
                description=f"All Tier-1 verifiers passed ({len(bim.spaces)} spaces, {len(bim.walls)} walls).",
                topic_type="Information",
                topic_status="Closed",
            )
        )
    return topics


def build_aec_mcp_server(rt: StudioRuntime, *, auth_token: str | None = None) -> FastMCP:
    token = auth_token or os.environ.get("AEC_IPC_TOKEN")
    auth = (
        StaticTokenVerifier(
            tokens={token: {"client_id": "studio-desktop", "scopes": ["aec:read", "aec:write"]}}
        )
        if token
        else None
    )

    @asynccontextmanager
    async def _studio_lifespan(_app: FastMCP):
        try:
            yield
        finally:
            await rt.monty.close()
            rt.geom_worker.close()

    mcp = FastMCP(
        name="agentic-aec-studio",
        instructions=(
            "Enterprise Agentic AEC Studio MCP server. Always pass expected_rev_sha256 when mutating "
            "and verify code/physics before exporting."
        ),
        auth=auth,
        lifespan=_studio_lifespan,
        transforms=[
            BM25SearchTransform(
                max_results=6,
                always_visible=ALWAYS_VISIBLE_TOOLS,
            )
        ],
    )
    mcp._aec_auth_token = token  # type: ignore[attr-defined]
    mcp._aec_runtime = rt  # type: ignore[attr-defined]

    @mcp.resource("ui://aec-studio/viewport.html")
    def studio_viewport_app() -> str:
        """SEP-1865 interactive MCP App shell backed by studio_web dist bundle."""
        dist_dir = resolve_web_dist_dir()
        idx_file = dist_dir / "index.html"
        if idx_file.exists():
            return idx_file.read_text(encoding="utf-8")
        return (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'>"
            "<title>Open Architect — Interactive BIM Viewport</title>"
            "<style>body{margin:0;background:#0f172a;color:#e2e8f0;font-family:system-ui,sans-serif;display:flex;flex-direction:column;height:100vh}"
            "header{padding:10px 16px;background:#1e293b;border-bottom:1px solid #334155;display:flex;justify-content:space-between;align-items:center}"
            "main{flex:1;display:grid;grid-template-columns:1fr 320px;gap:12px;padding:12px;overflow:hidden}"
            "section{background:#020617;border:1px solid #334155;border-radius:8px;padding:12px;overflow:auto}"
            "img{max-width:100%;max-height:100%;object-fit:contain;display:block;margin:auto}</style></head>"
            "<body><header><strong>Open Architect · SEP-1865 Bridge</strong><span id='rev'>syncing...</span></header>"
            "<main><section><img id='som' alt='Floorplan SoM'/></section><section><pre id='meta'>Waiting for state...</pre></section></main>"
            "<script>(async function(){try{const s=await fetch('/api/state');if(s.ok){const d=await s.json();"
            "document.getElementById('rev').textContent='rev '+String(d.rev_sha256||'').slice(0,12);"
            "document.getElementById('meta').textContent=JSON.stringify({spaces:Object.keys(d.spaces||{}).length,walls:Object.keys(d.walls||{}).length,theme:d.theme?.theme_id},null,2);"
            "document.getElementById('som').src='/api/som.png?t='+Date.now();}}catch(_){}"
            "window.addEventListener('message',ev=>{if(ev.data&&ev.data.type==='aec:refresh')location.reload();});})();</script></body></html>"
        )

    # -----------------------------------------------------------------------
    # Canonical MCP Tools
    # -----------------------------------------------------------------------

    @mcp.tool()
    async def aec_project_info(branch_id: str | None = None) -> dict[str, Any]:
        """Return project metadata, active branch head SHA-256, and space/wall counts."""
        bid = branch_id or rt.branch_id
        rev, bim = await _load_head_bim(rt, bid)
        return {
            "project_id": rt.project_id,
            "branch_id": bid,
            "rev_sha256": rev,
            "revision_id": bim.revision_id,
            "levels": list(bim.levels.keys()),
            "space_count": len(bim.spaces),
            "wall_count": len(bim.walls),
            "opening_count": len(bim.openings),
        }

    @mcp.tool()
    async def aec_get_state(branch_id: str | None = None) -> dict[str, Any]:
        """Return full RealizedBIM IR state and current rev_sha256."""
        rev, bim = await _load_head_bim(rt, branch_id or rt.branch_id)
        data = bim.model_dump(mode="json")
        data["rev_sha256"] = rev
        return data

    @mcp.tool()
    async def aec_compile_dcel_level(
        expected_rev_sha256: str,
        level_id: str,
        space_specs: list[dict[str, Any]],
        door_pairs: list[tuple[str, str, str]] | None = None,
        branch_id: str = "main",
        request_id: str | None = None,
    ) -> dict[str, Any]:
        """Compile generalized planar DCEL walls, spaces, and doors onto a LevelBand."""
        def _mutate(bim: RealizedBIM) -> RealizedBIM:
            lv = bim.levels.get(level_id) or LevelBand(
                level_id=level_id, label=level_id, floor_index=0, z_base_mm=0, z_top_mm=3150
            )
            bim.levels[level_id] = lv
            reg = SemanticSlugRegistry()
            spaces, verts, walls, ops = compile_arrangement_level(
                level=lv,
                space_specs=space_specs,
                door_pairs=[(a, b, c) for a, b, c in (door_pairs or [])],
                registry=reg,
            )
            bim.spaces.update(spaces)
            bim.vertices[level_id] = verts
            bim.walls.update(walls)
            bim.openings.update(ops)
            bim.semantic_to_uuid.update(reg.export_map())
            return bim

        res = await rt.bus.execute(
            branch_id=branch_id,
            expected_rev_sha256=expected_rev_sha256,
            tool_name="aec_compile_dcel_level",
            args={"level_id": level_id, "space_count": len(space_specs)},
            mutator=_mutate,
            request_id=request_id,
            allow_regression=True,
        )
        return {"ok": res.ok, "rev_sha256": res.rev_sha256, "decision": res.decision, "errors": [e.model_dump() for e in res.blocking_errors]}

    @mcp.tool()
    async def aec_add_opening(
        expected_rev_sha256: str,
        wall_id: str,
        opening_type: Literal["main_door", "room_door", "bath_door", "window", "ventilator"],
        u_pos: float = 0.5,
        width_mm: int = 1200,
        height_mm: int = 1200,
        sill_mm: int = 900,
        branch_id: str = "main",
    ) -> dict[str, Any]:
        """Host a parametric door or window at arc-length u_pos in [0,1] on a WallSegment."""
        def _mutate(bim: RealizedBIM) -> RealizedBIM:
            oid = f"op_{wall_id}_{len(bim.openings) + 1}"
            bim.openings[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=wall_id,
                block_id=f"{opening_type}_{width_mm}",
                opening_type=opening_type,
                u_pos=max(0.05, min(0.95, float(u_pos))),
                width_mm=width_mm,
                height_mm=height_mm,
                sill_mm=sill_mm,
            )
            return bim

        res = await rt.bus.execute(
            branch_id=branch_id,
            expected_rev_sha256=expected_rev_sha256,
            tool_name="aec_add_opening",
            args={"wall_id": wall_id, "opening_type": opening_type},
            mutator=_mutate,
            target_element_ids=[wall_id],
        )
        return {"ok": res.ok, "rev_sha256": res.rev_sha256, "decision": res.decision, "errors": [e.model_dump() for e in res.blocking_errors]}

    @mcp.tool()
    async def aec_lock_element(
        expected_rev_sha256: str,
        element_id: str,
        lock_mask: list[str],
        branch_id: str = "main",
    ) -> dict[str, Any]:
        """Set a human pin lock mask on a space, wall, opening, or column."""
        def _mutate(bim: RealizedBIM) -> RealizedBIM:
            for col in (bim.spaces, bim.walls, bim.openings, bim.columns):
                if element_id in col:
                    if hasattr(col[element_id], "pinned_by_user"):
                        col[element_id].pinned_by_user = True
                    col[element_id].lock.lock_owner = "human"
                    col[element_id].lock.lock_mask = lock_mask
            return bim

        res = await rt.bus.execute(
            branch_id=branch_id,
            expected_rev_sha256=expected_rev_sha256,
            tool_name="aec_lock_element",
            args={"element_id": element_id, "lock_mask": lock_mask},
            mutator=_mutate,
            actor_type="human",
        )
        return {"ok": res.ok, "rev_sha256": res.rev_sha256}

    @mcp.tool()
    async def aec_move_wall(
        expected_rev_sha256: str,
        wall_id: str,
        dx_mm: int = 0,
        dy_mm: int = 0,
        floor_index: int = 0,
        branch_id: str = "main",
    ) -> dict[str, Any]:
        """Translate a collinear wall chain using apply_wall_drag DCEL topology propagation via CommandBus."""
        def _mutate(bim: RealizedBIM) -> RealizedBIM:
            dragged = apply_wall_drag(
                bim,
                floor_index=floor_index,
                wall_id=wall_id,
                dx_mm=dx_mm,
                dy_mm=dy_mm,
                actor_type="agent",
            )
            return populate_interiors_and_shell(dragged, rt.site)

        try:
            res = await rt.bus.execute(
                branch_id=branch_id,
                expected_rev_sha256=expected_rev_sha256,
                tool_name="aec_move_wall",
                args={"wall_id": wall_id, "dx_mm": dx_mm, "dy_mm": dy_mm, "floor_index": floor_index},
                mutator=_mutate,
                target_element_ids=[wall_id],
                mutation_category="geometry",
                actor_type="agent",
            )
        except (ValueError, KeyError) as exc:
            return {"ok": False, "rev_sha256": expected_rev_sha256, "decision": "rejected_invalid", "error": str(exc)}
        return {
            "ok": res.ok,
            "rev_sha256": res.rev_sha256,
            "revision_id": res.bim.revision_id,
            "decision": res.decision,
            "errors": [e.model_dump() for e in res.blocking_errors],
        }

    @mcp.tool()
    async def aec_patch_design(
        expected_rev_sha256: str,
        op: str,
        target_id: str = "",
        level_id: str = "L0",
        payload: dict[str, Any] | None = None,
        branch_id: str = "main",
    ) -> dict[str, Any]:
        """Apply an atomic mid-task PatchAction (upsert_room, remove_room, wall_drag, toggle_pin, etc.)."""
        pa = PatchAction(op=op, target_id=target_id, level_id=level_id, branch_id=branch_id, payload=payload or {})  # type: ignore[arg-type]
        site_holder = [rt.site]

        def _mutate(bim: RealizedBIM) -> RealizedBIM:
            nb, ns = apply_patch_action(bim, site_holder[0], pa, scene_dag=rt.scene_dag, actor_type="human")
            site_holder[0] = ns
            return nb

        res = await rt.bus.execute(
            branch_id=branch_id,
            expected_rev_sha256=expected_rev_sha256,
            tool_name=f"patch_{op}",
            args={"op": op, "target_id": target_id},
            mutator=_mutate,
            actor_type="human",
            allow_regression=True,
        )
        if res.ok:
            rt.site = site_holder[0]
            await _persist_site(rt)
        return {"ok": res.ok, "rev_sha256": res.rev_sha256, "revision_id": res.bim.revision_id, "decision": res.decision}

    @mcp.tool()
    async def aec_undo(branch_id: str = "main") -> dict[str, Any]:
        """Undo the most recent committed snapshot on a branch."""
        out = await rt.db.undo_branch(rt.project_id, branch_id)
        if out is None:
            return {"ok": False, "error": "Nothing left to undo"}
        _, bim = out
        return {"ok": True, "rev_sha256": bim.rev_sha256, "revision_id": bim.revision_id}

    @mcp.tool()
    async def aec_redo(branch_id: str = "main") -> dict[str, Any]:
        """Redo a previously undone snapshot on a branch."""
        out = await rt.db.redo_branch(rt.project_id, branch_id)
        if out is None:
            return {"ok": False, "error": "Nothing left to redo"}
        _, bim = out
        return {"ok": True, "rev_sha256": bim.rev_sha256, "revision_id": bim.revision_id}

    @mcp.tool()
    async def aec_merge_branch(source_branch: str, target_branch: str = "main") -> dict[str, Any]:
        """3-way LCA semantic merge from source_branch into target_branch via InMemorySceneDAG + CommandBus."""
        if rt.scene_dag is None or source_branch not in rt.scene_dag.branches or target_branch not in rt.scene_dag.branches:
            return {"ok": False, "error": "Source or target branch not found in SceneDAG"}
        ok_m, _, conflicts = rt.scene_dag.merge_branch(source_branch, target_branch)
        if not ok_m:
            return {"ok": False, "conflicts": conflicts}
        merged_bim = rt.scene_dag.get_bim(rt.scene_dag.branches[target_branch].head_rev_sha256)
        tgt_rev, _ = await _load_head_bim(rt, target_branch)
        res = await rt.bus.execute(
            branch_id=target_branch,
            expected_rev_sha256=tgt_rev,
            tool_name="aec_merge_branch",
            args={"source_branch": source_branch, "target_branch": target_branch},
            mutator=lambda _old: merged_bim,
            actor_type="human",
            allow_regression=True,
        )
        return {"ok": res.ok, "rev_sha256": res.rev_sha256, "conflicts": []}

    @mcp.tool()
    async def aec_solve_zoning(
        plot_w_mm: int,
        plot_d_mm: int,
        rooms: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Solve Stage-A CP-SAT rectangular zoning layout on a buildable plot."""
        from aec_core.ir.schema import IntentGraph, RoomIntent

        intent = IntentGraph(
            project_name="zoning",
            rooms={str(r["room_id"]): RoomIntent(**r) for r in rooms},
        )
        res = solve_zoning_envelopes(
            site=SiteSpec(plot_polygon_mm=[(0, 0), (plot_w_mm, 0), (plot_w_mm, plot_d_mm), (0, plot_d_mm)]),
            intent=intent,
            levels=[LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3150)],
        )
        return {"ok": bool(res), "placements": res}

    @mcp.tool()
    async def aec_build_terrain_tin(points_mm: list[tuple[int, int, int]]) -> dict[str, Any]:
        """Build constrained Delaunay SiteTerrainTIN from 3D survey points."""
        tin = build_tin_from_points_and_breaklines(points_mm)
        return {"vertex_count": len(tin.vertices_mm), "triangle_count": len(tin.triangles)}

    @mcp.tool()
    async def aec_verify_code(branch_id: str = "main", code_id: str | None = None) -> dict[str, Any]:
        """Run Tier-1 Spatial & Regulatory Code Verifier (NBC/BBMP/UBBL/IRC/IBC)."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_spatial_and_code(bim, site=rt.site, code_id=code_id).to_dict()

    @mcp.tool()
    async def aec_verify_clearances(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1 Door Swing & Circulation Clearance Raycaster."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_clearance_raycast(bim).to_dict()

    @mcp.tool()
    async def aec_verify_structural(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1 Cracked-Section PyNiteFEA Frame & Slab Deflection Check."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_structural_tier1(bim).to_dict()

    @mcp.tool()
    async def aec_verify_thermal_solar(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1 pvlib + Clean-Room ISO 13790 5R1C & PMV/PPD Comfort Check."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_solar_thermal_5r1c(bim, site=rt.site).to_dict()

    @mcp.tool()
    async def aec_verify_airflow_acoustics(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1 Multi-Zone Orifice ACH & Sabine RT60 Acoustic Check."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_airflow_and_acoustics(bim).to_dict()

    @mcp.tool()
    async def aec_verify_mep_fire(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1 NFPA 13 Sprinkler, SLD Voltage Drop & Plumbing DFU Check."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_mep_and_fire_tier1(bim).to_dict()

    @mcp.tool()
    async def aec_estimate_boq(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1 Parametric BOQ Cost & A1-A3 Embodied Carbon Estimator."""
        _, bim = await _load_head_bim(rt, branch_id)
        return estimate_boq_and_carbon(bim, site=rt.site).to_dict()

    @mcp.tool()
    async def aec_verify_lateral_rsa(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1.5 Modal CQC Response Spectrum, Wind & P-Delta Drift Check."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_lateral_rsa_and_wind(bim).to_dict()

    @mcp.tool()
    async def aec_verify_foundation(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1.5 Winkler Soil-Spring & Stratified Pile Capacity Check."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_foundation_winkler_and_piles(bim).to_dict()

    @mcp.tool()
    async def aec_verify_hvac_plenum(branch_id: str = "main") -> dict[str, Any]:
        """Run Tier-1.5 Equal-Friction HVAC Duct Sizing & Plenum Clearance Check."""
        _, bim = await _load_head_bim(rt, branch_id)
        return verify_hvac_duct_and_plenum(bim).to_dict()

    @mcp.tool()
    async def aec_render_som_plan(branch_id: str = "main", size_px: int = 1536) -> dict[str, Any]:
        """Render deterministic 1536x1536 Set-of-Marks PNG floorplan via resvg_py."""
        _, bim = await _load_head_bim(rt, branch_id)
        png_bytes, som_map = render_plan_som_png(bim, size_px=size_px)
        return {
            "mime_type": "image/png",
            "som_map": som_map,
            "png_b64": base64.b64encode(png_bytes).decode("ascii"),
        }

    @mcp.tool()
    async def aec_export_artifacts(
        out_dir: str,
        branch_id: str = "main",
    ) -> dict[str, Any]:
        """Export IFC4X3, GLB, STEP, ISO-19650 DXF, GFC PDF, XLSX, CSV, Elevation SVGs & BCF."""
        _, bim = await _load_head_bim(rt, branch_id)
        bdict = bim.model_dump(mode="json")
        od = Path(out_dir)
        od.mkdir(parents=True, exist_ok=True)
        ifc_glb = rt.geom_worker.call({"op": "export_ifc_and_glb", "bim": bdict, "out_path": str(od / "model.ifc")})
        step_r = rt.geom_worker.call({"op": "export_step", "bim": bdict, "out_path": str(od / "model.step")})
        dxf_r = rt.geom_worker.call({"op": "export_dxf", "bim": bdict, "out_path": str(od / "plan.dxf")})
        rep = verify_spatial_and_code(bim, site=rt.site).to_dict()
        pdf_r = rt.geom_worker.call(
            {"op": "compile_pdf", "bim": bdict, "title": "Open Architect Dossier", "reports": [rep], "out_path": str(od / "dossier.pdf")}
        )
        (od / "boq.xlsx").write_bytes(export_bim_to_xlsx_bytes(rt.site, bim))
        (od / "boq.csv").write_bytes(export_bim_to_csv_bytes(rt.site, bim))
        (od / "issues.bcfzip").write_bytes(write_bcfzip(_topics_from_bim(bim, rt.site)))
        return {"ifc_glb": ifc_glb, "step": step_r, "dxf": dxf_r, "pdf": pdf_r}

    @mcp.tool()
    async def aec_export_bcf(branch_id: str = "main") -> dict[str, Any]:
        """Export open design review & verifier issues as a BCF 2.1 (.bcfzip) base64 archive."""
        _, bim = await _load_head_bim(rt, branch_id)
        topics = _topics_from_bim(bim, rt.site)
        raw = write_bcfzip(topics)
        return {
            "ok": True,
            "topic_count": len(topics),
            "bcf_b64": base64.b64encode(raw).decode("ascii"),
        }

    @mcp.tool()
    async def aec_import_bcf(bcf_b64: str) -> dict[str, Any]:
        """Safely import & parse a BCF 2.1/3.0 (.bcfzip) archive via defusedxml quarantine."""
        raw = base64.b64decode(bcf_b64)
        topics = read_bcfzip(raw)
        return {
            "ok": True,
            "topics": [
                {
                    "guid": t.guid,
                    "title": t.title,
                    "description": t.description,
                    "topic_type": t.topic_type,
                    "topic_status": t.topic_status,
                    "priority": t.priority,
                    "ifc_guids": t.ifc_guids,
                }
                for t in topics
            ],
        }

    @mcp.tool()
    async def aec_generate_tier2_decks(
        engines: list[Literal["energyplus", "radiance", "contam", "calculix"]] | None = None,
        branch_id: str = "main",
    ) -> dict[str, Any]:
        """Generate real BIM-derived Tier-2 physics decks (EnergyPlus/CalculiX/Radiance/CONTAM) & run if installed."""
        _, bim = await _load_head_bim(rt, branch_id)
        journal = Tier2JobJournal(rt.workspace_dir / "tier2_jobs")
        targets = engines or ["energyplus", "calculix", "radiance", "contam"]
        results = []
        for eng in targets:
            rec = journal.submit_and_run(bim, eng, site=rt.site)
            results.append(
                {
                    "job_id": rec.job_id,
                    "engine": rec.engine,
                    "status": rec.status,
                    "work_dir": rec.work_dir,
                    "metrics": rec.output_metrics,
                }
            )
        return {"ok": True, "jobs": results}

    @mcp.tool()
    async def aec_discover_connectors() -> dict[str, Any]:
        """Discover external CAD/BIM/render/physics connectors (Blender, FreeCAD, LibreCAD, EnergyPlus, CalculiX, Radiance, CONTAM) and built-in fallbacks."""
        statuses = discover_connectors()
        return {"ok": True, "connectors": [s.model_dump(mode="json") for s in statuses]}

    @mcp.tool()
    async def aec_run_connector(
        connector_id: str,
        branch_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run an external CAD/render/physics connector (or built-in fallback) against a branch head BIM."""
        bid = branch_id or rt.branch_id
        try:
            _, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return {"ok": False, "connector_id": connector_id, "error": str(exc)}
        cid = str(connector_id).strip().lower()
        out_dir = rt.workspace_dir / "connectors" / rt.project_id / bid / cid
        try:
            res = run_external_connector(cid, bim, site=rt.site, out_dir=out_dir, **(params or {}))
        except ValueError as exc:
            return {"ok": False, "connector_id": cid, "error": str(exc)}
        return {
            "ok": bool(res.get("ok", False)),
            "connector_id": str(res.get("connector_id", cid)),
            "mode": res.get("mode", "builtin_engine_fallback"),
            "artifact_path": res.get("artifact_path"),
            "deck_path": res.get("deck_path"),
            "output_metrics": dict(res.get("output_metrics") or {}),
            "summary": str(res.get("summary") or ""),
            "warnings": list(res.get("warnings") or []),
        }

    @mcp.tool()
    async def aec_discover_ollama_models(base_url: str = "http://127.0.0.1:11434") -> dict[str, Any]:
        """Discover ALREADY-INSTALLED local Ollama models (/api/tags & /v1/models). Strictly never pulls weights."""
        return await discover_ollama_models(base_url)

    @mcp.tool()
    async def aec_run_monty_batch(
        code: str,
        inputs: dict[str, Any] | None = None,
        agent_session_id: str = "default",
    ) -> dict[str, Any]:
        """Execute multi-step parametric design logic inside supervised AsyncMonty sandbox."""
        res = await rt.monty.run_batch(code, inputs=inputs, agent_session_id=agent_session_id)
        return {
            "ok": res.ok,
            "result": res.result,
            "error": res.error,
            "downgraded_to_json_tools": res.downgraded_to_json_tools,
        }

    @mcp.tool()
    async def aec_verify_clashes(
        boxes: list[dict[str, Any]] | None = None,
        branch_id: str = "main",
    ) -> dict[str, Any]:
        """Run Tier-1.5 rtree + manifold3d 3D clash federation across STR/ARC/MEP boxes."""
        if boxes:
            cboxes = [
                ClashingBox(
                    element_id=str(b["element_id"]),
                    discipline=str(b["discipline"]),
                    min_mm=tuple(b["min_mm"]),  # type: ignore[arg-type]
                    max_mm=tuple(b["max_mm"]),  # type: ignore[arg-type]
                    is_beam=bool(b.get("is_beam", False)),
                )
                for b in boxes
            ]
        else:
            _, bim = await _load_head_bim(rt, branch_id)
            cboxes = []
            for wid, w in bim.walls.items():
                vmap = bim.vertices.get(w.level_id, {})
                va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
                if va and vb:
                    cboxes.append(
                        ClashingBox(
                            element_id=wid,
                            discipline="STR" if w.wall_type == "shear" else "ARC",
                            min_mm=(min(va.x_mm, vb.x_mm), min(va.y_mm, vb.y_mm), w.z_min_mm),
                            max_mm=(max(va.x_mm, vb.x_mm) + w.thickness_mm, max(va.y_mm, vb.y_mm) + w.thickness_mm, w.z_max_mm),
                        )
                    )
        return verify_federated_clashes(cboxes).to_dict()

    # -----------------------------------------------------------------------
    # Health, Lifecycle, Workspace State & Projects
    # -----------------------------------------------------------------------

    @mcp.custom_route("/api/health", methods=["GET"])
    async def api_health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "version": "5.1.0",
                "project_id": rt.project_id,
                "branch_id": rt.branch_id,
                "desktop_auth": bool(token or os.environ.get("AEC_IPC_TOKEN")),
            }
        )

    @mcp.custom_route("/api/internal/shutdown", methods=["POST"])
    async def api_internal_shutdown(_request: Request) -> JSONResponse:
        if rt.server_controller is not None:
            rt.server_controller.should_exit = True
        return JSONResponse({"ok": True, "shutting_down": True})

    @mcp.custom_route("/api/workspace-state", methods=["GET", "POST", "PUT"])
    async def api_workspace_state(request: Request) -> JSONResponse:
        if request.method == "GET":
            st = await rt.db.get_workspace_state()
            return JSONResponse({"state": st or {"active_project_id": rt.project_id, "active_branch_id": rt.branch_id}})
        body = await request.json()
        saved = await rt.db.save_workspace_state(body if isinstance(body, dict) else {})
        return JSONResponse({"ok": True, "state": saved})

    @mcp.custom_route("/api/projects", methods=["GET", "POST"])
    async def api_projects(request: Request) -> JSONResponse:
        if request.method == "GET":
            projs = await rt.db.list_projects()
            return JSONResponse(
                {
                    "active_project_id": rt.project_id,
                    "active_branch_id": rt.branch_id,
                    "projects": projs,
                }
            )
        body = await request.json()
        action = str(body.get("action", "create")).lower()
        if action == "switch" or ("project_id" in body and "name" not in body):
            target_pid = str(body["project_id"])
            loaded_site = await rt.db.get_site(target_pid)
            if loaded_site is None:
                return JSONResponse({"ok": False, "error": f"Project '{target_pid}' not found"}, status_code=404)
            projs = await rt.db.list_projects()
            p_meta = next((p for p in projs if p["project_id"] == target_pid), {})
            rt.project_id = target_pid
            rt.branch_id = str(p_meta.get("active_branch_id") or "main")
            rt.site = loaded_site
            rt.bus.project_id = target_pid
            rt.bus.site = loaded_site
            rev, head_bim = await _load_head_bim(rt, rt.branch_id)
            rt.scene_dag = await _hydrate_scene_dag(rt.db, target_pid, rt.branch_id, head_bim)
            rt.bus.scene_dag = rt.scene_dag
            await rt.db.save_workspace_state({"active_project_id": rt.project_id, "active_branch_id": rt.branch_id})
            return JSONResponse({"ok": True, "project_id": rt.project_id, "branch_id": rt.branch_id, "rev_sha256": rev})

        pid = str(body.get("project_id") or f"proj_{uuid.uuid4().hex[:8]}")
        name = str(body.get("name") or "New AEC Project")
        site_obj = SiteSpec.model_validate(body["site"]) if isinstance(body.get("site"), dict) else rt.site.model_copy(deep=True)
        init_bim = RealizedBIM(
            levels={"L0": LevelBand(level_id="L0", label="Ground Floor", floor_index=0, z_base_mm=0, z_top_mm=3150)}
        )
        if body.get("generate", False):
            s_poly = site_obj.plot_polygon_mm
            s_area = (
                abs(
                    sum(
                        s_poly[i][0] * s_poly[(i + 1) % len(s_poly)][1]
                        - s_poly[(i + 1) % len(s_poly)][0] * s_poly[i][1]
                        for i in range(len(s_poly))
                    )
                )
                / 2_000_000.0
                if len(s_poly) >= 3
                else None
            )
            intent = build_program_intent(
                typology=str(body.get("typology", "residential")),
                bhk=max(0, min(6, int(body.get("bhk", 3)))),
                num_floors=site_obj.num_floors,
                double_height=bool(body["double_height"]) if "double_height" in body else ((s_area is None) or (s_area > 65.0)),
                has_stilt_parking=site_obj.has_stilt_parking,
                plot_area_sqm=s_area,
            )
            init_bim = compile_intent_to_bim(intent, site_obj)
        raw_bytes = init_bim.model_dump_json().encode("utf-8")
        rt.cas.put_bytes(raw_bytes)
        payload_zstd = zstd.ZstdCompressor(level=3).compress(raw_bytes)
        rev = compute_rev_sha256(init_bim)
        await rt.db.create_project_and_branch(
            tenant_id="local",
            project_id=pid,
            name=name,
            site_json=site_obj.model_dump_json().encode("utf-8"),
            branch_id="main",
            rev_sha256=rev,
            payload_zstd=payload_zstd,
            protected_main=False,
        )
        rt.project_id = pid
        rt.branch_id = "main"
        rt.site = site_obj
        rt.bus.project_id = pid
        rt.bus.site = site_obj
        rt.scene_dag = InMemorySceneDAG(init_bim, branch_id="main")
        rt.bus.scene_dag = rt.scene_dag
        await rt.db.save_workspace_state({"active_project_id": pid, "active_branch_id": "main"})
        return JSONResponse({"ok": True, "project_id": pid, "branch_id": "main", "rev_sha256": rev})

    @mcp.custom_route("/api/projects/{project_id}/export.archproj", methods=["GET"])
    async def api_export_archproj(request: Request) -> Response:
        pid = str(request.path_params.get("project_id") or rt.project_id)
        try:
            raw = await export_project_archproj_bytes(rt.db, pid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        return Response(
            content=raw,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{pid}.archproj"'},
        )

    @mcp.custom_route("/api/projects/import.archproj", methods=["POST"])
    async def api_import_archproj(request: Request) -> JSONResponse:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            body = await request.json()
            raw_b64 = str(body.get("data_b64", ""))
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            raw_bytes = base64.b64decode(raw_b64)
            activate = bool(body.get("activate", True))
        else:
            raw_bytes = await request.body()
            activate = True
        try:
            new_pid = await import_project_archproj_bytes(rt.db, raw_bytes)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        if activate:
            loaded_site = await rt.db.get_site(new_pid)
            projs = await rt.db.list_projects()
            p_meta = next((p for p in projs if p["project_id"] == new_pid), {})
            rt.project_id = new_pid
            rt.branch_id = str(p_meta.get("active_branch_id") or "main")
            if loaded_site is not None:
                rt.site = loaded_site
            rt.bus.project_id = new_pid
            rt.bus.site = rt.site
            _, imp_bim = await _load_head_bim(rt, rt.branch_id)
            rt.scene_dag = await _hydrate_scene_dag(rt.db, new_pid, rt.branch_id, imp_bim)
            rt.bus.scene_dag = rt.scene_dag
            await rt.db.save_workspace_state({"active_project_id": new_pid, "active_branch_id": rt.branch_id})
        return JSONResponse({"ok": True, "project_id": new_pid, "branch_id": rt.branch_id})

    # -----------------------------------------------------------------------
    # Core State, Verifiers, Synthesis & Chat Endpoints
    # -----------------------------------------------------------------------

    @mcp.custom_route("/api/state", methods=["GET"])
    async def api_state(request: Request) -> JSONResponse:
        bid = request.query_params.get("branch_id") or rt.branch_id
        try:
            rev, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        data = bim.model_dump(mode="json")
        data["rev_sha256"] = rev
        data["project_id"] = rt.project_id
        data["branch_id"] = bid
        data["site"] = rt.site.model_dump(mode="json")
        return JSONResponse(data)

    @mcp.custom_route("/api/verifiers", methods=["GET"])
    async def api_verifiers(request: Request) -> JSONResponse:
        bid = request.query_params.get("branch_id") or rt.branch_id
        try:
            _, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        return JSONResponse({"branch_id": bid, "reports": _collect_verifiers_list(bim, rt.site)})

    @mcp.custom_route("/api/som.png", methods=["GET"])
    async def api_som_png(request: Request) -> Response:
        bid = request.query_params.get("branch_id") or rt.branch_id
        try:
            _, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        png_bytes, som_map = render_plan_som_png(bim, size_px=1024)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"X-Som-Map": json.dumps(som_map)},
        )

    @mcp.custom_route("/api/model.glb", methods=["GET"])
    async def api_model_glb(request: Request) -> Response:
        bid = request.query_params.get("branch_id") or rt.branch_id
        try:
            _, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        glb = build_rich_architectural_glb(bim, site=rt.site)
        return Response(content=glb, media_type="model/gltf-binary")

    @mcp.custom_route("/api/lock", methods=["POST"])
    async def api_lock(request: Request) -> JSONResponse:
        body = await request.json()
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        eid = str(body["element_id"])
        mask = list(body.get("lock_mask", ["geometry"]))

        def _mutate(bim: RealizedBIM) -> RealizedBIM:
            for col in (bim.spaces, bim.walls, bim.openings, bim.columns):
                if eid in col:
                    if hasattr(col[eid], "pinned_by_user"):
                        col[eid].pinned_by_user = True
                    col[eid].lock.lock_owner = "human"
                    col[eid].lock.lock_mask = mask
            return bim

        res = await rt.bus.execute(
            branch_id=bid,
            expected_rev_sha256=rev,
            tool_name="api_lock",
            args={"element_id": eid, "lock_mask": mask},
            mutator=_mutate,
            actor_type="human",
        )
        return JSONResponse({"ok": res.ok, "rev_sha256": res.rev_sha256})

    @mcp.custom_route("/api/generate", methods=["POST"])
    async def api_generate(request: Request) -> JSONResponse:
        body = await request.json()
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)

        cur_poly = rt.site.plot_polygon_mm
        if len(cur_poly) >= 3:
            cur_xs = [p[0] for p in cur_poly]
            cur_ys = [p[1] for p in cur_poly]
            cur_w_m = max(4.0, (max(cur_xs) - min(cur_xs)) / 1000.0)
            cur_d_m = max(4.0, (max(cur_ys) - min(cur_ys)) / 1000.0)
        else:
            cur_w_m, cur_d_m = 15.0, 12.0

        if body.get("plot_polygon_mm"):
            plot_poly = [(int(p[0]), int(p[1])) for p in body["plot_polygon_mm"]]
        elif "plot_width_m" in body or "plot_depth_m" in body or not cur_poly:
            plot_w_mm = max(4000, int(float(body.get("plot_width_m", cur_w_m)) * 1000))
            plot_d_mm = max(4000, int(float(body.get("plot_depth_m", cur_d_m)) * 1000))
            plot_poly = [
                (0, 0),
                (plot_w_mm, 0),
                (plot_w_mm, plot_d_mm),
                (0, plot_d_mm),
            ]
        else:
            plot_poly = [(int(p[0]), int(p[1])) for p in cur_poly]

        plot_xs = [p[0] for p in plot_poly]
        plot_ys = [p[1] for p in plot_poly]
        plot_w_mm = max(4000, max(plot_xs) - min(plot_xs))
        plot_d_mm = max(4000, max(plot_ys) - min(plot_ys))

        num_floors = max(1, min(5, int(body.get("num_floors", rt.site.num_floors or 2))))
        bhk = max(0, min(6, int(body.get("bhk", 3))))
        typology = str(body.get("typology", "residential"))
        dcr_pack_id = str(body.get("dcr_pack_id", body.get("code_id", rt.site.dcr_pack_id or "in_bbmp_res")))
        curved_bay = bool(body.get("curved_bay", True))
        include_courtyard = bool(body.get("include_courtyard", False))
        include_study = bool(body.get("include_study", False))
        vastu_mode = str(body.get("vastu_mode", rt.site.vastu_mode))
        finish_tier = str(body.get("finish_tier", rt.site.finish_tier))
        currency = str(body.get("currency", rt.site.currency))
        city_index_key = str(body.get("city_index_key", rt.site.city_index_key))
        soil_type = str(body.get("soil_type", rt.site.soil_type))
        if "target_budget" in body:
            raw_tb = body.get("target_budget")
            target_budget = float(raw_tb) if raw_tb else None
        else:
            target_budget = rt.site.target_budget

        if "custom_bylaws" in body:
            raw_cb = body.get("custom_bylaws")
            custom_bylaws = CustomBylawParams.model_validate(raw_cb) if isinstance(raw_cb, dict) else None
        else:
            custom_bylaws = rt.site.custom_bylaws
        frontage_edge_index = (
            int(body["frontage_edge_index"])
            if body.get("frontage_edge_index") is not None
            else rt.site.frontage_edge_index
        )
        additional_road_edges = (
            [int(e) for e in body["additional_road_edges"]]
            if isinstance(body.get("additional_road_edges"), list)
            else list(rt.site.additional_road_edges)
        )
        include_garden = (
            bool(body["include_garden"])
            if "include_garden" in body and body["include_garden"] is not None
            else rt.site.include_garden
        )
        req_unit = str(body.get("unit_system") or rt.site.unit_system)
        unit_system = req_unit if req_unit in {"metric", "imperial"} else rt.site.unit_system

        preferred_theme_hint = (
            str(body["preferred_theme_hint"]) if body.get("preferred_theme_hint") is not None else rt.site.preferred_theme_hint
        )
        if "preferred_theme_hint" in body and body["preferred_theme_hint"] is None:
            preferred_theme_hint = None

        climate_zone = str(body.get("climate_zone") or rt.site.climate_zone)
        exterior_style = str(body.get("exterior_style") or rt.site.exterior_style)
        diagonal_vastu_policy = str(body.get("diagonal_vastu_policy") or rt.site.diagonal_vastu_policy)
        basement_levels = (
            int(body["basement_levels"])
            if body.get("basement_levels") is not None
            else rt.site.basement_levels
        )
        floor_to_floor_mm = (
            int(body["floor_to_floor_mm"])
            if body.get("floor_to_floor_mm") is not None
            else rt.site.floor_to_floor_mm
        )
        floor_heights_mm = (
            {int(k): int(v) for k, v in body["floor_heights_mm"].items()}
            if isinstance(body.get("floor_heights_mm"), dict)
            else dict(rt.site.floor_heights_mm)
        )
        if "terrain" in body:
            raw_terr = body.get("terrain")
            terrain = SiteTerrainTIN.model_validate(raw_terr) if isinstance(raw_terr, dict) else None
        else:
            terrain = rt.site.terrain.model_copy(deep=True) if rt.site.terrain is not None else None

        theme_id = str(body.get("theme_id") or (preferred_theme_hint if preferred_theme_hint in THEME_PRESETS else "warm_modern"))

        merged_site_data = rt.site.model_dump(mode="python")
        merged_site_data.update(
            {
                "plot_polygon_mm": plot_poly,
                "frontage_edge_index": frontage_edge_index,
                "additional_road_edges": additional_road_edges,
                "north_angle_deg": float(body.get("north_angle_deg", rt.site.north_angle_deg)),
                "road_width_m": float(body.get("road_width_m", rt.site.road_width_m)),
                "has_stilt_parking": bool(body.get("has_stilt_parking", rt.site.has_stilt_parking)),
                "include_garden": include_garden,
                "dcr_pack_id": dcr_pack_id,
                "custom_bylaws": custom_bylaws,
                "num_floors": num_floors,
                "basement_levels": basement_levels,
                "floor_to_floor_mm": floor_to_floor_mm,
                "floor_heights_mm": floor_heights_mm,
                "vastu_mode": vastu_mode,
                "diagonal_vastu_policy": diagonal_vastu_policy,
                "finish_tier": finish_tier,
                "currency": currency,
                "city_index_key": city_index_key,
                "unit_system": unit_system,
                "soil_type": soil_type,
                "target_budget": target_budget,
                "exterior_style": exterior_style,
                "preferred_theme_hint": preferred_theme_hint,
                "climate_zone": climate_zone,
                "terrain": terrain,
            }
        )
        try:
            next_site = SiteSpec.model_validate(merged_site_data)
        except ValidationError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

        plot_area_sqm = (
            abs(
                sum(
                    plot_poly[i][0] * plot_poly[(i + 1) % len(plot_poly)][1]
                    - plot_poly[(i + 1) % len(plot_poly)][0] * plot_poly[i][1]
                    for i in range(len(plot_poly))
                )
            )
            / 2_000_000.0
            if len(plot_poly) >= 3
            else (plot_w_mm * plot_d_mm) / 1_000_000.0
        )
        double_height = bool(body["double_height"]) if "double_height" in body else (plot_area_sqm > 65.0)
        intent = build_program_intent(
            typology=typology,
            bhk=bhk,
            num_floors=num_floors,
            include_courtyard=include_courtyard,
            include_study=include_study,
            double_height=double_height,
            has_stilt_parking=next_site.has_stilt_parking,
            plot_area_sqm=plot_area_sqm,
        )
        try:
            rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        try:
            gen_bim = compile_intent_to_bim(intent, next_site, theme_id=theme_id, curved_bay=curved_bay)
            repaired_bim = _run_deterministic_repairs(gen_bim, next_site)
        except ZoningInfeasibleError as exc:
            return JSONResponse(
                {
                    "ok": False,
                    "detail": {
                        "message": exc.message,
                        "conflicting_groups": exc.conflicting_groups,
                        "suggestions": exc.suggestions,
                    },
                },
                status_code=422,
            )

        rt.site = next_site
        await _persist_site(rt)

        res = await rt.bus.execute(
            branch_id=bid,
            expected_rev_sha256=rev,
            tool_name="api_generate",
            args=body,
            mutator=lambda _old: repaired_bim,
            actor_type="human",
            allow_regression=True,
        )
        return JSONResponse(
            {
                "ok": res.ok,
                "branch_id": bid,
                "rev_sha256": res.rev_sha256,
                "revision_id": res.bim.revision_id,
                "space_count": len(res.bim.spaces),
                "wall_count": len(res.bim.walls),
                "slab_voids": len(res.bim.slab_voids),
            }
        )

    @mcp.custom_route("/api/parse-brief", methods=["POST"])
    async def api_parse_brief(request: Request) -> JSONResponse:
        body = await request.json()
        res = parse_brief_to_intent_and_site(
            str(body.get("prompt", "")),
            base_site=rt.site,
            lock_plot_geometry=bool(body.get("lock_plot_geometry", False)),
        )
        return JSONResponse(res.model_dump(mode="json"))

    @mcp.custom_route("/api/monty", methods=["POST"])
    async def api_monty(request: Request) -> JSONResponse:
        body = await request.json()
        code = str(body.get("code", "1 + 1"))
        res = await rt.monty.run_batch(code, inputs=body.get("inputs"), agent_session_id="studio_ui")
        return JSONResponse(
            {
                "ok": res.ok,
                "result": res.result,
                "error": res.error,
                "downgraded_to_json_tools": res.downgraded_to_json_tools,
            }
        )

    @mcp.custom_route("/api/audit", methods=["GET"])
    async def api_audit(request: Request) -> JSONResponse:
        bid = request.query_params.get("branch_id") or rt.branch_id
        try:
            rev, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        ok_chain, event_count = await rt.db.verify_audit_chain(rt.project_id)
        boq = estimate_boq_and_carbon(bim, site=rt.site).to_dict()
        return JSONResponse(
            {
                "audit_chain_valid": ok_chain,
                "event_count": event_count,
                "branch_id": bid,
                "rev_sha256": rev,
                "boq_metrics": boq.get("metrics", {}),
            }
        )

    # -----------------------------------------------------------------------
    # Exports & BCF Import
    # -----------------------------------------------------------------------

    @mcp.custom_route("/api/export/{fmt}", methods=["GET"])
    async def api_export(request: Request) -> Response:
        fmt = str(request.path_params.get("fmt", "ifc")).lower()
        bid = request.query_params.get("branch_id") or rt.branch_id
        try:
            _, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        bdict = bim.model_dump(mode="json")

        if fmt == "glb":
            glb = build_rich_architectural_glb(bim, site=rt.site)
            return Response(
                content=glb,
                media_type="model/gltf-binary",
                headers={"Content-Disposition": 'attachment; filename="agentic_aec_model.glb"'},
            )
        if fmt == "xlsx":
            xlsx_bytes = export_bim_to_xlsx_bytes(rt.site, bim)
            return Response(
                content=xlsx_bytes,
                media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                headers={"Content-Disposition": 'attachment; filename="agentic_aec_boq.xlsx"'},
            )
        if fmt == "csv":
            csv_bytes = export_bim_to_csv_bytes(rt.site, bim)
            return Response(
                content=csv_bytes,
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="agentic_aec_boq.csv"'},
            )
        if fmt == "elevations_svg":
            view = str(request.query_params.get("view", "all")).lower()
            if view == "all":
                views = {
                    v: export_elevation_and_section_svg(rt.site, bim, mode="section" if v == "section" else "elevation", view=v)  # type: ignore[arg-type]
                    for v in ("front", "right", "rear", "left", "section")
                }
                return JSONResponse({"ok": True, "views": views})
            svg_txt = export_elevation_and_section_svg(
                rt.site,
                bim,
                mode="section" if view == "section" else "elevation",
                view=view,  # type: ignore[arg-type]
            )
            return Response(content=svg_txt, media_type="image/svg+xml")
        if fmt == "bcf":
            bcf_bytes = write_bcfzip(_topics_from_bim(bim, rt.site))
            return Response(
                content=bcf_bytes,
                media_type="application/zip",
                headers={"Content-Disposition": 'attachment; filename="agentic_aec_issues.bcfzip"'},
            )
        if fmt == "dxf":
            dxf_bytes = export_bim_to_dxf_bytes(rt.site, bim, project_id=rt.project_id)
            return Response(
                content=dxf_bytes,
                media_type="application/dxf",
                headers={"Content-Disposition": 'attachment; filename="agentic_aec_plan.dxf"'},
            )
        if fmt == "pdf":
            reports = _collect_verifiers_list(bim, rt.site)[:8]
            pdf_bytes = export_bim_to_pdf_bytes(
                rt.site,
                bim,
                project_name="Open Architect Engineering Dossier",
                verifier_reports=reports,
            )
            return Response(
                content=pdf_bytes,
                media_type="application/pdf",
                headers={"Content-Disposition": 'attachment; filename="agentic_aec_dossier.pdf"'},
            )

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            if fmt == "ifc":
                res = rt.geom_worker.call({"op": "build_ifc", "bim": bdict, "out_path": str(tdir / "model.ifc")})
                if res.get("ok"):
                    return Response(
                        content=Path(res["path"]).read_bytes(),
                        media_type="application/x-step",
                        headers={"Content-Disposition": 'attachment; filename="agentic_aec_model.ifc"'},
                    )
            elif fmt == "step":
                res = rt.geom_worker.call({"op": "export_step", "bim": bdict, "out_path": str(tdir / "model.step")})
                if res.get("ok"):
                    return Response(
                        content=Path(res["path"]).read_bytes(),
                        media_type="application/step",
                        headers={"Content-Disposition": 'attachment; filename="agentic_aec_model.step"'},
                    )
        return JSONResponse({"ok": False, "error": f"Export failed for format: {fmt}"}, status_code=400)

    @mcp.custom_route("/api/import/bcf", methods=["POST"])
    async def api_import_bcf(request: Request) -> JSONResponse:
        ctype = (request.headers.get("content-type") or "").lower()
        if "application/json" in ctype:
            body = await request.json()
            raw_b64 = str(body.get("data_b64", ""))
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            raw_bytes = base64.b64decode(raw_b64)
        else:
            raw_bytes = await request.body()
        topics = read_bcfzip(raw_bytes)
        return JSONResponse(
            {
                "ok": True,
                "topics": [
                    {
                        "guid": t.guid,
                        "title": t.title,
                        "description": t.description,
                        "topic_type": t.topic_type,
                        "topic_status": t.topic_status,
                        "priority": t.priority,
                        "ifc_guids": t.ifc_guids,
                    }
                    for t in topics
                ],
            }
        )

    @mcp.custom_route("/api/tier2/generate", methods=["POST"])
    async def api_tier2_generate(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            _, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        engines = body.get("engines") or ["energyplus", "calculix", "radiance", "contam"]
        journal = Tier2JobJournal(rt.workspace_dir / "tier2_jobs")
        jobs = []
        for eng in engines:
            rec = journal.submit_and_run(bim, eng, site=rt.site)
            jobs.append(
                {
                    "job_id": rec.job_id,
                    "engine": rec.engine,
                    "status": rec.status,
                    "work_dir": rec.work_dir,
                    "output_metrics": rec.output_metrics,
                }
            )
        return JSONResponse({"ok": True, "branch_id": bid, "jobs": jobs})

    @mcp.custom_route("/api/connectors", methods=["GET"])
    async def api_connectors(_request: Request) -> JSONResponse:
        statuses = discover_connectors()
        return JSONResponse({"ok": True, "connectors": [s.model_dump(mode="json") for s in statuses]})

    @mcp.custom_route("/api/connectors/run", methods=["POST"])
    async def api_connectors_run(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        cid = str(body.get("connector_id") or "").strip().lower()
        if not cid:
            return JSONResponse({"ok": False, "error": "connector_id is required"}, status_code=400)
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            _, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        params = body.get("params") if isinstance(body.get("params"), dict) else {}
        out_dir = rt.workspace_dir / "connectors" / rt.project_id / bid / cid
        try:
            res = run_external_connector(cid, bim, site=rt.site, out_dir=out_dir, **params)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return JSONResponse(
            {
                "ok": bool(res.get("ok", False)),
                "connector_id": str(res.get("connector_id", cid)),
                "mode": res.get("mode", "builtin_engine_fallback"),
                "artifact_path": res.get("artifact_path"),
                "deck_path": res.get("deck_path"),
                "output_metrics": dict(res.get("output_metrics") or {}),
                "summary": str(res.get("summary") or ""),
                "warnings": list(res.get("warnings") or []),
            }
        )

    # -----------------------------------------------------------------------
    # Chat, SSE Design Stream & Ingest
    # -----------------------------------------------------------------------

    @mcp.custom_route("/api/chat", methods=["GET", "POST"])
    async def api_chat(request: Request) -> JSONResponse:
        if request.method == "GET":
            pid = request.query_params.get("project_id") or rt.project_id
            messages = await rt.db.get_chat_history(pid)
            return JSONResponse({"ok": True, "project_id": pid, "messages": messages})

        body = await request.json()
        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            return JSONResponse({"ok": False, "error": "Prompt is required"}, status_code=400)
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            rev, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        raw_history = await rt.db.get_chat_history(rt.project_id)
        bounded_history = [{"role": m["role"], "content": m["content"]} for m in raw_history[-10:]]

        def _set_site(s: SiteSpec) -> None:
            rt.site = s

        outcome = await run_multi_agent_design_cycle(
            workspace_dir=rt.workspace_dir,
            bus=rt.bus,
            branch_id=bid,
            rev_sha256=rev,
            current_bim=bim,
            site=rt.site,
            update_site_cb=_set_site,
            user_prompt=prompt,
            monty=rt.monty,
            chat_history=bounded_history,
        )
        await _persist_site(rt)
        await rt.db.append_chat(rt.project_id, "user", prompt)
        await rt.db.append_chat(rt.project_id, "assistant", outcome.reply)
        return JSONResponse(
            {
                "ok": outcome.ok,
                "mode": outcome.mode,
                "reply": outcome.reply,
                "branch_id": bid,
                "rev_sha256": outcome.rev_sha256,
                "verifiers_passed": outcome.verifiers_passed,
                "tier2_jobs": outcome.tier2_jobs,
                "steps": [
                    {"role": s.role, "status": s.status, "message": s.message, "duration_ms": s.duration_ms}
                    for s in outcome.steps
                ],
            }
        )

    @mcp.custom_route("/api/projects/{project_id}/branches/{branch_id}/design-stream", methods=["GET", "POST"])
    async def api_design_stream(request: Request) -> Response:
        pid = str(request.path_params.get("project_id") or rt.project_id)
        bid = str(request.path_params.get("branch_id") or rt.branch_id)
        if request.method == "POST":
            body = await request.json()
            prompt = str(body.get("prompt", "")).strip()
        else:
            prompt = str(request.query_params.get("prompt", "")).strip()
        if not prompt:
            return JSONResponse({"ok": False, "error": "Prompt is required"}, status_code=400)

        switched_project = pid != rt.project_id
        if switched_project:
            loaded_site = await rt.db.get_site(pid)
            if loaded_site is None:
                return JSONResponse({"ok": False, "error": "Project not found"}, status_code=404)
            rt.project_id = pid
            rt.site = loaded_site
            rt.bus.project_id = pid
            rt.bus.site = loaded_site

        try:
            rev, bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        if switched_project:
            rt.scene_dag = await _hydrate_scene_dag(rt.db, pid, bid, bim)
            rt.bus.scene_dag = rt.scene_dag

        raw_history = await rt.db.get_chat_history(pid)
        bounded_history = [{"role": m["role"], "content": m["content"]} for m in raw_history[-10:]]

        def _set_site(s: SiteSpec) -> None:
            rt.site = s

        async def _sse_gen():
            async for evt, payload in stream_multi_agent_design_cycle(
                workspace_dir=rt.workspace_dir,
                bus=rt.bus,
                branch_id=bid,
                rev_sha256=rev,
                current_bim=bim,
                site=rt.site,
                update_site_cb=_set_site,
                user_prompt=prompt,
                monty=rt.monty,
                disconnect_check=request.is_disconnected,
                chat_history=bounded_history,
            ):
                if evt == "complete":
                    await _persist_site(rt)
                    await rt.db.append_chat(pid, "user", prompt)
                    await rt.db.append_chat(pid, "assistant", str(payload.get("reply") or ""))
                yield f"event: {evt}\ndata: {json.dumps(payload, default=str)}\n\n"

        return StreamingResponse(_sse_gen(), media_type="text/event-stream")

    @mcp.custom_route("/api/ingest", methods=["POST"])
    async def api_ingest(request: Request) -> JSONResponse:
        body = await request.json()
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        filename = str(body.get("filename", "upload.png"))
        raw_b64 = str(body.get("data_b64", ""))
        ref_w = body.get("reference_width_m")
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        raw_bytes = base64.b64decode(raw_b64)
        out = await ingest_architectural_file(
            filename=filename,
            raw_bytes=raw_bytes,
            workspace_dir=rt.workspace_dir,
            reference_width_m=float(ref_w) if ref_w else None,
        )
        rt.site = out.site
        await _persist_site(rt)
        res = await rt.bus.execute(
            branch_id=bid,
            expected_rev_sha256=rev,
            tool_name="api_ingest",
            args={"filename": filename, "source_kind": out.source_kind},
            mutator=lambda _old: out.bim,
            actor_type="human",
            allow_regression=True,
        )
        return JSONResponse(
            {
                "ok": res.ok,
                "branch_id": bid,
                "source_kind": out.source_kind,
                "scale_calibrated": out.scale_calibrated,
                "summary": out.summary,
                "warnings": out.warnings,
                "rev_sha256": res.rev_sha256,
            }
        )

    # -----------------------------------------------------------------------
    # Direct Mid-Task Interactive Edits, Undo/Redo, Branching & Concepts
    # -----------------------------------------------------------------------

    @mcp.custom_route("/api/edit/theme", methods=["POST"])
    async def api_edit_theme(request: Request) -> JSONResponse:
        body = await request.json()
        tid = str(body.get("theme_id", "warm_modern"))
        if tid not in THEME_PRESETS:
            return JSONResponse({"ok": False, "error": f"Unknown theme_id: {tid}"}, status_code=400)
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        def _mut(b: RealizedBIM) -> RealizedBIM:
            b.theme = THEME_PRESETS[tid].model_copy(deep=True)
            return populate_interiors_and_shell(b, rt.site)

        res = await rt.bus.execute(
            branch_id=bid,
            expected_rev_sha256=rev,
            tool_name="api_edit_theme",
            args={"theme_id": tid},
            mutator=_mut,
            actor_type="human",
        )
        return JSONResponse({"ok": res.ok, "branch_id": bid, "rev_sha256": res.rev_sha256})

    @mcp.custom_route("/api/edit/move_wall", methods=["POST"])
    async def api_edit_move_wall(request: Request) -> JSONResponse:
        body = await request.json()
        wid = str(body["wall_id"])
        dx_mm = int(body.get("dx_mm", 0))
        dy_mm = int(body.get("dy_mm", 0))
        fidx = int(body.get("floor_index", 0))
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            head_rev, head_bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        exp_sha = body.get("expected_rev_sha256")
        if exp_sha is not None and exp_sha != head_rev:
            return JSONResponse(
                {"ok": False, "error": f"Revision conflict: expected {exp_sha}, current {head_rev}"},
                status_code=409,
            )
        exp_rev_id = body.get("expected_revision_id")
        if exp_rev_id is not None and int(exp_rev_id) != head_bim.revision_id:
            return JSONResponse(
                {"ok": False, "error": f"Revision conflict: expected {exp_rev_id}, current {head_bim.revision_id}"},
                status_code=409,
            )

        def _mut(b: RealizedBIM) -> RealizedBIM:
            dragged = apply_wall_drag(
                b,
                floor_index=fidx,
                wall_id=wid,
                dx_mm=dx_mm,
                dy_mm=dy_mm,
                actor_type="human",
            )
            return populate_interiors_and_shell(dragged, rt.site)

        try:
            res = await rt.bus.execute(
                branch_id=bid,
                expected_rev_sha256=head_rev,
                tool_name="api_edit_move_wall",
                args={"wall_id": wid, "dx_mm": dx_mm, "dy_mm": dy_mm, "floor_index": fidx},
                mutator=_mut,
                target_element_ids=[wid],
                mutation_category="geometry",
                actor_type="human",
                allow_regression=True,
            )
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except RevisionConflictError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)
        except ValueError as exc:
            msg = str(exc)
            code = 409 if "CAS_CONFLICT" in msg else 400
            return JSONResponse({"ok": False, "error": msg}, status_code=code)

        return JSONResponse(
            {
                "ok": res.ok,
                "branch_id": bid,
                "decision": res.decision,
                "rev_sha256": res.rev_sha256,
                "revision_id": res.bim.revision_id,
            }
        )

    @mcp.custom_route("/api/edit/patch", methods=["POST"])
    async def api_edit_patch(request: Request) -> JSONResponse:
        body = await request.json()
        pa = PatchAction.model_validate(body)
        explicit_bid = body.get("branch_id") if isinstance(body, dict) else None
        bid = str(explicit_bid or request.query_params.get("branch_id") or rt.branch_id)
        pa.branch_id = bid
        try:
            head_rev, head_bim = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        if pa.expected_rev_sha256 is not None and pa.expected_rev_sha256 != head_rev:
            return JSONResponse({"ok": False, "error": "CAS revision SHA conflict"}, status_code=409)
        if pa.expected_revision_id is not None and pa.expected_revision_id != head_bim.revision_id:
            return JSONResponse({"ok": False, "error": "Revision ID conflict"}, status_code=409)

        if pa.op == "undo":
            out = await rt.db.undo_branch(rt.project_id, bid)
            if out is None:
                return JSONResponse({"ok": False, "error": "Nothing left to undo"}, status_code=400)
            _, ubim = out
            return JSONResponse({"ok": True, "branch_id": bid, "rev_sha256": ubim.rev_sha256, "revision_id": ubim.revision_id})
        if pa.op == "redo":
            out = await rt.db.redo_branch(rt.project_id, bid)
            if out is None:
                return JSONResponse({"ok": False, "error": "Nothing left to redo"}, status_code=400)
            _, rbim = out
            return JSONResponse({"ok": True, "branch_id": bid, "rev_sha256": rbim.rev_sha256, "revision_id": rbim.revision_id})

        site_holder = [rt.site]

        def _mut(b: RealizedBIM) -> RealizedBIM:
            nb, ns = apply_patch_action(b, site_holder[0], pa, scene_dag=rt.scene_dag, actor_type="human")
            site_holder[0] = ns
            return nb

        try:
            res = await rt.bus.execute(
                branch_id=bid,
                expected_rev_sha256=head_rev,
                tool_name=f"patch_{pa.op}",
                args=pa.model_dump(mode="json"),
                mutator=_mut,
                actor_type="human",
                allow_regression=True,
            )
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)

        rt.site = site_holder[0]
        await _persist_site(rt)
        return JSONResponse({"ok": res.ok, "branch_id": bid, "rev_sha256": res.rev_sha256, "revision_id": res.bim.revision_id})

    @mcp.custom_route("/api/edit/pin", methods=["POST"])
    async def api_edit_pin(request: Request) -> JSONResponse:
        body = await request.json()
        tid = str(body.get("target_id") or body.get("element_id") or "")
        pinned = bool(body.get("pinned", True))
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            head_rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        pa = PatchAction(
            op="toggle_pin",
            target_id=tid,
            branch_id=bid,
            payload={"pinned": pinned, "lock_mask": body.get("lock_mask", ["geometry"])},
        )
        try:
            res = await rt.bus.execute(
                branch_id=bid,
                expected_rev_sha256=head_rev,
                tool_name="api_edit_pin",
                args={"target_id": tid, "pinned": pinned},
                mutator=lambda b: apply_patch_action(b, rt.site, pa, actor_type="human")[0],
                actor_type="human",
                allow_regression=True,
            )
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        return JSONResponse({"ok": res.ok, "branch_id": bid, "rev_sha256": res.rev_sha256, "revision_id": res.bim.revision_id})

    @mcp.custom_route("/api/edit/opening", methods=["POST"])
    async def api_edit_opening(request: Request) -> JSONResponse:
        body = await request.json()
        action_op = str(body.get("op", "upsert_opening"))
        if action_op not in {"upsert_opening", "insert_opening", "delete_opening", "flip_opening_swing"}:
            return JSONResponse({"ok": False, "error": f"Unsupported opening op: {action_op}"}, status_code=400)
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            head_rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        pa = PatchAction(
            op=action_op,  # type: ignore[arg-type]
            target_id=str(body.get("opening_id") or body.get("wall_id") or ""),
            branch_id=bid,
            payload=body,
        )
        try:
            res = await rt.bus.execute(
                branch_id=bid,
                expected_rev_sha256=head_rev,
                tool_name=f"api_{action_op}",
                args=body,
                mutator=lambda b: apply_patch_action(b, rt.site, pa, actor_type="human")[0],
                actor_type="human",
                allow_regression=True,
            )
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
        return JSONResponse({"ok": res.ok, "branch_id": bid, "rev_sha256": res.rev_sha256, "revision_id": res.bim.revision_id})

    @mcp.custom_route("/api/edit/undo", methods=["POST"])
    async def api_edit_undo(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            await rt.db.get_branch_state("local", rt.project_id, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        out = await rt.db.undo_branch(rt.project_id, bid)
        if out is None:
            return JSONResponse({"ok": False, "error": "Nothing left to undo"}, status_code=400)
        _, bim = out
        loaded_site = await rt.db.get_site(rt.project_id)
        if loaded_site is not None:
            rt.site = loaded_site
            rt.bus.site = loaded_site
        return JSONResponse({"ok": True, "branch_id": bid, "rev_sha256": bim.rev_sha256, "revision_id": bim.revision_id})

    @mcp.custom_route("/api/edit/redo", methods=["POST"])
    async def api_edit_redo(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            await rt.db.get_branch_state("local", rt.project_id, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        out = await rt.db.redo_branch(rt.project_id, bid)
        if out is None:
            return JSONResponse({"ok": False, "error": "Nothing left to redo"}, status_code=400)
        _, bim = out
        loaded_site = await rt.db.get_site(rt.project_id)
        if loaded_site is not None:
            rt.site = loaded_site
            rt.bus.site = loaded_site
        return JSONResponse({"ok": True, "branch_id": bid, "rev_sha256": bim.rev_sha256, "revision_id": bim.revision_id})

    @mcp.custom_route("/api/branches", methods=["GET", "POST"])
    async def api_branches(request: Request) -> JSONResponse:
        if request.method == "GET":
            persisted = await _db_list_branches(rt.db, rt.project_id)
            out_branches: dict[str, dict[str, Any]] = {}
            for b in persisted:
                bid = b["branch_id"]
                b_rev = b["head_rev_sha256"]
                b_prot = bool(b["protected"])
                out_branches[bid] = {
                    "branch_id": bid,
                    "head_rev_sha256": b_rev,
                    "protected": b_prot,
                }
                if rt.scene_dag is not None and bid not in rt.scene_dag.branches:
                    if not rt.scene_dag.has_revision(b_rev):
                        p_zstd = await rt.db.get_commit_payload(b_rev)
                        if p_zstd is not None:
                            rt.scene_dag._commits[b_rev] = ("", None, True, p_zstd)
                            rt.scene_dag._depths[b_rev] = 0
                    if rt.scene_dag.has_revision(b_rev):
                        rt.scene_dag.create_branch(bid, b_rev, protected=b_prot)
            if rt.branch_id not in out_branches and "main" in out_branches:
                rt.branch_id = "main"
            return JSONResponse({"active_branch_id": rt.branch_id, "branches": out_branches})

        body = await request.json()
        new_bid = str(body["branch_id"]).strip()
        if not new_bid:
            return JSONResponse({"ok": False, "error": "branch_id is required"}, status_code=400)
        from_bid = str(body.get("from_branch") or rt.branch_id)
        protected = bool(body.get("protected", False))
        do_switch = bool(body.get("switch", False))
        try:
            rev, head_bim = await _load_head_bim(rt, from_bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        try:
            await _db_create_branch(
                rt.db,
                tenant_id="local",
                project_id=rt.project_id,
                branch_id=new_bid,
                base_rev_sha256=rev,
                base_bim=head_bim,
                protected=protected,
            )
        except ValueError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=409)

        if rt.scene_dag is not None:
            if not rt.scene_dag.has_revision(rev):
                rt.scene_dag.commit(from_bid, head_bim)
                rev = rt.scene_dag.branches[from_bid].head_rev_sha256
            rt.scene_dag.create_branch(new_bid, rev, protected=protected)

        if do_switch:
            rt.branch_id = new_bid
            await rt.db.set_active_branch(rt.project_id, new_bid)
            ws_cur = await rt.db.get_workspace_state() or {}
            ws_cur["active_project_id"] = rt.project_id
            ws_cur["active_branch_id"] = rt.branch_id
            await rt.db.save_workspace_state(ws_cur)

        return JSONResponse(
            {
                "ok": True,
                "branch_id": new_bid,
                "active_branch_id": rt.branch_id,
                "head_rev_sha256": rev,
            }
        )

    @mcp.custom_route("/api/branches/switch", methods=["POST"])
    async def api_branches_switch(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        target_bid = str(body.get("branch_id") or "").strip()
        if not target_bid:
            return JSONResponse({"ok": False, "error": "branch_id is required"}, status_code=400)
        try:
            bstate = await rt.db.get_branch_state("local", rt.project_id, target_bid)
            rev, _ = await _load_head_bim(rt, target_bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        if rt.scene_dag is not None and target_bid not in rt.scene_dag.branches:
            if not rt.scene_dag.has_revision(rev):
                p_zstd = await rt.db.get_commit_payload(rev)
                if p_zstd is not None:
                    rt.scene_dag._commits[rev] = ("", None, True, p_zstd)
                    rt.scene_dag._depths[rev] = 0
            if rt.scene_dag.has_revision(rev):
                rt.scene_dag.create_branch(target_bid, rev, protected=bool(bstate.protected))

        rt.branch_id = target_bid
        await rt.db.set_active_branch(rt.project_id, target_bid)
        ws_cur = await rt.db.get_workspace_state() or {}
        ws_cur["active_project_id"] = rt.project_id
        ws_cur["active_branch_id"] = rt.branch_id
        await rt.db.save_workspace_state(ws_cur)
        return JSONResponse(
            {
                "ok": True,
                "project_id": rt.project_id,
                "branch_id": rt.branch_id,
                "rev_sha256": rev,
            }
        )

    @mcp.custom_route("/api/branches/merge", methods=["POST"])
    async def api_branches_merge(request: Request) -> JSONResponse:
        body = await request.json()
        src_b = str(body["source_branch"])
        tgt_b = str(body.get("target_branch") or rt.branch_id)
        actor = str(body.get("actor_type") or "human")
        if rt.scene_dag is None or src_b not in rt.scene_dag.branches or tgt_b not in rt.scene_dag.branches:
            return JSONResponse({"ok": False, "error": "Branch not found"}, status_code=404)
        ok_m, _, conflicts = rt.scene_dag.merge_branch(src_b, tgt_b)
        if not ok_m:
            return JSONResponse({"ok": False, "conflicts": conflicts}, status_code=409)
        merged_bim = rt.scene_dag.get_bim(rt.scene_dag.branches[tgt_b].head_rev_sha256)
        tgt_rev, _ = await _load_head_bim(rt, tgt_b)
        try:
            res = await rt.bus.execute(
                branch_id=tgt_b,
                expected_rev_sha256=tgt_rev,
                tool_name="api_branches_merge",
                args={"source_branch": src_b, "target_branch": tgt_b},
                mutator=lambda _old: merged_bim,
                actor_type=actor,
                allow_regression=True,
            )
        except ProtectedBranchError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=403)
        return JSONResponse({"ok": res.ok, "rev_sha256": res.rev_sha256, "conflicts": []})

    @mcp.custom_route("/api/concepts", methods=["POST"])
    async def api_concepts(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        bhk = max(0, min(6, int(body.get("bhk", 3))))
        typology = str(body.get("typology", "residential"))
        comp, bundles = generate_design_concepts(site=rt.site, bhk=bhk, typology=typology)
        rt.cached_concepts = bundles
        return JSONResponse(comp.model_dump(mode="json"))

    @mcp.custom_route("/api/concepts/apply", methods=["POST"])
    async def api_concepts_apply(request: Request) -> JSONResponse:
        body = await request.json()
        cid = str(body.get("concept_id", ""))
        if cid not in rt.cached_concepts:
            return JSONResponse(
                {"ok": False, "error": f"Concept '{cid}' not found; run /api/concepts first."}, status_code=404
            )
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)
        c_bim, c_site = rt.cached_concepts[cid]
        rt.site = c_site.model_copy(deep=True)
        await _persist_site(rt)
        res = await rt.bus.execute(
            branch_id=bid,
            expected_rev_sha256=rev,
            tool_name="apply_design_concept",
            args={"concept_id": cid},
            mutator=lambda _old: c_bim.model_copy(deep=True),
            actor_type="human",
            allow_regression=True,
        )
        return JSONResponse({"ok": res.ok, "branch_id": bid, "concept_id": cid, "rev_sha256": res.rev_sha256})

    @mcp.custom_route("/api/edit/move_furniture", methods=["POST"])
    async def api_edit_move_furniture(request: Request) -> JSONResponse:
        body = await request.json()
        fid = str(body["item_id"])
        dx_mm = int(body.get("dx_mm", 0))
        dy_mm = int(body.get("dy_mm", 0))
        x_abs = body.get("x_mm")
        y_abs = body.get("y_mm")
        bid = str(body.get("branch_id") or request.query_params.get("branch_id") or rt.branch_id)
        try:
            rev, _ = await _load_head_bim(rt, bid)
        except KeyError as exc:
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=404)

        def _mut(b: RealizedBIM) -> RealizedBIM:
            f = b.furniture.get(fid)
            if not f:
                raise ValueError(f"Unknown furniture item_id: {fid}")
            if x_abs is not None and y_abs is not None:
                f.x_mm = round(float(x_abs))
                f.y_mm = round(float(y_abs))
            else:
                f.x_mm += dx_mm
                f.y_mm += dy_mm
            return b

        res = await rt.bus.execute(
            branch_id=bid,
            expected_rev_sha256=rev,
            tool_name="api_edit_move_furniture",
            args=body,
            mutator=_mut,
            actor_type="human",
            allow_regression=False,
        )
        return JSONResponse({"ok": res.ok, "branch_id": bid, "decision": res.decision, "rev_sha256": res.rev_sha256})

    # -----------------------------------------------------------------------
    # Hybrid LLM Settings, Profiles, 7-Role Routing & Ollama Discovery (No Pull!)
    # -----------------------------------------------------------------------

    @mcp.custom_route("/api/llm/settings", methods=["GET", "POST"])
    async def api_llm_settings(request: Request) -> JSONResponse:
        if request.method == "GET":
            st = load_llm_settings(rt.workspace_dir)
            return JSONResponse(st.model_dump(mode="json"))
        body = await request.json()
        st = save_llm_profile(
            rt.workspace_dir,
            profile_id=str(body["profile_id"]),
            provider=str(body["provider"]),  # type: ignore[arg-type]
            display_name=str(body.get("display_name", body["profile_id"])),
            base_url=str(body["base_url"]),
            model_id=str(body.get("model_id", "")),
            vision_model_id=str(body.get("vision_model_id", "")),
            api_key=body.get("api_key"),
            set_active=bool(body.get("set_active", True)),
            allow_lan=bool(body.get("allow_lan", False)),
            allow_insecure_http_auth=bool(body.get("allow_insecure_http_auth", False)),
        )
        return JSONResponse({"ok": True, "settings": st.model_dump(mode="json")})

    @mcp.custom_route("/api/llm/profiles", methods=["GET", "POST", "PUT"])
    async def api_llm_profiles(request: Request) -> JSONResponse:
        if request.method == "GET":
            st = load_llm_settings(rt.workspace_dir)
            routing = load_agent_routing(rt.workspace_dir)
            return JSONResponse(
                {
                    "active_profile_id": st.active_profile_id,
                    "profiles": [p.model_dump(mode="json") for p in st.profiles.values()],
                    "routing": routing.model_dump(mode="json"),
                    "agent_roles": list(AGENT_ROLE_IDS),
                }
            )
        body = await request.json()
        st = save_llm_profile(
            rt.workspace_dir,
            profile_id=str(body["profile_id"]),
            provider=str(body.get("provider", "custom_openai")),  # type: ignore[arg-type]
            display_name=str(body.get("display_name", body["profile_id"])),
            base_url=str(body["base_url"]),
            model_id=str(body.get("model_id", "")),
            vision_model_id=str(body.get("vision_model_id", "")),
            api_key=body.get("api_key"),
            set_active=bool(body.get("set_active", True)),
            allow_lan=bool(body.get("allow_lan", False)),
            allow_insecure_http_auth=bool(body.get("allow_insecure_http_auth", False)),
        )
        return JSONResponse({"ok": True, "settings": st.model_dump(mode="json")})

    @mcp.custom_route("/api/llm/routing", methods=["GET", "POST", "PUT"])
    async def api_llm_routing(request: Request) -> JSONResponse:
        if request.method == "GET":
            routing = load_agent_routing(rt.workspace_dir)
            return JSONResponse({"routing": routing.model_dump(mode="json"), "agent_roles": list(AGENT_ROLE_IDS)})
        body = await request.json()
        cfg = AgentRoutingConfig.model_validate(body.get("routing", body))
        saved = save_agent_routing(rt.workspace_dir, cfg)
        return JSONResponse({"ok": True, "routing": saved.model_dump(mode="json")})

    @mcp.custom_route("/api/llm/probe", methods=["POST"])
    async def api_llm_probe(request: Request) -> JSONResponse:
        body = await request.json() if (await request.body()) else {}
        pid = str(body.get("profile_id") or "nvidia_nim").strip()
        override_keys = ("provider", "base_url", "api_key", "model_id", "allow_lan", "allow_insecure_http_auth")
        has_overrides = any(body.get(k) is not None for k in override_keys)
        store = load_llm_settings(rt.workspace_dir)
        existing = store.profiles.get(pid)

        if not has_overrides and existing is not None:
            pr = await probe_and_discover_models(rt.workspace_dir, pid)
            return JSONResponse(
                {
                    "ok": pr.ok,
                    "profile_id": pr.profile_id,
                    "latency_ms": pr.latency_ms,
                    "models": pr.models,
                    "model_details": pr.model_details,
                    "error": redact_secrets(pr.error) if pr.error else None,
                }
            )

        raw_prov = str(body.get("provider") or (existing.provider if existing else "custom_openai")).strip()
        if raw_prov == "ollama":
            raw_prov = "ollama_local"
        if raw_prov not in PROVIDER_DEFAULTS:
            return JSONResponse(
                {
                    "ok": False,
                    "profile_id": pid,
                    "latency_ms": 0,
                    "models": [],
                    "model_details": [],
                    "error": f"Unknown provider '{raw_prov}'",
                },
                status_code=400,
            )

        eff_base_url = str(
            body.get("base_url")
            if body.get("base_url") is not None
            else (existing.base_url if existing else PROVIDER_DEFAULTS[raw_prov]["base_url"])  # type: ignore[index]
        ).strip()
        eff_allow_lan = (
            bool(body["allow_lan"])
            if body.get("allow_lan") is not None
            else (existing.allow_lan if existing else False)
        )
        eff_allow_insecure = (
            bool(body["allow_insecure_http_auth"])
            if body.get("allow_insecure_http_auth") is not None
            else (existing.allow_insecure_http_auth if existing else False)
        )
        unsaved_key = str(body["api_key"]).strip() if body.get("api_key") is not None else ""
        eff_key = unsaved_key or (get_profile_api_key(pid, workspace_dir=rt.workspace_dir) if existing else "")

        def _redact_err(msg: str | None) -> str | None:
            if not msg:
                return msg
            cleaned = redact_secrets(msg)
            if eff_key and eff_key in cleaned:
                cleaned = cleaned.replace(eff_key, "[REDACTED]")
            return cleaned

        is_loopback = _is_loopback_hostname(urlsplit(eff_base_url).hostname or "")
        is_local_prof = raw_prov == "ollama_local" and is_loopback
        try:
            ep = validate_and_pin_url(
                eff_base_url,
                allow_lan=eff_allow_lan or is_loopback,
                has_secret=bool(eff_key and not is_loopback),
                allow_insecure_http_auth=eff_allow_insecure or is_local_prof,
            )
        except SSRFBlockedError as exc:
            return JSONResponse(
                {
                    "ok": False,
                    "profile_id": pid,
                    "latency_ms": 0,
                    "models": [],
                    "model_details": [],
                    "error": _redact_err(str(exc)),
                }
            )

        if not eff_key and not ep.is_loopback and not eff_allow_lan:
            return JSONResponse(
                {
                    "ok": False,
                    "profile_id": pid,
                    "latency_ms": 0,
                    "models": [],
                    "model_details": [],
                    "error": "API key not configured",
                }
            )

        t0 = time.perf_counter()
        if raw_prov == "ollama_local":
            ol = await discover_ollama_models(ep.original_url)
            ms = int((time.perf_counter() - t0) * 1000)
            names = [m["model_id"] for m in ol.get("models", [])]
            return JSONResponse(
                {
                    "ok": bool(ol["ok"]),
                    "profile_id": pid,
                    "latency_ms": ms,
                    "models": names[:80],
                    "model_details": list(ol.get("models", [])),
                    "error": _redact_err(ol.get("error")),
                }
            )

        headers: dict[str, str] = {}
        if raw_prov == "anthropic":
            headers = {"x-api-key": eff_key, "anthropic-version": "2023-06-01"}
        elif eff_key:
            headers = {"Authorization": f"Bearer {eff_key}"}

        try:
            rel_models = resolve_endpoint_relpath(ep.base_path, "models")
            resp = await _pinned_request(ep, "GET", rel_models, headers=headers, timeout_s=15.0)
            ms = int((time.perf_counter() - t0) * 1000)
            if resp.status_code >= 400:
                return JSONResponse(
                    {
                        "ok": False,
                        "profile_id": pid,
                        "latency_ms": ms,
                        "models": [],
                        "model_details": [],
                        "error": _redact_err(f"HTTP {resp.status_code}"),
                    }
                )
            data = resp.json()
            raw_list = data.get("data") or data.get("models") or []
            models = sorted(
                {
                    str(m.get("id") or m.get("name") or "")
                    for m in raw_list
                    if isinstance(m, dict) and (m.get("id") or m.get("name"))
                }
            )
            details = [
                {
                    "name": m,
                    "model_id": m,
                    "supports_vision": _infer_supports_vision(raw_prov, m),
                }
                for m in models[:80]
            ]
            return JSONResponse(
                {
                    "ok": True,
                    "profile_id": pid,
                    "latency_ms": ms,
                    "models": models[:80],
                    "model_details": details,
                    "error": None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                {
                    "ok": False,
                    "profile_id": pid,
                    "latency_ms": int((time.perf_counter() - t0) * 1000),
                    "models": [],
                    "model_details": [],
                    "error": _redact_err(str(exc)),
                }
            )

    @mcp.custom_route("/api/llm/ollama-models", methods=["GET"])
    async def api_llm_ollama_models(request: Request) -> JSONResponse:
        st = load_llm_settings(rt.workspace_dir)
        ol_prof = st.profiles.get("ollama_local")
        base_url = str(request.query_params.get("base_url") or (ol_prof.base_url if ol_prof else "http://127.0.0.1:11434"))
        res = await discover_ollama_models(base_url)
        return JSONResponse(res)

    return mcp


class _TokenGuardASGIMiddleware:
    """Pure ASGI token guard enforcing X-Architect-Token or Bearer token on /api/* (except /api/health & OPTIONS)."""

    def __init__(self, app: Any, *, explicit_token: str | None = None) -> None:
        self.app = app
        self.explicit_token = explicit_token

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            expected = self.explicit_token or os.environ.get("AEC_IPC_TOKEN") or ""
            method = str(scope.get("method", "GET")).upper()
            path = str(scope.get("path", ""))
            if expected and method != "OPTIONS" and path.startswith("/api/") and path != "/api/health":
                hdrs = {k.decode("latin1").lower(): v.decode("latin1") for k, v in scope.get("headers", [])}
                provided = hdrs.get("x-architect-token", "").strip()
                if not provided:
                    auth_h = hdrs.get("authorization", "").strip()
                    if auth_h.lower().startswith("bearer "):
                        provided = auth_h[7:].strip()
                if not hmac.compare_digest(provided, expected):
                    resp = JSONResponse({"detail": "Invalid or missing desktop session token"}, status_code=401)
                    await resp(scope, receive, send)
                    return
        await self.app(scope, receive, send)


def create_http_app(
    mcp: FastMCP,
    *,
    desktop_mode: bool = True,
    auth_token: str | None = None,
) -> Any:
    """Create Starlette/ASGI HTTP app with token guard, DNS-rebinding protection & studio_web UI."""
    app = mcp.http_app(
        host_origin_protection="auto" if desktop_mode else True,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://tauri.localhost",
            "https://tauri.localhost",
            "tauri://localhost",
            "http://127.0.0.1:8765",
            "http://localhost:8765",
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Architect-Token"],
    )
    dist_dir = resolve_web_dist_dir()
    if dist_dir.exists():
        app.router.routes.append(
            Mount("/", app=StaticFiles(directory=str(dist_dir), html=True), name="studio_web")
        )
    effective_token = auth_token or getattr(mcp, "_aec_auth_token", None)
    return _TokenGuardASGIMiddleware(app, explicit_token=effective_token)


def main() -> None:
    """Console entrypoint (`aec-mcp`) launching stdio FastMCP 4.2.6 server."""
    ws = Path(os.environ.get("AEC_STUDIO_WORKSPACE", "./studio_workspace"))
    rt = asyncio.run(create_studio_runtime(ws))
    mcp = build_aec_mcp_server(rt)
    mcp.run(transport="stdio")
