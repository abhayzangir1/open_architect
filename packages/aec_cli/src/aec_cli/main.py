"""Agentic AEC Studio CLI (`aec`): info, serve, verify, export, ingest, repair, tier2, benchmark & worker IPC."""
from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from typing import Annotated

import typer
import uvicorn

app = typer.Typer(name="aec", help="Agentic AEC Studio CLI")


@app.callback(invoke_without_command=True)
def main_callback(
    ctx: typer.Context,
    ifc_worker: Annotated[bool, typer.Option("--ifc-worker", help="Run isolated OpenBIM/IFC worker stdio loop")] = False,
    occt_worker: Annotated[bool, typer.Option("--occt-worker", help="Run isolated OCCT/B-Rep geometry worker stdio loop")] = False,
) -> None:
    """Dispatch frozen sidecar worker loops or delegate to CLI subcommands."""
    if ifc_worker or occt_worker:
        from aec_geometry_worker.worker_ipc import worker_stdio_loop

        worker_stdio_loop()
        raise typer.Exit(0)
    if ctx.invoked_subcommand is None:
        typer.echo(ctx.get_help())
        raise typer.Exit(0)


@app.command()
def info(
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
) -> None:
    """Inspect active workspace state and head revision."""
    from aec_mcp.server import create_studio_runtime

    async def _run() -> None:
        rt = await create_studio_runtime(workspace)
        try:
            bstate = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            typer.echo(
                json.dumps(
                    {
                        "workspace": str(workspace),
                        "project_id": rt.project_id,
                        "branch": rt.branch_id,
                        "rev_sha256": bstate.head_rev_sha256,
                    },
                    indent=2,
                )
            )
        finally:
            rt.geom_worker.close()
            rt.db.close()

    asyncio.run(_run())


@app.command()
def serve(
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
    transport: Annotated[str, typer.Option(help="stdio | streamable-http")] = "stdio",
    port: Annotated[int, typer.Option(help="HTTP port if streamable-http (0 = ephemeral auto-port)")] = 8765,
    host: Annotated[str, typer.Option(help="Bind host")] = "127.0.0.1",
) -> None:
    """Start the FastMCP 4.2.6 server (stdio default or token-guarded localhost HTTP with AEC_READY handshake)."""
    from aec_mcp.server import build_aec_mcp_server, create_http_app, create_studio_runtime

    rt = asyncio.run(create_studio_runtime(workspace))
    mcp = build_aec_mcp_server(rt)
    if transport == "stdio":
        try:
            mcp.run(transport="stdio")
        finally:
            rt.geom_worker.close()
            rt.db.close()
        return

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(128)
    actual_port = int(sock.getsockname()[1])
    token_req = bool(getattr(mcp, "_aec_auth_token", None) or os.environ.get("AEC_IPC_TOKEN"))

    class DesktopUvicornServer(uvicorn.Server):
        async def startup(self, sockets: list[socket.socket] | None = None) -> None:
            await super().startup(sockets=sockets)
            if sys.stdout is not None:
                banner = json.dumps({"port": actual_port, "pid": os.getpid(), "token_required": token_req})
                sys.stdout.write(f"AEC_READY:{banner}\n")
                sys.stdout.flush()

    app_asgi = create_http_app(mcp, desktop_mode=True)
    config = uvicorn.Config(app_asgi, host=host, port=actual_port, log_level="warning", access_log=False)
    server = DesktopUvicornServer(config)
    rt.server_controller = server
    try:
        server.run(sockets=[sock])
    finally:
        try:
            sock.close()
        except OSError:
            pass
        rt.geom_worker.close()
        rt.db.close()


@app.command()
def verify(
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
    branch: Annotated[str, typer.Option(help="Branch ID")] = "main",
    strict: Annotated[bool, typer.Option(help="Exit non-zero if any blocking issue is found")] = False,
) -> None:
    """Run all Tier-1 & Tier-1.5 engineering verifiers on the active workspace BIM."""
    from aec_mcp.server import _collect_verifiers_list, _load_head_bim, create_studio_runtime

    async def _run() -> tuple[list[dict], int]:
        rt = await create_studio_runtime(workspace)
        try:
            _, bim = await _load_head_bim(rt, branch)
            reports = _collect_verifiers_list(bim, rt.site)
            total_blocking = sum(int(r.get("blocking_count", 0)) for r in reports)
            return reports, total_blocking
        finally:
            rt.geom_worker.close()
            rt.db.close()

    reports, total_blocking = asyncio.run(_run())
    typer.echo(
        json.dumps(
            {
                "passed": total_blocking == 0,
                "total_blocking": total_blocking,
                "reports": reports,
            },
            indent=2,
        )
    )
    if strict and total_blocking > 0:
        raise typer.Exit(1)


@app.command()
def export(
    out: Annotated[Path, typer.Option(help="Output file path")],
    format: Annotated[str, typer.Option("--format", "-f", help="ifc|glb|step|dxf|pdf|xlsx|csv|elevations_svg|bcf")] = "pdf",
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
    branch: Annotated[str, typer.Option(help="Branch ID")] = "main",
) -> None:
    """Export active workspace BIM to construction-ready IFC, GLB, STEP, DXF, GFC PDF, XLSX, CSV, SVG, or BCF."""
    from aec_core.geometry.rich_bim_glb import build_rich_architectural_glb
    from aec_core.interop.bcf_zip import BcfTopic, write_bcfzip
    from aec_geometry_worker.boq_export import export_bim_to_csv_bytes, export_bim_to_xlsx_bytes
    from aec_geometry_worker.cad_ifc_engine import (
        build_ifc4x3_from_bim,
        export_brep_step_via_build123d,
    )
    from aec_geometry_worker.drawings_and_docs import (
        export_bim_to_dxf_bytes,
        export_bim_to_pdf_bytes,
    )
    from aec_geometry_worker.sections_svg import export_elevation_and_section_svg
    from aec_mcp.server import _collect_verifiers_list, _load_head_bim, create_studio_runtime

    fmt = format.strip().lower()

    async def _run() -> dict[str, str | int | bool]:
        rt = await create_studio_runtime(workspace)
        try:
            _, bim = await _load_head_bim(rt, branch)
            out.parent.mkdir(parents=True, exist_ok=True)
            if fmt == "glb":
                data = build_rich_architectural_glb(bim, site=rt.site)
                out.write_bytes(data)
            elif fmt == "xlsx":
                data = export_bim_to_xlsx_bytes(rt.site, bim)
                out.write_bytes(data)
            elif fmt == "csv":
                data = export_bim_to_csv_bytes(rt.site, bim)
                out.write_bytes(data)
            elif fmt == "dxf":
                data = export_bim_to_dxf_bytes(rt.site, bim, project_id=rt.project_id)
                out.write_bytes(data)
            elif fmt == "pdf":
                reports = _collect_verifiers_list(bim, rt.site)[:8]
                data = export_bim_to_pdf_bytes(
                    rt.site,
                    bim,
                    project_name=rt.project_id,
                    verifier_reports=reports,
                )
                out.write_bytes(data)
            elif fmt == "elevations_svg":
                svg = export_elevation_and_section_svg(rt.site, bim, mode="elevation", view="front")
                out.write_text(svg, encoding="utf-8")
            elif fmt == "bcf":
                topics = [BcfTopic(title="Project Review", description=f"{len(bim.spaces)} spaces exported.")]
                out.write_bytes(write_bcfzip(topics))
            elif fmt == "ifc":
                build_ifc4x3_from_bim(bim, out, project_id=rt.project_id)
            elif fmt == "step":
                export_brep_step_via_build123d(bim, out)
            else:
                raise typer.BadParameter(f"Unsupported export format: {fmt}")
            return {"ok": True, "format": fmt, "path": str(out.resolve()), "bytes": out.stat().st_size}
        finally:
            rt.geom_worker.close()
            rt.db.close()

    res = asyncio.run(_run())
    typer.echo(json.dumps(res, indent=2))


@app.command()
def ingest(
    file: Annotated[Path, typer.Option(help="Input architectural file (PNG/JPG/PDF/DXF/IFC/GLB/OBJ/STL)")],
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
    reference_width_m: Annotated[float | None, typer.Option(help="Optional calibrated width in meters")] = None,
) -> None:
    """Ingest a sketch, PDF, DXF, IFC, or 3D mesh into the workspace BIM via CommandBus."""
    from aec_ingest import ingest_architectural_file
    from aec_mcp.server import _load_head_bim, create_studio_runtime

    async def _run() -> dict[str, object]:
        rt = await create_studio_runtime(workspace)
        try:
            raw_bytes = file.read_bytes()
            out = await ingest_architectural_file(
                filename=file.name,
                raw_bytes=raw_bytes,
                workspace_dir=rt.workspace_dir,
                reference_width_m=reference_width_m,
            )
            rt.site = out.site
            await rt.db.save_site(rt.project_id, rt.site)
            rev, _ = await _load_head_bim(rt)
            res = await rt.bus.execute(
                branch_id=rt.branch_id,
                expected_rev_sha256=rev,
                tool_name="cli_ingest",
                args={"filename": file.name, "source_kind": out.source_kind},
                mutator=lambda _old: out.bim,
                actor_type="human",
                allow_regression=True,
            )
            return {
                "ok": res.ok,
                "source_kind": out.source_kind,
                "scale_calibrated": out.scale_calibrated,
                "space_count": len(res.bim.spaces),
                "wall_count": len(res.bim.walls),
                "rev_sha256": res.rev_sha256,
                "summary": out.summary,
            }
        finally:
            rt.geom_worker.close()
            rt.db.close()

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


@app.command()
def repair(
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
    branch: Annotated[str, typer.Option(help="Branch ID")] = "main",
) -> None:
    """Run closed-loop deterministic architectural/ergonomic/structural repairs via CommandBus."""
    from aec_agents.orchestrator import _evaluate_all_critics, _run_deterministic_repairs
    from aec_mcp.server import _load_head_bim, create_studio_runtime

    async def _run() -> dict[str, object]:
        rt = await create_studio_runtime(workspace)
        try:
            rev, _ = await _load_head_bim(rt, branch)
            res = await rt.bus.execute(
                branch_id=branch,
                expected_rev_sha256=rev,
                tool_name="cli_repair",
                args={"branch": branch},
                mutator=lambda b: _run_deterministic_repairs(b, rt.site),
                actor_type="human",
                allow_regression=True,
            )
            passed, blockers = _evaluate_all_critics(res.bim, rt.site)
            return {
                "ok": res.ok,
                "rev_sha256": res.rev_sha256,
                "verifiers_passed": passed,
                "remaining_blockers": blockers,
            }
        finally:
            rt.geom_worker.close()
            rt.db.close()

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


@app.command()
def tier2(
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
    engine: Annotated[str, typer.Option(help="energyplus|calculix|radiance|contam|all")] = "all",
    branch: Annotated[str, typer.Option(help="Branch ID")] = "main",
) -> None:
    """Generate Tier-2 physics simulation decks (EnergyPlus/CalculiX/Radiance/CONTAM) & run if installed."""
    from aec_mcp.server import _load_head_bim, create_studio_runtime
    from aec_tier2 import Tier2JobJournal

    async def _run() -> dict[str, object]:
        rt = await create_studio_runtime(workspace)
        try:
            _, bim = await _load_head_bim(rt, branch)
            journal = Tier2JobJournal(rt.workspace_dir / "tier2_jobs")
            targets = ["energyplus", "calculix", "radiance", "contam"] if engine == "all" else [engine]
            jobs = []
            for eng in targets:
                rec = journal.submit_and_run(bim, eng, site=rt.site)  # type: ignore[arg-type]
                jobs.append(
                    {
                        "job_id": rec.job_id,
                        "engine": rec.engine,
                        "status": rec.status,
                        "work_dir": rec.work_dir,
                        "metrics": rec.output_metrics,
                    }
                )
            return {"ok": True, "jobs": jobs}
        finally:
            rt.geom_worker.close()
            rt.db.close()

    typer.echo(json.dumps(asyncio.run(_run()), indent=2))


connectors_app = typer.Typer(name="connectors", help="Discover and run external CAD/BIM/render/physics connectors")
app.add_typer(connectors_app, name="connectors")


@connectors_app.command("list")
def connectors_list() -> None:
    """List external CAD/BIM/render/physics connectors and built-in fallbacks."""
    from aec_tier2.connectors import discover_connectors

    statuses = discover_connectors()
    typer.echo(
        json.dumps(
            {"ok": True, "connectors": [s.model_dump(mode="json") for s in statuses]},
            indent=2,
        )
    )


@connectors_app.command("run")
def connectors_run(
    connector_id: Annotated[str, typer.Argument(help="Connector ID: blender|freecad|librecad|energyplus|calculix|radiance|contam")],
    workspace: Annotated[Path, typer.Option(help="Studio workspace dir")] = Path("./studio_workspace"),
    branch: Annotated[str, typer.Option(help="Branch ID")] = "main",
    out_dir: Annotated[Path | None, typer.Option(help="Optional output directory")] = None,
    params_json: Annotated[str | None, typer.Option("--params", help="Optional JSON object of connector parameters")] = None,
) -> None:
    """Run an external CAD/render/physics connector (or built-in fallback) against workspace BIM."""
    from aec_mcp.server import _load_head_bim, create_studio_runtime
    from aec_tier2.connectors import run_external_connector

    parsed_params: dict[str, object] = {}
    if params_json:
        loaded = json.loads(params_json)
        if not isinstance(loaded, dict):
            raise typer.BadParameter("--params must be a JSON object")
        parsed_params = loaded

    async def _run() -> dict[str, object]:
        rt = await create_studio_runtime(workspace)
        try:
            _, bim = await _load_head_bim(rt, branch)
            cid = connector_id.strip().lower()
            target_dir = out_dir if out_dir is not None else (rt.workspace_dir / "connectors" / rt.project_id / branch / cid)
            return run_external_connector(cid, bim, site=rt.site, out_dir=target_dir, **parsed_params)
        finally:
            rt.geom_worker.close()
            rt.db.close()

    try:
        res = asyncio.run(_run())
    except (ValueError, KeyError) as exc:
        typer.echo(json.dumps({"ok": False, "error": str(exc)}, indent=2), err=True)
        raise typer.Exit(1) from exc

    typer.echo(json.dumps(res, indent=2))
    if not res.get("ok"):
        raise typer.Exit(1)


@app.command()
def benchmark() -> None:
    """Run the 260-scenario enterprise AEC benchmark & anti-reward-hacking suite."""
    from aec_rlvr import run_benchmark_260

    summary = run_benchmark_260()
    typer.echo(
        json.dumps(
            {
                "total_scenarios": summary.total_scenarios,
                "passed_scenarios": summary.passed_scenarios,
                "anti_hack_blocked": summary.anti_hack_blocked,
                "elapsed_ms": round(summary.elapsed_ms, 2),
                "domain_scores": summary.domain_scores,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    app()
