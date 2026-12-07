"""External Tool Connector Registry & Runner (Blender, FreeCAD, LibreCAD, EnergyPlus, CalculiX, Radiance, CONTAM)."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

from aec_core.ir.schema import RealizedBIM, SiteSpec
from pydantic import BaseModel, Field

from aec_tier2.blender_companion import find_blender_executable, render_glb_via_blender_or_fallback
from aec_tier2.tier2_runner import Tier2JobJournal

ConnectorCategory = Literal["render", "cad_bim", "physics"]


class ConnectorSpec(BaseModel):
    id: str
    name: str
    category: ConnectorCategory
    executables: list[str] = Field(default_factory=list)
    builtin_fallback: str
    capabilities: list[str] = Field(default_factory=list)


class ConnectorStatus(BaseModel):
    id: str
    name: str
    category: ConnectorCategory
    available: bool
    executable: str | None = None
    builtin_fallback: str
    capabilities: list[str] = Field(default_factory=list)


CONNECTOR_SPECS: dict[str, ConnectorSpec] = {
    "blender": ConnectorSpec(
        id="blender",
        name="Blender",
        category="render",
        executables=["blender"],
        builtin_fallback="rich_bim_glb + Three.js WebGPU",
        capabilities=["pbr_glb_render", "cycles_eevee_turntable", "headless_factory_startup"],
    ),
    "freecad": ConnectorSpec(
        id="freecad",
        name="FreeCAD",
        category="cad_bim",
        executables=["freecadcmd", "FreeCADCmd", "freecad"],
        builtin_fallback="build123d B-Rep STEP + ifcopenshell OCCT",
        capabilities=["step_brep_export", "ifc_inspection", "headless_macro"],
    ),
    "librecad": ConnectorSpec(
        id="librecad",
        name="LibreCAD",
        category="cad_bim",
        executables=["librecad"],
        builtin_fallback="ezdxf R2018 21+ layer DXF + sections_svg",
        capabilities=["dxf_2d_drafting", "dxf2pdf_dxf2svg"],
    ),
    "energyplus": ConnectorSpec(
        id="energyplus",
        name="EnergyPlus",
        category="physics",
        executables=["energyplus"],
        builtin_fallback="solar_thermal_5r1c (pvlib + ISO 13790)",
        capabilities=["idf_24_2_deck", "hourly_thermal_loads"],
    ),
    "calculix": ConnectorSpec(
        id="calculix",
        name="CalculiX",
        category="physics",
        executables=["ccx"],
        builtin_fallback="structural_tier1 (Pynite FEA)",
        capabilities=["inp_shell_beam_fea", "static_deflection"],
    ),
    "radiance": ConnectorSpec(
        id="radiance",
        name="Radiance",
        category="physics",
        executables=["rtrace", "oconv"],
        builtin_fallback="vastu_daylight_verifier",
        capabilities=["rad_scene_deck", "oconv_rtrace_illuminance"],
    ),
    "contam": ConnectorSpec(
        id="contam",
        name="CONTAM",
        category="physics",
        executables=["contamx3"],
        builtin_fallback="airflow_orifice",
        capabilities=["prj_multizone_network", "ach_cross_vent"],
    ),
}


def _find_connector_executable(connector_id: str) -> str | None:
    if connector_id == "blender":
        return find_blender_executable()
    spec = CONNECTOR_SPECS.get(connector_id)
    if spec is None:
        return None
    if connector_id == "radiance":
        rtrace_bin = shutil.which("rtrace")
        oconv_bin = shutil.which("oconv")
        return rtrace_bin if (rtrace_bin and oconv_bin) else None
    for exe in spec.executables:
        found = shutil.which(exe)
        if found:
            return found
    if connector_id == "freecad":
        for pat in ("C:/Program Files/FreeCAD*/bin/FreeCADCmd.exe", "C:/Program Files/FreeCAD*/bin/freecadcmd.exe"):
            for cand in sorted(Path("C:/Program Files").glob(pat.removeprefix("C:/Program Files/")), reverse=True):
                if cand.is_file():
                    return str(cand)
    elif connector_id == "librecad":
        for cand in (
            Path("C:/Program Files (x86)/LibreCAD/LibreCAD.exe"),
            Path("C:/Program Files/LibreCAD/LibreCAD.exe"),
        ):
            if cand.is_file():
                return str(cand)
    return None


def discover_connectors() -> list[ConnectorStatus]:
    """Probe real external CAD/BIM/render/physics executables and pair with built-in fallbacks."""
    statuses: list[ConnectorStatus] = []
    for cid, spec in CONNECTOR_SPECS.items():
        exe = _find_connector_executable(cid)
        statuses.append(
            ConnectorStatus(
                id=spec.id,
                name=spec.name,
                category=spec.category,
                available=bool(exe),
                executable=exe,
                builtin_fallback=spec.builtin_fallback,
                capabilities=list(spec.capabilities),
            )
        )
    return statuses


def run_external_connector(
    connector_id: str,
    bim: RealizedBIM,
    site: SiteSpec | None = None,
    out_dir: Path | None = None,
    **params: Any,
) -> dict[str, Any]:
    """Execute a native CAD/render/physics connector or produce genuine built-in engine artifacts & decks."""
    cid = str(connector_id).strip().lower()
    if cid not in CONNECTOR_SPECS:
        raise ValueError(f"Unknown connector_id '{connector_id}'. Valid connectors: {sorted(CONNECTOR_SPECS)}")

    work_dir = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix=f"aec_conn_{cid}_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []

    if cid == "blender":
        from aec_core.geometry.rich_bim_glb import build_rich_architectural_glb

        glb_path = work_dir / "model.glb"
        glb_bytes = build_rich_architectural_glb(bim, site=site)
        glb_path.write_bytes(glb_bytes)
        width = int(params.get("width", 1280))
        height = int(params.get("height", 720))
        png_path = work_dir / "render.png"
        res = render_glb_via_blender_or_fallback(glb_path, png_path, width=width, height=height)
        native_ok = res.get("backend") == "blender_isolated" and bool(res.get("ok"))
        if res.get("backend") == "blender_isolated" and not native_ok:
            warnings.append(f"Blender native render exited with code {res.get('exit_code')}; returning GLB fallback.")
        elif res.get("backend") != "blender_isolated":
            warnings.append("Blender binary not found; built-in rich_bim_glb + Three.js WebGPU fallback generated.")
        return {
            "ok": True,
            "connector_id": cid,
            "mode": "native_executed" if native_ok else "builtin_engine_fallback",
            "artifact_path": str(png_path if native_ok else glb_path),
            "deck_path": res.get("script_path"),
            "output_metrics": {
                "glb_bytes": len(glb_bytes),
                "spaces": len(bim.spaces),
                "walls": len(bim.walls),
                "furniture": len(bim.furniture),
                "backend": res.get("backend"),
            },
            "summary": (
                f"Rendered PBR scene via headless Blender ({width}x{height})."
                if native_ok
                else f"Generated rich PBR GLB ({len(glb_bytes):,} bytes) + headless Blender render script."
            ),
            "warnings": warnings,
        }

    if cid == "freecad":
        from aec_geometry_worker.cad_ifc_engine import (
            build_ifc4x3_from_bim,
            export_brep_step_via_build123d,
        )

        step_path = export_brep_step_via_build123d(bim, work_dir / "model.step")
        ifc_path = build_ifc4x3_from_bim(bim, work_dir / "model.ifc")
        summary_json = work_dir / "freecad_summary.json"
        macro_path = work_dir / "freecad_inspect.py"
        macro_path.write_text(
            f"""import json
import Part
shape = Part.read({str(step_path)!r})
solids = getattr(shape, "Solids", [])
summary = {{"solids": len(solids), "volume_mm3": float(getattr(shape, "Volume", 0.0))}}
with open({str(summary_json)!r}, "w", encoding="utf-8") as fh:
    json.dump(summary, fh)
""",
            encoding="utf-8",
        )
        exe = _find_connector_executable("freecad")
        native_ok = False
        fc_metrics: dict[str, Any] = {}
        if exe:
            proc = subprocess.run(
                [exe, str(macro_path)],
                cwd=work_dir,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if proc.returncode == 0 and summary_json.exists():
                native_ok = True
                fc_metrics = json.loads(summary_json.read_text(encoding="utf-8"))
            else:
                warnings.append(f"FreeCADCmd exited with code {proc.returncode}; using build123d/OCCT artifacts.")
        else:
            warnings.append("FreeCAD binary not found; using built-in build123d STEP + IfcOpenShell OCCT artifacts.")
        return {
            "ok": True,
            "connector_id": cid,
            "mode": "native_executed" if native_ok else "builtin_engine_fallback",
            "artifact_path": str(step_path),
            "deck_path": str(macro_path),
            "output_metrics": {
                "step_bytes": step_path.stat().st_size,
                "ifc_bytes": ifc_path.stat().st_size,
                "ifc_path": str(ifc_path),
                "walls": len(bim.walls),
                "columns": len(bim.columns),
                "cores": len(bim.cores),
                **fc_metrics,
            },
            "summary": (
                f"Executed FreeCAD headless B-Rep inspection on {step_path.name}."
                if native_ok
                else f"Generated OCCT B-Rep STEP ({step_path.stat().st_size:,} B) + IFC4X3 ({ifc_path.stat().st_size:,} B) via build123d/IfcOpenShell."
            ),
            "warnings": warnings,
        }

    if cid == "librecad":
        from aec_geometry_worker.drawings_and_docs import export_iso19650_dxf
        from aec_geometry_worker.sections_svg import export_elevation_and_section_svg

        dxf_path = export_iso19650_dxf(bim, work_dir / "plan.dxf")
        req_view = str(params.get("view", "section")).lower()
        if req_view in {"section_aa", "section"}:
            svg_view = "section"
            svg_mode = "section"
        elif req_view in {"front", "right", "rear", "left"}:
            svg_view = req_view
            svg_mode = "elevation"
        else:
            svg_view = "front"
            svg_mode = "elevation"
        svg_str = export_elevation_and_section_svg(site, bim, mode=svg_mode, view=svg_view)  # type: ignore[arg-type]
        svg_path = work_dir / f"{svg_view}.svg"
        svg_path.write_text(svg_str, encoding="utf-8")

        exe = _find_connector_executable("librecad")
        native_ok = False
        pdf_path = work_dir / "plan.pdf"
        if exe:
            proc = subprocess.run(
                [exe, "dxf2pdf", "-o", str(pdf_path), str(dxf_path)],
                cwd=work_dir,
                capture_output=True,
                text=True,
                check=False,
                timeout=90,
            )
            if proc.returncode == 0 and pdf_path.exists():
                native_ok = True
            else:
                warnings.append(f"LibreCAD CLI exited with code {proc.returncode}; using ezdxf + sections_svg artifacts.")
        else:
            warnings.append("LibreCAD binary not found; using built-in ezdxf R2018 DXF + sections_svg fallback.")

        return {
            "ok": True,
            "connector_id": cid,
            "mode": "native_executed" if native_ok else "builtin_engine_fallback",
            "artifact_path": str(pdf_path if native_ok else svg_path),
            "deck_path": str(dxf_path),
            "output_metrics": {
                "dxf_bytes": dxf_path.stat().st_size,
                "svg_bytes": svg_path.stat().st_size,
                "walls": len(bim.walls),
                "openings": len(bim.openings),
            },
            "summary": (
                f"Converted ISO19650 DXF to PDF via LibreCAD CLI ({pdf_path.name})."
                if native_ok
                else f"Generated ISO19650 21+ layer DXF ({dxf_path.stat().st_size:,} B) + section SVG via ezdxf."
            ),
            "warnings": warnings,
        }

    # Physics connectors: energyplus, calculix, radiance, contam
    journal = Tier2JobJournal(work_dir / "journal")
    rec = journal.submit_and_run(bim, cid, site=site)  # type: ignore[arg-type]

    if cid == "energyplus":
        from aec_verifiers.solar_thermal_5r1c import verify_solar_thermal_5r1c

        t1_rep = verify_solar_thermal_5r1c(bim, site=site)
    elif cid == "calculix":
        from aec_verifiers.structural_tier1 import verify_structural_tier1

        t1_rep = verify_structural_tier1(bim)
    elif cid == "radiance":
        from aec_verifiers.vastu_daylight_verifier import verify_vastu_and_daylight

        t1_rep = verify_vastu_and_daylight(bim, site=site)
    else:
        from aec_verifiers.airflow_orifice import verify_airflow_and_acoustics

        t1_rep = verify_airflow_and_acoustics(bim)

    native_ok = rec.status == "completed"
    if rec.status == "failed":
        warnings.append(f"Native {cid} solver failed (exit_code={rec.output_metrics.get('exit_code')}); Tier-1 fallback metrics included.")
    elif not native_ok:
        warnings.append(
            f"Native {cid} binary unavailable; generated real simulation deck and evaluated Tier-1 fallback ({t1_rep.verifier_name})."
        )

    deck_path = rec.output_metrics.get("deck_path")
    artifact_path = rec.output_metrics.get("octree_path") or deck_path
    merged_metrics = {
        **rec.output_metrics,
        "tier1_verifier": t1_rep.verifier_name,
        "tier1_passed": t1_rep.passed,
        **t1_rep.metrics,
    }
    return {
        "ok": bool(native_ok or rec.status == "deck_generated_native_unavailable"),
        "connector_id": cid,
        "mode": "native_executed" if native_ok else "builtin_engine_fallback",
        "artifact_path": artifact_path,
        "deck_path": deck_path,
        "output_metrics": merged_metrics,
        "summary": (
            f"Executed native {CONNECTOR_SPECS[cid].name} solver (job {rec.job_id})."
            if native_ok
            else f"Generated {CONNECTOR_SPECS[cid].name} deck ({Path(str(deck_path)).name}) + Tier-1 {t1_rep.verifier_name} fallback."
        ),
        "warnings": warnings,
    }


__all__ = [
    "CONNECTOR_SPECS",
    "ConnectorCategory",
    "ConnectorSpec",
    "ConnectorStatus",
    "discover_connectors",
    "run_external_connector",
]
