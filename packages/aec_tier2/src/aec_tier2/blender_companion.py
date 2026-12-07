"""Hardened Blender Companion Renderer (--factory-startup --disable-autoexec) with GLB Fallback."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any


def find_blender_executable() -> str | None:
    on_path = shutil.which("blender")
    if on_path:
        return on_path
    prog_files = Path("C:/Program Files/Blender Foundation")
    if prog_files.is_dir():
        for cand in sorted(prog_files.glob("Blender*/blender.exe"), reverse=True):
            if cand.is_file():
                return str(cand)
    return None


def write_blender_render_script(
    glb_path: Path,
    out_png_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
) -> Path:
    """Write a safe headless Blender Python render script."""
    py_script = out_png_path.with_suffix(".render.py")
    py_script.write_text(
        f"""import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath={str(glb_path)!r})
scene = bpy.context.scene
scene.render.resolution_x = {width}
scene.render.resolution_y = {height}
scene.render.filepath = {str(out_png_path)!r}
bpy.ops.render.render(write_still=True)
""",
        encoding="utf-8",
    )
    return py_script


def render_glb_via_blender_or_fallback(
    glb_path: Path,
    out_png_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
) -> dict[str, Any]:
    """Invoke Blender with --factory-startup --disable-autoexec, or record WebGPU GLB fallback."""
    out_png_path.parent.mkdir(parents=True, exist_ok=True)
    py_script = write_blender_render_script(glb_path, out_png_path, width=width, height=height)
    blender = find_blender_executable()
    if blender is None:
        return {
            "ok": True,
            "backend": "threejs_webgpu_fallback",
            "glb_path": str(glb_path),
            "script_path": str(py_script),
            "note": "Blender not installed on PATH; use studio_web Three.js WebGPU renderer.",
        }

    proc = subprocess.run(
        [
            blender,
            "--background",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "--python",
            str(py_script),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    rendered_ok = proc.returncode == 0 and out_png_path.exists()
    return {
        "ok": rendered_ok,
        "backend": "blender_isolated",
        "exit_code": proc.returncode,
        "out_png": str(out_png_path),
        "script_path": str(py_script),
        "stderr": (proc.stderr or "")[:400] if not rendered_ok else "",
    }
