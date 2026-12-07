"""
Full one-command production desktop bundle builder:
  1. scripts/build_sidecar.py (PyInstaller --onedir + CGAL strip + native binary & license audits)
  2. apps/studio_web npm run build
  3. Tauri production build with apps/desktop_tauri/tauri.bundle.conf.json
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "apps" / "studio_web"
TAURI_DIR = ROOT / "apps" / "desktop_tauri"


def _run(cmd: list[str], cwd: Path) -> None:
    print(f"> {' '.join(cmd)} (cwd={cwd})")
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def _resolve_tauri_cmd() -> list[str]:
    local_bin = WEB_DIR / "node_modules" / ".bin" / ("tauri.cmd" if os.name == "nt" else "tauri")
    if local_bin.exists():
        return [str(local_bin)]
    cargo_bin = shutil.which("cargo")
    if cargo_bin:
        return [cargo_bin, "tauri"]
    raise RuntimeError("Neither apps/studio_web/node_modules/.bin/tauri nor cargo-tauri was found.")


def main() -> int:
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    _run([npm_cmd, "run", "build"], WEB_DIR)
    _run([sys.executable, str(ROOT / "scripts" / "build_sidecar.py")], ROOT)
    tauri_cmd = _resolve_tauri_cmd()
    _run(
        [*tauri_cmd, "build", "--config", str(TAURI_DIR / "tauri.bundle.conf.json")],
        TAURI_DIR,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
