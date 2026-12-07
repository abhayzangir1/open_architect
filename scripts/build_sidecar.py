"""
Build frozen PyInstaller --onedir sidecar into apps/desktop_tauri/resources/aec_sidecar.

Supports both normal `serve` CLI and frozen `--ifc-worker` / `--occt-worker` flags,
and runs CGAL stripping, native binary audit, bundle exclusion verification, and license gating.
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
PACKAGES_DIR = ROOT / "packages"
PACKS_DIR = ROOT / "packs"
WEB_DIST_DIR = ROOT / "apps" / "studio_web" / "dist"
TAURI_DIR = ROOT / "apps" / "desktop_tauri"
OUT_ROOT = TAURI_DIR / "resources"
WORK_DIR = TAURI_DIR / "build" / "pyinstaller_work"
SPEC_DIR = TAURI_DIR / "build"
ENTRY_PY = WORK_DIR / "aec_sidecar_entry.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_native_binaries import audit_directory
from check_licenses import audit_python_licenses
from strip_ifcopenshell_cgal import strip_cgal_from_site_packages

LAUNCHER_SOURCE = """\
\"\"\"Frozen desktop sidecar launcher for Agentic AEC Studio.\"\"\"
from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
import sys


def _ensure_home_env() -> None:
    fallback = os.environ.get("AEC_STUDIO_WORKSPACE") or os.environ.get("TEMP") or str(Path.cwd())
    os.environ.setdefault("XDG_CONFIG_HOME", fallback)
    if not os.environ.get("HOME") and not os.environ.get("USERPROFILE"):
        os.environ["USERPROFILE"] = fallback
        os.environ["HOME"] = fallback


def main() -> None:
    multiprocessing.freeze_support()
    _ensure_home_env()
    from aec_cli.main import app

    app()


if __name__ == "__main__":
    main()
"""

COLLECT_ALL_PACKAGES = (
    "ortools",
    "ifcopenshell",
    "certifi",
    "tzdata",
    "pypdfium2",
    "pypdfium2_raw",
    "pydantic_monty",
    "typst",
    "resvg_py",
    "pvlib",
    "pythermalcomfort",
    "pyroomacoustics",
    "pyproj",
    "matplotlib",
    "OCP",
    "lib3mf",
    "bd_materials",
    "threejs_materials",
    "fastmcp",
    "mcp",
    "cyclopts",
    "rich",
    "jaraco",
)

COLLECT_BINARIES_PACKAGES = (
    "manifold3d",
    "apsw",
    "zstandard",
    "rtree",
    "imagecodecs",
    "mapbox_earcut",
    "numba",
    "llvmlite",
    "contourpy",
    "kiwisolver",
    "psutil",
    "watchfiles",
    "websockets",
    "h5py",
)

COLLECT_SUBMODULES_PACKAGES = (
    "shapely",
    "ezdxf",
    "reportlab",
    "pypdf",
    "keyring",
    "build123d",
    "IPython",
    "Pynite",
    "rustworkx",
    "aec_core",
    "aec_verifiers",
    "aec_geometry_worker",
    "aec_harness",
    "aec_mcp",
    "aec_cli",
    "aec_tier2",
    "aec_rlvr",
    "aec_agents",
    "aec_ingest",
    "uvicorn",
    "starlette",
    "pydantic",
    "pydantic_settings",
    "typer",
    "httpx",
    "httpx2",
    "httpcore2",
    "fastmcp_slim",
    "ocpsvg",
    "ocp_gordon",
    "trianglesolver",
    "anytree",
    "fontTools",
    "sklearn",
    "pandas",
    "sympy",
    "webcolors",
    "PIL",
    "yaml",
    "cryptography",
    "defusedxml",
    "lxml",
    "trimesh",
    "scipy",
    "numpy",
    "laspy",
    "pygltflib",
    "svgwrite",
    "svgpathtools",
    "svgelements",
    "truststore",
    "win32ctypes",
    "secretstorage",
    "jeepney",
    "anyio",
    "sse_starlette",
    "multipart",
    "python_multipart",
    "pydocket",
    "key_value",
    "uncalled_for",
)

HIDDEN_IMPORTS = (
    "uvicorn.logging",
    "uvicorn.loops.auto",
    "uvicorn.protocols.http.auto",
    "uvicorn.lifespan.on",
    "multipart",
    "python_multipart",
    "apsw",
    "aec_tier2.connectors",
    "aec_tier2.blender_companion",
    "ifctester",
    "ifctester.ids",
    "ifctester.facet",
    "ifctester.reporter",
)

EXCLUDED_MODULES = (
    "tkinter",
    "pytest",
    "jupyter",
    "PyInstaller",
    "pyinstaller_hooks_contrib",
    "playwright",
    "PIL._avif",
    "PIL.ImageTk",
)


def main() -> int:
    if importlib.util.find_spec("PyInstaller") is None:
        print(
            "ERROR: PyInstaller is not installed in the active Python environment. "
            'Run: pip install -e ".[build]" or pip install "pyinstaller>=6.10"',
            file=sys.stderr,
        )
        return 1

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    SPEC_DIR.mkdir(parents=True, exist_ok=True)

    target_dir = OUT_ROOT / "aec_sidecar"
    if target_dir.exists():
        shutil.rmtree(target_dir)

    ENTRY_PY.write_text(LAUNCHER_SOURCE, encoding="utf-8")

    data_sep = ";" if os.name == "nt" else ":"
    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "aec_sidecar",
        "--distpath",
        str(OUT_ROOT),
        "--workpath",
        str(WORK_DIR),
        "--specpath",
        str(SPEC_DIR),
    ]

    for pkg_dir in sorted(PACKAGES_DIR.iterdir()):
        src_dir = pkg_dir / "src"
        if src_dir.is_dir():
            cmd.extend(["--paths", str(src_dir)])

    cmd.append(f"--add-data={PACKS_DIR}{data_sep}packs")
    if WEB_DIST_DIR.is_dir():
        cmd.append(f"--add-data={WEB_DIST_DIR}{data_sep}studio_web/dist")
    ifctester_spec = importlib.util.find_spec("ifctester")
    if ifctester_spec is not None and ifctester_spec.origin:
        ifctester_dir = Path(ifctester_spec.origin).parent
        ids_xsd = ifctester_dir / "ids.xsd"
        if ids_xsd.is_file():
            cmd.append(f"--add-data={ids_xsd}{data_sep}ifctester")
        templates_dir = ifctester_dir / "templates"
        if templates_dir.is_dir():
            cmd.append(f"--add-data={templates_dir}{data_sep}ifctester/templates")

    for pkg in COLLECT_ALL_PACKAGES:
        if importlib.util.find_spec(pkg) is not None:
            cmd.extend(["--collect-all", pkg])

    for pkg in COLLECT_BINARIES_PACKAGES:
        if importlib.util.find_spec(pkg) is not None:
            cmd.extend(["--collect-binaries", pkg])

    for pkg in COLLECT_SUBMODULES_PACKAGES:
        if importlib.util.find_spec(pkg) is not None:
            cmd.extend(["--collect-submodules", pkg])

    for mod in HIDDEN_IMPORTS:
        if importlib.util.find_spec(mod.split(".")[0]) is not None:
            cmd.extend(["--hidden-import", mod])

    for mod in EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])

    cmd.append(str(ENTRY_PY))

    print("Running PyInstaller:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    if proc.returncode != 0:
        return proc.returncode

    exe_name = "aec_sidecar.exe" if os.name == "nt" else "aec_sidecar"
    built_exe = target_dir / exe_name
    if not built_exe.exists():
        print(f"ERROR: Expected sidecar binary missing at {built_exe}", file=sys.stderr)
        return 1
    if os.name != "nt":
        os.chmod(built_exe, 0o755)

    # 1. Strip any GPL/CGAL/GMP/MPFR/svgfill plugins from the bundled sidecar
    removed_cgal = strip_cgal_from_site_packages(target_dir)
    print(f"[BUILD_SIDECAR] Stripped {len(removed_cgal)} CGAL/svgfill/GMP/MPFR files from {target_dir}")

    # 2. Audit all bundled native binaries for forbidden CGAL/GMP/MPFR symbols
    _, bin_violations = audit_directory(target_dir, strip_cgal=False)
    if bin_violations:
        for v in bin_violations:
            print(f"[BINARY_AUDIT_FAIL] {v}", file=sys.stderr)
        return 1
    print(f"[BINARY_AUDIT_PASS] Zero forbidden CGAL/GMP/MPFR binaries or symbols in {target_dir}.")

    # 3. Verify runtime licenses & ensure PyInstaller/dev tools are absent from _internal
    internal_dir = target_dir / "_internal"
    lic_violations = audit_python_licenses(
        sys.executable,
        {"shapely", "ifcopenshell"},
        include_build_tools=False,
        bundle_internal_dir=internal_dir,
    )
    if lic_violations:
        for v in lic_violations:
            print(f"[LICENSE_GATE_FAIL] {v}", file=sys.stderr)
        return 1
    print(f"[LICENSE_GATE_PASS] Runtime license & _internal exclusion checks passed for {internal_dir}.")

    print(f"Sidecar successfully built and audited at {built_exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
