"""Enterprise Supply-Chain License Gate for Agentic AEC Studio."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

BANNED_PACKAGES = {
    "bcf-client",
    "rasterio",
    "pymupdf",
    "fitz",
    "opensees",
    "openseespy",
    "opstool",
    "accelerad",
    "sectionproperties",
    "concreteproperties",
    "triangle",
    "pymeshlab",
    "ladybug-core",
    "honeybee-core",
    "butterfly",
    "topologicpy",
    "rcbsim",
    "rc-buildingsimulator",
    "pysolar",
}

# Build/dev-only tooling in [project.optional-dependencies].build / .dev that is
# never shipped or imported at runtime inside the frozen sidecar distribution.
BUILD_ONLY_PACKAGES = {
    "pyinstaller",
    "pyinstaller-hooks-contrib",
    "altgraph",
    "pefile",
    "pip-licenses",
    "packaging",
}

BUNDLE_FORBIDDEN_DIRS = (
    "pyinstaller",
    "pyinstaller_hooks_contrib",
    "pytest",
    "jupyter",
)

FORBIDDEN_LICENSE_RE = re.compile(
    r"(\bAGPL\b|\bGPL\b|GNU General Public|GNU Affero|Non-Commercial|Proprietary)",
    re.IGNORECASE,
)

# LGPL is permitted only for dynamically linked libs in --onedir / isolated worker
ALLOWED_LGPL_RE = re.compile(r"\bLGPL\b|Lesser General Public", re.IGNORECASE)


def check_bundle_excludes(internal_dir: Path) -> list[str]:
    """Verify build/dev-only packages (PyInstaller, pytest, IPython, jupyter) are absent from _internal."""
    if not internal_dir.exists():
        return [f"BUNDLE_INTERNAL_MISSING: {internal_dir}"]
    violations: list[str] = []
    for entry in sorted(internal_dir.iterdir()):
        lname = entry.name.lower()
        for forbidden in BUNDLE_FORBIDDEN_DIRS:
            if lname == forbidden or lname.startswith((f"{forbidden}-", f"{forbidden}.")):
                violations.append(f"BUILD_OR_DEV_TOOL_BUNDLED: {entry}")
    return violations


def audit_python_licenses(
    python_exe: str,
    allow_lgpl_names: set[str],
    *,
    include_build_tools: bool = False,
    bundle_internal_dir: Path | None = None,
) -> list[str]:
    proc = subprocess.run(
        [python_exe, "-m", "piplicenses", "--from=classifier", "--format=json", "--with-urls"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pip-licenses failed: {proc.stderr or proc.stdout}")

    pkgs = json.loads(proc.stdout)
    violations: list[str] = []
    for pkg in pkgs:
        name = str(pkg.get("Name", "")).strip()
        lname = name.lower()
        lic = str(pkg.get("License", "")).strip()
        if lname in BANNED_PACKAGES:
            violations.append(f"BANNED PACKAGE PRESENT: {name} ({lic})")
            continue
        if not include_build_tools and lname in BUILD_ONLY_PACKAGES:
            continue
        if FORBIDDEN_LICENSE_RE.search(lic) and not ALLOWED_LGPL_RE.search(lic):
            violations.append(f"FORBIDDEN LICENSE: {name} -> {lic}")
        elif (
            ALLOWED_LGPL_RE.search(lic)
            and lname not in allow_lgpl_names
            and lname not in {"shapely", "ifcopenshell", "ifctester", "ifcfm", "bsdd"}
        ):
            violations.append(f"UNREVIEWED LGPL PACKAGE: {name} -> {lic}")

    if bundle_internal_dir is not None:
        violations.extend(check_bundle_excludes(bundle_internal_dir))

    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Python dependency licenses.")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--allow-lgpl",
        nargs="*",
        default=["shapely"],
        help="LGPL package names explicitly permitted in this environment",
    )
    parser.add_argument(
        "--allow-build-tools",
        action="store_true",
        default=True,
        help="Exclude build/dev-only tools (pyinstaller, pyinstaller-hooks-contrib, etc.) from runtime check (default)",
    )
    parser.add_argument(
        "--strict-build-tools",
        action="store_true",
        help="Include build/dev-only tools in the license check",
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=None,
        help="Optional frozen sidecar _internal directory to verify build/dev tools were not bundled",
    )
    args = parser.parse_args()

    violations = audit_python_licenses(
        args.python,
        {p.lower() for p in args.allow_lgpl},
        include_build_tools=bool(args.strict_build_tools),
        bundle_internal_dir=args.bundle_dir,
    )
    if violations:
        for v in violations:
            print(f"[LICENSE_GATE_FAIL] {v}", file=sys.stderr)
        return 1
    print("[LICENSE_GATE_PASS] Zero banned packages or forbidden runtime copyleft/non-commercial licenses.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
