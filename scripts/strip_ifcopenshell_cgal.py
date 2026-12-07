"""Build-time sanitizer: strip GPL/CGAL/GMP/MPFR/svgfill binaries from IfcOpenShell."""
from __future__ import annotations

import sys
from pathlib import Path

STRIP_PATTERNS = (
    "*ifcopenshell_geometry_kernel_cgal*",
    "*cgalsimple*",
    "*ifcopenshell_geometry_svgfill*",
    "*libgmp*",
    "*libmpfr*",
    "*gmp*.dll",
    "*mpfr*.dll",
    "*cgal*.dll",
    "*cgal*.so*",
)


def strip_cgal_from_site_packages(site_packages: Path) -> list[str]:
    removed: list[str] = []
    for pat in STRIP_PATTERNS:
        for p in site_packages.rglob(pat):
            if p.is_file():
                p.unlink()
                removed.append(str(p))
    return removed


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".venv/Lib/site-packages")
    if not root.exists():
        print(f"Path not found: {root}", file=sys.stderr)
        return 1
    removed = strip_cgal_from_site_packages(root)
    print(f"[STRIP_IFCOPENSHELL] Removed {len(removed)} CGAL/svgfill/GMP/MPFR files:")
    for item in removed:
        print(f"  - {item}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
