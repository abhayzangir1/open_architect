"""Native Binary & Static-Symbol Supply Chain Audit (PE/ELF/Mach-O).

Detects and optionally strips CGAL/GMP/MPFR runtime plugins (including static CGAL inside
ifcopenshell_geometry_svgfill*) and scans retained binaries for embedded copyleft symbols.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

FORBIDDEN_BIN_PATTERNS = (
    "ifcopenshell_geometry_kernel_cgal",
    "ifcopenshell_geometry_cgalsimple",
    "ifcopenshell_geometry_svgfill",
    "cgalsimple",
    "libgmp",
    "libmpfr",
)

FORBIDDEN_SYMBOLS = (
    b"CGAL::",
    b"CGAL_SS_i",
    b"cgal_arrangement",
    b"__gmp_bits_per_limb",
    b"gmp_int",
    b"mpfr_",
)

NATIVE_SUFFIXES = {".dll", ".pyd", ".so", ".dylib"}


def _is_native(path: Path) -> bool:
    name = path.name.lower()
    return path.suffix.lower() in NATIVE_SUFFIXES or ".so." in name


def _scan_pe_sections(raw: bytes) -> list[str]:
    hits: list[str] = []
    for sym in FORBIDDEN_SYMBOLS:
        if sym in raw:
            hits.append(sym.decode("ascii", errors="replace"))
    try:
        import pefile  # type: ignore[import-untyped]

        pe = pefile.PE(data=raw, fast_load=True)
        pe.parse_data_directories(
            directories=[pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]]
        )
        if hasattr(pe, "DIRECTORY_ENTRY_IMPORT"):
            for entry in pe.DIRECTORY_ENTRY_IMPORT:
                dll_name = entry.dll.decode("ascii", errors="replace").lower()
                if any(p in dll_name for p in ("cgal", "gmp", "mpfr")):
                    hits.append(f"IMPORT:{dll_name}")
        pe.close()
    except pefile.PEFormatError:
        # Non-PE (ELF/Mach-O) or parse fallback still gets raw byte symbol scan above
        return sorted(set(hits))
    return sorted(set(hits))


def audit_directory(root: Path, *, strip_cgal: bool = False) -> tuple[list[str], list[str]]:
    stripped: list[str] = []
    violations: list[str] = []
    if not root.exists():
        return stripped, [f"Target directory does not exist: {root}"]

    for path in sorted(root.rglob("*")):
        if not path.is_file() or not _is_native(path):
            continue
        lname = path.name.lower()
        if any(pat in lname for pat in FORBIDDEN_BIN_PATTERNS):
            if strip_cgal:
                path.unlink()
                stripped.append(str(path))
                continue
            violations.append(f"FORBIDDEN_BINARY: {path}")
            continue

        # Skip _ifcopenshell_wrapper.pyd only for option-name strings, still check hard CGAL symbols
        raw = path.read_bytes()
        hits = _scan_pe_sections(raw)
        if hits:
            violations.append(f"FORBIDDEN_SYMBOLS in {path}: {', '.join(hits)}")
    return stripped, violations


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit native binaries for CGAL/GMP/MPFR symbols.")
    parser.add_argument("target_dir", type=Path, help="Directory to scan (.venv site-packages or --onedir)")
    parser.add_argument("--strip-cgal", action="store_true", help="Remove known CGAL/svgfill plugin binaries")
    args = parser.parse_args()

    stripped, violations = audit_directory(args.target_dir, strip_cgal=args.strip_cgal)
    for s in stripped:
        print(f"[STRIPPED_CGAL] {s}")
    if violations:
        for v in violations:
            print(f"[BINARY_AUDIT_FAIL] {v}", file=sys.stderr)
        return 1
    print(f"[BINARY_AUDIT_PASS] Zero forbidden CGAL/GMP/MPFR binaries or symbols in {args.target_dir}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
