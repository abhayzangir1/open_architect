# Open Architect

**Open Architect** is a unified, commercial-clean AI architectural, structural, MEP, daylight/airflow, Vastu, and OpenBIM studio platform with a Python engineering kernel, React 19 + Konva 2D + React Three Fiber 3D web workbench, FastMCP server/CLI, and native Windows Tauri v2 desktop application.

## Architecture
- `packages/aec_core`: Planar arrangement DCEL, IR v5.1, SQLite ChaCha20 CAS + Ed25519 audit ledger, OR-Tools CP-SAT scale-adaptive zoning, straight-skeleton roof compiler, PBR GLB packer, `.archproj` & BCF 3.0 interop, and terrain TIN.
- `packages/aec_verifiers` & `packages/aec_tier2`: Code setbacks & egress (`rustworkx`), PyNiteFEA structural & fiber PMM sections, lateral RSA/wind, Winkler foundation piles, ISO 13790 5R1C thermal, cross-ventilation & airflow orifice checks, Vastu & daylight sDA, 2-tier elemental BOQ, and CalculiX/EnergyPlus/CONTAM deck generation.
- `packages/aec_ingest` & `packages/aec_geometry_worker`: Quarantine-guarded ingest for images/sketches/photos, multi-page PDF (`pypdfium2`), DXF (`ezdxf`), IFC4X3 (`ifcopenshell`), and GLB/OBJ/STL meshes (`trimesh`); exports for A3 GFC PDF (`reportlab`), 21-layer DXF, IFC4X3, B-Rep STEP (`build123d`), SVG sections/elevations, and 6-sheet formula XLSX.
- `packages/aec_agents`, `packages/aec_harness`, `packages/aec_mcp`, `packages/aec_cli`: Multi-agent `StudioCrew`, hybrid cloud/local LLM gateway (OS keyring + Win32 DPAPI + SSRF guard + installed-only Ollama discovery), mid-task edits with pinned-room preservation & CAS conflict protection, FastMCP server, and `aec` CLI.
- `apps/studio_web` & `apps/desktop_tauri`: React 19 + Konva 2D + R3F 3D studio frontend and Tauri v2 native desktop shell with hardened PyInstaller sidecar lifecycle.

## Quick Verification
```powershell
.\.venv\Scripts\ruff.exe check packages tests scripts
.\.venv\Scripts\python.exe -m pytest -v
cd apps\studio_web; npm run typecheck; npm run build
cd ..\desktop_tauri; cargo test --lib
```

## Desktop Packaging
```powershell
.\.venv\Scripts\python.exe scripts\build_desktop.py
```
