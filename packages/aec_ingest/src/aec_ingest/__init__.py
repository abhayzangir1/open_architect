"""Unified Any-Input Architectural Ingestion (Images/PDF, 2D DXF, 3D IFC/GLB/OBJ/STL)."""
from aec_ingest.dxf_ingest import (
    inspect_dxf_plan_preview,
    parse_plan_dxf_bundle,
    parse_plot_polygon_from_dxf_bytes,
)
from aec_ingest.unified_ingest import IngestOutcome, ingest_architectural_file

__all__ = [
    "IngestOutcome",
    "ingest_architectural_file",
    "inspect_dxf_plan_preview",
    "parse_plan_dxf_bundle",
    "parse_plot_polygon_from_dxf_bytes",
]
