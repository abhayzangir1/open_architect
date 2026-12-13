"""Milestone M4 Comprehensive Tests: Universal Ingest & Construction-Ready Geometry/Doc Exports."""
from __future__ import annotations

import csv
import io
import subprocess
import sys
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import ezdxf
import ifcopenshell
import numpy as np
import pytest
import trimesh
from aec_core.geometry import build_rich_architectural_glb
from aec_core.ir import (
    ArchitecturalTheme,
    LevelBand,
    RealizedBIM,
    SiteSpec,
)
from aec_core.ir.architectural_enricher import populate_interiors_and_shell
from aec_core.ir.arrangement_dcel import compile_arrangement_level, verify_level_connectivity
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_geometry_worker import (
    GeometryWorkerClient,
    build_ifc4x3_from_bim,
    compile_typst_calc_pdf,
    export_bim_to_csv_bytes,
    export_bim_to_xlsx_bytes,
    export_brep_step_via_build123d,
    export_elevation_and_section_svg,
    export_iso19650_dxf,
)
from aec_harness import render_plan_som_png
from aec_ingest import (
    ingest_architectural_file,
    inspect_dxf_plan_preview,
    parse_plan_dxf_bundle,
    parse_plot_polygon_from_dxf_bytes,
)
from aec_ingest.unified_ingest import _infer_room_type
from aec_verifiers import verify_clearance_raycast
from PIL import Image, ImageDraw
from pypdf import PdfReader
from reportlab.pdfgen import canvas as rl_canvas
from shapely.geometry import Polygon


def _build_two_storey_rich_bim() -> tuple[RealizedBIM, SiteSpec]:
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground Floor", floor_index=0, z_base_mm=0, z_top_mm=3150)
    l1 = LevelBand(level_id="L1", label="First Floor", floor_index=1, z_base_mm=3150, z_top_mm=6300)

    sp0, v0, w0, op0 = compile_arrangement_level(
        level=l0,
        space_specs=[
            {"space_id": "living", "label": "Living Room", "room_type": "living", "polygon_mm": [(0, 0), (5200, 0), (5200, 4400), (0, 4400)]},
            {"space_id": "kitchen", "label": "Kitchen", "room_type": "kitchen", "polygon_mm": [(5200, 0), (8800, 0), (8800, 3400), (5200, 3400)]},
            {"space_id": "bed1", "label": "Master Suite", "room_type": "master_bedroom", "polygon_mm": [(0, 4400), (4600, 4400), (4600, 8200), (0, 8200)]},
            {"space_id": "bath1", "label": "Master Bath", "room_type": "bathroom", "polygon_mm": [(4600, 4400), (7000, 4400), (7000, 6800), (4600, 6800)]},
        ],
        door_pairs=[("living", "kitchen", "room_door"), ("living", "bed1", "room_door"), ("bed1", "bath1", "bath_door")],
        registry=reg,
    )
    sp1, v1, w1, op1 = compile_arrangement_level(
        level=l1,
        space_specs=[
            {"space_id": "lounge", "label": "Upper Lounge", "room_type": "living", "polygon_mm": [(0, 0), (5200, 0), (5200, 4400), (0, 4400)]},
            {"space_id": "bed2", "label": "Bedroom 2", "room_type": "bedroom", "polygon_mm": [(0, 4400), (4600, 4400), (4600, 8200), (0, 8200)]},
        ],
        door_pairs=[("lounge", "bed2", "room_door")],
        registry=reg,
    )

    site = SiteSpec(
        plot_polygon_mm=[(-2500, -3000), (13500, -3000), (13500, 12000), (-2500, 12000)],
        num_floors=2,
        city_index_key="bengaluru",
        finish_tier="standard",
        soil_type="normal",
    )
    bim = RealizedBIM(
        levels={"L0": l0, "L1": l1},
        spaces={**sp0, **sp1},
        vertices={"L0": v0, "L1": v1},
        walls={**w0, **w1},
        openings={**op0, **op1},
        theme=ArchitecturalTheme(
            theme_id="tropical_terracotta",
            style_name="Tropical Sloped",
            roof_type="pitched_hip",
            exterior_wall_color="#F3EDE2",
            accent_cladding_color="#9C4D34",
            trim_color="#3E2B22",
        ),
    )
    bim = populate_interiors_and_shell(bim, site, stair_kind="dog_legged")
    return bim, site


@pytest.mark.asyncio
async def test_ingest_quarantine_image_vlm_split_sheet_and_photo_palette(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    # 1. Quarantine caps: > 10MB image rejected; SVG rejected
    with pytest.raises(ValueError, match="10 MB"):
        await ingest_architectural_file(filename="huge.png", raw_bytes=b"0" * (10 * 1024 * 1024 + 16), workspace_dir=ws)
    with pytest.raises(ValueError, match="SVG"):
        await ingest_architectural_file(filename="bad.png", raw_bytes=b"<svg xmlns='http://www.w3.org/2000/svg'></svg>", workspace_dir=ws)

    # 2. vision_analyst hook path
    tiny_img = Image.new("RGB", (120, 100), (255, 255, 255))
    tbuf = io.BytesIO()
    tiny_img.save(tbuf, format="PNG")

    def _mock_vision(_png: bytes, filename: str = "") -> dict:
        assert filename == "hook_plan.png"
        return {
            "input_type": "floorplan_2d",
            "width_m": 12.0,
            "depth_m": 10.0,
            "num_floors": 1,
            "theme_id": "minimalist_nordic",
            "rooms": [
                {"space_id": "v_living", "label": "VLM Living", "room_type": "living", "x_norm": 0.0, "y_norm": 0.0, "w_norm": 0.6, "h_norm": 1.0},
                {"space_id": "v_bed", "label": "VLM Bed", "room_type": "bedroom", "x_norm": 0.6, "y_norm": 0.0, "w_norm": 0.4, "h_norm": 1.0},
            ],
        }

    out_hook = await ingest_architectural_file(
        filename="hook_plan.png",
        raw_bytes=tbuf.getvalue(),
        workspace_dir=ws,
        vision_analyst=_mock_vision,
    )
    assert out_hook.ok and len(out_hook.bim.spaces) == 2
    assert out_hook.bim.theme.theme_id == "minimalist_nordic"

    # 3. Deterministic split_lr multi-floor sketch detection
    split_img = Image.new("RGB", (480, 220), (252, 252, 252))
    dr = ImageDraw.Draw(split_img)
    # Left panel (Ground floor: 2 rooms)
    dr.rectangle([20, 20, 195, 195], outline=(10, 10, 10), width=6)
    dr.line([110, 20, 110, 195], fill=(10, 10, 10), width=6)
    # Right panel (First floor: 2 rooms)
    dr.rectangle([285, 20, 460, 195], outline=(10, 10, 10), width=6)
    dr.line([285, 110, 460, 110], fill=(10, 10, 10), width=6)
    sbuf = io.BytesIO()
    split_img.save(sbuf, format="PNG")
    out_split = await ingest_architectural_file(
        filename="two_floor_split.png",
        raw_bytes=sbuf.getvalue(),
        workspace_dir=ws,
        reference_width_m=12.0,
    )
    assert out_split.ok and out_split.source_kind == "floorplan_cv"
    assert len(out_split.bim.levels) >= 2
    assert len(out_split.bim.spaces) >= 4

    # 4. Reference photo foreground-masked palette extraction (sky + lawn + terracotta facade)
    arr = np.zeros((160, 200, 3), dtype=np.uint8)
    arr[:55, :, :] = [70, 145, 235]     # sky
    arr[120:, :, :] = [40, 130, 55]     # lawn
    arr[45:125, 50:150, :] = [190, 95, 55]  # terracotta building facade
    pbuf = io.BytesIO()
    Image.fromarray(arr).save(pbuf, format="PNG")
    out_photo = await ingest_architectural_file(filename="ref_facade.jpg", raw_bytes=pbuf.getvalue(), workspace_dir=ws)
    assert out_photo.source_kind == "exterior_photo"
    assert out_photo.bim.theme.source == "photo_extract"


@pytest.mark.asyncio
async def test_ingest_multipage_vector_and_raster_pdf(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    # Create a 2-page vector PDF (Page 0 = Ground Floor 2 rooms, Page 1 = First Floor 2 rooms)
    pdf_buf = io.BytesIO()
    c = rl_canvas.Canvas(pdf_buf, pagesize=(500, 400))
    # Page 1 (L0)
    c.rect(50, 50, 400, 300)
    c.line(250, 50, 250, 350)
    c.drawString(120, 200, "Living Room")
    c.drawString(310, 200, "Kitchen")
    c.showPage()
    # Page 2 (L1)
    c.rect(50, 50, 400, 300)
    c.line(50, 200, 450, 200)
    c.drawString(180, 120, "Master Bedroom")
    c.drawString(180, 270, "Study")
    c.showPage()
    c.save()

    out_pdf = await ingest_architectural_file(
        filename="multipage_vector.pdf",
        raw_bytes=pdf_buf.getvalue(),
        workspace_dir=ws,
        reference_width_m=16.0,
    )
    assert out_pdf.ok and out_pdf.source_kind == "pdf_drawing"
    assert len(out_pdf.bim.levels) == 2
    assert len(out_pdf.bim.spaces) >= 4
    labels_low = {sp.label.lower() for sp in out_pdf.bim.spaces.values()}
    assert any("living" in lbl for lbl in labels_low)
    assert any("kitchen" in lbl for lbl in labels_low)
    assert any("master" in lbl or "study" in lbl for lbl in labels_low)


@pytest.mark.asyncio
async def test_ingest_dxf_plot_units_and_multifloor_bundle(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    # 1. DXF Plot Boundary in feet ($INSUNITS = 2) -> 40ft x 50ft = 12192mm x 15240mm
    doc_ft = ezdxf.new("R2010")
    doc_ft.header["$INSUNITS"] = 2
    msp_ft = doc_ft.modelspace()
    msp_ft.add_lwpolyline([(0, 0), (40, 0), (40, 50), (0, 50)], close=True)
    sio_ft = io.StringIO()
    doc_ft.write(sio_ft)
    poly_mm = parse_plot_polygon_from_dxf_bytes(sio_ft.getvalue().encode("utf-8"))
    assert poly_mm[1] == (12192, 0) and poly_mm[2] == (12192, 15240)

    # 2. Multi-floor DXF Plan Bundle with rooms & text labels in meters ($INSUNITS = 6)
    doc_plan = ezdxf.new("R2010")
    doc_plan.header["$INSUNITS"] = 6
    msp = doc_plan.modelspace()
    msp.add_lwpolyline([(0, 0), (14, 0), (14, 12), (0, 12)], close=True, dxfattribs={"layer": "PLOT_BOUNDARY"})
    # Ground Floor rooms
    msp.add_lwpolyline([(2, 2), (8, 2), (8, 7), (2, 7)], close=True, dxfattribs={"layer": "A-ROOM-F0"})
    msp.add_text("Living Hall", height=0.3).set_placement((5, 4.5))
    msp.add_lwpolyline([(8, 2), (12, 2), (12, 7), (8, 7)], close=True, dxfattribs={"layer": "A-ROOM-F0"})
    msp.add_text("Kitchen", height=0.3).set_placement((10, 4.5))
    # First Floor rooms
    msp.add_lwpolyline([(2, 2), (8, 2), (8, 9), (2, 9)], close=True, dxfattribs={"layer": "A-ROOM-F1"})
    msp.add_text("Master Bedroom", height=0.3).set_placement((5, 5.5))
    sio_p = io.StringIO()
    doc_plan.write(sio_p)
    plan_bytes = sio_p.getvalue().encode("utf-8")

    preview = inspect_dxf_plan_preview(plan_bytes)
    assert preview["floors_detected"] == 2 and len(preview["rooms"]) == 3

    _site, _intent, bim, _warns = parse_plan_dxf_bundle(plan_bytes, project_name="DXF MultiFloor")
    assert len(bim.levels) == 2
    assert len(bim.spaces) == 3

    out_ing = await ingest_architectural_file(filename="multifloor.dxf", raw_bytes=plan_bytes, workspace_dir=ws)
    assert out_ing.ok and out_ing.source_kind == "dxf_2d"
    assert len(out_ing.bim.levels) == 2 and len(out_ing.bim.spaces) == 3


@pytest.mark.asyncio
async def test_ingest_multistorey_ifc_real_wall_lengths_and_openings(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    bim, _site = _build_two_storey_rich_bim()
    ifc_path = build_ifc4x3_from_bim(bim, tmp_path / "two_storey.ifc")

    # Verify IFC4X3 contains true void/fill relations, slabs, columns, beams, stair flights, roof, MEP
    f = ifcopenshell.open(str(ifc_path))
    assert len(f.by_type("IfcBuildingStorey")) == 2
    assert len(f.by_type("IfcRelVoidsElement")) >= len(bim.openings)
    assert len(f.by_type("IfcRelFillsElement")) >= len(bim.openings)
    assert len(f.by_type("IfcSlab")) >= 2
    assert len(f.by_type("IfcColumn")) >= 4
    assert len(f.by_type("IfcBeam")) >= 2
    assert len(f.by_type("IfcStairFlight")) >= 1
    assert len(f.by_type("IfcRoof")) >= 1
    assert len(f.by_type("IfcFlowSegment")) >= 1

    # Re-ingest IFC and verify multi-storey + exact non-3600 wall lengths + hosted openings
    out_ifc = await ingest_architectural_file(
        filename="two_storey.ifc",
        raw_bytes=ifc_path.read_bytes(),
        workspace_dir=ws,
    )
    assert out_ifc.ok and out_ifc.source_kind == "ifc_3d"
    assert len(out_ifc.bim.levels) == 2
    assert len(out_ifc.bim.spaces) >= 6
    wall_lengths = {w.length_mm for w in out_ifc.bim.walls.values()}
    # Real wall lengths (e.g. 5200, 4400, 3600, 3400, 4600, 3800) - NOT all hardcoded 3600!
    assert len(wall_lengths) >= 2 and any(wl != 3600 for wl in wall_lengths)
    assert len(out_ifc.bim.openings) >= len(bim.openings)


@pytest.mark.asyncio
async def test_ingest_multistorey_glb_obj_stl_meshes(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)

    # 1. Two-storey GLB (Y-up glTF)
    bim, site = _build_two_storey_rich_bim()
    glb_bytes = build_rich_architectural_glb(bim, site=site)
    out_glb = await ingest_architectural_file(filename="two_storey.glb", raw_bytes=glb_bytes, workspace_dir=ws)
    assert out_glb.ok and out_glb.source_kind == "mesh_3d"
    assert len(out_glb.bim.levels) >= 2
    assert len(out_glb.bim.spaces) >= 2

    # 2. Two-storey OBJ (Z-up 10m x 8m x 6.3m shell) & STL
    box_mesh = trimesh.creation.box(extents=[10.0, 8.0, 6.3])
    box_mesh.apply_translation([5.0, 4.0, 3.15])
    obj_bytes = box_mesh.export(file_type="obj").encode("utf-8")
    stl_bytes = box_mesh.export(file_type="stl")

    out_obj = await ingest_architectural_file(filename="building.obj", raw_bytes=obj_bytes, workspace_dir=ws)
    assert out_obj.ok and out_obj.source_kind == "mesh_3d" and len(out_obj.bim.levels) >= 2

    out_stl = await ingest_architectural_file(filename="building.stl", raw_bytes=stl_bytes, workspace_dir=ws)
    assert out_stl.ok and out_stl.source_kind == "mesh_3d" and len(out_stl.bim.levels) >= 2


def test_all_construction_ready_exports_and_frozen_worker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    bim, site = _build_two_storey_rich_bim()

    # Add a curved wall segment to verify curved wall support in GLB, IFC, STEP & DXF
    l0_v = bim.vertices["L0"]
    v_c1 = next(iter(l0_v.values()))
    v_c2 = list(l0_v.values())[1]
    bim.walls["w_curved_test"] = bim.walls[next(iter(bim.walls))].model_copy(
        update={
            "wall_id": "w_curved_test",
            "semantic_slug": "w_curved_test",
            "v_start": v_c1.vertex_id,
            "v_end": v_c2.vertex_id,
            "kind": "circular_arc",
            "arc_center_mm": ((v_c1.x_mm + v_c2.x_mm) // 2, (v_c1.y_mm + v_c2.y_mm) // 2 + 2000),
            "arc_radius_mm": 2500,
        }
    )

    # 1. Rich GLB (multi-part SubBox3D furniture, straight-skeleton sloped roof, dog-legged stairs, landscape)
    glb = build_rich_architectural_glb(bim, site=site)
    assert glb[:4] == b"glTF" and len(glb) > 10_000

    # 2. Full B-Rep STEP (walls w/ punched openings + slabs + columns + beams + stairs + roof)
    step_path = export_brep_step_via_build123d(bim, tmp_path / "full_assembly.step")
    step_txt = step_path.read_text(encoding="utf-8", errors="ignore")
    assert "ISO-10303-21;" in step_txt and step_path.stat().st_size > 15_000

    # 3. 21+ Layer ISO/AIA DXF
    dxf_path = export_iso19650_dxf(bim, tmp_path / "gfc_plan.dxf", project_id="M4_GFC", site=site)
    doc = ezdxf.readfile(str(dxf_path))
    layer_names = {lyr.dxf.name for lyr in doc.layers}
    for req_lyr in ("A-DOOR", "A-GLAZ", "A-FURN", "A-ANNO-DIMS", "S-GRID", "S-COLS", "S-BEAM", "S-FOOTING", "M-PLUMB-WATER", "M-PLUMB-SEWER", "E-ELEC-LIGHT", "E-ELEC-PWR"):
        assert req_lyr in layer_names
    assert len(layer_names) >= 21

    # 4. Multi-Sheet A3 GFC PDF retaining required headings
    reports = [{"verifier_name": "spatial_code", "passed": True, "elapsed_ms": 12.4, "metrics": {}}]
    pdf_path = compile_typst_calc_pdf("M4 Test Villa", "M4_PROJ", reports, tmp_path / "gfc_dossier.pdf", bim=bim, site=site)
    reader = PdfReader(str(pdf_path))
    assert len(reader.pages) >= 6
    full_text = "\n".join(pg.extract_text() or "" for pg in reader.pages)
    assert "Architectural Floorplan Plates" in full_text
    assert "Elemental Cost Takeoff" in full_text
    assert "SCHEMATIC CONCEPT ONLY" in full_text

    # 5. 4-Side Orthographic Elevations + Cross-Section A-A SVGs
    for view in ("front", "right", "rear", "left", "section"):
        mode = "section" if view == "section" else "elevation"
        svg = export_elevation_and_section_svg(site, bim, mode=mode, view=view)  # type: ignore[arg-type]
        assert svg.startswith("<svg") and "</svg>" in svg and len(svg) > 500

    # 6. Pure-stdlib 6-sheet OpenXML XLSX & Formula-Hardened CSV
    xlsx_bytes = export_bim_to_xlsx_bytes(site, bim, project_name="=CMD|' /C calc'!A0")
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "xl/workbook.xml" in names
        assert "xl/styles.xml" in names
        assert "xl/sharedStrings.xml" in names
        sheet_files = [n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")]
        assert len(sheet_files) == 6
        styles_xml = zf.read("xl/styles.xml").decode("utf-8")
        assert '<patternFill patternType="none"/>' in styles_xml
        assert '<patternFill patternType="gray125"/>' in styles_xml
        sst_xml = zf.read("xl/sharedStrings.xml").decode("utf-8")
        # Injection neutralized with leading apostrophe
        assert "'=CMD" in sst_xml
        soq_xml = zf.read("xl/worksheets/sheet2.xml").decode("utf-8")
        assert "<f>ROUND(" in soq_xml or "<f>SUM(" in soq_xml

    csv_bytes = export_bim_to_csv_bytes(site, bim, project_name="+HYPERLINK(\"http://evil\")")
    csv_txt = csv_bytes.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(csv_txt)))
    assert rows[0][1].startswith("'+HYPERLINK")

    # 7. Frozen worker dispatch check in worker_ipc.py
    spawned_cmds: list[list[str]] = []
    mock_proc = MagicMock()
    mock_proc.poll.return_value = None

    def _fake_popen(cmd: list[str], **_kwargs):
        spawned_cmds.append(cmd)
        return mock_proc

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    client_occt = GeometryWorkerClient(worker_flag="--occt-worker")
    client_occt.start()
    client_ifc = GeometryWorkerClient(worker_flag="--ifc-worker")
    client_ifc.start()
    assert spawned_cmds[0] == [sys.executable, "--occt-worker"]
    assert spawned_cmds[1] == [sys.executable, "--ifc-worker"]


@pytest.mark.asyncio
async def test_som_rasterizer_glyphs_balcony_inference_and_compact_yflip_ingest(tmp_path: Path):
    """Strict regression guard: SoM PNG renders bright glyphs inside dark badges, balcony/corridor type inference works, and compact <0.15 normalized rooms preserve scale + CAD Y-flip."""
    bim, _site = _build_two_storey_rich_bim()
    png_bytes, id_map = render_plan_som_png(bim, level_id="L0", size_px=1024)
    assert len(id_map) == 4
    arr = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGB"))
    # White badge text (#FFFFFF) must appear directly adjacent to dark badge pills (#0F172A);
    # missing system font causes solid dark badges with zero white glyph pixels inside them.
    dark = (arr[:, :, 0] < 35) & (arr[:, :, 1] < 45) & (arr[:, :, 2] < 70)
    white = (arr[:, :, 0] > 220) & (arr[:, :, 1] > 220) & (arr[:, :, 2] > 220)
    dilated_dark = np.zeros_like(dark)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            ys = slice(max(0, dy), arr.shape[0] + min(0, dy))
            xs = slice(max(0, dx), arr.shape[1] + min(0, dx))
            yd = slice(max(0, -dy), arr.shape[0] + min(0, -dy))
            xd = slice(max(0, -dx), arr.shape[1] + min(0, -dx))
            dilated_dark[ys, xs] |= dark[yd, xd]
    assert int((white & dilated_dark).sum()) >= 60, "SoM badge labels rendered without visible glyphs"

    assert _infer_room_type('BALCONY 10\'-6" X 4\'-0"') == "balcony"
    assert _infer_room_type('PASSAGE 4\'-0" WIDE') == "corridor"

    ws = tmp_path / "som_ingest_ws"
    ws.mkdir(parents=True, exist_ok=True)
    tiny_img = Image.new("RGB", (120, 100), (255, 255, 255))
    buf = io.BytesIO()
    tiny_img.save(buf, format="PNG")

    def _compact_vision(_png: bytes, filename: str = "") -> dict:
        return {
            "input_type": "floorplan_2d",
            "width_m": 12.0,
            "depth_m": 10.0,
            "num_floors": 1,
            "rooms": [
                {
                    "space_id": "unit_balcony",
                    "label": 'BALCONY 10\'-6" X 4\'-0"',
                    "x_norm": 0.10,
                    "y_norm": 0.10,
                    "w_norm": 0.25,
                    "h_norm": 0.10,
                },
                {
                    "space_id": "unit_living",
                    "label": "Living Room",
                    "x_norm": 0.10,
                    "y_norm": 0.55,
                    "w_norm": 0.45,
                    "h_norm": 0.35,
                },
            ],
        }

    out = await ingest_architectural_file(
        filename="compact_yflip.png",
        raw_bytes=buf.getvalue(),
        workspace_dir=ws,
        vision_analyst=_compact_vision,
    )
    assert out.ok is True
    balc = out.bim.spaces["unit_balcony"]
    liv = out.bim.spaces["unit_living"]
    assert balc.room_type == "balcony"
    bb_balc = Polygon(balc.polygon_mm).bounds
    assert (bb_balc[3] - bb_balc[1]) <= 1150.0, f"Compact h_norm=0.10 unexpectedly clamped upward: {bb_balc}"
    cy_balc = Polygon(balc.polygon_mm).centroid.y
    cy_liv = Polygon(liv.polygon_mm).centroid.y
    assert cy_balc > cy_liv, f"Top-down y_norm=0.10 was not flipped to higher CAD Y ({cy_balc} <= {cy_liv})"


@pytest.mark.asyncio
async def test_pdf_cad_second_floor_stilt_compass_stairs_and_ctb_filter(tmp_path: Path):
    """Upper-floor vector CAD PDF must synthesize L0 Stilt + L1 + L2, extract 2 stair cores, detect rotated compass N, and ignore orange CAD furniture."""
    ws = tmp_path / "pdf_cad_ws"
    ws.mkdir(parents=True, exist_ok=True)

    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=(842, 595))
    # Sheet title + rotated compass rose pointing North left (S right -> N left = 270 deg)
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(300, 560, "PROPOSED SECOND FLOOR PLAN")
    c.setFont("Helvetica", 8)
    c.drawString(55, 535, "N")
    c.drawString(95, 535, "S")
    c.drawString(75, 555, "E")
    c.drawString(75, 515, "W")

    # Main orthogonal building envelope (x: 100..700, y: 120..440 -> 600pt wide)
    c.setStrokeColorRGB(0, 0, 0)
    c.setLineWidth(2.2)
    # Outer rectangle + interior walls with narrow doorway gaps (< 24pt)
    c.rect(100, 120, 600, 320, stroke=1, fill=0)
    # Stair left (x=100..170, y=120..260), Stair right (x=630..700, y=120..260)
    c.line(170, 120, 170, 240)
    c.line(100, 260, 170, 260)
    c.line(630, 120, 630, 240)
    c.line(630, 260, 700, 260)
    # Top row partitions: Bedroom (100..320), Kitchen (320..490), Living (490..700) on y=260..440
    c.line(100, 260, 290, 260)
    c.line(310, 260, 630, 260)
    c.line(320, 280, 320, 440)
    c.line(490, 280, 490, 440)

    # Steel-blue parallel stair treads inside both stair bays (74, 112, 149)
    c.setStrokeColorRGB(74 / 255.0, 112 / 255.0, 149 / 255.0)
    c.setLineWidth(1.2)
    for sy in range(135, 250, 10):
        c.line(108, sy, 162, sy)
        c.line(638, sy, 692, sy)

    # Red filled corner columns (205, 32, 39)
    c.setFillColorRGB(205 / 255.0, 32 / 255.0, 39 / 255.0)
    for cx, cy in ((100, 120), (165, 255), (630, 255), (690, 430)):
        c.rect(cx, cy, 10, 10, stroke=0, fill=1)

    # Orange CAD furniture inside Living & Bedroom (MUST be ignored by wall polygonization)
    c.setStrokeColorRGB(221 / 255.0, 110 / 255.0, 0.0)
    c.setLineWidth(1.0)
    c.rect(520, 310, 130, 90, stroke=1, fill=0)
    c.rect(130, 300, 140, 100, stroke=1, fill=0)

    # Neutral grey wardrobe hatch lines inside Bedroom (MUST be ignored)
    c.setStrokeColorRGB(84 / 255.0, 84 / 255.0, 84 / 255.0)
    c.rect(105, 410, 80, 24, stroke=1, fill=0)

    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 9)
    c.drawString(160, 350, 'BEDROOM 14\'-0" X 12\'-0"')
    c.drawString(360, 350, 'KITCHEN 10\'-0" X 12\'-0"')
    c.drawString(545, 350, 'LIVING 14\'-0" X 12\'-0"')
    c.drawString(350, 185, 'PASSAGE 16\'-0" X 8\'-0"')
    c.save()

    out = await ingest_architectural_file(
        filename="client_second_floor_opt4.pdf",
        raw_bytes=buf.getvalue(),
        workspace_dir=ws,
    )
    assert out.ok is True
    assert out.source_kind == "pdf_drawing"
    assert out.scale_calibrated is True
    assert list(out.bim.levels.keys()) == ["L0", "L1", "L2"]
    assert out.site.has_stilt_parking is True
    assert 260.0 <= out.site.north_angle_deg <= 280.0
    assert len(out.bim.cores) == 2
    assert len(out.bim.slab_voids) == 4
    assert len(out.bim.columns) >= 4
    l2_spaces = {k: v for k, v in out.bim.spaces.items() if v.level_id == "L2"}
    l2_walls = {k: v for k, v in out.bim.walls.items() if v.level_id == "L2"}
    l2_openings = {k: v for k, v in out.bim.openings.items() if v.wall_id in l2_walls}
    conn_ok, disc = verify_level_connectivity(l2_spaces, l2_walls, l2_openings)
    assert conn_ok, f"Disconnected L2 rooms after PDF CAD ingest: {disc}"


@pytest.mark.asyncio
async def test_cad_png_vlm_fusion_watershed_stairs_and_unlabeled_pocket(tmp_path: Path):
    """White-paper CAD PNG + VLM hook must fuse watershed walls, retain unlabeled adjacent pockets, isolate steel-blue stair treads, and synthesize Stilt+2."""
    ws = tmp_path / "png_cad_ws"
    ws.mkdir(parents=True, exist_ok=True)

    im = Image.new("RGB", (1200, 760), (255, 255, 255))
    dr = ImageDraw.Draw(im)
    # Outer enclosure & interior walls (with a 35px doorway gap)
    dr.rectangle([120, 120, 1080, 620], outline=(10, 10, 10), width=6)
    dr.line([(480, 120), (480, 330)], fill=(10, 10, 10), width=6)
    dr.line([(480, 370), (480, 620)], fill=(10, 10, 10), width=6)
    dr.line([(780, 120), (780, 330)], fill=(10, 10, 10), width=6)
    dr.line([(780, 370), (780, 620)], fill=(10, 10, 10), width=6)
    # Lower split: unlabeled Toilet pocket (780..1080, 420..620) & Staircase (930..1080, 120..420)
    dr.line([(120, 400), (440, 400)], fill=(10, 10, 10), width=6)
    dr.line([(480, 400), (740, 400)], fill=(10, 10, 10), width=6)
    dr.line([(780, 420), (900, 420)], fill=(10, 10, 10), width=6)
    dr.line([(930, 120), (930, 420)], fill=(10, 10, 10), width=6)
    # Staircase steel-blue parallel treads inside (930..1080, 120..420)
    for ty in range(145, 395, 16):
        dr.line([(945, ty), (1065, ty)], fill=(74, 112, 149), width=3)
    # Pure blue fixture symbol inside Living room (0,0,255 -> must NOT become fake staircase)
    dr.rectangle([530, 170, 650, 260], outline=(0, 0, 255), width=4)
    # Orange CAD furniture inside Bedroom (must NOT split pocket)
    dr.rectangle([170, 160, 360, 320], outline=(221, 110, 0), width=3)
    # Solid red structural columns
    for cx, cy in ((120, 120), (474, 120), (774, 120), (1068, 608)):
        dr.rectangle([cx, cy, cx + 14, cy + 14], fill=(205, 32, 39))

    buf = io.BytesIO()
    im.save(buf, format="PNG")

    def _cad_vlm(_png: bytes, filename: str = "") -> dict:
        return {
            "input_type": "floorplan_2d",
            "floor_label": "Second Floor",
            "compass_north_direction": "left",
            "width_m": 18.0,
            "depth_m": 11.0,
            "num_floors": 1,
            "rooms": [
                {"space_id": "r1", "label": 'BEDROOM 12\'-0" X 10\'-0"', "x_norm": 0.15, "y_norm": 0.25, "w_norm": 0.20, "h_norm": 0.20},
                {"space_id": "r2", "label": 'LIVING 14\'-0" X 10\'-0"', "x_norm": 0.45, "y_norm": 0.25, "w_norm": 0.18, "h_norm": 0.20},
                {"space_id": "r3", "label": 'KITCHEN 10\'-0" X 9\'-0"', "x_norm": 0.15, "y_norm": 0.65, "w_norm": 0.20, "h_norm": 0.18},
                {"space_id": "r4", "label": 'DINING 12\'-0" X 9\'-0"', "x_norm": 0.45, "y_norm": 0.65, "w_norm": 0.18, "h_norm": 0.18},
                {"space_id": "r5", "label": 'BEDROOM 10\'-0" X 9\'-0"', "x_norm": 0.67, "y_norm": 0.25, "w_norm": 0.08, "h_norm": 0.20},
            ],
        }

    out = await ingest_architectural_file(
        filename="client_second_floor_cad.png",
        raw_bytes=buf.getvalue(),
        workspace_dir=ws,
        vision_analyst=_cad_vlm,
    )
    assert out.ok is True
    assert any("pixel CAD watershed + Vision fusion" in w for w in out.warnings)
    assert list(out.bim.levels.keys()) == ["L0", "L1", "L2"]
    assert out.site.has_stilt_parking is True
    assert out.site.north_angle_deg == pytest.approx(270.0)
    # Exactly 1 true staircase core (pure-blue fixture in Living ignored) + unlabeled toilet pocket retained (>= 7 spaces per floor)
    assert len(out.bim.cores) == 1
    assert len(out.bim.slab_voids) == 2
    assert len(out.bim.columns) >= 4
    l2_spaces = [sp for sp in out.bim.spaces.values() if sp.level_id == "L2"]
    assert len(l2_spaces) >= 7
    assert verify_clearance_raycast(out.bim).passed is True
