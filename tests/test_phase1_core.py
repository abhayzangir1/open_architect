"""Phase 1 Core, Storage, Supply-Chain, Terrain, DCEL, Zoning, GLB & Quarantine Tests."""
from __future__ import annotations

import io
import sys
from pathlib import Path

import apsw
import manifold3d
import numpy as np
import pytest
import tifffile
import trimesh
from aec_core.geometry import GlbMeshInput, pack_meshes_to_glb
from aec_core.interop import BcfTopic, read_bcfzip, write_bcfzip
from aec_core.ir import (
    AuditEventRecord,
    ElementLock,
    IntentGraph,
    LevelBand,
    RealizedBIM,
    RetainingWall,
    RoomIntent,
    SemanticSlugRegistry,
    SiteSpec,
)
from aec_core.ir.arrangement_dcel import (
    compile_arrangement_level,
    discretize_wall_curve,
    enforce_lock_guard,
    eval_curve_at_u,
    punch_double_height_slab_voids,
    verify_level_connectivity,
)
from aec_core.ir.scene_dag import InMemorySceneDAG, compute_rev_sha256
from aec_core.security import (
    quarantine_image,
    quarantine_pdf,
    quarantine_xml_or_ids,
    sanitize_untrusted_label,
)
from aec_core.solver import solve_zoning_envelopes
from aec_core.storage import (
    CasBlobStore,
    ProtectedBranchError,
    RevisionConflictError,
    SqliteDbActor,
)
from aec_core.terrain import (
    build_tin_from_points_and_breaklines,
    check_retaining_wall_stability,
    ingest_geotiff_dem,
    optimize_pad_elevation,
)
from PIL import Image
from pypdf import PdfWriter


def test_supply_chain_license_and_native_binary_gates():
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "scripts"))
    from audit_native_binaries import audit_directory
    from check_licenses import audit_python_licenses

    lic_violations = audit_python_licenses(sys.executable, {"shapely"})
    assert lic_violations == [], f"License violations: {lic_violations}"

    venv_site = Path(sys.executable).resolve().parents[1] / "Lib" / "site-packages"
    if venv_site.exists():
        _, bin_violations = audit_directory(venv_site, strip_cgal=False)
        assert bin_violations == [], f"Native binary violations: {bin_violations}"


@pytest.mark.asyncio
async def test_encrypted_sqlite_actor_cas_audit_chain_and_blobs(tmp_path: Path):
    cas = CasBlobStore(tmp_path / "cas")
    d1 = cas.put_bytes(b"mesh_payload_alpha")
    d2 = cas.put_bytes(b"mesh_payload_beta")
    assert cas.exists(d1)
    assert b"".join(cas.read_range(d1, start=5, end=11)) == b"payload"
    removed = cas.sweep_unreferenced({d1})
    assert removed == 1 and not cas.exists(d2)

    db_path = tmp_path / "studio_enc.sqlite3"
    actor = SqliteDbActor(db_path, encryption_key="enterprise-secret-passphrase-2026")
    try:
        bim0 = RealizedBIM()
        rev0 = compute_rev_sha256(bim0)
        await actor.create_project_and_branch(
            tenant_id="t1",
            project_id="p1",
            name="Enterprise Villa",
            site_json=b"{}",
            branch_id="main",
            rev_sha256=rev0,
            payload_zstd=b"z0",
            protected_main=True,
        )

        # Direct agent commit to protected main MUST fail
        with pytest.raises(ProtectedBranchError):
            await actor.commit_branch_cas(
                tenant_id="t1",
                project_id="p1",
                branch_id="main",
                expected_rev_sha256=rev0,
                new_rev_sha256="a" * 64,
                is_keyframe=False,
                payload_zstd=b"z1",
                audit_record=AuditEventRecord(
                    event_id="e1",
                    tenant_id="t1",
                    project_id="p1",
                    branch_id="main",
                    rev_sha256="a" * 64,
                    parent_rev_sha256=rev0,
                    tool_name="edit_wall",
                    args_sha256="0" * 64,
                    ts_utc="2026-12-04T00:00:00Z",
                ),
            )

        # Unencrypted raw apsw open MUST fail to read encrypted pages
        raw_conn = apsw.Connection(str(db_path))
        with pytest.raises(apsw.Error):
            raw_conn.execute("SELECT count(*) FROM projects").fetchall()
        raw_conn.close()

        # Append-only trigger check + valid signature chain
        ok_chain, n_events = await actor.verify_audit_chain("p1")
        assert ok_chain and n_events == 1

        # Protected branch commit with allow_protected=True + stale CAS rejection
        rev1 = "b" * 64
        await actor.commit_branch_cas(
            tenant_id="t1",
            project_id="p1",
            branch_id="main",
            expected_rev_sha256=rev0,
            new_rev_sha256=rev1,
            is_keyframe=False,
            payload_zstd=b"z1",
            allow_protected=True,
            audit_record=AuditEventRecord(
                event_id="e2",
                tenant_id="t1",
                project_id="p1",
                branch_id="main",
                rev_sha256=rev1,
                parent_rev_sha256=rev0,
                actor_type="human",
                tool_name="merge_branch",
                args_sha256="1" * 64,
                decision="approved_pe",
                ts_utc="2026-12-04T00:01:00Z",
            ),
        )
        with pytest.raises(RevisionConflictError):
            await actor.commit_branch_cas(
                tenant_id="t1",
                project_id="p1",
                branch_id="main",
                expected_rev_sha256=rev0,
                new_rev_sha256="c" * 64,
                is_keyframe=False,
                payload_zstd=b"z2",
                allow_protected=True,
                audit_record=AuditEventRecord(
                    event_id="e3",
                    tenant_id="t1",
                    project_id="p1",
                    branch_id="main",
                    rev_sha256="c" * 64,
                    parent_rev_sha256=rev0,
                    tool_name="merge_branch",
                    args_sha256="2" * 64,
                    ts_utc="2026-12-04T00:02:00Z",
                ),
            )
        ok_chain2, n_events2 = await actor.verify_audit_chain("p1")
        assert ok_chain2 and n_events2 == 2
    finally:
        actor.close()


def test_generalized_curved_dcel_double_height_locks_and_scene_dag():
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", floor_index=0, label="Ground", z_base_mm=0, z_top_mm=3200)
    l1 = LevelBand(level_id="L1", floor_index=1, label="First", z_base_mm=3200, z_top_mm=6400)

    # Curved circular-arc living bay + dining sharing vertical partition
    arc_pts = discretize_wall_curve(
        (0, 4000),
        (4000, 4000),
        kind="circular_arc",
        arc_center_mm=(2000, 4000),
        arc_radius_mm=2000,
        arc_ccw=False,
    )
    assert len(arc_pts) >= 8
    pt, _tan, _norm = eval_curve_at_u(arc_pts, 0.5)
    assert abs(pt[0] - 2000) < 25 and pt[1] >= 5950

    specs = [
        {
            "space_id": "living",
            "label": "Double-Height Living",
            "room_type": "living",
            "z_span_levels": 2,
            "polygon_mm": [(0, 0), (4000, 0), (4000, 4000), (0, 4000)],
            "curved_edges": {
                2: {"kind": "circular_arc", "arc_center_mm": (2000, 4000), "arc_radius_mm": 2000, "arc_ccw": False}
            },
        },
        {
            "space_id": "dining",
            "label": "Dining",
            "room_type": "dining",
            "z_span_levels": 1,
            "polygon_mm": [(4000, 0), (8000, 0), (8000, 4000), (4000, 4000)],
        },
    ]
    spaces, verts, walls, openings = compile_arrangement_level(
        level=l0,
        space_specs=specs,
        door_pairs=[("living", "dining", "room_door")],
        registry=reg,
    )
    ok_conn, bad = verify_level_connectivity(spaces, walls, openings, root_space_id="living")
    assert ok_conn and bad == []
    assert any(w.kind == "circular_arc" for w in walls.values())
    assert len(walls) == 7  # zero duplicate shared edge between living & dining

    bim = RealizedBIM(
        levels={"L0": l0, "L1": l1},
        spaces=spaces,
        vertices={"L0": verts},
        walls=walls,
        openings=openings,
        semantic_to_uuid=reg.export_map(),
    )
    bim.slab_voids = punch_double_height_slab_voids(bim)
    assert "void_dh_L1_living" in bim.slab_voids

    # Human pin lock hard guard
    pin_err = enforce_lock_guard(
        ElementLock(lock_owner="human", lock_mask=["geometry"]),
        "L0_living",
        "geometry",
        actor_type="agent",
    )
    assert pin_err is not None and pin_err.code == "PIN_CONFLICT"

    # Scene DAG Zstd keyframe + delta + branch + 3-way merge
    dag = InMemorySceneDAG(bim, branch_id="main")
    rev_base = dag.branches["main"].head_rev_sha256
    dag.create_branch("work_a", rev_base)
    dag.create_branch("work_b", rev_base)

    bim_a = dag.get_bim(rev_base)
    bim_a.spaces["living"].material_tag = "oak_fluted"
    dag.commit("work_a", bim_a, expected_rev_sha256=rev_base)

    bim_b = dag.get_bim(rev_base)
    bim_b.spaces["dining"].material_tag = "terrazzo"
    dag.commit("work_b", bim_b, expected_rev_sha256=rev_base)

    ok_merge, _, conflicts = dag.merge_branch("work_a", "work_b")
    assert ok_merge and conflicts == []
    merged = dag.get_bim(dag.branches["work_b"].head_rev_sha256)
    assert merged.spaces["living"].material_tag == "oak_fluted"
    assert merged.spaces["dining"].material_tag == "terrazzo"


def test_terrain_tin_geotiff_cpsat_glb_bcf_and_quarantine():
    # Synthetic sloped site: west=0mm, east=3000mm
    pts = [
        (0, 0, 0),
        (15000, 0, 3000),
        (15000, 15000, 3000),
        (0, 15000, 0),
        (7500, 7500, 1500),
    ]
    tin = build_tin_from_points_and_breaklines(pts, flood_datum_mm=200)
    assert len(tin.triangles) >= 2
    grading = optimize_pad_elevation(tin, [(3000, 3000), (12000, 3000), (12000, 12000), (3000, 12000)])
    assert grading.target_z_mm >= 500
    assert grading.cut_volume_m3 >= 0.0 and grading.fill_volume_m3 >= 0.0

    # GeoTIFF ingest without rasterio
    dem = np.array([[10.0, 11.0], [10.5, 11.5]], dtype=np.float32)
    tif_buf = io.BytesIO()
    tifffile.imwrite(
        tif_buf,
        dem,
        extratags=[
            (33550, "d", 3, (10.0, 10.0, 1.0), False),  # ModelPixelScaleTag
            (33922, "d", 6, (0.0, 0.0, 0.0, 500000.0, 1400000.0, 0.0), False),  # ModelTiepointTag
        ],
    )
    gtin = ingest_geotiff_dem(tif_buf.getvalue(), target_epsg=32643)
    assert len(gtin.triangles) == 2

    # Retaining wall stability (Rankine + Mononobe-Okabe)
    rw = RetainingWall(
        wall_id="rw_1",
        polyline_mm=[(0, 0), (12000, 0)],
        base_z_mm=0,
        top_z_mm=2500,
        stem_thickness_mm=350,
        toe_mm=700,
        heel_mm=1600,
    )
    ok_rw, fs_ot, fs_sl = check_retaining_wall_stability(rw, kh_seismic=0.12)
    assert ok_rw and fs_ot >= 2.0 and fs_sl >= 1.5

    # Stage-A CP-SAT zoning
    site = SiteSpec(plot_polygon_mm=[(0, 0), (12000, 0), (12000, 15000), (0, 15000)], num_floors=2)
    intent = IntentGraph(
        project_name="Zoning Check",
        rooms={
            "living": RoomIntent(room_id="living", label="Living", room_type="living", floor_index=0, target_area_sqm=20.0),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=10.0),
            "stair_0": RoomIntent(room_id="stair_0", label="Stair", room_type="staircase", floor_index=0, target_area_sqm=8.0),
            "bed_1": RoomIntent(room_id="bed_1", label="Bedroom 1", room_type="bedroom", floor_index=1, target_area_sqm=14.0),
            "stair_1": RoomIntent(room_id="stair_1", label="Stair", room_type="staircase", floor_index=1, target_area_sqm=8.0),
        },
    )
    levels = [
        LevelBand(level_id="L0", floor_index=0, label="Ground", z_base_mm=0, z_top_mm=3150),
        LevelBand(level_id="L1", floor_index=1, label="First", z_base_mm=3150, z_top_mm=6300),
    ]
    zoning = solve_zoning_envelopes(site, intent, levels)
    assert len(zoning["L0"]) == 3 and len(zoning["L1"]) == 2
    s0 = next(x for x in zoning["L0"] if x["space_id"] == "stair_0")
    s1 = next(x for x in zoning["L1"] if x["space_id"] == "stair_1")
    assert s0["polygon_mm"] == s1["polygon_mm"]

    # Clean-room GLB 2.0 packer verified via trimesh
    box_m = manifold3d.Manifold.cube([2.0, 3.0, 2.5]).to_mesh()
    glb = pack_meshes_to_glb([GlbMeshInput(name="box_wall", vertices_m=box_m.vert_properties[:, :3], indices=box_m.tri_verts)])
    assert glb[:4] == b"glTF"
    scene = trimesh.load(io.BytesIO(glb), file_type="glb")
    assert len(scene.geometry) == 1

    # Clean-room BCF 2.1 roundtrip
    bcf_bytes = write_bcfzip([BcfTopic(title="Beam clash", description="Move duct 120mm", ifc_guids=["1234567890"])])
    topics = read_bcfzip(bcf_bytes)
    assert len(topics) == 1 and topics[0].ifc_guids == ["1234567890"]

    # Quarantine checks
    assert "\u202e" not in sanitize_untrusted_label("Room\u202eEvil" + "X" * 60)
    from defusedxml.common import DefusedXmlException

    with pytest.raises(DefusedXmlException):
        quarantine_xml_or_ids(b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><r>&xxe;</r>')
    with pytest.raises(ValueError):
        quarantine_image(b"<svg xmlns='http://www.w3.org/2000/svg'></svg>")

    pw = PdfWriter()
    pw.add_blank_page(width=200, height=200)
    pbuf = io.BytesIO()
    pw.write(pbuf)
    pq = quarantine_pdf(pbuf.getvalue())
    assert pq.privilege_escalation_locked is True

    ibuf = io.BytesIO()
    Image.new("RGBA", (32, 32), (255, 0, 0, 255)).save(ibuf, format="PNG")
    iq = quarantine_image(ibuf.getvalue())
    assert iq.clean_bytes[:8] == b"\x89PNG\r\n\x1a\n"


def test_packs_loader_frozen_resolvers_and_ir_v51_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from aec_core.ir import (
        WALL_OPEN_BAY,
        ArchitecturalTheme,
        BeamSegment,
        EngineeringPackage,
        ExteriorFacadeSpec,
        FootingPad,
        LandscapeFeature,
        PatchAction,
        PlumbingPipe,
        RoofAssembly,
        RoomInteriorSpec,
        StructuralGridLine,
        WallSegment,
    )
    from aec_core.packs_loader import (
        list_dcr_packs,
        load_code_pack_dict,
        load_cost_rates,
        load_dcr_pack,
        load_vastu_pack,
        resolve_packs_dir,
        resolve_site_regulations,
        resolve_web_dist_dir,
    )

    packs_dir = resolve_packs_dir()
    assert (packs_dir / "codes" / "in_bbmp_res.json").exists()
    assert (packs_dir / "codes" / "nbc_india_2016.yaml").exists()
    assert (packs_dir / "rates" / "cost_rates.json").exists()
    assert (packs_dir / "rates" / "vastu_rules.json").exists()

    # Env override & PyInstaller _MEIPASS resolution
    custom_packs = tmp_path / "frozen_packs"
    (custom_packs / "codes").mkdir(parents=True)
    monkeypatch.setenv("AEC_PACKS_DIR", str(custom_packs))
    assert resolve_packs_dir() == custom_packs
    monkeypatch.delenv("AEC_PACKS_DIR")

    fake_meipass = tmp_path / "meipass"
    (fake_meipass / "packs").mkdir(parents=True)
    (fake_meipass / "studio_web" / "dist").mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(fake_meipass), raising=False)
    assert resolve_packs_dir() == fake_meipass / "packs"
    assert resolve_web_dist_dir() == fake_meipass / "studio_web" / "dist"
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)

    # Clear lru_cache and verify JSON + YAML packs, plot tiers, road-width FAR caps, and custom_bylaws
    load_dcr_pack.cache_clear()
    load_code_pack_dict.cache_clear()
    packs_meta = list_dcr_packs()
    assert {p["pack_id"] for p in packs_meta} >= {"in_bbmp_res", "in_delhi_ubbl_res", "us_irc_res", "custom_bylaw"}

    vastu = load_vastu_pack()
    assert vastu.room_zone_weights["kitchen"]["SE"] == 12
    assert len(vastu.entrance_32_padas["N"]) == 8

    rates = load_cost_rates()
    assert rates["currency_packs"]["INR"]["city_indices"]["bengaluru"] == 1.08
    assert "USD" in rates["currency_packs"]

    # Plot-area tiers + road-width FAR caps
    site_small = SiteSpec(plot_polygon_mm=[(0, 0), (6000, 0), (6000, 9000), (0, 9000)], road_width_m=6.0, code_id="in_bbmp_res")
    assert site_small.dcr_pack_id == "in_bbmp_res" and site_small.code_id == "in_bbmp_res"
    reg_small = resolve_site_regulations(site_small, 54.0)
    assert reg_small.front_setback_m == 1.0 and reg_small.rear_setback_m == 0.0
    assert reg_small.max_far == 1.75

    site_large = SiteSpec(plot_polygon_mm=[(0, 0), (30000, 0), (30000, 30000), (0, 30000)], road_width_m=18.0, dcr_pack_id="in_bbmp_res")
    reg_large = resolve_site_regulations(site_large, 900.0)
    assert reg_large.front_setback_m == 4.5 and reg_large.max_far == 2.5

    # Custom bylaw override
    from aec_core.ir import CustomBylawParams, SetbackOverride

    site_custom = SiteSpec(
        plot_polygon_mm=[(0, 0), (12000, 0), (12000, 15000), (0, 15000)],
        dcr_pack_id="custom_bylaw",
        custom_bylaws=CustomBylawParams(
            max_ground_coverage_pct=55.0,
            max_far=1.9,
            max_height_m=12.0,
            setbacks=SetbackOverride(front_m=4.0, rear_m=2.5, left_m=2.0, right_m=2.0),
        ),
    )
    reg_custom = resolve_site_regulations(site_custom, 180.0)
    assert reg_custom.front_setback_m == 4.0 and reg_custom.max_far == 1.9 and reg_custom.max_height_m == 12.0

    # Backward compatibility with YAML pack dicts
    yaml_nbc = load_code_pack_dict("NBC_INDIA_2016")
    assert yaml_nbc["staircase"]["max_riser_mm"] == 190
    json_bbmp = load_code_pack_dict("in_bbmp_res")
    assert len(json_bbmp["plot_tiers"]) == 5

    # SiteSpec / IntentGraph / RealizedBIM v5.1 roundtrip
    site_v51 = SiteSpec(
        plot_polygon_mm=[(0, 0), (15000, 0), (15000, 12000), (0, 12000)],
        additional_road_edges=[1],
        floor_to_floor_mm=3200,
        floor_heights_mm={0: 3400, 1: 3150},
        has_stilt_parking=True,
        diagonal_vastu_policy="align_north",
        city_index_key="mumbai",
        preferred_theme_hint="tropical_courtyard",
        include_garden=True,
    )
    site_rt = SiteSpec.model_validate_json(site_v51.model_dump_json())
    assert site_rt.floor_heights_mm == {0: 3400, 1: 3150}
    assert site_rt.preferred_theme_hint == "tropical_courtyard"

    rm = RoomIntent(
        room_id="living",
        label="Living",
        room_type="living",
        target_area_sqm=22.0,
        adjacent_room_ids=["kitchen"],
        avoid_adjacent_room_ids=["wc"],
        open_link_ids=["dining"],
        quiet_side=False,
        preferred_rect_u=(0, 0, 50, 40),
        exact_pin_rect=True,
        pinned=True,
        preferred_zone="NE",
    )
    assert rm.adjacent_to == ["kitchen"]

    open_wall = WallSegment(wall_id="w_bay", v_start="v0", v_end="v1", wall_type="open_bay")
    assert open_wall.assembly_id == WALL_OPEN_BAY

    bim_v51 = RealizedBIM(
        revision_id=3,
        theme=ArchitecturalTheme(theme_id="tropical_courtyard"),
        exterior_spec=ExteriorFacadeSpec(architectural_style="tropical_vernacular"),
        room_interiors={"living": RoomInteriorSpec(floor_finish="terrazzo")},
        roof_assembly=RoofAssembly(roof_type="pitched_hip", overhang_mm=600),
        landscape_features=[LandscapeFeature(feature_id="lf1", kind="tree", x_mm=1000, y_mm=1000, width_mm=1200, depth_mm=1200)],
        engineering_package=EngineeringPackage(
            structural_grids=[StructuralGridLine(grid_id="gx1", axis="X", label="A", coord_mm=0)],
            beams=[BeamSegment(beam_id="b1", floor_index=0, x1_mm=0, y1_mm=0, x2_mm=5000, y2_mm=0)],
            footings=[FootingPad(footing_id="f1", col_id="c1", x_mm=0, y_mm=0, width_mm=1200, depth_mm=1200)],
            plumbing_pipes=[PlumbingPipe(pipe_id="p1", floor_index=0, system="sewer", x1_mm=0, y1_mm=0, x2_mm=1000, y2_mm=0)],
        ),
        boq_summary={"total_estimated": 4200000.0, "currency": "INR"},
        efficiency_notes=["Compact wet-wall stack saves 2.4m pipe run"],
    )
    bim_rt = RealizedBIM.model_validate_json(bim_v51.model_dump_json())
    assert bim_rt.revision_id == 3
    assert bim_rt.engineering_package is not None and len(bim_rt.engineering_package.structural_beams) == 1
    assert bim_rt.boq_summary["total_estimated"] == 4200000.0

    patch = PatchAction(op="wall_drag", target_id="w_bay", expected_revision_id=3, payload={"dx_mm": 200})
    assert patch.op == "wall_drag"


@pytest.mark.asyncio
async def test_persistent_ed25519_key_across_restarts_workspace_state_and_archproj(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import hashlib
    import hmac
    import json
    import zipfile

    import keyring
    import zstandard as zstd
    from aec_core.interop import (
        ARCHIVE_MAGIC,
        LEGACY_ARCHIVE_MAGIC,
        export_project_archproj_bytes,
        import_project_archproj_bytes,
    )
    from aec_core.ir import SpaceVolume
    from keyring.errors import KeyringError

    # Force keyring failure to verify restricted workspace keyfile (DPAPI / 0600) fallback works across restarts!
    def _fail_get(*_args, **_kwargs):
        raise KeyringError("No keyring backend")

    def _fail_set(*_args, **_kwargs):
        raise KeyringError("No keyring backend")

    monkeypatch.setattr(keyring, "get_password", _fail_get)
    monkeypatch.setattr(keyring, "set_password", _fail_set)

    db_path = tmp_path / "persist" / "studio.sqlite3"
    site = SiteSpec(plot_polygon_mm=[(0, 0), (12000, 0), (12000, 15000), (0, 15000)], city_index_key="delhi_ncr")
    intent = IntentGraph(
        project_name="Persistent Residence",
        rooms={"living": RoomIntent(room_id="living", label="Living", room_type="living", target_area_sqm=20.0)},
    )
    bim1 = RealizedBIM(
        revision_id=1,
        levels={"L0": LevelBand(level_id="L0", floor_index=0, label="Ground", z_base_mm=0, z_top_mm=3150)},
        spaces={
            "living": SpaceVolume(
                space_id="living",
                label="Living",
                room_type="living",
                polygon_mm=[(0, 0), (5000, 0), (5000, 4000), (0, 4000)],
                area_sqm=20.0,
            )
        },
    )
    rev1 = compute_rev_sha256(bim1)
    zcomp = zstd.ZstdCompressor(level=3)

    actor1 = SqliteDbActor(db_path)
    try:
        assert "keyfile" in actor1.ledger_key_source
        await actor1.create_project_and_branch(
            tenant_id="local",
            project_id="p_persist",
            name="Persistent Residence",
            site_json=site.model_dump_json().encode("utf-8"),
            branch_id="main",
            rev_sha256=rev1,
            payload_zstd=zcomp.compress(bim1.model_dump_json().encode("utf-8")),
            intent_json=intent.model_dump_json().encode("utf-8"),
            protected_main=False,
        )
        bim2 = bim1.model_copy(deep=True)
        bim2.spaces["living"].material_tag = "terrazzo"
        stamped2 = await actor1.save_branch_snapshot(
            "p_persist",
            "main",
            bim=bim2,
            intent=intent,
            summary="Change floor material",
            expected_revision_id=1,
        )
        assert stamped2.revision_id == 2

        # Stale revision_id CAS must raise RevisionConflictError
        with pytest.raises(RevisionConflictError):
            await actor1.save_branch_snapshot(
                "p_persist",
                "main",
                bim=bim2,
                summary="Stale write",
                expected_revision_id=1,
            )

        await actor1.save_workspace_state({"active_project_id": "p_persist", "stage": "studio"})
        await actor1.append_chat("p_persist", "user", "Add skylight over living")
        ok1, cnt1 = await actor1.verify_audit_chain("p_persist")
        assert ok1 and cnt1 == 2
    finally:
        actor1.close()

    # Reopen in a brand new SqliteDbActor instance (simulating process restart)
    actor2 = SqliteDbActor(db_path)
    try:
        assert actor2.ledger_key_source == "keyfile"
        ok2, cnt2 = await actor2.verify_audit_chain("p_persist")
        assert ok2 and cnt2 == 2

        loaded_site = await actor2.get_site("p_persist")
        assert loaded_site is not None and loaded_site.city_index_key == "delhi_ncr"
        loaded_intent = await actor2.get_intent("p_persist", "main")
        assert loaded_intent is not None and "living" in loaded_intent.rooms
        ws_state = await actor2.get_workspace_state()
        assert ws_state is not None and ws_state["stage"] == "studio"
        chat = await actor2.get_chat_history("p_persist")
        assert len(chat) == 1 and chat[0]["content"] == "Add skylight over living"

        # Undo & Redo roundtrip
        undone = await actor2.undo_branch("p_persist", "main")
        assert undone is not None and undone[1].spaces["living"].material_tag == "plaster_warm"
        redone = await actor2.redo_branch("p_persist", "main")
        assert redone is not None and redone[1].spaces["living"].material_tag == "terrazzo"

        # .archproj export & re-import roundtrip
        arch_bytes = await export_project_archproj_bytes(actor2, "p_persist")
        assert arch_bytes[:2] == b"PK"
        imported_pid = await import_project_archproj_bytes(actor2, arch_bytes)
        assert imported_pid != "p_persist"
        imp_site = await actor2.get_site(imported_pid)
        assert imp_site is not None and imp_site.city_index_key == "delhi_ncr"

        # Path traversal zip attack must be rejected cleanly
        bad_zip_buf = io.BytesIO()
        with zipfile.ZipFile(bad_zip_buf, "w") as zf:
            zf.writestr("../evil.json", "{}")
        with pytest.raises(ValueError, match="traversal|Unsafe"):
            await import_project_archproj_bytes(actor2, bad_zip_buf.getvalue())

        # Legacy AUTOMATE_ARCHITECT_PROJECT v4 JSON backward import
        legacy_payload = {
            "name": "Legacy V4 House",
            "schema_version": "4.0.0",
            "active_branch_id": "opt-a",
            "site": {
                "plot_polygon_mm": [[0, 0], [10000, 0], [10000, 12000], [0, 12000]],
                "dcr_pack_id": "in_bbmp_res",
            },
            "branches": {
                "opt-a": {
                    "label": "Option A",
                    "preset_used": "vastu_optimal",
                    "intent": {
                        "project_name": "Legacy V4 House",
                        "rooms": {
                            "living": {
                                "room_id": "living",
                                "label": "Living",
                                "room_type": "living",
                                "floor_index": 0,
                                "target_area_sqm": 18.0,
                            }
                        },
                    },
                    "bim": {
                        "schema_version": "4.0.0",
                        "revision_id": 2,
                        "branch_id": "opt-a",
                        "floors": {
                            "0": {
                                "floor_index": 0,
                                "label": "Ground",
                                "elevation_mm": 0,
                                "floor_height_mm": 3150,
                                "footprint_polygon_mm": [[0, 0], [6000, 0], [6000, 4000], [0, 4000]],
                                "vertices": {
                                    "v0": {"vertex_id": "v0", "x_mm": 0, "y_mm": 0},
                                    "v1": {"vertex_id": "v1", "x_mm": 6000, "y_mm": 0},
                                },
                                "walls": {
                                    "w0": {"wall_id": "w0", "floor_index": 0, "v_start": "v0", "v_end": "v1", "wall_type": "exterior"}
                                },
                                "openings": {},
                                "rooms": {
                                    "living": {
                                        "room_id": "living",
                                        "room_type": "living",
                                        "label": "Living",
                                        "floor_index": 0,
                                        "polygon_mm": [[0, 0], [6000, 0], [6000, 4000], [0, 4000]],
                                        "area_sqm": 24.0,
                                        "width_mm": 6000,
                                        "depth_mm": 4000,
                                        "vastu_zone": "NE",
                                    }
                                },
                            }
                        },
                    },
                }
            },
            "chat": [{"role": "assistant", "content": "Legacy welcome"}],
            "snapshots": [],
        }
        canon = json.dumps(legacy_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        legacy_env = {
            "magic": LEGACY_ARCHIVE_MAGIC,
            "archive_version": 1,
            "sha256": hashlib.sha256(canon).hexdigest(),
            "payload": legacy_payload,
        }
        leg_pid = await import_project_archproj_bytes(actor2, json.dumps(legacy_env).encode("utf-8"))
        leg_intent = await actor2.get_intent(leg_pid, "opt-a")
        assert leg_intent is not None and "living" in leg_intent.rooms
        leg_chat = await actor2.get_chat_history(leg_pid)
        assert leg_chat[0]["content"] == "Legacy welcome"
        assert ARCHIVE_MAGIC == "AGENTIC_AEC_PROJECT"
        _ = hmac
    finally:
        actor2.close()


@pytest.mark.asyncio
async def test_persistent_ed25519_key_os_keyring_path_with_cleanup(tmp_path: Path):
    import hashlib

    import keyring
    import zstandard as zstd
    from aec_core.storage.sqlite_actor import KEYRING_SERVICE
    from keyring.errors import KeyringError

    db_path = tmp_path / "kr_ws" / "studio.sqlite3"
    ws_hash = hashlib.sha256(str(db_path.resolve()).encode("utf-8")).hexdigest()[:16]
    kr_user = f"ledger_key_{ws_hash}"

    actor1 = SqliteDbActor(db_path)
    try:
        bim = RealizedBIM()
        rev = compute_rev_sha256(bim)
        await actor1.create_project_and_branch(
            tenant_id="local",
            project_id="p_kr",
            name="KR Test",
            site_json=b"{}",
            branch_id="main",
            rev_sha256=rev,
            payload_zstd=zstd.ZstdCompressor(level=3).compress(bim.model_dump_json().encode("utf-8")),
        )
        ok1, cnt1 = await actor1.verify_audit_chain("p_kr")
        assert ok1 and cnt1 == 1
    finally:
        actor1.close()

    actor2 = SqliteDbActor(db_path)
    try:
        ok2, cnt2 = await actor2.verify_audit_chain("p_kr")
        assert ok2 and cnt2 == 1
    finally:
        actor2.close()
        try:
            keyring.delete_password(KEYRING_SERVICE, kr_user)
        except (KeyringError, OSError):
            pass
