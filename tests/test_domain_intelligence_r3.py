"""R3 Architectural Domain Intelligence Verification Suite (Programmatic Geometry & Constraint Checks)."""
from __future__ import annotations

from pathlib import Path

import ifcopenshell
import pytest
from aec_agents import build_program_intent
from aec_agents.intake import parse_brief_to_intent_and_site
from aec_agents.orchestrator import (
    _apply_architect_actions,
    _evaluate_all_critics,
    _run_deterministic_repairs,
)
from aec_core.ir.architectural_enricher import populate_interiors_and_shell
from aec_core.ir.arrangement_dcel import (
    compile_arrangement_level,
    verify_multifloor_stair_connectivity,
)
from aec_core.ir.schema import (
    LevelBand,
    OpeningHost,
    RealizedBIM,
    SiteSpec,
)
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.solver.zoning_cpsat import compile_intent_to_bim
from aec_geometry_worker.cad_ifc_engine import (
    build_ifc4x3_from_bim,
    export_brep_step_via_build123d,
)
from aec_verifiers import verify_airflow_and_acoustics, verify_spatial_and_code
from shapely.geometry import Polygon, box


def _make_two_room_setback_bim() -> tuple[RealizedBIM, SiteSpec]:
    """Create a 2-room ground floor where south wall is within blind setback (<900mm) and east wall is clear."""
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3150)
    sp, v, w, op = compile_arrangement_level(
        level=l0,
        space_specs=[
            {
                "space_id": "living",
                "label": "Living",
                "room_type": "living",
                "polygon_mm": [(1500, 400), (6000, 400), (6000, 4400), (1500, 4400)],
            },
            {
                "space_id": "bed1",
                "label": "Bedroom",
                "room_type": "bedroom",
                "polygon_mm": [(6000, 400), (9500, 400), (9500, 4400), (6000, 4400)],
            },
        ],
        door_pairs=[("living", "bed1", "room_door")],
        registry=reg,
    )
    # South boundary y=0 is 400mm from south wall (<900mm blind setback); east boundary x=12500 is 3000mm clear
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (12500, 0), (12500, 9000), (0, 9000)],
        num_floors=1,
        vastu_mode="off",
    )
    bim = RealizedBIM(levels={"L0": l0}, spaces=sp, vertices={"L0": v}, walls=w, openings=op)
    return bim, site


def test_r3_zero_interior_partition_windows_and_blind_setback_guard():
    bim, site = _make_two_room_setback_bim()

    # 1. Verify spatial_code catches a window illegally placed on an interior room-to-room partition
    interior_wall = next(
        w for w in bim.walls.values() if w.left_space_id is not None and w.right_space_id is not None
    )
    illegal_bim = bim.model_copy(deep=True)
    illegal_bim.openings["bad_int_win"] = OpeningHost(
        opening_id="bad_int_win",
        semantic_slug="bad_int_win",
        wall_id=interior_wall.wall_id,
        block_id="W_STD_1500",
        opening_type="window",
        u_pos=0.5,
        width_mm=1500,
        height_mm=1200,
        sill_mm=900,
        connects_spaces=[interior_wall.left_space_id, interior_wall.right_space_id],  # type: ignore[list-item]
    )
    rep_bad = verify_spatial_and_code(illegal_bim, site=site)
    assert any(e.code == "INTERIOR_WALL_WINDOW" and e.blocking for e in rep_bad.errors)

    # 2. add_window_to_space must NEVER place windows on interior partitions and must skip blind <900mm wall
    # Bed1 has south wall at y=400 (blind setback 400mm < 900mm), north wall at y=4400 (clear 4600mm), east wall at x=9500 (clear 3000mm)
    mut_bim, _ = _apply_architect_actions(bim, site, [{"op": "add_window_to_space", "space_id": "bed1"}])
    bed_wins = [
        (op, mut_bim.walls[op.wall_id])
        for op in mut_bim.openings.values()
        if op.opening_type in {"window", "ventilator"}
        and op.wall_id in mut_bim.walls
        and "bed1" in (mut_bim.walls[op.wall_id].left_space_id, mut_bim.walls[op.wall_id].right_space_id)
    ]
    assert bed_wins, "Expected an exterior opening to be placed on bed1"
    for op, w in bed_wins:
        assert w.left_space_id is None or w.right_space_id is None, "Window placed on interior partition!"
        vmap = mut_bim.vertices[w.level_id]
        va, vb = vmap[w.v_start], vmap[w.v_end]
        my = (va.y_mm + vb.y_mm) * 0.5
        if abs(my - 400.0) < 50.0:
            assert op.opening_type == "ventilator", "Blind setback wall must only receive high ventilator, never window"

    # 3. When ONLY a blind setback wall (<900mm) is unoccupied, add_window_to_space uses high-sill V_BATH_600 ventilator
    only_blind_bim = RealizedBIM(
        levels={"L0": bim.levels["L0"]},
        spaces={
            "room_a": bim.spaces["bed1"].model_copy(
                update={
                    "space_id": "room_a",
                    "polygon_mm": [(400, 400), (4400, 400), (4400, 4400), (400, 4400)],
                }
            )
        },
        vertices={},
        walls={},
        openings={},
    )
    sp_b, v_b, w_b, op_b = compile_arrangement_level(
        level=bim.levels["L0"],
        space_specs=[
            {"space_id": "room_a", "label": "Room A", "room_type": "bedroom", "polygon_mm": [(400, 400), (4400, 400), (4400, 4400), (400, 4400)]}
        ],
        door_pairs=[],
        registry=SemanticSlugRegistry(),
    )
    only_blind_bim = RealizedBIM(levels={"L0": bim.levels["L0"]}, spaces=sp_b, vertices={"L0": v_b}, walls=w_b, openings=op_b)
    tight_site = SiteSpec(plot_polygon_mm=[(0, 0), (4800, 0), (4800, 4800), (0, 4800)], num_floors=1, vastu_mode="off")
    blind_out, _ = _apply_architect_actions(only_blind_bim, tight_site, [{"op": "add_window_to_space", "space_id": "room_a"}])
    placed_ops = [op for op in blind_out.openings.values() if op.opening_type in {"window", "ventilator"}]
    assert len(placed_ops) >= 1
    assert all(op.opening_type == "ventilator" and op.sill_mm >= 1800 for op in placed_ops)

    # 4. Full synthesized 2-storey residential layout has zero interior partition windows
    gen_site = SiteSpec(plot_polygon_mm=[(0, 0), (14000, 0), (14000, 12000), (0, 12000)], num_floors=2)
    gen_bim = compile_intent_to_bim(build_program_intent(typology="residential", bhk=3, num_floors=2), gen_site)
    gen_bim = _run_deterministic_repairs(gen_bim, gen_site)
    ots_ids = {sid for sid, sp in gen_bim.spaces.items() if sp.room_type == "ots"}
    for op in gen_bim.openings.values():
        if op.opening_type in {"window", "ventilator"}:
            w = gen_bim.walls[op.wall_id]
            is_ext_or_ots = (
                w.left_space_id is None
                or w.right_space_id is None
                or w.left_space_id in ots_ids
                or w.right_space_id in ots_ids
            )
            assert is_ext_or_ots, f"Opening {op.opening_id} sits on interior partition {w.wall_id}"


@pytest.mark.parametrize("ots_on_left", [True, False])
def test_r3_ots_open_bay_symmetry_and_cross_vent_ach_repair(ots_on_left: bool):
    """Verify airflow_orifice credits OTS open_bay regardless of left_space_id vs right_space_id ordering."""
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3150)
    if ots_on_left:
        specs = [
            {"space_id": "ots_1", "label": "OTS", "room_type": "ots", "polygon_mm": [(0, 0), (2000, 0), (2000, 4000), (0, 4000)]},
            {"space_id": "living", "label": "Living", "room_type": "living", "polygon_mm": [(2000, 0), (6500, 0), (6500, 4000), (2000, 4000)]},
        ]
    else:
        specs = [
            {"space_id": "living", "label": "Living", "room_type": "living", "polygon_mm": [(0, 0), (4500, 0), (4500, 4000), (0, 4000)]},
            {"space_id": "ots_1", "label": "OTS", "room_type": "ots", "polygon_mm": [(4500, 0), (6500, 0), (6500, 4000), (4500, 4000)]},
        ]
    sp, v, w, op = compile_arrangement_level(
        level=l0,
        space_specs=specs,
        door_pairs=[],
        open_links={("living", "ots_1")},
        registry=reg,
    )
    shared = [ws for ws in w.values() if {ws.left_space_id, ws.right_space_id} == {"living", "ots_1"}]
    assert shared and shared[0].wall_type == "open_bay"
    if ots_on_left:
        assert shared[0].left_space_id == "ots_1" or shared[0].right_space_id == "ots_1"

    bim = RealizedBIM(levels={"L0": l0}, spaces=sp, vertices={"L0": v}, walls=w, openings=op)
    rep = verify_airflow_and_acoustics(bim)
    assert rep.metrics["ots_linked_rooms"] >= 1
    assert rep.metrics["cross_ventilated_rooms"] >= 1
    assert not any(e.code in {"SINGLE_ASPECT_VENTILATION", "WINDOWLESS_HABITABLE_SPACE"} for e in rep.errors)


def test_r3_dual_aspect_cross_vent_and_ach_repair():
    """Single-aspect low-ACH room with an orthogonal exterior wall is repaired to dual-aspect & ACH >= 1.5."""
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=4000)
    sp, v, w, op = compile_arrangement_level(
        level=l0,
        space_specs=[
            {
                "space_id": "studio",
                "label": "Studio",
                "room_type": "living",
                "polygon_mm": [(2000, 2000), (12000, 2000), (12000, 10000), (2000, 10000)],
            }
        ],
        door_pairs=[],
        registry=reg,
    )
    # Place one small ventilator on south wall -> single-aspect AND ACH < 1.5 (0.27 m2 for 80 m2 * 4.0 m = 320 m3 -> ACH ~ 1.2)
    south_w = next(
        ws
        for ws in w.values()
        if (ws.left_space_id is None or ws.right_space_id is None)
        and abs(v[ws.v_start].y_mm - 2000) < 10
        and abs(v[ws.v_end].y_mm - 2000) < 10
    )
    op["small_win"] = OpeningHost(
        opening_id="small_win",
        semantic_slug="small_win",
        wall_id=south_w.wall_id,
        block_id="V_BATH_600",
        opening_type="window",
        u_pos=0.5,
        width_mm=600,
        height_mm=450,
        sill_mm=1000,
        connects_spaces=["studio"],
    )
    site = SiteSpec(plot_polygon_mm=[(0, 0), (16000, 0), (16000, 14000), (0, 14000)], num_floors=1, vastu_mode="off")
    bim = RealizedBIM(levels={"L0": l0}, spaces=sp, vertices={"L0": v}, walls=w, openings=op)

    before_rep = verify_airflow_and_acoustics(bim)
    assert any(e.code == "SINGLE_ASPECT_VENTILATION" for e in before_rep.errors)
    assert any(e.code == "LOW_NATURAL_VENTILATION_ACH" for e in before_rep.errors)
    assert before_rep.metrics["mean_ach"] < 1.5

    repaired = _run_deterministic_repairs(bim, site)
    after_rep = verify_airflow_and_acoustics(repaired)
    assert after_rep.metrics["dual_aspect_rooms"] >= 1
    assert after_rep.metrics["cross_ventilated_rooms"] >= 1
    assert after_rep.metrics["mean_ach"] >= 1.5
    assert not any(e.code in {"SINGLE_ASPECT_VENTILATION", "LOW_NATURAL_VENTILATION_ACH"} for e in after_rep.errors)


def test_r3_multifloor_stair_connectivity_width_void_and_ifc_step_branching(tmp_path: Path):
    # 1. Landscape staircase room (span_x > span_y) must preserve >= 2*min_flight_w + 100 for dog_legged
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3150)
    l1 = LevelBand(level_id="L1", label="First", floor_index=1, z_base_mm=3150, z_top_mm=6300)
    sp0, v0, w0, op0 = compile_arrangement_level(
        level=l0,
        space_specs=[
            {"space_id": "living_0", "label": "Living", "room_type": "living", "polygon_mm": [(0, 0), (5000, 0), (5000, 4500), (0, 4500)]},
            {"space_id": "stair_0", "label": "Stair", "room_type": "staircase", "polygon_mm": [(5000, 0), (9200, 0), (9200, 2400), (5000, 2400)]},
        ],
        door_pairs=[("living_0", "stair_0", "room_door")],
        registry=reg,
    )
    sp1, v1, w1, op1 = compile_arrangement_level(
        level=l1,
        space_specs=[
            {"space_id": "bed_1", "label": "Master", "room_type": "bedroom", "polygon_mm": [(0, 0), (5000, 0), (5000, 4500), (0, 4500)]},
            {"space_id": "stair_1", "label": "Stair L1", "room_type": "staircase", "polygon_mm": [(5000, 0), (9200, 0), (9200, 2400), (5000, 2400)]},
        ],
        door_pairs=[("bed_1", "stair_1", "room_door")],
        registry=reg,
    )
    site = SiteSpec(plot_polygon_mm=[(-2000, -2000), (12000, -2000), (12000, 8000), (-2000, 8000)], num_floors=2, vastu_mode="off")
    bim = RealizedBIM(
        levels={"L0": l0, "L1": l1},
        spaces={**sp0, **sp1},
        vertices={"L0": v0, "L1": v1},
        walls={**w0, **w1},
        openings={**op0, **op1},
    )
    enriched = populate_interiors_and_shell(bim, site, stair_kind="dog_legged")
    core = enriched.cores["stair_main"]
    assert min(core.width_mm, core.length_mm) >= 2100
    sv = enriched.slab_voids["void_stair_L1"]
    sv_poly = Polygon(sv.polygon_mm)
    core_poly = box(
        core.x_mm - core.width_mm * 0.5,
        core.y_mm - core.length_mm * 0.5,
        core.x_mm + core.width_mm * 0.5,
        core.y_mm + core.length_mm * 0.5,
    )
    # Center alignment & >= 70% SlabVoid coverage
    assert abs(core.x_mm - sv_poly.centroid.x) <= 20.0
    assert abs(core.y_mm - sv_poly.centroid.y) <= 20.0
    assert core_poly.intersection(sv_poly).area / core_poly.area >= 0.70

    rep_sc = verify_spatial_and_code(enriched, site=site)
    stair_codes = {
        "STAIR_RISER_EXCEEDED",
        "STAIR_TREAD_TOO_NARROW",
        "STAIR_FLIGHT_WIDTH_NARROW",
        "STAIR_HEADROOM_VIOLATION",
        "STAIR_CORE_ROOM_CONFLICT",
        "STAIR_CORE_DISCONNECTED",
        "DOOR_STAIR_CLASH",
    }
    assert not any(e.code in stair_codes for e in rep_sc.errors), f"Unexpected stair errors: {rep_sc.errors}"

    # 2. Multi-floor stair connectivity failure checks
    no_void = enriched.model_copy(deep=True)
    no_void.slab_voids = {}
    assert any(e.code == "STAIR_HEADROOM_VIOLATION" for e in verify_multifloor_stair_connectivity(no_void))

    bath_clash = enriched.model_copy(deep=True)
    bath_clash.spaces["stair_1"].room_type = "bathroom"
    assert any(e.code == "STAIR_CORE_ROOM_CONFLICT" for e in verify_multifloor_stair_connectivity(bath_clash))

    # 3. stair_kind branching across IFC4X3 and STEP exports
    mesh_sigs: dict[str, tuple[str, int, int]] = {}
    step_sizes: dict[str, int] = {}
    for skind in ("straight", "dog_legged", "l_shaped"):
        b_k = enriched.model_copy(deep=True)
        b_k.cores["stair_main"].stair_kind = skind  # type: ignore[assignment]
        ifc_path = build_ifc4x3_from_bim(b_k, tmp_path / f"stair_{skind}.ifc")
        ifc = ifcopenshell.open(str(ifc_path))
        flights = ifc.by_type("IfcStairFlight")
        assert len(flights) >= 1
        fl0 = flights[0]
        assert fl0.ObjectType == skind
        # Inspect tessellated face set vertex/face count
        rep = fl0.Representation.Representations[0].Items[0]
        v_cnt = len(rep.Coordinates.CoordList)
        f_cnt = len(rep.Faces)
        mesh_sigs[skind] = (fl0.ObjectType, v_cnt, f_cnt)

        step_path = export_brep_step_via_build123d(b_k, tmp_path / f"stair_{skind}.step")
        assert step_path.exists() and step_path.stat().st_size > 2000
        assert "ISO-10303-21" in step_path.read_text(encoding="utf-8", errors="ignore")[:256]
        step_sizes[skind] = step_path.stat().st_size

    # straight uses 1 flight + landing; dog_legged uses 2 flights + landing; l_shaped uses perpendicular 2 flights + landing
    assert mesh_sigs["straight"][1] != mesh_sigs["dog_legged"][1]
    assert len({step_sizes["straight"], step_sizes["dog_legged"], step_sizes["l_shaped"]}) >= 2


def test_r3_habitable_room_aspect_ratio_validation():
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3150)

    def _run_ratio(w_mm: int, d_mm: int):
        sp, v, w, op = compile_arrangement_level(
            level=l0,
            space_specs=[
                {
                    "space_id": "bed_test",
                    "label": "Bedroom",
                    "room_type": "bedroom",
                    "polygon_mm": [(0, 0), (w_mm, 0), (w_mm, d_mm), (0, d_mm)],
                }
            ],
            door_pairs=[],
            registry=reg,
        )
        b = RealizedBIM(levels={"L0": l0}, spaces=sp, vertices={"L0": v}, walls=w, openings=op)
        return verify_spatial_and_code(b)

    rep_ok = _run_ratio(4500, 3200)  # 1.41 <= 3.5
    assert not any(e.code == "HABITABLE_ROOM_PROPORTION_SKEWED" for e in rep_ok.errors)

    rep_warn = _run_ratio(11400, 3000)  # 3.80 -> warning (<= 4.0)
    warn_errs = [e for e in rep_warn.errors if e.code == "HABITABLE_ROOM_PROPORTION_SKEWED"]
    assert len(warn_errs) == 1 and warn_errs[0].blocking is False

    rep_block = _run_ratio(13500, 3000)  # 4.50 > 4.0 -> blocking
    blk_errs = [e for e in rep_block.errors if e.code == "HABITABLE_ROOM_PROPORTION_SKEWED"]
    assert len(blk_errs) == 1 and blk_errs[0].blocking is True


def test_r3_parcel_adaptation_oversized_estate_and_constrained_narrow_lot():
    # (a) Oversized estate (> 150m & > 12000 sqm) parsed without truncation, frontage-anchored + wrap-around landscape
    estate_brief = "Design a 4BHK luxury courtyard villa on a 180m x 120m estate plot, 2 floors"
    parsed_est = parse_brief_to_intent_and_site(estate_brief)
    xs_est = [p[0] for p in parsed_est.site.plot_polygon_mm]
    ys_est = [p[1] for p in parsed_est.site.plot_polygon_mm]
    assert max(xs_est) - min(xs_est) == 180_000
    assert max(ys_est) - min(ys_est) == 120_000
    assert Polygon(parsed_est.site.plot_polygon_mm).area / 1_000_000.0 == pytest.approx(21600.0, rel=1e-3)

    est_bim = compile_intent_to_bim(parsed_est.intent, parsed_est.site, preset="courtyard_atrium")
    est_bim = _run_deterministic_repairs(est_bim, parsed_est.site)
    est_rep = verify_spatial_and_code(est_bim, site=parsed_est.site)
    assert est_rep.passed, f"Estate spatial_code failed: {[e.code for e in est_rep.errors if e.blocking]}"

    # Building cluster must be frontage-anchored near front edge (frontage_edge_index=0 -> y=0 side), not detached far rear
    est_polys = [Polygon(sp.polygon_mm) for sp in est_bim.spaces.values() if sp.room_type != "ots"]
    assert est_polys
    min_y_bldg = min(p.bounds[1] for p in est_polys)
    max_y_bldg = max(p.bounds[3] for p in est_polys)
    assert min_y_bldg <= 15_000, f"Estate cluster detached from frontage: min_y={min_y_bldg}"
    assert max_y_bldg <= 70_000, f"Estate cluster drifted into rear half: max_y={max_y_bldg}"
    assert sum(1 for lf in est_bim.landscape_features if lf.kind == "tree") >= 4
    assert any(lf.kind == "paver_driveway" for lf in est_bim.landscape_features)

    # (b) Constrained narrow urban lot (5.5m x 9m = 49.5 sqm < 70 sqm)
    tiny_poly = [(0, 0), (5500, 0), (5500, 9000), (0, 9000)]
    tiny_site = SiteSpec(plot_polygon_mm=tiny_poly, num_floors=3, vastu_mode="off")
    tiny_intent = build_program_intent(
        typology="residential",
        bhk=2,
        num_floors=3,
        plot_area_sqm=49.5,
    )
    tiny_bim = compile_intent_to_bim(tiny_intent, tiny_site)
    tiny_bim = _run_deterministic_repairs(tiny_bim, tiny_site)

    # Plot must NEVER inflate
    assert tiny_site.plot_polygon_mm == tiny_poly
    plot_shp = Polygon(tiny_poly)
    for sp in tiny_bim.spaces.values():
        if sp.room_type != "ots":
            assert plot_shp.buffer(50.0).covers(Polygon(sp.polygon_mm)), f"Space {sp.space_id} escaped tiny plot!"

    # Floor rebalancing distributes spaces across >= 2 floors and uses compact dog-leg stairs
    assert len({sp.level_id for sp in tiny_bim.spaces.values()}) >= 2
    assert "stair_main" in tiny_bim.cores
    assert tiny_bim.cores["stair_main"].stair_kind == "dog_legged"
    tiny_rep = verify_spatial_and_code(tiny_bim, site=tiny_site)
    assert tiny_rep.passed, f"Constrained lot spatial_code failed: {[e.code for e in tiny_rep.errors if e.blocking]}"
    assert not verify_multifloor_stair_connectivity(tiny_bim)


def test_r3_constrained_5x8_5m_2bhk_3f_zero_blocking_critics():
    """Verify 5.0m x 8.5m (42.5 sqm) 2BHK 3F solves with 0 blocking critics and all rooms inside 5000x8500 bounds."""
    plot_poly = [(0, 0), (5000, 0), (5000, 8500), (0, 8500)]
    site = SiteSpec(plot_polygon_mm=plot_poly, num_floors=3)
    intent = build_program_intent(typology="residential", bhk=2, num_floors=3, plot_area_sqm=42.5)
    bim = compile_intent_to_bim(intent, site)

    ok, blocking = _evaluate_all_critics(bim, site)
    assert ok is True and blocking == [], f"Expected 0 blocking errors on 5.0m x 8.5m 2BHK 3F, got: {blocking}"
    assert len(bim.spaces) >= 4
    assert len({sp.level_id for sp in bim.spaces.values()}) >= 2

    plot_box = box(0, 0, 5000, 8500)
    for sp in bim.spaces.values():
        assert plot_box.covers(Polygon(sp.polygon_mm)), f"Space {sp.space_id} outside 5000x8500 plot bounds: {sp.polygon_mm}"
        for x_mm, y_mm in sp.polygon_mm:
            assert 0 <= x_mm <= 5000 and 0 <= y_mm <= 8500, f"Space {sp.space_id} vertex {(x_mm, y_mm)} out of bounds"
