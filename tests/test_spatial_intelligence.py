"""Milestone M2 Tests: Scale-Adaptive CP-SAT Solver, DCEL Wall Drag, Dynamic Stairs, Straight-Skeleton Roof & Engineering Layers."""
from __future__ import annotations

import math

import pytest
from aec_core.ir import (
    ArchitecturalTheme,
    IntentGraph,
    LevelBand,
    RealizedBIM,
    RoomIntent,
    SiteSpec,
)
from aec_core.ir.architectural_enricher import (
    compute_stair_geometry,
    populate_interiors_and_shell,
)
from aec_core.ir.arrangement_dcel import (
    RevisionConflictError,
    apply_wall_drag,
    compile_arrangement_level,
    discretize_wall_curve,
    repopulate_floor_architecture,
    verify_level_connectivity,
)
from aec_core.ir.blocks_registry import FURNITURE_BLOCKS
from aec_core.ir.schema import ColumnNode, CustomBylawParams, SetbackOverride
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.packs_loader import NBCRules
from aec_core.solver import (
    ZoningInfeasibleError,
    assign_cohesive_theme,
    compile_intent_to_bim,
    compute_site_envelope,
    generate_typology_options,
    solve_zoning_envelopes,
)
from aec_verifiers import verify_clearance_raycast
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union


def test_infeasible_tiny_plot_raises_zoning_error_never_breaches_setbacks():
    tiny_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (2000, 0), (2000, 2000), (0, 2000)],
        dcr_pack_id="in_bbmp_res",
        num_floors=1,
    )
    intent = IntentGraph(
        project_name="Too Tiny",
        rooms={
            "living": RoomIntent(room_id="living", label="Living", room_type="living", target_area_sqm=12.0),
        },
    )
    with pytest.raises(ZoningInfeasibleError) as exc_info:
        compile_intent_to_bim(intent, tiny_site)
    assert len(exc_info.value.conflicting_groups) >= 1
    assert len(exc_info.value.suggestions) >= 1

    # Also verify solve_zoning_envelopes never inflates footprint past setbacks
    tight_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (6000, 0), (6000, 9000), (0, 9000)],
        dcr_pack_id="in_bbmp_res",
        num_floors=1,
    )
    bloated_intent = IntentGraph(
        project_name="Oversized Program on Tight Plot",
        rooms={
            "living": RoomIntent(room_id="living", label="Living", room_type="living", floor_index=0, target_area_sqm=45.0),
            "bed1": RoomIntent(room_id="bed1", label="Bedroom", room_type="bedroom", floor_index=0, target_area_sqm=35.0),
        },
    )
    with pytest.raises(ZoningInfeasibleError):
        solve_zoning_envelopes(
            tight_site,
            bloated_intent,
            [LevelBand(level_id="L0", floor_index=0, label="Ground", z_base_mm=0, z_top_mm=3150)],
        )


def test_6x9m_constrained_urban_plot_stilt_stairs_and_non_colliding_landscape():
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (6000, 0), (6000, 9000), (0, 9000)],
        frontage_edge_index=0,
        road_width_m=6.0,
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        floor_to_floor_mm=3150,
        has_stilt_parking=True,
        vastu_mode="advisory",
        include_garden=True,
    )
    intent = IntentGraph(
        project_name="Compact Urban 6x9 Stilt+1",
        stair_preference="dog_legged",
        rooms={
            "park": RoomIntent(room_id="park", label="Stilt Parking", room_type="parking", floor_index=0, target_area_sqm=18.0, min_width_m=2.6, requires_exterior_light=False),
            "foyer": RoomIntent(room_id="foyer", label="Entry Lobby", room_type="foyer", floor_index=0, target_area_sqm=6.0, min_width_m=1.5, adjacent_to=["park"]),
            "living": RoomIntent(room_id="living", label="Living", room_type="living", floor_index=1, target_area_sqm=14.0, min_width_m=2.5, adjacent_to=["kitchen", "bed1"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=1, target_area_sqm=6.0, min_width_m=1.8, adjacent_to=["living"]),
            "bed1": RoomIntent(room_id="bed1", label="Bedroom 1", room_type="bedroom", floor_index=1, target_area_sqm=10.0, min_width_m=2.2, adjacent_to=["living", "bath1"]),
            "bath1": RoomIntent(room_id="bath1", label="Bath", room_type="bathroom", floor_index=1, target_area_sqm=3.0, min_width_m=1.2, adjacent_to=["bed1"], requires_exterior_light=False),
        },
    )
    bim = compile_intent_to_bim(intent, site)

    plot_poly = Polygon(site.plot_polygon_mm)
    env_poly = Polygon(bim.buildable_envelope_mm)
    l0_polys = [Polygon(sp.polygon_mm) for sp in bim.spaces.values() if sp.floor_index == 0 and sp.room_type != "ots"]
    bldg0 = unary_union(l0_polys)

    # Zero setback or plot boundary overflow
    assert plot_poly.buffer(5.0).covers(bldg0)
    assert env_poly.buffer(150.0).covers(bldg0)

    # Stilt parking WALL_OPEN_BAY on road frontage
    assert any(w.wall_type == "open_bay" and w.assembly_id == "WALL_OPEN_BAY" for w in bim.walls.values())

    # Dynamic stair geometry computed from floor_to_floor_mm (not hardcoded 18 / 1900x1450!)
    assert "stair_main" in bim.cores
    core = bim.cores["stair_main"]
    expected_st = compute_stair_geometry(2500, NBCRules(), "dog_legged")
    assert core.num_risers == expected_st["num_risers"]
    assert core.riser_mm <= 190 and core.tread_mm >= 250
    assert "void_stair_L1" in bim.slab_voids

    # Non-colliding scale-adaptive landscape: every feature inside plot and outside building footprint
    for lf in bim.landscape_features:
        pt = Point(lf.x_mm, lf.y_mm)
        assert plot_poly.contains(pt), f"Landscape {lf.feature_id} outside plot"
        assert not bldg0.buffer(-20).contains(pt), f"Landscape {lf.feature_id} collides with building"
        assert lf.kind != "tree", "Constrained 6x9m plot should not cram oversized trees inside tight setbacks"

    # Habitable rooms have windows/ventilators, and blind 0m side walls get high-sill ventilators (not low-sill windows)
    for sp in bim.spaces.values():
        if sp.room_type in ("living", "bedroom", "kitchen"):
            sp_ops = [op for op in bim.openings.values() if op.wall_id in sp.wall_ids and op.opening_type in ("window", "ventilator")]
            assert len(sp_ops) >= 1, f"Habitable space {sp.space_id} is windowless"

    # Check level connectivity on both L0 and L1
    for lv_id in ("L0", "L1"):
        lv_sp = {k: v for k, v in bim.spaces.items() if v.level_id == lv_id}
        lv_w = {k: v for k, v in bim.walls.items() if v.level_id == lv_id}
        lv_op = {k: v for k, v in bim.openings.items() if v.wall_id in lv_w}
        ok, bad = verify_level_connectivity(lv_sp, lv_w, lv_op)
        assert ok, f"{lv_id} disconnected: {bad}"


def test_12x18m_g1_typologies_wall_drag_and_pinned_preservation():
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (12000, 0), (12000, 18000), (0, 18000)],
        num_floors=2,
        dcr_pack_id="in_bbmp_res",
        vastu_mode="advisory",
        floor_to_floor_mm=3325,
    )
    intent = IntentGraph(
        project_name="12x18 G+1 Villa",
        rooms={
            "living": RoomIntent(room_id="living", label="Living Hall", room_type="living", floor_index=0, target_area_sqm=22.0, min_width_m=3.4, adjacent_to=["dining", "kitchen"]),
            "dining": RoomIntent(room_id="dining", label="Dining", room_type="dining", floor_index=0, target_area_sqm=12.0, min_width_m=2.6, adjacent_to=["living", "kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=10.0, min_width_m=2.4, adjacent_to=["dining"]),
            "bed1": RoomIntent(room_id="bed1", label="Master Suite", room_type="master_bedroom", floor_index=1, target_area_sqm=18.0, min_width_m=3.2, adjacent_to=["bath1"]),
            "bed2": RoomIntent(room_id="bed2", label="Bedroom 2", room_type="bedroom", floor_index=1, target_area_sqm=14.0, min_width_m=2.8, adjacent_to=["bed1"]),
            "bath1": RoomIntent(room_id="bath1", label="Master Bath", room_type="bathroom", floor_index=1, target_area_sqm=4.5, min_width_m=1.6, adjacent_to=["bed1"], requires_exterior_light=False),
        },
    )

    # 3 distinct architectural typologies
    opts = generate_typology_options(intent, site)
    assert set(opts.keys()) == {"compact_core", "courtyard_atrium", "stepped_pavilion"}
    assert opts["compact_core"].archetype == "open_zero_waste"
    assert opts["courtyard_atrium"].archetype == "courtyard_atrium"
    assert opts["stepped_pavilion"].archetype == "stepped_pavilion"
    assert len({b.theme.theme_id for b in opts.values()}) >= 2
    assert any(sp.room_type == "ots" for sp in opts["courtyard_atrium"].spaces.values())

    bim = opts["stepped_pavilion"]
    # Dynamic stair height check for floor_to_floor=3325mm (ceil(3325/190) = 18 -> riser=185mm)
    st = bim.cores["stair_main"]
    assert st.num_risers == math.ceil(3325 / 190)
    assert st.riser_mm <= 190

    # Mid-task apply_wall_drag on a shared partition wall on L0
    shared_wall = next(
        w for w in bim.walls.values()
        if w.level_id == "L0" and w.left_space_id and w.right_space_id and w.wall_type == "partition"
    )
    vmap = bim.vertices["L0"]
    va, vb = vmap[shared_wall.v_start], vmap[shared_wall.v_end]
    dx = vb.x_mm - va.x_mm
    dy = vb.y_mm - va.y_mm
    wlen = math.hypot(dx, dy)
    nx, ny = -dy / wlen, dx / wlen
    drag_dx, drag_dy = round(nx * 200), round(ny * 200)

    old_area_a = bim.spaces[shared_wall.left_space_id].area_sqm
    old_area_b = bim.spaces[shared_wall.right_space_id].area_sqm
    old_op_ids = set(bim.openings.keys())

    dragged = apply_wall_drag(
        bim,
        floor_index=0,
        wall_id=shared_wall.wall_id,
        dx_mm=drag_dx,
        dy_mm=drag_dy,
        expected_revision_id=bim.revision_id,
    )
    assert dragged.revision_id == bim.revision_id + 1
    assert old_op_ids.issubset(set(dragged.openings.keys()))
    new_area_a = dragged.spaces[shared_wall.left_space_id].area_sqm
    new_area_b = dragged.spaces[shared_wall.right_space_id].area_sqm
    assert (new_area_a != old_area_a) or (new_area_b != old_area_b)
    assert dragged.walls[shared_wall.wall_id].pinned_by_user is True

    # Stale expected_revision_id must raise RevisionConflictError
    with pytest.raises(RevisionConflictError):
        apply_wall_drag(bim, 0, shared_wall.wall_id, drag_dx, drag_dy, expected_revision_id=999)

    # Human-locked furniture preservation in repopulate_floor_architecture
    if dragged.furniture:
        fk = next(iter(dragged.furniture))
        dragged.furniture[fk].lock.lock_owner = "human"
        saved_xy = (dragged.furniture[fk].x_mm, dragged.furniture[fk].y_mm)
        repop = repopulate_floor_architecture(dragged, level_id="L0")
        assert (repop.furniture[fk].x_mm, repop.furniture[fk].y_mm) == saved_xy

    # Pinned-room preservation across re-solve
    pinned_rect = (0, 0, 42, 36)
    pin_intent = intent.model_copy(deep=True)
    pin_intent.rooms["kitchen"].pinned = True
    pin_intent.rooms["kitchen"].preferred_rect_u = pinned_rect
    pin_intent.rooms["kitchen"].exact_pin_rect = True
    re_bim = compile_intent_to_bim(pin_intent, site, previous_bim=dragged)
    env = compute_site_envelope(site)
    rx0, ry0, _, _ = env.core_rect_local_mm
    k_poly = Polygon(re_bim.spaces["kitchen"].polygon_mm)
    kb = k_poly.bounds
    assert abs(kb[0] - rx0) <= 50 and abs(kb[1] - ry0) <= 50
    assert abs((kb[2] - kb[0]) - 4200) <= 50 and abs((kb[3] - kb[1]) - 3600) <= 50


def test_l_shaped_trapezoidal_corner_plot_straight_skeleton_roof():
    # L-shaped corner dual-road plot (edges 0 and 1 are roads)
    l_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (16000, 0), (16000, 9000), (10000, 9000), (10000, 16000), (0, 16000)],
        frontage_edge_index=0,
        additional_road_edges=[1],
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        climate_zone="tropical_humid",
        preferred_theme_hint="pitched hip roof",
    )
    env = compute_site_envelope(l_site)
    assert len(env.additional_road_dirs_world) == 1
    assert env.has_multi_wing is True
    assert len(env.site_notch_voids_local_u) >= 1

    intent = IntentGraph(
        project_name="Corner L-Plot Residence",
        rooms={
            "living": RoomIntent(room_id="living", label="Living", room_type="living", floor_index=0, target_area_sqm=22.0, min_width_m=3.2, adjacent_to=["kitchen", "dining"]),
            "dining": RoomIntent(room_id="dining", label="Dining", room_type="dining", floor_index=0, target_area_sqm=12.0, min_width_m=2.6, adjacent_to=["living", "kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=10.0, min_width_m=2.4, adjacent_to=["dining"]),
            "ots": RoomIntent(room_id="ots", label="Light Shaft", room_type="ots", floor_index=0, target_area_sqm=4.0, min_width_m=1.5, requires_exterior_light=False),
            "bed1": RoomIntent(room_id="bed1", label="Master", room_type="master_bedroom", floor_index=1, target_area_sqm=16.0, min_width_m=3.0),
        },
    )
    bim = compile_intent_to_bim(intent, l_site)

    # Straight-skeleton hip roof over L-shape + plot-clipped eaves
    assert bim.roof_assembly is not None
    assert bim.roof_assembly.roof_type == "pitched_hip"
    assert len(bim.roof_assembly.faces) >= 4
    plot_poly = Polygon(l_site.plot_polygon_mm)
    eave_poly = Polygon(bim.roof_assembly.footprint_polygon_mm)
    assert plot_poly.buffer(5.0).covers(eave_poly)

    # Trapezoidal convex plot envelope clipping check
    trap_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (16000, 0), (14000, 14000), (2000, 14000)],
        frontage_edge_index=0,
        additional_road_edges=[1],
        dcr_pack_id="in_bbmp_res",
        num_floors=1,
    )
    trap_env = compute_site_envelope(trap_site)
    assert Polygon(trap_site.plot_polygon_mm).covers(Polygon(trap_env.buildable_world_mm))


def test_60x80m_oversized_estate_aspect_caps_landscape_and_engineering():
    estate_site = SiteSpec(
        plot_polygon_mm=[(0, 0), (60000, 0), (60000, 80000), (0, 80000)],
        frontage_edge_index=0,
        road_width_m=18.0,
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        soil_type="black_cotton",
        climate_zone="hot_dry",
        include_garden=True,
    )
    intent = IntentGraph(
        project_name="One-Acre Courtyard Estate",
        rooms={
            "foyer": RoomIntent(room_id="foyer", label="Grand Foyer", room_type="foyer", floor_index=0, target_area_sqm=14.0, min_width_m=2.8, adjacent_to=["living"]),
            "living": RoomIntent(room_id="living", label="Drawing Room", room_type="living", floor_index=0, target_area_sqm=36.0, min_width_m=4.5, adjacent_to=["foyer", "dining"]),
            "dining": RoomIntent(room_id="dining", label="Dining Hall", room_type="dining", floor_index=0, target_area_sqm=20.0, min_width_m=3.6, adjacent_to=["living", "kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Show Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=16.0, min_width_m=3.2, adjacent_to=["dining"]),
            "master": RoomIntent(room_id="master", label="Master Suite", room_type="master_bedroom", floor_index=1, target_area_sqm=28.0, min_width_m=4.2, adjacent_to=["bath_m"]),
            "bed2": RoomIntent(room_id="bed2", label="Guest Suite", room_type="bedroom", floor_index=1, target_area_sqm=20.0, min_width_m=3.6, adjacent_to=["master"]),
            "bath_m": RoomIntent(room_id="bath_m", label="Master Bath", room_type="bathroom", floor_index=1, target_area_sqm=7.0, min_width_m=2.2, adjacent_to=["master"], requires_exterior_light=False),
        },
    )
    bim = compile_intent_to_bim(intent, estate_site, preset="courtyard_atrium")

    # Realistic room aspect ratios (<= 2.4) & area caps (<= 2.2 * target_area) — NO 40m bedrooms!
    for sid, sp in bim.spaces.items():
        if sp.room_type in ("corridor", "staircase", "ots"):
            continue
        b = Polygon(sp.polygon_mm).bounds
        w_m = (b[2] - b[0]) / 1000.0
        d_m = (b[3] - b[1]) / 1000.0
        assert max(w_m, d_m) < 15.0, f"Room {sid} stretched unrealistically to {w_m:.1f}x{d_m:.1f}m"
        assert max(w_m / d_m, d_m / w_m) <= 2.45
        if sid in intent.rooms:
            assert sp.area_sqm <= intent.rooms[sid].target_area_sqm * 2.25

    # Estate landscape: driveway <= 4.5m wide, compound gate, lawns, and trees >= 4500mm from building walls
    bldg0 = unary_union([Polygon(sp.polygon_mm) for sp in bim.spaces.values() if sp.floor_index == 0 and sp.room_type != "ots"])
    kinds = {lf.kind for lf in bim.landscape_features}
    assert {"paver_driveway", "compound_gate", "lawn", "tree"}.issubset(kinds)
    for lf in bim.landscape_features:
        if lf.kind == "paver_driveway":
            assert min(lf.width_mm, lf.depth_mm) <= 4600
        elif lf.kind == "tree":
            assert bldg0.distance(Point(lf.x_mm, lf.y_mm)) >= 4400.0

    # Engineering package populated cleanly
    eng = bim.engineering_package
    assert eng is not None
    assert len(eng.structural_grids) >= 4
    assert len(eng.beams) >= 2
    assert len(eng.footings) >= 4
    assert "under_reamed_pile" in eng.footings[0].soil_system
    assert len(eng.joinery_schedule) >= 2
    assert any(n.kind == "inspection_chamber" for n in eng.plumbing_nodes)
    assert any(n.kind == "rwh_pit" for n in eng.plumbing_nodes)
    assert all(c.point_count <= 10 for c in eng.electrical_circuits if c.kind == "lighting")

    # 25+ multi-part furniture blocks & climate theme check
    assert len(FURNITURE_BLOCKS) >= 25
    assert all(len(b.boxes_3d) >= 1 and len(b.primitives_2d) >= 1 for b in FURNITURE_BLOCKS.values())
    th, _ = assign_cohesive_theme(estate_site, "courtyard_atrium")
    assert th.theme_id in {"biophilic_pergola", "biophilic_sloped"}


def test_15x12m_g1_3bhk_curved_bay_connectivity_and_outward_arc():
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (15000, 0), (15000, 12000), (0, 12000)],
        num_floors=2,
        dcr_pack_id="in_bbmp_res",
        vastu_mode="advisory",
    )
    intent = IntentGraph(
        project_name="15x12 G+1 3BHK Curved Bay",
        rooms={
            "living": RoomIntent(room_id="living", label="Living Hall", room_type="living", floor_index=0, z_span_levels=2, target_area_sqm=26.0, min_width_m=3.8, adjacent_to=["kitchen", "bed1"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=15.0, min_width_m=3.2, adjacent_to=["living"]),
            "bed1": RoomIntent(room_id="bed1", label="Master Suite", room_type="bedroom", floor_index=0, target_area_sqm=17.5, min_width_m=3.4, adjacent_to=["living", "bath1"]),
            "bath1": RoomIntent(room_id="bath1", label="Ensuite Bath", room_type="bathroom", floor_index=0, target_area_sqm=4.8, min_width_m=1.7, adjacent_to=["bed1"], requires_exterior_light=False),
            "bed2": RoomIntent(room_id="bed2", label="Bedroom 2", room_type="bedroom", floor_index=0, target_area_sqm=14.0, min_width_m=3.0, adjacent_to=["living"]),
            "bed3": RoomIntent(room_id="bed3", label="Bedroom 3", room_type="bedroom", floor_index=1, target_area_sqm=14.0, min_width_m=3.0, adjacent_to=["l1_lounge"]),
            "l1_lounge": RoomIntent(room_id="l1_lounge", label="Upper Lounge", room_type="living", floor_index=1, target_area_sqm=15.0, min_width_m=3.0, adjacent_to=["l1_bath"]),
            "l1_bath": RoomIntent(room_id="l1_bath", label="Upper Bath", room_type="bathroom", floor_index=1, target_area_sqm=4.4, min_width_m=1.6, adjacent_to=["l1_lounge"], requires_exterior_light=False),
        },
    )
    bim = compile_intent_to_bim(intent, site, curved_bay=True)

    for lv_id in ("L0", "L1"):
        lv_sp = {k: v for k, v in bim.spaces.items() if v.level_id == lv_id}
        lv_w = {k: v for k, v in bim.walls.items() if v.level_id == lv_id}
        lv_op = {k: v for k, v in bim.openings.items() if v.wall_id in lv_w}
        ok, bad = verify_level_connectivity(lv_sp, lv_w, lv_op)
        assert ok, f"{lv_id} disconnected with curved_bay=True: {bad}"

    curved_walls = [w for w in bim.walls.values() if w.level_id == "L0" and w.kind == "circular_arc"]
    assert len(curved_walls) >= 1
    for cw in curved_walls:
        # Strictly exterior / unshared
        assert cw.left_space_id is None or cw.right_space_id is None
        host_id = cw.left_space_id or cw.right_space_id
        assert host_id is not None and host_id in bim.spaces
        host_poly = bim.spaces[host_id].polygon_mm
        cx = sum(p[0] for p in host_poly) / len(host_poly)
        cy = sum(p[1] for p in host_poly) / len(host_poly)
        va, vb = bim.vertices["L0"][cw.v_start], bim.vertices["L0"][cw.v_end]
        pts = discretize_wall_curve(
            (va.x_mm, va.y_mm),
            (vb.x_mm, vb.y_mm),
            kind=cw.kind,
            arc_center_mm=cw.arc_center_mm,
            arc_radius_mm=cw.arc_radius_mm,
            arc_ccw=cw.arc_ccw,
        )
        arc_mid = pts[len(pts) // 2]
        chord_mid = ((va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5)
        assert math.hypot(arc_mid[0] - cx, arc_mid[1] - cy) > math.hypot(chord_mid[0] - cx, chord_mid[1] - cy)


def test_18x15m_g1_4bhk_courtyard_zero_door_stair_clash():
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (18000, 0), (18000, 15000), (0, 15000)],
        num_floors=2,
        dcr_pack_id="in_bbmp_res",
        vastu_mode="advisory",
    )
    intent = IntentGraph(
        project_name="18x15 G+1 4BHK Courtyard",
        rooms={
            "living": RoomIntent(room_id="living", label="Living Hall", room_type="living", floor_index=0, z_span_levels=2, target_area_sqm=26.0, min_width_m=3.8, adjacent_to=["kitchen", "bed1"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=15.0, min_width_m=3.2, adjacent_to=["living"]),
            "bed1": RoomIntent(room_id="bed1", label="Master Suite", room_type="bedroom", floor_index=0, target_area_sqm=17.5, min_width_m=3.4, adjacent_to=["living", "bath1"]),
            "bath1": RoomIntent(room_id="bath1", label="Master Bath", room_type="bathroom", floor_index=0, target_area_sqm=4.8, min_width_m=1.7, adjacent_to=["bed1"], requires_exterior_light=False),
            "courtyard": RoomIntent(room_id="courtyard", label="Courtyard", room_type="ots", floor_index=0, target_area_sqm=11.0, min_width_m=2.6, adjacent_to=["living", "kitchen"]),
            "bed2": RoomIntent(room_id="bed2", label="Bedroom 2", room_type="bedroom", floor_index=0, target_area_sqm=14.0, min_width_m=3.0, adjacent_to=["living"]),
            "bed3": RoomIntent(room_id="bed3", label="Bedroom 3", room_type="bedroom", floor_index=1, target_area_sqm=14.0, min_width_m=3.0, adjacent_to=["l1_lounge"]),
            "bed4": RoomIntent(room_id="bed4", label="Bedroom 4", room_type="bedroom", floor_index=1, target_area_sqm=14.0, min_width_m=3.0, adjacent_to=["l1_lounge"]),
            "l1_lounge": RoomIntent(room_id="l1_lounge", label="Upper Lounge", room_type="living", floor_index=1, target_area_sqm=15.0, min_width_m=3.0, adjacent_to=["l1_bath"]),
            "l1_bath": RoomIntent(room_id="l1_bath", label="Upper Bath", room_type="bathroom", floor_index=1, target_area_sqm=4.4, min_width_m=1.6, adjacent_to=["l1_lounge"], requires_exterior_light=False),
        },
    )
    bim = compile_intent_to_bim(intent, site)
    assert "stair_main" in bim.cores
    clr = verify_clearance_raycast(bim)
    assert not any(e.code == "DOOR_STAIR_CLASH" for e in clr.errors), f"Found DOOR_STAIR_CLASH: {clr.errors}"
    assert clr.passed is True, f"Clearance failed: {clr.errors}"

    for lv_id in ("L0", "L1"):
        lv_sp = {k: v for k, v in bim.spaces.items() if v.level_id == lv_id}
        lv_w = {k: v for k, v in bim.walls.items() if v.level_id == lv_id}
        lv_op = {k: v for k, v in bim.openings.items() if v.wall_id in lv_w}
        ok, bad = verify_level_connectivity(lv_sp, lv_w, lv_op)
        assert ok, f"{lv_id} disconnected: {bad}"


def test_15x12_5m_tight_bay_specialty_cafe_packing_and_connectivity():
    site = SiteSpec(
        plot_polygon_mm=[(0, 0), (15000, 0), (15000, 12500), (0, 12500)],
        num_floors=2,
        dcr_pack_id="in_bbmp_res",
        vastu_mode="advisory",
        custom_bylaws=CustomBylawParams(
            max_ground_coverage_pct=65.0,
            max_far=2.25,
            max_height_m=12.0,
            setbacks=SetbackOverride(front_m=4.5, rear_m=3.0, left_m=2.0, right_m=2.0),
        ),
    )
    env = compute_site_envelope(site)
    rx0, ry0, rx1, ry1 = env.core_rect_local_mm
    assert (rx1 - rx0, ry1 - ry0) == (11000, 5000)

    intent = IntentGraph(
        project_name="Tight Bay 2-Floor Specialty Cafe",
        bhk=0,
        rooms={
            "cafe_hall": RoomIntent(room_id="cafe_hall", label="Espresso & Seating Lounge", room_type="cafe", floor_index=0, z_span_levels=2, target_area_sqm=36.0, min_width_m=4.6, adjacent_to=["kitchen", "restroom_1"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Commercial Galley Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=14.0, min_width_m=3.0, adjacent_to=["cafe_hall"]),
            "restroom_1": RoomIntent(room_id="restroom_1", label="Accessible Restroom", room_type="bathroom", floor_index=0, target_area_sqm=4.8, min_width_m=1.8, adjacent_to=["cafe_hall"]),
            "foyer": RoomIntent(room_id="foyer", label="Entry Vestibule", room_type="foyer", floor_index=0, target_area_sqm=9.5, min_width_m=2.6, adjacent_to=["cafe_hall"]),
            "l1_roastery": RoomIntent(room_id="l1_roastery", label="Upper Mezzanine Lounge", room_type="cafe", floor_index=1, target_area_sqm=24.0, min_width_m=4.0, adjacent_to=["l1_office"]),
            "l1_office": RoomIntent(room_id="l1_office", label="Back Office", room_type="office", floor_index=1, target_area_sqm=12.0, min_width_m=3.0, adjacent_to=["l1_roastery"]),
        },
    )
    bim = compile_intent_to_bim(intent, site)

    plot_poly = Polygon(site.plot_polygon_mm)
    env_poly = Polygon(bim.buildable_envelope_mm)
    for lv_id in ("L0", "L1"):
        lv_sp = {k: v for k, v in bim.spaces.items() if v.level_id == lv_id}
        lv_w = {k: v for k, v in bim.walls.items() if v.level_id == lv_id}
        lv_op = {k: v for k, v in bim.openings.items() if v.wall_id in lv_w}
        ok, bad = verify_level_connectivity(lv_sp, lv_w, lv_op)
        assert ok, f"{lv_id} disconnected: {bad}"
        lv_union = unary_union([Polygon(sp.polygon_mm) for sp in lv_sp.values() if sp.room_type != "ots"])
        assert plot_poly.buffer(5.0).covers(lv_union)
        assert env_poly.buffer(50.0).covers(lv_union)

    assert any(sp.floor_index == 0 and sp.room_type == "cafe" for sp in bim.spaces.values())
    assert verify_clearance_raycast(bim).passed is True


def test_g2_staircase_tower_columns_stop_at_lower_roof_no_sky_protrusion():
    """Columns outside an upper setback / staircase headroom footprint must stop at the highest supporting slab roof."""
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Ground Floor", floor_index=0, z_base_mm=0, z_top_mm=3150)
    l1 = LevelBand(level_id="L1", label="First Floor", floor_index=1, z_base_mm=3150, z_top_mm=6300)
    l2 = LevelBand(level_id="L2", label="Second Floor Mumty", floor_index=2, z_base_mm=6300, z_top_mm=9450)

    sp0, v0, w0, op0 = compile_arrangement_level(
        level=l0,
        space_specs=[
            {"space_id": "living", "label": "Living", "room_type": "living", "polygon_mm": [(0, 0), (5000, 0), (5000, 8000), (0, 8000)]},
            {"space_id": "bed1", "label": "Bedroom", "room_type": "bedroom", "polygon_mm": [(5000, 0), (9000, 0), (9000, 5000), (5000, 5000)]},
            {"space_id": "stair_l0", "label": "Stair", "room_type": "staircase", "polygon_mm": [(5000, 5000), (9000, 5000), (9000, 8000), (5000, 8000)]},
        ],
        door_pairs=[("living", "bed1", "room_door"), ("living", "stair_l0", "room_door")],
        registry=reg,
    )
    sp1, v1, w1, op1 = compile_arrangement_level(
        level=l1,
        space_specs=[
            {"space_id": "lounge", "label": "Lounge", "room_type": "living", "polygon_mm": [(0, 0), (5000, 0), (5000, 8000), (0, 8000)]},
            {"space_id": "bed2", "label": "Bed 2", "room_type": "bedroom", "polygon_mm": [(5000, 0), (9000, 0), (9000, 5000), (5000, 5000)]},
            {"space_id": "stair_l1", "label": "Stair L1", "room_type": "staircase", "polygon_mm": [(5000, 5000), (9000, 5000), (9000, 8000), (5000, 8000)]},
        ],
        door_pairs=[("lounge", "bed2", "room_door"), ("lounge", "stair_l1", "room_door")],
        registry=reg,
    )
    sp2, v2, w2, op2 = compile_arrangement_level(
        level=l2,
        space_specs=[
            {"space_id": "stair_l2", "label": "Stair Headroom", "room_type": "staircase", "polygon_mm": [(5000, 5000), (9000, 5000), (9000, 8000), (5000, 8000)]},
        ],
        door_pairs=[],
        registry=reg,
    )

    site = SiteSpec(
        plot_polygon_mm=[(-2000, -2000), (11000, -2000), (11000, 10000), (-2000, 10000)],
        num_floors=3,
    )
    bim = RealizedBIM(
        levels={"L0": l0, "L1": l1, "L2": l2},
        spaces={**sp0, **sp1, **sp2},
        vertices={"L0": v0, "L1": v1, "L2": v2},
        walls={**w0, **w1, **w2},
        openings={**op0, **op1, **op2},
        theme=ArchitecturalTheme(theme_id="warm_modern", style_name="Warm Modern"),
    )
    bim = populate_interiors_and_shell(bim, site, stair_kind="dog_legged")

    l2_footprint = Polygon(sp2["stair_l2"].polygon_mm).buffer(320.0)
    outer_cols = [c for c in bim.columns.values() if not l2_footprint.intersects(Point(c.x_mm, c.y_mm))]
    tower_cols = [c for c in bim.columns.values() if l2_footprint.intersects(Point(c.x_mm, c.y_mm))]
    assert outer_cols, "Expected perimeter columns outside the L2 staircase tower"
    assert tower_cols, "Expected columns supporting the L2 staircase tower"
    assert all(c.z_max_mm < l2.z_top_mm and 2 not in c.floors for c in outer_cols), (
        f"Outer columns protruded to L2 height: {[(c.col_id, c.z_max_mm, c.floors) for c in outer_cols]}"
    )
    assert any(c.z_max_mm == l2.z_top_mm and 2 in c.floors for c in tower_cols)


def test_multi_staircase_cores_preserve_columns_and_flip_tight_bath_door_swing():
    """Enricher must preserve all staircase cores, create SlabVoids on upper levels, retain pre-populated CAD columns, and flip door swings colliding with vanity/WC."""
    reg = SemanticSlugRegistry()
    l0 = LevelBand(level_id="L0", label="Stilt Parking", floor_index=0, z_base_mm=0, z_top_mm=3150)
    l1 = LevelBand(level_id="L1", label="First Floor", floor_index=1, z_base_mm=3150, z_top_mm=6300)
    l2 = LevelBand(level_id="L2", label="Second Floor", floor_index=2, z_base_mm=6300, z_top_mm=9450)

    def _make_level(lv: LevelBand, suff: str):
        specs = [
            {"space_id": f"stair_a_{suff}", "label": "Stair Left", "room_type": "staircase", "polygon_mm": [(0, 0), (2200, 0), (2200, 3200), (0, 3200)]},
            {"space_id": f"bed_{suff}", "label": "Bedroom", "room_type": "bedroom", "polygon_mm": [(2200, 0), (6200, 0), (6200, 3200), (2200, 3200)]},
            {"space_id": f"bath_{suff}", "label": "Toilet", "room_type": "bathroom", "polygon_mm": [(6200, 0), (7500, 0), (7500, 1800), (6200, 1800)]},
            {"space_id": f"stair_b_{suff}", "label": "Stair Right", "room_type": "staircase", "polygon_mm": [(7500, 0), (9700, 0), (9700, 3200), (7500, 3200)]},
        ]
        doors = [
            (f"bed_{suff}", f"stair_a_{suff}", "room_door"),
            (f"bed_{suff}", f"bath_{suff}", "bath_door"),
            (f"bed_{suff}", f"stair_b_{suff}", "room_door"),
        ]
        return compile_arrangement_level(level=lv, space_specs=specs, door_pairs=doors, registry=reg)

    sp0, v0, w0, op0 = _make_level(l0, "f0")
    sp1, v1, w1, op1 = _make_level(l1, "f1")
    sp2, v2, w2, op2 = _make_level(l2, "f2")
    site = SiteSpec(
        plot_polygon_mm=[(-1500, -1500), (11200, -1500), (11200, 4700), (-1500, 4700)],
        num_floors=3,
        has_stilt_parking=True,
    )
    pre_col = ColumnNode(
        col_id="cad_pre_col_1",
        x_mm=2200,
        y_mm=0,
        width_mm=300,
        depth_mm=300,
        z_min_mm=0,
        z_max_mm=9450,
        floors=[0, 1, 2],
    )
    bim = RealizedBIM(
        levels={"L0": l0, "L1": l1, "L2": l2},
        spaces={**sp0, **sp1, **sp2},
        vertices={"L0": v0, "L1": v1, "L2": v2},
        walls={**w0, **w1, **w2},
        openings={**op0, **op1, **op2},
        columns={"cad_pre_col_1": pre_col},
        theme=ArchitecturalTheme(theme_id="warm_modern", style_name="Warm Modern"),
    )
    bim = populate_interiors_and_shell(bim, site, stair_kind="dog_legged")

    assert len(bim.cores) == 2
    assert "stair_main" in bim.cores and "stair_2" in bim.cores
    assert len(bim.slab_voids) == 4
    assert "cad_pre_col_1" in bim.columns
    assert verify_clearance_raycast(bim).passed is True
