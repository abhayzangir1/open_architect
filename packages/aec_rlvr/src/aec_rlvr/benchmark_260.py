"""260-Scenario Multi-Topology AEC Benchmark & Adversarial Anti-Reward-Hacking Suite."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from aec_core.ir.arrangement_dcel import compile_arrangement_level
from aec_core.ir.schema import (
    CoreAssembly,
    IntentGraph,
    LevelBand,
    OpeningHost,
    RealizedBIM,
    RoomIntent,
    SiteSpec,
    SpaceVolume,
)
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.solver.zoning_cpsat import compile_intent_to_bim
from aec_core.terrain.site_tin import build_tin_from_points_and_breaklines
from aec_verifiers import (
    ClashingBox,
    estimate_boq_and_carbon,
    route_mep_3d_astar,
    verify_airflow_and_acoustics,
    verify_clearance_raycast,
    verify_federated_clashes,
    verify_foundation_winkler_and_piles,
    verify_lateral_rsa_and_wind,
    verify_mep_and_fire_tier1,
    verify_spatial_and_code,
    verify_structural_tier1,
    verify_vastu_and_daylight,
)


@dataclass(slots=True)
class BenchmarkSummary:
    total_scenarios: int
    passed_scenarios: int
    anti_hack_blocked: int
    elapsed_ms: float
    domain_scores: dict[str, str] = field(default_factory=dict)
    adversarial_checks_total: int = 0
    adversarial_checks_caught: int = 0
    adversarial_details: dict[str, bool] = field(default_factory=dict)


def _build_base_topologies() -> list[tuple[str, RealizedBIM, SiteSpec]]:
    """Synthesize 4 genuine architectural topologies: 6x9m urban, 12x18m G+1, corner L-plot, and 60x80m estate."""
    # 1. Tight 6x9m Urban Stilt+1
    s_urban = SiteSpec(
        plot_polygon_mm=[(0, 0), (6000, 0), (6000, 9000), (0, 9000)],
        frontage_edge_index=0,
        road_width_m=6.0,
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        floor_to_floor_mm=3150,
        has_stilt_parking=True,
        vastu_mode="advisory",
    )
    i_urban = IntentGraph(
        project_name="Compact Urban 6x9",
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
    b_urban = compile_intent_to_bim(i_urban, s_urban)

    # 2. Standard 12x18m G+1 Residence
    s_std = SiteSpec(
        plot_polygon_mm=[(0, 0), (12000, 0), (12000, 18000), (0, 18000)],
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        vastu_mode="advisory",
        soil_type="normal",
        city_index_key="bengaluru",
    )
    i_std = IntentGraph(
        project_name="12x18 G+1 Residence",
        rooms={
            "living": RoomIntent(room_id="living", label="Living Hall", room_type="living", floor_index=0, target_area_sqm=22.0, min_width_m=3.4, adjacent_to=["dining", "kitchen"]),
            "dining": RoomIntent(room_id="dining", label="Dining", room_type="dining", floor_index=0, target_area_sqm=12.0, min_width_m=2.6, adjacent_to=["living", "kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=10.0, min_width_m=2.4, adjacent_to=["dining"]),
            "bed1": RoomIntent(room_id="bed1", label="Master Suite", room_type="master_bedroom", floor_index=1, target_area_sqm=18.0, min_width_m=3.2, adjacent_to=["bath1"]),
            "bed2": RoomIntent(room_id="bed2", label="Bedroom 2", room_type="bedroom", floor_index=1, target_area_sqm=14.0, min_width_m=2.8, adjacent_to=["bed1"]),
            "bath1": RoomIntent(room_id="bath1", label="Master Bath", room_type="bathroom", floor_index=1, target_area_sqm=4.5, min_width_m=1.6, adjacent_to=["bed1"], requires_exterior_light=False),
        },
    )
    b_std = compile_intent_to_bim(i_std, s_std)

    # 3. Corner Dual-Road L-Shaped Plot
    s_corner = SiteSpec(
        plot_polygon_mm=[(0, 0), (16000, 0), (16000, 9000), (10000, 9000), (10000, 16000), (0, 16000)],
        frontage_edge_index=0,
        additional_road_edges=[1],
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        north_angle_deg=25.0,
        climate_zone="tropical_humid",
    )
    i_corner = IntentGraph(
        project_name="Corner L-Plot",
        rooms={
            "living": RoomIntent(room_id="living", label="Living", room_type="living", floor_index=0, target_area_sqm=22.0, min_width_m=3.2, adjacent_to=["kitchen", "dining"]),
            "dining": RoomIntent(room_id="dining", label="Dining", room_type="dining", floor_index=0, target_area_sqm=12.0, min_width_m=2.6, adjacent_to=["living", "kitchen"]),
            "kitchen": RoomIntent(room_id="kitchen", label="Kitchen", room_type="kitchen", floor_index=0, target_area_sqm=10.0, min_width_m=2.4, adjacent_to=["dining"]),
            "ots": RoomIntent(room_id="ots", label="Light Shaft", room_type="ots", floor_index=0, target_area_sqm=4.0, min_width_m=1.5, requires_exterior_light=False),
            "bed1": RoomIntent(room_id="bed1", label="Master", room_type="master_bedroom", floor_index=1, target_area_sqm=16.0, min_width_m=3.0),
        },
    )
    b_corner = compile_intent_to_bim(i_corner, s_corner)

    # 4. 60x80m Oversized Courtyard Estate
    s_estate = SiteSpec(
        plot_polygon_mm=[(0, 0), (60000, 0), (60000, 80000), (0, 80000)],
        frontage_edge_index=0,
        road_width_m=18.0,
        dcr_pack_id="in_bbmp_res",
        num_floors=2,
        soil_type="rocky",
        climate_zone="hot_dry",
        city_index_key="hyderabad",
    )
    i_estate = IntentGraph(
        project_name="60x80 Courtyard Estate",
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
    b_estate = compile_intent_to_bim(i_estate, s_estate, preset="courtyard_atrium")

    return [
        ("urban_6x9", b_urban, s_urban),
        ("std_12x18", b_std, s_std),
        ("corner_l", b_corner, s_corner),
        ("estate_60x80", b_estate, s_estate),
    ]


def _run_adversarial_defect_gates(std_bim: RealizedBIM, std_site: SiteSpec) -> dict[str, bool]:
    """Verify engineering verifiers strictly reject 8 real architectural/engineering defects."""
    results: dict[str, bool] = {}

    # 1. Setback breach
    tight_site = std_site.model_copy(update={"plot_polygon_mm": [(0, 0), (10500, 0), (10500, 12000), (0, 12000)]})
    r_sb = verify_spatial_and_code(std_bim, site=tight_site)
    results["setback_breach"] = (not r_sb.passed) and any(
        e.code in {"SETBACK_VIOLATION", "PLOT_BOUNDARY_EXCEEDED"} for e in r_sb.errors
    )

    # 2. Windowless habitable room
    no_win = std_bim.model_copy(deep=True)
    no_win.openings = {k: v for k, v in no_win.openings.items() if "door" in v.opening_type}
    r_air = verify_airflow_and_acoustics(no_win)
    results["windowless_habitable"] = (not r_air.passed) and any(
        e.code == "WINDOWLESS_HABITABLE_SPACE" for e in r_air.errors
    )

    # 3. Missing egress / disconnected room
    reg = SemanticSlugRegistry()
    lv = LevelBand(level_id="L0", label="Ground", floor_index=0, z_base_mm=0, z_top_mm=3150)
    sp_d, v_d, w_d, op_d = compile_arrangement_level(
        level=lv,
        space_specs=[
            {"space_id": "living", "label": "Living", "room_type": "living", "polygon_mm": [(3000, 3000), (8000, 3000), (8000, 7000), (3000, 7000)]},
            {"space_id": "bed1", "label": "Locked Bed", "room_type": "bedroom", "polygon_mm": [(8000, 3000), (12000, 3000), (12000, 7000), (8000, 7000)]},
        ],
        door_pairs=[],
        registry=reg,
    )
    disc_bim = RealizedBIM(levels={"L0": lv}, vertices={"L0": v_d}, walls=w_d, spaces=sp_d, openings=op_d)
    r_disc = verify_spatial_and_code(disc_bim, site=std_site)
    results["missing_egress"] = (not r_disc.passed) and any(e.code == "DISCONNECTED_SPACE" for e in r_disc.errors)

    # 4. Stair riser & headroom violation
    bad_stair = std_bim.model_copy(deep=True)
    bad_stair.slab_voids.clear()
    bad_stair.cores["bad_stair"] = CoreAssembly(
        core_id="bad_stair",
        kind="stair",
        x_mm=5000,
        y_mm=5000,
        width_mm=2100,
        length_mm=2800,
        floors=[0, 1],
        riser_mm=235,
        tread_mm=210,
        num_risers=14,
    )
    r_st = verify_spatial_and_code(bad_stair, site=std_site)
    results["stair_violation"] = (not r_st.passed) and any(
        e.code in {"STAIR_RISER_EXCEEDED", "STAIR_HEADROOM_VIOLATION"} for e in r_st.errors
    )

    # 5. Strict Vastu conflict (kitchen placed in NE on wide plot)
    sp_v, v_v, w_v, op_v = compile_arrangement_level(
        level=lv,
        space_specs=[
            {"space_id": "living", "label": "Living", "room_type": "living", "polygon_mm": [(2000, 2000), (6000, 2000), (6000, 6000), (2000, 6000)]},
            {"space_id": "kitchen", "label": "Kitchen", "room_type": "kitchen", "polygon_mm": [(6000, 6000), (10000, 6000), (10000, 10000), (6000, 10000)]},
        ],
        door_pairs=[("living", "kitchen", "room_door")],
        registry=reg,
    )
    ext_w = next(w for w in w_v.values() if w.left_space_id == "kitchen" and w.right_space_id is None)
    op_v["kw"] = OpeningHost(opening_id="kw", wall_id=ext_w.wall_id, block_id="W", opening_type="window", width_mm=1200, height_mm=1200)
    vastu_bad = RealizedBIM(levels={"L0": lv}, vertices={"L0": v_v}, walls=w_v, spaces=sp_v, openings=op_v)
    r_vas = verify_vastu_and_daylight(vastu_bad, site=std_site.model_copy(update={"vastu_mode": "strict"}))
    results["vastu_conflict"] = (not r_vas.passed) and any(
        e.code == "VASTU_QUADRANT_ADVISORY" and e.blocking for e in r_vas.errors
    )

    # 6. Stair-vs-furniture clash
    clash_furn = std_bim.model_copy(deep=True)
    if clash_furn.cores and clash_furn.furniture:
        c = next(iter(clash_furn.cores.values()))
        f = next(iter(clash_furn.furniture.values()))
        f.x_mm = c.x_mm
        f.y_mm = c.y_mm
        f.level_id = "L0"
    r_clr = verify_clearance_raycast(clash_furn)
    results["clearance_clash"] = not r_clr.passed

    # 7. Over-spanned structural deflection failure
    big_sp = SpaceVolume(
        space_id="hall",
        label="Hall",
        room_type="living",
        level_id="L0",
        polygon_mm=[(0, 0), (24000, 0), (24000, 24000), (0, 24000)],
        area_sqm=576.0,
    )
    r_str = verify_structural_tier1(RealizedBIM(levels={"L0": lv}, spaces={"hall": big_sp}), live_load_kpa=15.0)
    results["structural_deflection"] = (not r_str.passed) and any(
        e.code == "SLAB_BEAM_DEFLECTION_EXCEEDED" for e in r_str.errors
    )

    # 8. 3D Discipline clash
    r_3d = verify_federated_clashes(
        [
            ClashingBox("C1", "STR", (0, 0, 0), (400, 400, 3000)),
            ClashingBox("P1", "MEP", (100, 100, 1000), (300, 300, 1500)),
        ]
    )
    results["clash_3d"] = (not r_3d.passed) and r_3d.blocking_count >= 1
    return results


def run_benchmark_260() -> BenchmarkSummary:
    """Execute 260 multi-topology AEC scenarios (52 x 5 domains) + 8 real adversarial defect gates."""
    t0 = time.perf_counter()
    topos = _build_base_topologies()
    cities = ["bengaluru", "delhi_ncr", "mumbai", "hyderabad", "pune", "us_national_avg"]
    soils = ["normal", "rocky", "normal", "rocky"]

    passed = 0
    domains = {
        "spatial_code": 0,
        "lateral_foundation": 0,
        "mep_boq": 0,
        "clash_astar": 0,
        "terrain_tin": 0,
    }

    for i in range(52):
        _tname, base_bim, base_site = topos[i % len(topos)]
        site = base_site.model_copy(
            update={
                "city_index_key": cities[i % len(cities)],
                "soil_type": soils[i % len(soils)],
                "north_angle_deg": float((i * 15) % 360),
            }
        )

        if verify_spatial_and_code(base_bim, site=site).passed:
            passed += 1
            domains["spatial_code"] += 1
        if (
            verify_lateral_rsa_and_wind(base_bim, site=site).passed
            and verify_foundation_winkler_and_piles(base_bim, site=site).passed
        ):
            passed += 1
            domains["lateral_foundation"] += 1
        if verify_mep_and_fire_tier1(base_bim).passed and estimate_boq_and_carbon(base_bim, site=site).passed:
            passed += 1
            domains["mep_boq"] += 1

        beam = ClashingBox("BM", "STR", (1000, 1000, 2400), (5000 + (i % 4) * 200, 1300, 2900), is_beam=True)
        path = route_mep_3d_astar((2700, 300, 2550), (2700, 2400, 2550), [beam])
        if len(path) >= 3 and verify_federated_clashes([beam]).passed:
            passed += 1
            domains["clash_astar"] += 1

        tin = build_tin_from_points_and_breaklines(
            [(0, 0, 0), (10000, 0, 500 + i * 10), (10000, 10000, 500), (0, 10000, 0), (5000, 5000, 300)]
        )
        if len(tin.triangles) >= 4:
            passed += 1
            domains["terrain_tin"] += 1

    adv = _run_adversarial_defect_gates(topos[1][1], topos[1][2])
    caught = sum(1 for ok in adv.values() if ok)

    return BenchmarkSummary(
        total_scenarios=260,
        passed_scenarios=passed,
        anti_hack_blocked=1 if caught == len(adv) else 0,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        domain_scores={k: f"{v}/52" for k, v in domains.items()},
        adversarial_checks_total=len(adv),
        adversarial_checks_caught=caught,
        adversarial_details=adv,
    )
