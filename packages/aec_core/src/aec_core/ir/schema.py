"""Canonical Enterprise Architectural Semantic IR Models v5.1 (Integer-mm Precision)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

UnitSystem = Literal["metric", "imperial"]
VastuMode = Literal["off", "advisory", "strict"]
DiagonalVastuPolicy = Literal["align_north", "align_plot", "strict_cardinal"]
FinishTier = Literal["economy", "standard", "luxury"]
CurrencyCode = Literal["INR", "USD", "EUR", "GBP"]
SoilType = Literal["normal", "black_cotton", "rocky", "clay_soft", "unknown"]
EdgeKind = Literal["line", "circular_arc", "cubic_spline"]
LockOwner = Literal["human", "agent", "none"]
LockMaskCategory = Literal["geometry", "openings", "materials", "structure", "mep"]
FloorMaterialTag = Literal["marble", "wood", "terrazzo", "tile"]

WALL_OPEN_BAY = "WALL_OPEN_BAY"

StairKind = Literal[
    "straight",
    "quarter_turn",
    "l_shaped",
    "dog_legged",
    "bifurcated",
    "scissor_interlocked",
    "helical",
    "spiral",
]
RoofKind = Literal[
    "flat_parapet",
    "gable",
    "tropical_gable",
    "pitched_hip",
    "shed",
    "butterfly",
    "barrel_vault",
    "diagrid_shell",
    "pergola_modern",
]
ExteriorArchetype = Literal[
    "warm_minimalist",
    "tropical_vernacular",
    "japandi_timber",
    "neo_classical",
    "mediterranean",
    "modern_brutalist",
    "coastal_breeze",
    "contemporary_indian",
]
DesignArchetype = Literal[
    "open_zero_waste",
    "courtyard_atrium",
    "stepped_pavilion",
    "linear_spine",
    "custom_imported",
]
PatchOpKind = Literal[
    "upsert_room",
    "remove_room",
    "wall_drag",
    "toggle_pin",
    "upsert_opening",
    "delete_opening",
    "flip_opening_swing",
    "insert_room",
    "insert_opening",
    "update_style",
    "undo",
    "redo",
    "merge_branch",
]


class ElementLock(BaseModel):
    lock_owner: LockOwner = "none"
    lock_mask: list[LockMaskCategory] = Field(default_factory=list)
    reason: str = ""


class ToolRecoveryError(BaseModel):
    code: str
    blocking: bool = True
    element_id: str = ""
    conflict_ids: list[str] = Field(default_factory=list)
    overlap_mm: int = 0
    valid_hosts: list[str] = Field(default_factory=list)
    suggested_delta_mm: tuple[int, int, int] = (0, 0, 0)
    recovery_hint: str


class FastAuditSummary(BaseModel):
    blocking_code_errors: int = 0
    structural_dc_failures: int = 0
    clearance_collisions: int = 0
    soft_warnings: int = 0
    weighted_perf_score: float = 0.0
    max_structural_dc: float = 0.0
    egress_pass: bool = True
    clash_count: int = 0
    elapsed_ms: float = 0.0
    recovery_errors: list[ToolRecoveryError] = Field(default_factory=list)

    def score_tuple(self) -> tuple[int, int, int, int, float]:
        """Lexicographic severity tuple for monotonic Do-No-Harm comparisons."""
        return (
            self.blocking_code_errors,
            self.structural_dc_failures,
            self.clearance_collisions,
            self.soft_warnings,
            -self.weighted_perf_score,
        )


class SceneDiffResult(BaseModel):
    base_rev_id: str
    head_rev_id: str
    committed: bool = True
    added_elements: list[str] = Field(default_factory=list)
    modified_elements: list[str] = Field(default_factory=list)
    removed_elements: list[str] = Field(default_factory=list)
    tier1_audit: FastAuditSummary | None = None


class SetbackOverride(BaseModel):
    front_m: float = 3.0
    rear_m: float = 2.0
    left_m: float = 1.5
    right_m: float = 1.5


class CustomBylawParams(BaseModel):
    max_ground_coverage_pct: float = 65.0
    max_far: float = 2.25
    max_height_m: float = 15.0
    setbacks: SetbackOverride = Field(default_factory=SetbackOverride)


class SiteTerrainTIN(BaseModel):
    crs_epsg: int = 3857
    origin_enu_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    vertices_mm: list[tuple[int, int, int]] = Field(default_factory=list)
    triangles: list[tuple[int, int, int]] = Field(default_factory=list)
    breaklines: list[list[int]] = Field(default_factory=list)
    flood_datum_mm: int = 0
    water_table_z_mm: int | None = None


class GradingOperation(BaseModel):
    op_id: str
    kind: Literal["pad", "cut_slope", "fill_berm", "road_crown"] = "pad"
    polygon_mm: list[tuple[int, int]]
    target_z_mm: int
    batter_slope_h_v: float = 2.0
    cut_volume_m3: float = 0.0
    fill_volume_m3: float = 0.0


class RetainingWall(BaseModel):
    wall_id: str
    polyline_mm: list[tuple[int, int]]
    base_z_mm: int
    top_z_mm: int
    stem_thickness_mm: int = 300
    toe_mm: int = 600
    heel_mm: int = 1200
    overturning_fs: float = 2.0
    sliding_fs: float = 1.5


class SiteSpec(BaseModel):
    plot_polygon_mm: list[tuple[int, int]]
    frontage_edge_index: int = 0
    additional_road_edges: list[int] = Field(default_factory=list)
    north_angle_deg: float = 0.0
    road_width_m: float = 9.0
    dcr_pack_id: str = "in_bbmp_res"
    custom_bylaws: CustomBylawParams | None = None
    num_floors: int = 2
    basement_levels: int = 0
    floor_to_floor_mm: int = 3150
    floor_heights_mm: dict[int, int] = Field(default_factory=dict)
    vastu_mode: VastuMode = "advisory"
    diagonal_vastu_policy: DiagonalVastuPolicy = "align_plot"
    soil_type: SoilType = "normal"
    finish_tier: FinishTier = "standard"
    currency: CurrencyCode = "INR"
    city_index_key: str = "bengaluru"
    unit_system: UnitSystem = "metric"
    target_budget: float | None = None
    exterior_style: str = "contemporary"
    preferred_theme_hint: str | None = None
    climate_zone: str = "tropical_moderate"
    has_stilt_parking: bool = False
    include_garden: bool = True
    terrain: SiteTerrainTIN | None = None
    grading_ops: list[GradingOperation] = Field(default_factory=list)
    retaining_walls: list[RetainingWall] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _compat_code_id(cls, data: Any) -> Any:
        if isinstance(data, dict):
            d = dict(data)
            if "code_id" in d and "dcr_pack_id" not in d:
                d["dcr_pack_id"] = d.pop("code_id")
            else:
                d.pop("code_id", None)
            return d
        return data

    @property
    def code_id(self) -> str:
        return self.dcr_pack_id

    @code_id.setter
    def code_id(self, value: str) -> None:
        self.dcr_pack_id = value


class RoomIntent(BaseModel):
    room_id: str
    label: str
    room_type: str
    floor_index: int = 0
    level_band_id: str | None = None
    z_span_levels: int = 1
    target_area_sqm: float
    min_width_m: float = 2.4
    preferred_zone: str | None = None
    adjacent_to: list[str] = Field(default_factory=list)
    adjacent_room_ids: list[str] = Field(default_factory=list)
    avoid_adjacent_room_ids: list[str] = Field(default_factory=list)
    open_link_ids: list[str] = Field(default_factory=list)
    requires_exterior_light: bool = True
    quiet_side: bool = False
    pinned: bool = False
    preferred_rect_u: tuple[int, int, int, int] | None = None
    exact_pin_rect: bool = False

    @model_validator(mode="after")
    def _sync_adjacency_fields(self) -> RoomIntent:
        if self.adjacent_to and not self.adjacent_room_ids:
            self.adjacent_room_ids = list(self.adjacent_to)
        elif self.adjacent_room_ids and not self.adjacent_to:
            self.adjacent_to = list(self.adjacent_room_ids)
        return self


class IntentGraph(BaseModel):
    project_name: str = "Custom Residence"
    bhk: int = 3
    preset_style: str = "contemporary_indian"
    stair_preference: StairKind = "dog_legged"
    rooms: dict[str, RoomIntent] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _compat_spaces_alias(cls, data: Any) -> Any:
        if isinstance(data, dict):
            d = dict(data)
            if "spaces" in d and "rooms" not in d:
                d["rooms"] = d.pop("spaces")
            else:
                d.pop("spaces", None)
            return d
        return data

    @property
    def spaces(self) -> dict[str, RoomIntent]:
        return self.rooms


class LevelBand(BaseModel):
    level_id: str
    floor_index: int
    label: str
    z_base_mm: int
    z_top_mm: int
    slab_thickness_mm: int = 150
    is_basement: bool = False
    is_refuge: bool = False


class DCELVertex(BaseModel):
    vertex_id: str
    x_mm: int
    y_mm: int


class WallSegment(BaseModel):
    wall_id: str
    semantic_slug: str = ""
    level_id: str = "L0"
    v_start: str
    v_end: str
    kind: EdgeKind = "line"
    arc_center_mm: tuple[int, int] | None = None
    arc_radius_mm: int | None = None
    arc_ccw: bool = True
    spline_ctrl_mm: list[tuple[int, int]] = Field(default_factory=list)
    z_min_mm: int = 0
    z_max_mm: int = 3150
    left_space_id: str | None = None
    right_space_id: str | None = None
    thickness_mm: int = 230
    wall_type: Literal[
        "exterior",
        "interior_load",
        "partition",
        "parapet",
        "open_bay",
        "earth_retaining",
        "walkout_exposed",
        "curtain_wall",
        "fire_rated",
    ] = "partition"
    assembly_id: str = "WALL_INT_115"
    fire_rating_hr: float = 0.0
    length_mm: int = 0
    pinned_by_user: bool = False
    split_from_id: str | None = None
    lock: ElementLock = Field(default_factory=ElementLock)

    @model_validator(mode="after")
    def _sync_open_bay_assembly(self) -> WallSegment:
        if self.wall_type == "open_bay" and self.assembly_id == "WALL_INT_115":
            self.assembly_id = WALL_OPEN_BAY
        elif self.assembly_id == WALL_OPEN_BAY and self.wall_type == "partition":
            self.wall_type = "open_bay"
        return self


class OpeningHost(BaseModel):
    opening_id: str
    semantic_slug: str = ""
    wall_id: str
    block_id: str
    opening_type: Literal[
        "main_door",
        "room_door",
        "bath_door",
        "sliding_door",
        "fire_door",
        "window",
        "ventilator",
    ] = "room_door"
    u_pos: float = 0.5
    width_mm: int = 900
    height_mm: int = 2100
    sill_mm: int = 0
    swing_sign: int = 1
    schedule_tag: str | None = None
    pinned_by_user: bool = False
    connects_spaces: list[str] = Field(default_factory=list)
    lock: ElementLock = Field(default_factory=ElementLock)


class CurtainWallAssembly(BaseModel):
    cw_id: str
    wall_id: str
    u_panels: int = 4
    v_panels: int = 2
    mullion_width_mm: int = 60
    mullion_depth_mm: int = 150
    spandrel_rows: list[int] = Field(default_factory=list)
    operable_cells: list[tuple[int, int]] = Field(default_factory=list)
    has_2h_perimeter_firestop: bool = True
    shading_fin_depth_mm: int = 0


class SpaceVolume(BaseModel):
    space_id: str
    semantic_slug: str = ""
    label: str
    room_type: str
    level_id: str = "L0"
    floor_index: int = 0
    z_min_mm: int = 0
    z_max_mm: int = 3150
    polygon_mm: list[tuple[int, int]]
    wall_ids: list[str] = Field(default_factory=list)
    area_sqm: float = 0.0
    min_inscribed_width_mm: int = 0
    vastu_zone: str = "CENTER"
    preferred_zone: str | None = None
    material_tag: str = "plaster_warm"
    is_exterior_lit: bool = True
    is_wet_room: bool = False
    pinned_by_user: bool = False
    lock: ElementLock = Field(default_factory=ElementLock)


class SlabVoid(BaseModel):
    void_id: str
    level_id: str
    polygon_mm: list[tuple[int, int]]
    reason: Literal["stairwell", "elevator_shaft", "ots", "double_height", "ramp", "mep_shaft"]


class ColumnNode(BaseModel):
    col_id: str
    semantic_slug: str = ""
    x_mm: int
    y_mm: int
    width_mm: int = 300
    depth_mm: int = 300
    z_min_mm: int = 0
    z_max_mm: int = 3150
    floors: list[int] = Field(default_factory=lambda: [0])
    lock: ElementLock = Field(default_factory=ElementLock)


class RampElement(BaseModel):
    ramp_id: str
    path_pts_mm: list[tuple[int, int]]
    width_mm: int = 3600
    z_start_mm: int = 0
    z_end_mm: int = -3000
    transition_len_mm: int = 2500
    max_grade_pct: float = 12.5


class CoreAssembly(BaseModel):
    core_id: str
    kind: Literal["stair", "elevator", "combined_core"] = "stair"
    stair_kind: StairKind = "dog_legged"
    x_mm: int
    y_mm: int
    width_mm: int
    length_mm: int
    floors: list[int] = Field(default_factory=list)
    riser_mm: int = 175
    tread_mm: int = 275
    num_risers: int = 18
    fire_rating_hr: float = 2.0
    pressurized: bool = False
    clockwise: bool = True


class RoofZone(BaseModel):
    roof_id: str
    kind: RoofKind = "pitched_hip"
    footprint_mm: list[tuple[int, int]]
    holes_mm: list[list[tuple[int, int]]] = Field(default_factory=list)
    edge_pitches_deg: list[float] = Field(default_factory=list)
    base_z_mm: int = 6300
    ridge_height_mm: int = 1800
    overhang_mm: int = 450
    drainage_slope_ratio: float = 0.0125


class RoofFace3D(BaseModel):
    vertices_mm: list[tuple[float, float, float]] = Field(default_factory=list)
    material_tag: Literal["roof_tile", "roof_metal", "roof_concrete", "fascia", "pergola_wood"] = "roof_tile"
    color_hex: str = "#8C4A32"


class RoofAssembly(BaseModel):
    roof_type: RoofKind = "flat_parapet"
    overhang_mm: int = 0
    ridge_height_mm: int = 0
    base_elevation_mm: int = 0
    footprint_polygon_mm: list[tuple[int, int]] = Field(default_factory=list)
    void_cutouts_mm: list[list[tuple[int, int]]] = Field(default_factory=list)
    faces: list[RoofFace3D] = Field(default_factory=list)


class LandscapeFeature(BaseModel):
    feature_id: str
    kind: Literal["lawn", "tree", "paver_driveway", "compound_gate", "planter"]
    x_mm: int
    y_mm: int
    width_mm: int
    depth_mm: int
    height_mm: int = 100
    rotation_deg: float = 0.0
    color_hex: str = "#4D7C4F"
    polygon_mm: list[tuple[int, int]] = Field(default_factory=list)


class ArchitecturalTheme(BaseModel):
    theme_id: str = "warm_modern"
    style_name: str = "Warm Contemporary"
    roof_type: RoofKind = "flat_parapet"
    exterior_wall_color: str = "#EFEAE1"
    accent_cladding_color: str = "#9E6B43"
    interior_wall_color: str = "#FAF7F2"
    floor_material: FloorMaterialTag = "marble"
    trim_color: str = "#27272A"
    light_warmth_kelvin: int = 3000
    materialx_profile_id: str = "matx_warm_limewash"
    rationale: str = ""
    source: Literal["architect_reasoner", "photo_extract", "prompt_override", "default"] = "architect_reasoner"


class ExteriorFacadeSpec(BaseModel):
    source: Literal["auto", "user_edit", "ai_designer", "photo_extract"] = "auto"
    architectural_style: ExteriorArchetype = "warm_minimalist"
    plinth_height_mm: int = 450
    plinth_color_hex: str = "#475569"
    wall_render_hex: str = "#EFEAE1"
    secondary_facade_hex: str = "#D6CFC3"
    cladding_material: Literal[
        "none",
        "fluted_wood",
        "natural_stone",
        "exposed_brick",
        "charcoal_louvers",
        "terracotta_jali",
    ] = "fluted_wood"
    window_frame_color: str = "#27272A"
    window_mullion_style: Literal[
        "single_casement",
        "double_mullion",
        "grid_colonial",
        "corner_picture",
    ] = "double_mullion"
    sunshade_chajja_mm: int = 450
    stringcourse_bands: bool = True
    entry_canopy: bool = True
    parapet_style: Literal[
        "solid_coped",
        "glass_balustrade",
        "pergola_railing",
        "perforated_jali",
    ] = "glass_balustrade"
    compound_wall_style: Literal[
        "minimal_plaster",
        "timber_slat_gate",
        "stone_pillar_lantern",
    ] = "timber_slat_gate"
    exterior_lighting_warmth_k: int = 2700


class RoomInteriorSpec(BaseModel):
    source: Literal["auto", "user_edit", "ai_designer"] = "auto"
    style_preset: str = "warm_minimalist"
    floor_finish: Literal[
        "marble",
        "wood_plank",
        "herringbone_oak",
        "terrazzo",
        "matte_tile",
        "granite",
    ] = "marble"
    wall_paint_hex: str = "#F7F4EE"
    accent_wall_treatment: Literal[
        "none",
        "fluted_oak",
        "stone_vein",
        "wainscoting",
        "pastel_limewash",
        "charcoal_panel",
    ] = "none"
    accent_color_hex: str = "#9E6B43"
    ceiling_design: Literal[
        "flush",
        "gypsum_cove_led",
        "timber_rafters",
        "coffered_tray",
    ] = "gypsum_cove_led"
    cabinetry_finish_hex: str = "#6E4F37"
    upholstery_hex: str = "#7E8994"
    metal_hardware_hex: str = "#B48A4E"
    lighting_temp_k: int = 3000
    include_planter: bool = True
    include_rug: bool = True
    include_curtains: bool = True


class RoomRationale(BaseModel):
    space_id: str
    placement_reason: str
    daylight_reason: str
    ventilation_note: str
    vastu_or_acoustic_note: str = ""


class SpaceEfficiencyReport(BaseModel):
    net_carpet_area_sqm: float
    circulation_corridor_sqm: float
    circulation_ratio_pct: float
    wet_wall_shared_count: int
    space_saving_strategies: list[str] = Field(default_factory=list)
    efficiency_score: int = 85


class AgentTraceStep(BaseModel):
    agent_role: str
    provider_id: str
    model_used: str
    summary: str
    key_decisions: list[str] = Field(default_factory=list)
    duration_ms: int = 0
    fallback_used: bool = False


class StructuralGridLine(BaseModel):
    grid_id: str
    axis: Literal["X", "Y"]
    label: str
    coord_mm: int
    is_primary: bool = True


class BeamSegment(BaseModel):
    beam_id: str
    floor_index: int
    x1_mm: int
    y1_mm: int
    x2_mm: int
    y2_mm: int
    width_mm: int = 230
    depth_mm: int = 400
    span_mm: int = 0
    is_transfer: bool = False
    label: str = "PB-230x400"


class FootingPad(BaseModel):
    footing_id: str
    col_id: str
    x_mm: int
    y_mm: int
    width_mm: int
    depth_mm: int
    thickness_mm: int = 450
    polygon_mm: list[tuple[int, int]] = Field(default_factory=list)
    is_eccentric: bool = False
    is_combined: bool = False
    soil_system: str = "isolated_pad"


class PlumbingNode(BaseModel):
    node_id: str
    floor_index: int
    room_id: str
    kind: Literal[
        "wc",
        "basin",
        "shower",
        "sink",
        "soil_stack",
        "waste_stack",
        "cw_riser",
        "inspection_chamber",
        "rwh_pit",
        "sump",
    ]
    x_mm: int
    y_mm: int
    label: str = ""


class PlumbingPipe(BaseModel):
    pipe_id: str
    floor_index: int
    system: Literal["sewer", "waste", "cold_water", "rainwater"]
    x1_mm: int
    y1_mm: int
    x2_mm: int
    y2_mm: int
    diameter_mm: int = 110
    is_horizontal_transfer: bool = False
    slope: str = ""
    sunken_slab_mm: int = 0


class ElectricalNode(BaseModel):
    node_id: str
    floor_index: int
    room_id: str
    kind: Literal["db_panel", "switchboard", "light", "fan", "socket_6a", "socket_16a", "ac_20a"]
    circuit_id: str
    x_mm: int
    y_mm: int
    height_mm: int = 1200
    label: str = ""


class ElectricalCircuit(BaseModel):
    circuit_id: str
    floor_index: int
    kind: Literal["lighting", "power_6a", "power_16a", "ac_20a"]
    point_count: int
    points_mm: list[tuple[int, int]] = Field(default_factory=list)


class JoineryScheduleRow(BaseModel):
    tag: str
    opening_type: str
    block_id: str
    width_mm: int
    height_mm: int
    sill_mm: int
    material_spec: str
    rooms: list[str] = Field(default_factory=list)
    floor_counts: dict[str, int] = Field(default_factory=dict)
    total_count: int
    total_area_sqm: float


class ElectricalSummary(BaseModel):
    total_light_points: int = 0
    total_fan_points: int = 0
    total_socket_6a: int = 0
    total_socket_16a: int = 0
    total_ac_20a: int = 0
    total_switchboards: int = 0
    total_circuits: int = 0
    db_count: int = 0


class EngineeringPackage(BaseModel):
    structural_grids: list[StructuralGridLine] = Field(default_factory=list)
    beams: list[BeamSegment] = Field(default_factory=list)
    footings: list[FootingPad] = Field(default_factory=list)
    soil_advisory: str = ""
    plumbing_nodes: list[PlumbingNode] = Field(default_factory=list)
    plumbing_pipes: list[PlumbingPipe] = Field(default_factory=list)
    sunken_transfer_rooms: list[str] = Field(default_factory=list)
    electrical_nodes: list[ElectricalNode] = Field(default_factory=list)
    electrical_circuits: list[ElectricalCircuit] = Field(default_factory=list)
    electrical_summary: ElectricalSummary = Field(default_factory=ElectricalSummary)
    joinery_schedule: list[JoineryScheduleRow] = Field(default_factory=list)
    opening_tags: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _compat_aliases(cls, data: Any) -> Any:
        if isinstance(data, dict):
            d = dict(data)
            if "s_grid" in d and "structural_grids" not in d:
                d["structural_grids"] = d.pop("s_grid")
            if "structural_beams" in d and "beams" not in d:
                d["beams"] = d.pop("structural_beams")
            if "plumbing_runs" in d and "plumbing_pipes" not in d:
                d["plumbing_pipes"] = d.pop("plumbing_runs")
            return d
        return data

    @property
    def s_grid(self) -> list[StructuralGridLine]:
        return self.structural_grids

    @property
    def structural_beams(self) -> list[BeamSegment]:
        return self.beams

    @property
    def plumbing_runs(self) -> list[PlumbingPipe]:
        return self.plumbing_pipes


class PatchAction(BaseModel):
    """Atomic mid-task modification contract preserving pinned geometry & CAS revisions."""

    op: PatchOpKind
    target_id: str = ""
    level_id: str = "L0"
    branch_id: str = "main"
    expected_revision_id: int | None = None
    expected_rev_sha256: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""


class FurnitureItem(BaseModel):
    item_id: str
    space_id: str
    level_id: str = "L0"
    category: Literal[
        "sofa",
        "coffee_table",
        "media_console",
        "bed_queen",
        "wardrobe",
        "dining_table",
        "kitchen_counter",
        "wc",
        "vanity",
        "shower",
        "desk",
        "stair_flight",
        "kitchen_island",
        "espresso_bar",
        "cafe_table",
        "conference_table",
        "workstation",
        "reception_desk",
        "bookshelf",
        "nightstand",
    ]
    label: str = ""
    x_mm: int
    y_mm: int
    z_mm: int = 0
    width_mm: int
    depth_mm: int
    height_mm: int = 750
    rotation_deg: float = 0.0
    color_hex: str = "#8B6F4E"
    lock: ElementLock = Field(default_factory=ElementLock)


class ExteriorFeature(BaseModel):
    feature_id: str
    kind: Literal[
        "balcony",
        "terrace",
        "portico",
        "louver_fin",
        "parapet",
        "compound_wall",
        "driveway",
        "tree_canopy",
        "water_feature",
    ]
    level_id: str = "L0"
    x_mm: int
    y_mm: int
    z_mm: int = 0
    width_mm: int = 1200
    depth_mm: int = 1200
    height_mm: int = 1050
    rotation_deg: float = 0.0
    color_hex: str = "#CBD5E1"
    label: str = ""


class LightingFixture(BaseModel):
    fixture_id: str
    space_id: str
    level_id: str = "L0"
    kind: Literal["ambient_downlight", "pendant_dining", "task_under_cabinet", "facade_sconce"] = "ambient_downlight"
    x_mm: int
    y_mm: int
    z_mm: int = 2950
    wattage_w: float = 12.0
    lumens: float = 1100.0
    kelvin: int = 3000


class MEPFixtureRun(BaseModel):
    mep_id: str
    space_id: str
    level_id: str = "L0"
    kind: Literal["plumbing_stack", "electrical_db", "hvac_cassette", "sprinkler_head"]
    x_mm: int
    y_mm: int
    z_mm: int = 2800
    capacity_label: str = ""
    flow_lps: float = 0.0
    cooling_cfm: float = 0.0
    power_kw: float = 0.0


class DesignConcept(BaseModel):
    concept_id: str
    title: str
    strategy: str
    theme_id: str
    built_up_sqm: float
    estimated_cost: float
    currency: CurrencyCode = "INR"
    carpet_efficiency_pct: float = 78.0
    daylight_sda_pct: float = 65.0
    embodied_carbon_tco2e: float = 0.0
    vastu_score_pct: float = 80.0
    blocking_issues: int = 0
    highlight_pros: list[str] = Field(default_factory=list)
    tradeoff_notes: list[str] = Field(default_factory=list)


class ConceptComparison(BaseModel):
    concepts: list[DesignConcept] = Field(default_factory=list)
    recommended_id: str = ""


class BranchState(BaseModel):
    branch_id: str
    head_rev_sha256: str = ""
    protected: bool = False
    lease_owner: str | None = None
    lease_expires_at_utc: str | None = None


class AuditEventRecord(BaseModel):
    seq_no: int = 0
    event_id: str
    tenant_id: str = "local"
    project_id: str
    branch_id: str
    rev_sha256: str
    parent_rev_sha256: str = ""
    actor_type: Literal["human", "agent", "api_key"] = "agent"
    actor_sub: str = "local-user"
    agent_model_id: str = ""
    tool_name: str
    args_sha256: str
    diff_sha256: str = ""
    verifier_score_tuple: list[float] = Field(default_factory=list)
    decision: Literal[
        "committed",
        "rejected_cas",
        "rejected_dnh",
        "pin_conflict",
        "approved_pe",
    ] = "committed"
    ts_utc: str
    prev_event_hash: str = ""
    event_hash: str = ""
    signature_b64: str = ""


class RealizedBIM(BaseModel):
    schema_version: str = "5.1.0"
    revision_id: int = 1
    rev_sha256: str = ""
    branch_id: str = "main"
    preset_used: str = "vastu_optimal"
    archetype: str = "stepped_pavilion"
    dominant_axis_deg: float = 0.0
    buildable_envelope_mm: list[tuple[int, int]] = Field(default_factory=list)
    levels: dict[str, LevelBand] = Field(default_factory=dict)
    spaces: dict[str, SpaceVolume] = Field(default_factory=dict)
    vertices: dict[str, dict[str, DCELVertex]] = Field(default_factory=dict)
    walls: dict[str, WallSegment] = Field(default_factory=dict)
    openings: dict[str, OpeningHost] = Field(default_factory=dict)
    curtain_walls: dict[str, CurtainWallAssembly] = Field(default_factory=dict)
    slab_voids: dict[str, SlabVoid] = Field(default_factory=dict)
    columns: dict[str, ColumnNode] = Field(default_factory=dict)
    ramps: dict[str, RampElement] = Field(default_factory=dict)
    cores: dict[str, CoreAssembly] = Field(default_factory=dict)
    roofs: dict[str, RoofZone] = Field(default_factory=dict)
    roof_assembly: RoofAssembly | None = None
    furniture: dict[str, FurnitureItem] = Field(default_factory=dict)
    exterior_features: dict[str, ExteriorFeature] = Field(default_factory=dict)
    landscape_features: list[LandscapeFeature] = Field(default_factory=list)
    lighting: dict[str, LightingFixture] = Field(default_factory=dict)
    mep_runs: dict[str, MEPFixtureRun] = Field(default_factory=dict)
    theme: ArchitecturalTheme = Field(default_factory=ArchitecturalTheme)
    exterior_spec: ExteriorFacadeSpec = Field(default_factory=ExteriorFacadeSpec)
    room_interiors: dict[str, RoomInteriorSpec] = Field(default_factory=dict)
    rationales: dict[str, RoomRationale] = Field(default_factory=dict)
    engineering_package: EngineeringPackage | None = None
    boq_summary: dict[str, Any] = Field(default_factory=dict)
    efficiency_notes: list[str] = Field(default_factory=list)
    efficiency_report: SpaceEfficiencyReport | None = None
    agent_traces: list[AgentTraceStep] = Field(default_factory=list)
    semantic_to_uuid: dict[str, str] = Field(default_factory=dict)
    last_audit: FastAuditSummary | None = None
    scale_calibrated: bool = True
    source_origin: str = "synthesized"


def sync_exterior_spec_from_theme(
    theme: ArchitecturalTheme,
    existing: ExteriorFacadeSpec | None = None,
) -> ExteriorFacadeSpec:
    """Derive an articulated ExteriorFacadeSpec from ArchitecturalTheme without discarding edits."""
    tid = (theme.theme_id or "").lower()
    style: ExteriorArchetype = "warm_minimalist"
    cladding: Literal[
        "none",
        "fluted_wood",
        "natural_stone",
        "exposed_brick",
        "charcoal_louvers",
        "terracotta_jali",
    ] = "fluted_wood"
    plinth = "#475569"
    mullion: Literal["single_casement", "double_mullion", "grid_colonial", "corner_picture"] = "double_mullion"
    parapet: Literal["solid_coped", "glass_balustrade", "pergola_railing", "perforated_jali"] = "glass_balustrade"
    chajja = 450

    if "tropical" in tid or "kerala" in tid or "terracotta" in tid:
        style = "tropical_vernacular"
        cladding = "exposed_brick" if "terracotta" in tid else "fluted_wood"
        plinth = "#57483D"
        chajja = 600
        parapet = "perforated_jali"
    elif "desert" in tid or "sandstone" in tid or "pergola" in tid:
        style = "contemporary_indian"
        cladding = "natural_stone"
        plinth = "#6B5744"
        chajja = 550
        parapet = "pergola_railing"
    elif "urban" in tid or "compact" in tid or "brutalist" in tid:
        style = "modern_brutalist"
        cladding = "charcoal_louvers"
        plinth = "#334155"
        mullion = "corner_picture"
        chajja = 300
    elif "alpine" in tid or "biophilic" in tid or "japandi" in tid:
        style = "japandi_timber"
        cladding = "fluted_wood"
        plinth = "#4A423B"
        mullion = "grid_colonial" if "alpine" in tid else "double_mullion"
        chajja = 550

    if existing is not None and existing.source != "auto":
        return existing
    return ExteriorFacadeSpec(
        source="auto",
        architectural_style=style,
        plinth_height_mm=450,
        plinth_color_hex=plinth,
        wall_render_hex=theme.exterior_wall_color or "#EFEAE1",
        secondary_facade_hex=theme.accent_cladding_color or "#9E6B43",
        cladding_material=cladding,
        window_frame_color=theme.trim_color or "#27272A",
        window_mullion_style=mullion,
        sunshade_chajja_mm=chajja,
        stringcourse_bands=True,
        entry_canopy=True,
        parapet_style=parapet,
        compound_wall_style="stone_pillar_lantern"
        if style in ("tropical_vernacular", "contemporary_indian")
        else "timber_slat_gate",
        exterior_lighting_warmth_k=theme.light_warmth_kelvin or 2850,
    )


def seed_room_interiors_from_bim(bim: RealizedBIM) -> dict[str, RoomInteriorSpec]:
    """Assign bespoke RoomInteriorSpec palettes tailored to each SpaceVolume without dropping edits."""
    theme = bim.theme
    ext = bim.exterior_spec
    base_floor: Literal["marble", "wood_plank", "herringbone_oak", "terrazzo", "matte_tile", "granite"] = (
        "wood_plank"
        if theme.floor_material == "wood"
        else ("terrazzo" if theme.floor_material == "terrazzo" else ("matte_tile" if theme.floor_material == "tile" else "marble"))
    )
    style = ext.architectural_style if ext else "warm_minimalist"
    accent_wood = "#8B5E3C" if style != "modern_brutalist" else "#475569"
    warm_k = theme.light_warmth_kelvin or 3000

    valid_ids = set(bim.spaces.keys())
    out: dict[str, RoomInteriorSpec] = {
        rid: spec for rid, spec in (bim.room_interiors or {}).items() if rid in valid_ids
    }
    for sid, sp in bim.spaces.items():
        if sid in out:
            continue
        rt = sp.room_type
        if rt in ("living", "foyer", "reception", "cafe"):
            out[sid] = RoomInteriorSpec(
                style_preset=style,
                floor_finish="marble" if base_floor != "wood_plank" else "herringbone_oak",
                wall_paint_hex=theme.interior_wall_color or "#F7F4EE",
                accent_wall_treatment="fluted_oak"
                if style in ("warm_minimalist", "japandi_timber", "tropical_vernacular")
                else "stone_vein",
                accent_color_hex=ext.secondary_facade_hex or accent_wood,
                ceiling_design="gypsum_cove_led",
                cabinetry_finish_hex="#5C402C",
                upholstery_hex="#64748B" if style == "modern_brutalist" else "#8A7968",
                metal_hardware_hex="#B48A4E",
                lighting_temp_k=warm_k,
                include_planter=True,
                include_rug=True,
                include_curtains=True,
            )
        elif rt in ("master_bedroom", "bedroom", "study", "office"):
            out[sid] = RoomInteriorSpec(
                style_preset=style,
                floor_finish="herringbone_oak" if rt == "master_bedroom" else "wood_plank",
                wall_paint_hex="#F5F0E8" if rt == "master_bedroom" else "#F2F4F7",
                accent_wall_treatment="fluted_oak" if rt == "master_bedroom" else "pastel_limewash",
                accent_color_hex="#7A5638" if rt == "master_bedroom" else "#6E8577",
                ceiling_design="gypsum_cove_led" if rt == "master_bedroom" else "flush",
                cabinetry_finish_hex="#DFD8CD" if rt not in ("study", "office") else "#6E4F37",
                upholstery_hex="#52606D" if rt == "master_bedroom" else "#8D99AE",
                metal_hardware_hex="#B48A4E",
                lighting_temp_k=max(2700, warm_k - 150),
                include_planter=(rt in ("master_bedroom", "study")),
                include_rug=(rt == "master_bedroom"),
                include_curtains=True,
            )
        elif rt in ("bathroom", "wc", "utility"):
            out[sid] = RoomInteriorSpec(
                style_preset=style,
                floor_finish="matte_tile",
                wall_paint_hex="#F1F5F9",
                accent_wall_treatment="stone_vein" if rt == "bathroom" else "none",
                accent_color_hex="#94A3B8",
                ceiling_design="flush",
                cabinetry_finish_hex="#6E4F37",
                upholstery_hex="#94A3B8",
                metal_hardware_hex="#CBD5E1",
                lighting_temp_k=4000,
                include_planter=False,
                include_rug=False,
                include_curtains=False,
            )
        elif rt in ("kitchen", "dining"):
            out[sid] = RoomInteriorSpec(
                style_preset=style,
                floor_finish="granite" if rt == "kitchen" else base_floor,
                wall_paint_hex="#FAF7F2",
                accent_wall_treatment="wainscoting" if rt == "dining" else "none",
                accent_color_hex=ext.secondary_facade_hex or "#8B5E3C",
                ceiling_design="timber_rafters"
                if (rt == "dining" and style in ("tropical_vernacular", "japandi_timber"))
                else "flush",
                cabinetry_finish_hex="#D6CFC3" if rt == "kitchen" else "#6D4C35",
                upholstery_hex="#7C6E63",
                metal_hardware_hex="#27272A",
                lighting_temp_k=3500 if rt == "kitchen" else warm_k,
                include_planter=(rt == "dining"),
                include_rug=(rt == "dining"),
                include_curtains=(rt == "dining"),
            )
        else:
            out[sid] = RoomInteriorSpec(
                style_preset=style,
                floor_finish=base_floor,
                wall_paint_hex=theme.interior_wall_color or "#F7F4EE",
                accent_wall_treatment="none",
                accent_color_hex=accent_wood,
                ceiling_design="flush",
                lighting_temp_k=warm_k,
                include_planter=False,
                include_rug=False,
                include_curtains=False,
            )
    return out
