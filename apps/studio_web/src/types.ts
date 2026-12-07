export type UnitSystem = 'metric' | 'imperial';
export type VastuMode = 'off' | 'advisory' | 'strict';
export type DiagonalVastuPolicy = 'align_north' | 'align_plot' | 'strict_cardinal';
export type FinishTier = 'economy' | 'standard' | 'luxury';
export type CurrencyCode = 'INR' | 'USD' | 'EUR' | 'GBP';
export type SoilType = 'normal' | 'black_cotton' | 'rocky' | 'clay_soft' | 'unknown';
export type RoofType =
  | 'flat_parapet'
  | 'gable'
  | 'tropical_gable'
  | 'pitched_hip'
  | 'shed'
  | 'butterfly'
  | 'barrel_vault'
  | 'diagrid_shell'
  | 'pergola_modern';
export type FloorMaterialTag = 'marble' | 'wood' | 'terrazzo' | 'tile';
export type EdgeKind = 'line' | 'circular_arc' | 'cubic_spline';
export type LockOwner = 'human' | 'agent' | 'none';
export type LockMaskCategory = 'geometry' | 'openings' | 'materials' | 'structure' | 'mep';

export interface ElementLock {
  lock_owner: LockOwner;
  lock_mask: LockMaskCategory[];
  reason?: string;
}

export interface SetbackOverride {
  front_m: number;
  rear_m: number;
  left_m: number;
  right_m: number;
}

export interface CustomBylawParams {
  max_ground_coverage_pct: number;
  max_far: number;
  max_height_m: number;
  setbacks: SetbackOverride;
}

export interface SiteSpec {
  plot_polygon_mm: [number, number][];
  frontage_edge_index: number;
  additional_road_edges: number[];
  north_angle_deg: number;
  road_width_m: number;
  dcr_pack_id: string;
  custom_bylaws?: CustomBylawParams | null;
  num_floors: number;
  basement_levels?: number;
  floor_to_floor_mm: number;
  floor_heights_mm?: Record<string, number>;
  vastu_mode: VastuMode;
  diagonal_vastu_policy: DiagonalVastuPolicy;
  soil_type: SoilType;
  finish_tier: FinishTier;
  currency: CurrencyCode;
  city_index_key: string;
  unit_system: UnitSystem;
  target_budget?: number | null;
  exterior_style?: string;
  preferred_theme_hint?: string | null;
  climate_zone?: string;
  has_stilt_parking: boolean;
  include_garden: boolean;
}

export interface RoomIntent {
  room_id: string;
  label: string;
  room_type: string;
  floor_index: number;
  level_band_id?: string | null;
  z_span_levels?: number;
  target_area_sqm: number;
  min_width_m: number;
  preferred_zone?: string | null;
  adjacent_to?: string[];
  adjacent_room_ids?: string[];
  requires_exterior_light: boolean;
  quiet_side?: boolean;
  pinned: boolean;
}

export interface IntentGraph {
  project_name: string;
  bhk?: number;
  preset_style?: string;
  stair_preference?: string;
  rooms: Record<string, RoomIntent>;
  notes: string[];
}

export interface LevelBand {
  level_id: string;
  floor_index: number;
  label: string;
  z_base_mm: number;
  z_top_mm: number;
  slab_thickness_mm: number;
  is_basement?: boolean;
  is_refuge?: boolean;
}

export interface DCELVertex {
  vertex_id: string;
  x_mm: number;
  y_mm: number;
}

export interface WallSegment {
  wall_id: string;
  semantic_slug?: string;
  level_id: string;
  v_start: string;
  v_end: string;
  kind?: EdgeKind;
  arc_center_mm?: [number, number] | null;
  arc_radius_mm?: number | null;
  arc_ccw?: boolean;
  spline_ctrl_mm?: [number, number][];
  z_min_mm: number;
  z_max_mm: number;
  left_space_id?: string | null;
  right_space_id?: string | null;
  thickness_mm: number;
  wall_type:
    | 'exterior'
    | 'interior_load'
    | 'partition'
    | 'parapet'
    | 'open_bay'
    | 'earth_retaining'
    | 'walkout_exposed'
    | 'curtain_wall'
    | 'fire_rated';
  assembly_id?: string;
  length_mm?: number;
  pinned_by_user: boolean;
  lock?: ElementLock;
}

export interface OpeningHost {
  opening_id: string;
  semantic_slug?: string;
  wall_id: string;
  block_id: string;
  opening_type:
    | 'main_door'
    | 'room_door'
    | 'bath_door'
    | 'sliding_door'
    | 'fire_door'
    | 'window'
    | 'ventilator';
  u_pos: number;
  width_mm: number;
  height_mm: number;
  sill_mm: number;
  swing_sign: number;
  schedule_tag?: string | null;
  pinned_by_user: boolean;
  connects_spaces?: string[];
  lock?: ElementLock;
}

export interface SpaceVolume {
  space_id: string;
  semantic_slug?: string;
  label: string;
  room_type: string;
  level_id: string;
  floor_index: number;
  z_min_mm: number;
  z_max_mm: number;
  polygon_mm: [number, number][];
  wall_ids: string[];
  area_sqm: number;
  min_inscribed_width_mm: number;
  vastu_zone: string;
  preferred_zone?: string | null;
  material_tag?: string;
  is_exterior_lit: boolean;
  is_wet_room: boolean;
  pinned_by_user: boolean;
  lock?: ElementLock;
}

export interface SlabVoid {
  void_id: string;
  level_id: string;
  polygon_mm: [number, number][];
  reason: string;
}

export interface ColumnNode {
  col_id: string;
  semantic_slug?: string;
  x_mm: number;
  y_mm: number;
  width_mm: number;
  depth_mm: number;
  z_min_mm: number;
  z_max_mm: number;
  floors: number[];
}

export interface CoreAssembly {
  core_id: string;
  kind: 'stair' | 'elevator' | 'combined_core';
  stair_kind: string;
  x_mm: number;
  y_mm: number;
  width_mm: number;
  length_mm: number;
  floors: number[];
  riser_mm: number;
  tread_mm: number;
  num_risers: number;
  clockwise: boolean;
}

export interface RoofZone {
  roof_id: string;
  kind: RoofType;
  footprint_mm: [number, number][];
  holes_mm?: [number, number][][];
  base_z_mm: number;
  ridge_height_mm: number;
  overhang_mm: number;
}

export interface RoofFace3D {
  vertices_mm: [number, number, number][];
  material_tag: string;
  color_hex: string;
}

export interface RoofAssembly {
  roof_type: RoofType;
  overhang_mm: number;
  ridge_height_mm: number;
  base_elevation_mm: number;
  footprint_polygon_mm: [number, number][];
  void_cutouts_mm: [number, number][][];
  faces: RoofFace3D[];
}

export interface FurnitureItem {
  item_id: string;
  space_id: string;
  level_id: string;
  category: string;
  label: string;
  x_mm: number;
  y_mm: number;
  z_mm: number;
  width_mm: number;
  depth_mm: number;
  height_mm: number;
  rotation_deg: number;
  color_hex: string;
}

export interface ExteriorFeature {
  feature_id: string;
  kind: string;
  level_id: string;
  x_mm: number;
  y_mm: number;
  z_mm: number;
  width_mm: number;
  depth_mm: number;
  height_mm: number;
  rotation_deg: number;
  color_hex: string;
  label: string;
}

export interface LandscapeFeature {
  feature_id: string;
  kind: 'lawn' | 'tree' | 'paver_driveway' | 'compound_gate' | 'planter';
  x_mm: number;
  y_mm: number;
  width_mm: number;
  depth_mm: number;
  height_mm: number;
  rotation_deg: number;
  color_hex: string;
  polygon_mm: [number, number][];
}

export interface LightingFixture {
  fixture_id: string;
  space_id: string;
  level_id: string;
  kind: 'ambient_downlight' | 'pendant_dining' | 'task_under_cabinet' | 'facade_sconce';
  x_mm: number;
  y_mm: number;
  z_mm: number;
  wattage_w: number;
  lumens: number;
  kelvin: number;
}

export interface MEPFixtureRun {
  mep_id: string;
  space_id: string;
  level_id: string;
  kind: 'plumbing_stack' | 'electrical_db' | 'hvac_cassette' | 'sprinkler_head';
  x_mm: number;
  y_mm: number;
  z_mm: number;
  capacity_label: string;
}

export interface ArchitecturalTheme {
  theme_id: string;
  style_name: string;
  roof_type: RoofType;
  exterior_wall_color: string;
  accent_cladding_color: string;
  interior_wall_color: string;
  floor_material: FloorMaterialTag;
  trim_color: string;
  light_warmth_kelvin: number;
  rationale: string;
  source: string;
}

export type ExteriorArchetype =
  | 'warm_minimalist'
  | 'tropical_vernacular'
  | 'japandi_timber'
  | 'neo_classical'
  | 'mediterranean'
  | 'modern_brutalist'
  | 'coastal_breeze'
  | 'contemporary_indian';

export interface ExteriorFacadeSpec {
  source: 'auto' | 'user_edit' | 'ai_designer' | 'photo_extract';
  architectural_style: ExteriorArchetype;
  plinth_height_mm: number;
  plinth_color_hex: string;
  wall_render_hex: string;
  secondary_facade_hex: string;
  cladding_material:
    | 'none'
    | 'fluted_wood'
    | 'natural_stone'
    | 'exposed_brick'
    | 'charcoal_louvers'
    | 'terracotta_jali';
  window_frame_color: string;
  window_mullion_style: 'single_casement' | 'double_mullion' | 'grid_colonial' | 'corner_picture';
  sunshade_chajja_mm: number;
  stringcourse_bands: boolean;
  entry_canopy: boolean;
  parapet_style: 'solid_coped' | 'glass_balustrade' | 'pergola_railing' | 'perforated_jali';
  compound_wall_style: 'minimal_plaster' | 'timber_slat_gate' | 'stone_pillar_lantern';
  exterior_lighting_warmth_k: number;
}

export interface RoomInteriorSpec {
  source: 'auto' | 'user_edit' | 'ai_designer';
  style_preset: string;
  floor_finish: 'marble' | 'wood_plank' | 'herringbone_oak' | 'terrazzo' | 'matte_tile' | 'granite';
  wall_paint_hex: string;
  accent_wall_treatment:
    | 'none'
    | 'fluted_oak'
    | 'stone_vein'
    | 'wainscoting'
    | 'pastel_limewash'
    | 'charcoal_panel';
  accent_color_hex: string;
  ceiling_design: 'flush' | 'gypsum_cove_led' | 'timber_rafters' | 'coffered_tray';
  cabinetry_finish_hex: string;
  upholstery_hex: string;
  metal_hardware_hex: string;
  lighting_temp_k: number;
  include_planter: boolean;
  include_rug: boolean;
  include_curtains: boolean;
}

export interface RoomRationale {
  space_id: string;
  placement_reason: string;
  daylight_reason: string;
  ventilation_note: string;
  vastu_or_acoustic_note: string;
}

export interface SpaceEfficiencyReport {
  net_carpet_area_sqm: number;
  circulation_corridor_sqm: number;
  circulation_ratio_pct: number;
  wet_wall_shared_count: number;
  space_saving_strategies: string[];
  efficiency_score: number;
}

export interface AgentTraceStep {
  agent_role: string;
  provider_id: string;
  model_used: string;
  summary: string;
  key_decisions: string[];
  duration_ms: number;
  fallback_used: boolean;
}

export interface StructuralGridLine {
  grid_id: string;
  axis: 'X' | 'Y';
  label: string;
  coord_mm: number;
  is_primary: boolean;
}

export interface BeamSegment {
  beam_id: string;
  floor_index: number;
  x1_mm: number;
  y1_mm: number;
  x2_mm: number;
  y2_mm: number;
  width_mm: number;
  depth_mm: number;
  span_mm: number;
  is_transfer: boolean;
  label: string;
}

export interface FootingPad {
  footing_id: string;
  col_id: string;
  x_mm: number;
  y_mm: number;
  width_mm: number;
  depth_mm: number;
  thickness_mm: number;
  polygon_mm: [number, number][];
  is_eccentric: boolean;
  is_combined: boolean;
  soil_system: string;
}

export interface PlumbingNode {
  node_id: string;
  floor_index: number;
  room_id: string;
  kind: string;
  x_mm: number;
  y_mm: number;
  label: string;
}

export interface PlumbingPipe {
  pipe_id: string;
  floor_index: number;
  system: 'sewer' | 'waste' | 'cold_water' | 'rainwater';
  x1_mm: number;
  y1_mm: number;
  x2_mm: number;
  y2_mm: number;
  diameter_mm: number;
  is_horizontal_transfer: boolean;
  slope: string;
  sunken_slab_mm: number;
}

export interface ElectricalNode {
  node_id: string;
  floor_index: number;
  room_id: string;
  kind: string;
  circuit_id: string;
  x_mm: number;
  y_mm: number;
  height_mm: number;
  label: string;
}

export interface ElectricalCircuit {
  circuit_id: string;
  floor_index: number;
  kind: 'lighting' | 'power_6a' | 'power_16a' | 'ac_20a';
  point_count: number;
  points_mm: [number, number][];
}

export interface JoineryScheduleRow {
  tag: string;
  opening_type: string;
  block_id: string;
  width_mm: number;
  height_mm: number;
  sill_mm: number;
  material_spec: string;
  rooms: string[];
  floor_counts: Record<string, number>;
  total_count: number;
  total_area_sqm: number;
}

export interface ElectricalSummary {
  total_light_points: number;
  total_fan_points: number;
  total_socket_6a: number;
  total_socket_16a: number;
  total_ac_20a: number;
  total_switchboards: number;
  total_circuits: number;
  db_count: number;
}

export interface EngineeringPackage {
  structural_grids: StructuralGridLine[];
  beams: BeamSegment[];
  footings: FootingPad[];
  soil_advisory: string;
  plumbing_nodes: PlumbingNode[];
  plumbing_pipes: PlumbingPipe[];
  sunken_transfer_rooms: string[];
  electrical_nodes: ElectricalNode[];
  electrical_circuits: ElectricalCircuit[];
  electrical_summary: ElectricalSummary;
  joinery_schedule: JoineryScheduleRow[];
  opening_tags: Record<string, string>;
}

export interface ToolRecoveryError {
  code: string;
  blocking: boolean;
  element_id: string;
  conflict_ids: string[];
  overlap_mm: number;
  recovery_hint: string;
  measured_value?: number | null;
  required_value?: number | null;
}

export interface FastAuditSummary {
  blocking_code_errors: number;
  structural_dc_failures: number;
  clearance_collisions: number;
  soft_warnings: number;
  weighted_perf_score: number;
  max_structural_dc: number;
  egress_pass: boolean;
  clash_count: number;
  elapsed_ms: number;
  recovery_errors: ToolRecoveryError[];
}

export interface RealizedBIM {
  schema_version: string;
  revision_id: number;
  rev_sha256: string;
  project_id?: string;
  branch_id: string;
  preset_used: string;
  archetype: string;
  dominant_axis_deg: number;
  buildable_envelope_mm: [number, number][];
  levels: Record<string, LevelBand>;
  spaces: Record<string, SpaceVolume>;
  vertices: Record<string, Record<string, DCELVertex>>;
  walls: Record<string, WallSegment>;
  openings: Record<string, OpeningHost>;
  slab_voids: Record<string, SlabVoid>;
  columns: Record<string, ColumnNode>;
  cores: Record<string, CoreAssembly>;
  roofs?: Record<string, RoofZone>;
  roof_assembly?: RoofAssembly | null;
  furniture: Record<string, FurnitureItem>;
  exterior_features?: Record<string, ExteriorFeature>;
  landscape_features?: LandscapeFeature[];
  lighting?: Record<string, LightingFixture>;
  mep_runs?: Record<string, MEPFixtureRun>;
  theme: ArchitecturalTheme;
  exterior_spec?: ExteriorFacadeSpec;
  room_interiors?: Record<string, RoomInteriorSpec>;
  rationales?: Record<string, RoomRationale>;
  engineering_package?: EngineeringPackage | null;
  boq_summary?: Record<string, unknown>;
  efficiency_notes?: string[];
  efficiency_report?: SpaceEfficiencyReport | null;
  agent_traces?: AgentTraceStep[];
  last_audit?: FastAuditSummary | null;
  scale_calibrated?: boolean;
  source_origin?: string;
  site?: SiteSpec;
}

export interface VerifierReport {
  verifier_name: string;
  passed: boolean;
  elapsed_ms: number;
  blocking_count: number;
  warning_count: number;
  metrics: Record<string, unknown>;
  errors: ToolRecoveryError[];
}

export interface BoQLineItem {
  code: string;
  item: string;
  qty: number;
  unit: string;
  amount: number;
}

export interface DesignConcept {
  concept_id: string;
  title: string;
  strategy: string;
  theme_id: string;
  built_up_sqm: number;
  estimated_cost: number;
  currency: CurrencyCode;
  carpet_efficiency_pct: number;
  daylight_sda_pct: number;
  embodied_carbon_tco2e: number;
  vastu_score_pct: number;
  blocking_issues: number;
  highlight_pros: string[];
  tradeoff_notes: string[];
}

export interface ConceptComparison {
  concepts: DesignConcept[];
  recommended_id: string;
}

export interface ProjectSummary {
  project_id: string;
  name: string;
  active_branch_id: string;
  updated_at?: string;
}

export interface BranchSummary {
  branch_id: string;
  head_rev_sha256: string;
  protected: boolean;
}

export interface ChatMessage {
  role: 'user' | 'assistant';
  content: string;
  created_at: string;
  steps?: Array<{ role: string; status: string; message: string; duration_ms: number }>;
}

export interface ChatMessageRow {
  role: 'user' | 'assistant' | string;
  content: string;
  created_at: string;
}

export interface LLMProbeOverrides {
  provider?: ProviderPresetKind;
  base_url?: string;
  api_key?: string;
  model_id?: string;
  allow_lan?: boolean;
  allow_insecure_http_auth?: boolean;
}

export type ConnectorCategory = 'render' | 'cad_bim' | 'physics';

export interface ConnectorStatus {
  id: string;
  name: string;
  category: ConnectorCategory;
  available: boolean;
  executable?: string | null;
  builtin_fallback: string;
  capabilities: string[];
}

export interface ConnectorRunResult {
  ok: boolean;
  connector_id: string;
  mode: 'native_executed' | 'builtin_engine_fallback';
  artifact_path?: string | null;
  deck_path?: string | null;
  output_metrics: Record<string, unknown>;
  summary: string;
  warnings: string[];
  error?: string;
}

export interface ClientIntakeResult {
  project_name: string;
  typology: string;
  bhk: number;
  include_courtyard: boolean;
  include_study: boolean;
  site: SiteSpec;
  intent: IntentGraph;
  unit_resolution_note?: string | null;
  ambiguous_dimensions: boolean;
  parsed_summary: string[];
  provenance: Record<string, string>;
}

export interface IngestResult {
  ok: boolean;
  source_kind: string;
  scale_calibrated: boolean;
  summary: string;
  warnings: string[];
  rev_sha256: string;
}

export interface Tier2Job {
  job_id: string;
  engine: 'energyplus' | 'calculix' | 'radiance' | 'contam';
  status: string;
  work_dir: string;
  output_metrics: Record<string, unknown>;
}

export interface AuditResponse {
  audit_chain_valid: boolean;
  event_count: number;
  rev_sha256: string;
  boq_metrics: Record<string, unknown>;
}

export interface BcfTopic {
  guid: string;
  title: string;
  description: string;
  topic_type: string;
  topic_status: string;
  priority: string;
  ifc_guids: string[];
}

export type ProviderPresetKind =
  | 'nvidia_nim'
  | 'openrouter'
  | 'openai'
  | 'gemini'
  | 'anthropic'
  | 'ollama_local'
  | 'custom_openai';

export type AgentRoleId =
  | 'brief_strategist'
  | 'spatial_architect'
  | 'code_critic'
  | 'exterior_designer'
  | 'interior_designer'
  | 'vision_analyst'
  | 'value_engineer';

export interface LLMProfileConfig {
  profile_id: string;
  provider: ProviderPresetKind;
  display_name: string;
  base_url: string;
  model_id: string;
  vision_model_id: string;
  enabled: boolean;
  has_api_key: boolean;
  allow_lan: boolean;
  allow_insecure_http_auth: boolean;
}

export interface AgentRouteTarget {
  profile_id: string;
  model_name: string;
}

export interface AgentRoutingConfig {
  global_default: AgentRouteTarget;
  role_routes: Record<string, AgentRouteTarget>;
}

export interface LLMProfilesResponse {
  active_profile_id: string;
  profiles: LLMProfileConfig[];
  routing: AgentRoutingConfig;
  agent_roles: AgentRoleId[];
}

export interface LLMProbeResponse {
  ok: boolean;
  profile_id: string;
  latency_ms: number;
  models: string[];
  model_details: Array<{
    name?: string;
    model_id: string;
    parameter_size?: string;
    quantization?: string;
    size_bytes?: number;
    supports_vision?: boolean;
  }>;
  error?: string | null;
}

export interface OllamaModelsResponse {
  ok: boolean;
  online: boolean;
  base_url: string;
  models: Array<{
    name: string;
    model_id: string;
    parameter_size?: string;
    quantization?: string;
    size_bytes?: number;
    supports_vision?: boolean;
  }>;
  error?: string | null;
  pull_disabled: boolean;
}

export interface DCRPackSummary {
  pack_id: string;
  name: string;
  country: string;
  jurisdiction: string;
  default_unit_system: UnitSystem;
  advisory_note: string;
}

export type StudioStage = 'site' | 'options' | 'plan2d' | 'view3d' | 'design' | 'docs';
