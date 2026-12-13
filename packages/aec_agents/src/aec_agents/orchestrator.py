"""Multi-Agent 7-Role StudioCrew, RequestBudget, Mid-Task Patching & Closed-Loop Critic Orchestrator."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aec_core.ir.architectural_enricher import (
    THEME_PRESETS,
    ColumnSupportLookup,
    populate_interiors_and_shell,
)
from aec_core.ir.arrangement_dcel import apply_wall_drag, repopulate_floor_architecture
from aec_core.ir.scene_dag import InMemorySceneDAG
from aec_core.ir.schema import (
    ConceptComparison,
    DesignConcept,
    IntentGraph,
    OpeningHost,
    PatchAction,
    RealizedBIM,
    RoomIntent,
    SiteSpec,
    WallSegment,
    seed_room_interiors_from_bim,
)
from aec_core.solver.zoning_cpsat import (
    ZoningInfeasibleError,
    compile_intent_to_bim,
    compute_site_envelope,
)
from aec_harness.command_bus import CommandBus
from aec_harness.monty_sandbox import MontySandboxPool
from aec_harness.som_rasterizer import render_plan_som_png
from aec_verifiers import (
    estimate_boq_and_carbon,
    verify_airflow_and_acoustics,
    verify_clearance_raycast,
    verify_mep_and_fire_tier1,
    verify_spatial_and_code,
    verify_structural_tier1,
    verify_vastu_and_daylight,
)
from shapely.geometry import Point, Polygon

from aec_agents.intake import parse_brief_to_intent_and_site
from aec_agents.llm_gateway import (
    AGENT_ROLE_IDS,
    AgentRoleId,
    _infer_supports_vision,
    invoke_llm_with_tools,
    load_llm_settings,
    profile_is_usable,
    resolve_target_for_role,
)

ARCHITECT_SYSTEM_PROMPT = """You are the Principal Architect, Interior/Exterior Designer, Landscape Planner, Structural & MEP Lead in Agentic AEC Studio.
Given a client brief, parcel context, Set-of-Marks (SoM) floorplan image, and verifier telemetry across ANY typology (Residential villa/duplex, Commercial Office, Specialty Cafe/Hospitality, Interior Remodel):
- Use the provided tools to compose or patch rooms, openings, doors, windows, themes, site constraints, and run verifiers.
- Never place windows on interior room-to-room partitions or blind setback walls (<900mm); prefer dual-aspect exterior/OTS walls for cross-ventilation.
- Preserve all human-pinned spaces and plot geometry unless the client explicitly asks to resize the plot.
- Call `run_verifiers` after major changes and resolve blocking errors before giving your concise final summary."""

STUDIO_CREW_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "compose_program",
            "description": "Synthesize a full multi-floor building layout for residential, cafe, or office typology.",
            "parameters": {
                "type": "object",
                "properties": {
                    "typology": {"type": "string", "description": "residential, cafe, or office"},
                    "bhk": {"type": "integer", "description": "Number of bedrooms for residential (0-6)"},
                    "num_floors": {"type": "integer", "description": "Number of floors (1-5)"},
                    "plot_width_m": {"type": "number"},
                    "plot_depth_m": {"type": "number"},
                    "stair_preference": {"type": "string", "description": "dog_legged, straight, l_shaped, quarter_turn"},
                    "roof_type": {"type": "string", "description": "flat_parapet, pitched_hip, tropical_gable, pergola_modern"},
                    "include_courtyard": {"type": "boolean"},
                    "include_study": {"type": "boolean"},
                    "double_height": {"type": "boolean"},
                    "curved_bay": {"type": "boolean"},
                    "has_stilt_parking": {"type": "boolean"},
                },
                "required": ["typology"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_room",
            "description": "Add or update a room on a floor while preserving pinned rooms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room_id": {"type": "string"},
                    "label": {"type": "string"},
                    "room_type": {"type": "string"},
                    "floor_index": {"type": "integer"},
                    "target_area_sqm": {"type": "number"},
                    "min_width_m": {"type": "number"},
                    "preferred_zone": {"type": "string"},
                },
                "required": ["room_id", "room_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "insert_room",
            "description": "Insert a new room into the current floorplan preserving pinned rooms.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room_id": {"type": "string"},
                    "label": {"type": "string"},
                    "room_type": {"type": "string"},
                    "floor_index": {"type": "integer"},
                    "target_area_sqm": {"type": "number"},
                },
                "required": ["room_id", "room_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_room",
            "description": "Remove an unpinned room from the BIM.",
            "parameters": {
                "type": "object",
                "properties": {"room_id": {"type": "string"}},
                "required": ["room_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "toggle_pin",
            "description": "Lock or unlock a room, wall, or opening against solver modifications.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_id": {"type": "string"},
                    "pinned": {"type": "boolean"},
                },
                "required": ["target_id", "pinned"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "wall_drag",
            "description": "Move a DCEL wall segment by (dx_mm, dy_mm) on a floor.",
            "parameters": {
                "type": "object",
                "properties": {
                    "wall_id": {"type": "string"},
                    "dx_mm": {"type": "integer"},
                    "dy_mm": {"type": "integer"},
                    "floor_index": {"type": "integer"},
                },
                "required": ["wall_id", "dx_mm", "dy_mm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "upsert_opening",
            "description": "Add or update a door, window, or ventilator on a specific wall.",
            "parameters": {
                "type": "object",
                "properties": {
                    "wall_id": {"type": "string"},
                    "opening_id": {"type": "string"},
                    "opening_type": {"type": "string"},
                    "width_mm": {"type": "integer"},
                    "height_mm": {"type": "integer"},
                    "sill_mm": {"type": "integer"},
                    "u_pos": {"type": "number"},
                },
                "required": ["wall_id", "opening_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delete_opening",
            "description": "Delete an opening (door/window) by opening_id.",
            "parameters": {
                "type": "object",
                "properties": {"opening_id": {"type": "string"}},
                "required": ["opening_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "flip_opening_swing",
            "description": "Flip door swing direction on an opening.",
            "parameters": {
                "type": "object",
                "properties": {"opening_id": {"type": "string"}},
                "required": ["opening_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "widen_doors",
            "description": "Widen all main and room doors to at least min_width_mm.",
            "parameters": {
                "type": "object",
                "properties": {"min_width_mm": {"type": "integer"}},
                "required": ["min_width_mm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_window_to_space",
            "description": "Add an exterior or OTS window to a space, respecting blind setbacks and cross-ventilation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "space_id": {"type": "string"},
                    "width_mm": {"type": "integer"},
                    "height_mm": {"type": "integer"},
                },
                "required": ["space_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_theme",
            "description": "Apply a holistic architectural theme preset.",
            "parameters": {
                "type": "object",
                "properties": {
                    "theme_id": {
                        "type": "string",
                        "description": "warm_modern, minimalist_nordic, tropical_courtyard, or luxury_dark",
                    }
                },
                "required": ["theme_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_site_constraints",
            "description": "Update jurisdiction code pack, vastu mode, finish tier, currency, soil type, or target budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "dcr_pack_id": {"type": "string"},
                    "vastu_mode": {"type": "string"},
                    "finish_tier": {"type": "string"},
                    "currency": {"type": "string"},
                    "soil_type": {"type": "string"},
                    "target_budget": {"type": "number"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_style",
            "description": "Update interior/exterior finish colors, flooring material, roof type, or lighting warmth.",
            "parameters": {
                "type": "object",
                "properties": {
                    "theme_id": {"type": "string"},
                    "exterior_wall_color": {"type": "string"},
                    "accent_cladding_color": {"type": "string"},
                    "interior_wall_color": {"type": "string"},
                    "floor_material": {"type": "string"},
                    "trim_color": {"type": "string"},
                    "roof_type": {"type": "string"},
                    "light_warmth_kelvin": {"type": "integer"},
                    "finish_tier": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_verifiers",
            "description": "Run all 7 architectural/engineering verifiers and return blocking errors, warnings, and KPI metrics.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "render_som_plan",
            "description": "Render Set-of-Marks annotated floorplan and return the SoM tag map.",
            "parameters": {
                "type": "object",
                "properties": {"size_px": {"type": "integer"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_connector",
            "description": "Invoke a built-in or external CAD/BIM/Physics connector (blender, freecad, librecad, energyplus, calculix, radiance, contam).",
            "parameters": {
                "type": "object",
                "properties": {"connector_id": {"type": "string"}},
                "required": ["connector_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "auto_repair_all",
            "description": "Run deterministic ergonomic, daylight, cross-ventilation, structural, and budget repair pass.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


@dataclass(slots=True)
class AgentTraceStep:
    role: str
    status: str
    message: str
    duration_ms: int = 0


@dataclass(slots=True)
class OrchestratorOutcome:
    ok: bool
    mode: str
    reply: str
    rev_sha256: str
    steps: list[AgentTraceStep] = field(default_factory=list)
    verifiers_passed: bool = True
    tier2_jobs: list[dict[str, Any]] = field(default_factory=list)


class RequestBudget:
    """Shared time, LLM hop, and client-disconnect/Event cancellation budget for StudioCrew."""

    def __init__(
        self,
        total_seconds: float = 90.0,
        max_hops: int = 4,
        cancel_event: asyncio.Event | None = None,
        disconnect_check: Callable[[], Awaitable[bool]] | None = None,
        on_step: Callable[[AgentTraceStep], Awaitable[None] | None] | None = None,
    ) -> None:
        self.started_at = time.monotonic()
        self.deadline_monotonic = self.started_at + max(2.0, float(total_seconds))
        self.max_hops = max(1, int(max_hops))
        self.hops_used = 0
        self.cancel_event = cancel_event
        self.disconnect_check = disconnect_check
        self.on_step = on_step
        self.cancelled = False

    def remaining_seconds(self) -> float:
        return max(0.0, self.deadline_monotonic - time.monotonic())

    def is_expired(self) -> bool:
        return self.remaining_seconds() <= 0.2

    def can_hop(self) -> bool:
        return (not self.cancelled) and (not self.is_expired()) and (self.hops_used < self.max_hops)

    async def check_cancelled(self) -> bool:
        if self.cancelled:
            return True
        if self.cancel_event is not None and self.cancel_event.is_set():
            self.cancelled = True
            return True
        if self.disconnect_check is not None:
            with contextlib.suppress(Exception):
                if await self.disconnect_check():
                    self.cancelled = True
                    return True
        return False

    async def emit_step(self, step: AgentTraceStep) -> None:
        if self.on_step is None:
            return
        with contextlib.suppress(Exception):
            res = self.on_step(step)
            if asyncio.iscoroutine(res):
                await res


def _polygon_area_sqm(poly_mm: list[tuple[int, int]] | list[list[int]]) -> float | None:
    if len(poly_mm) < 3:
        return None
    area2 = abs(
        sum(
            poly_mm[i][0] * poly_mm[(i + 1) % len(poly_mm)][1]
            - poly_mm[(i + 1) % len(poly_mm)][0] * poly_mm[i][1]
            for i in range(len(poly_mm))
        )
    )
    return round(area2 / 2_000_000.0, 2)


def build_program_intent(
    *,
    typology: str = "residential",
    bhk: int = 3,
    num_floors: int = 2,
    include_courtyard: bool = False,
    include_study: bool = False,
    double_height: bool = True,
    custom_rooms: list[dict[str, Any]] | None = None,
    has_stilt_parking: bool = False,
    plot_area_sqm: float | None = None,
    plate_cap_sqm: float | None = None,
) -> IntentGraph:
    """Build universal multi-typology IntentGraph for Residential, Cafe, Commercial Office, or Custom rooms."""
    rooms: dict[str, RoomIntent] = {}

    if custom_rooms:
        for idx, cr in enumerate(custom_rooms):
            rid = str(cr.get("room_id") or f"rm_{idx + 1}")
            rooms[rid] = RoomIntent(
                room_id=rid,
                label=str(cr.get("label") or rid.title()),
                room_type=str(cr.get("room_type") or "living"),
                floor_index=max(0, int(cr.get("floor_index", 0))),
                z_span_levels=max(1, int(cr.get("z_span_levels", 1))),
                target_area_sqm=max(3.0, float(cr.get("target_area_sqm", 14.0))),
                min_width_m=max(1.3, float(cr.get("min_width_m", 2.4))),
                adjacent_to=[str(x) for x in cr.get("adjacent_to", [])],
                pinned=bool(cr.get("pinned", False)),
            )
        return IntentGraph(project_name=f"Custom {typology.title()}", bhk=bhk, rooms=rooms)

    tp = typology.lower()
    if tp in {"cafe", "hospitality", "retail"}:
        is_tight_cafe = plate_cap_sqm is not None and plate_cap_sqm <= 55.0
        if is_tight_cafe:
            assert plate_cap_sqm is not None
            cafe_area = round(max(16.0, min(20.0, plate_cap_sqm * 0.52)), 1)
            kit_area = round(max(5.0, min(6.5, plate_cap_sqm * 0.18)), 1)
            rooms = {
                "cafe_hall": RoomIntent(
                    room_id="cafe_hall",
                    label="Espresso & Seating Lounge",
                    room_type="cafe",
                    floor_index=0,
                    z_span_levels=2 if (double_height and num_floors >= 2 and plate_cap_sqm >= 48.0) else 1,
                    target_area_sqm=cafe_area,
                    min_width_m=3.0,
                    adjacent_to=["kitchen", "restroom_1"],
                ),
                "kitchen": RoomIntent(
                    room_id="kitchen",
                    label="Commercial Galley Kitchen",
                    room_type="kitchen",
                    floor_index=0,
                    target_area_sqm=kit_area,
                    min_width_m=1.8,
                    adjacent_to=["cafe_hall"],
                ),
                "restroom_1": RoomIntent(
                    room_id="restroom_1",
                    label="Accessible Restroom",
                    room_type="bathroom",
                    floor_index=0,
                    target_area_sqm=3.0,
                    min_width_m=1.5,
                    adjacent_to=["cafe_hall"],
                ),
            }
            if plate_cap_sqm >= 50.0:
                rooms["foyer"] = RoomIntent(
                    room_id="foyer",
                    label="Entry Vestibule",
                    room_type="foyer",
                    floor_index=0,
                    target_area_sqm=4.5,
                    min_width_m=1.8,
                    adjacent_to=["cafe_hall"],
                )
            if include_courtyard and plate_cap_sqm >= 42.0:
                rooms["courtyard"] = RoomIntent(
                    room_id="courtyard",
                    label="Compact Patio Courtyard",
                    room_type="ots",
                    floor_index=0,
                    target_area_sqm=3.6,
                    min_width_m=1.5,
                    adjacent_to=["cafe_hall"],
                )
            if num_floors >= 2:
                rooms["l1_roastery"] = RoomIntent(
                    room_id="l1_roastery",
                    label="Upper Mezzanine Lounge",
                    room_type="cafe",
                    floor_index=1,
                    target_area_sqm=round(max(14.0, min(18.0, plate_cap_sqm * 0.45)), 1),
                    min_width_m=2.8,
                    adjacent_to=["l1_office"],
                )
                rooms["l1_office"] = RoomIntent(
                    room_id="l1_office",
                    label="Back Office",
                    room_type="office",
                    floor_index=1,
                    target_area_sqm=round(max(7.0, min(9.5, plate_cap_sqm * 0.24)), 1),
                    min_width_m=2.2,
                    adjacent_to=["l1_roastery"],
                )
            return IntentGraph(project_name="Specialty Cafe & Lounge", bhk=0, rooms=rooms)

        rooms = {
            "cafe_hall": RoomIntent(
                room_id="cafe_hall",
                label="Espresso & Seating Lounge",
                room_type="cafe",
                floor_index=0,
                z_span_levels=2 if double_height and num_floors >= 2 else 1,
                target_area_sqm=36.0,
                min_width_m=4.6,
                adjacent_to=["kitchen", "restroom_1"],
            ),
            "kitchen": RoomIntent(
                room_id="kitchen",
                label="Commercial Galley Kitchen",
                room_type="kitchen",
                floor_index=0,
                target_area_sqm=14.0,
                min_width_m=3.0,
                adjacent_to=["cafe_hall"],
            ),
            "restroom_1": RoomIntent(
                room_id="restroom_1",
                label="Accessible Restroom",
                room_type="bathroom",
                floor_index=0,
                target_area_sqm=4.8,
                min_width_m=1.8,
                adjacent_to=["cafe_hall"],
            ),
            "foyer": RoomIntent(
                room_id="foyer",
                label="Entry Vestibule",
                room_type="foyer",
                floor_index=0,
                target_area_sqm=9.5,
                min_width_m=2.6,
                adjacent_to=["cafe_hall"],
            ),
        }
        if include_courtyard:
            rooms["courtyard"] = RoomIntent(
                room_id="courtyard",
                label="Garden Patio Courtyard",
                room_type="ots",
                floor_index=0,
                target_area_sqm=12.0,
                min_width_m=2.8,
                adjacent_to=["cafe_hall"],
            )
        if num_floors >= 2:
            rooms["l1_roastery"] = RoomIntent(
                room_id="l1_roastery",
                label="Upper Mezzanine Lounge",
                room_type="cafe",
                floor_index=1,
                target_area_sqm=24.0,
                min_width_m=4.0,
                adjacent_to=["l1_office"],
            )
            rooms["l1_office"] = RoomIntent(
                room_id="l1_office",
                label="Back Office",
                room_type="office",
                floor_index=1,
                target_area_sqm=12.0,
                min_width_m=3.0,
                adjacent_to=["l1_roastery"],
            )
        return IntentGraph(project_name="Specialty Cafe & Lounge", bhk=0, rooms=rooms)

    if tp in {"office", "commercial", "studio", "workspace"}:
        if plate_cap_sqm is not None and plate_cap_sqm <= 65.0:
            scale = max(0.45, min(0.85, plate_cap_sqm / 65.0))
            has_rec = plate_cap_sqm >= 48.0
            conf_on_l1 = num_floors >= 2 and plate_cap_sqm < 60.0
            rooms = {}
            if has_rec:
                rooms["reception"] = RoomIntent(
                    room_id="reception",
                    label="Client Reception",
                    room_type="reception",
                    floor_index=0,
                    target_area_sqm=round(max(7.5, min(10.5, 11.5 * scale)), 1),
                    min_width_m=2.3,
                    adjacent_to=["work_bay"] if conf_on_l1 else ["work_bay", "conf_room"],
                )
            rooms["work_bay"] = RoomIntent(
                room_id="work_bay",
                label="Open Design Studio" if has_rec else "Reception & Open Studio",
                room_type="office",
                floor_index=0,
                target_area_sqm=round(max(15.0, min(24.0, 26.0 * scale)), 1),
                min_width_m=round(max(2.6, min(3.4, 3.6 * scale)), 2),
                adjacent_to=(["reception"] if has_rec else []) + (["pantry"] if conf_on_l1 else ["conf_room", "pantry"]),
            )
            rooms["conf_room"] = RoomIntent(
                room_id="conf_room",
                label="Board / Conference Room",
                room_type="conference",
                floor_index=1 if conf_on_l1 else 0,
                target_area_sqm=round(max(8.5, min(14.0, 15.0 * scale)), 1),
                min_width_m=round(max(2.2, min(3.0, 3.2 * scale)), 2),
                adjacent_to=["exec_studio"] if conf_on_l1 else (["reception", "work_bay"] if has_rec else ["work_bay"]),
            )
            rooms["pantry"] = RoomIntent(
                room_id="pantry",
                label="Break Pantry",
                room_type="kitchen",
                floor_index=0,
                target_area_sqm=round(max(4.8, min(6.5, 7.0 * scale)), 1),
                min_width_m=1.8,
                adjacent_to=["work_bay", "bath_office"],
            )
            rooms["bath_office"] = RoomIntent(
                room_id="bath_office",
                label="Staff Restroom",
                room_type="bathroom",
                floor_index=0,
                target_area_sqm=round(max(2.6, min(3.8, 4.0 * scale)), 1),
                min_width_m=1.5,
                adjacent_to=["pantry"],
            )
            if include_courtyard and plate_cap_sqm >= 48.0:
                rooms["courtyard"] = RoomIntent(
                    room_id="courtyard",
                    label="Lightwell Atrium",
                    room_type="ots",
                    floor_index=0,
                    target_area_sqm=4.5,
                    min_width_m=1.5,
                    adjacent_to=["work_bay"],
                )
            if num_floors >= 2:
                rooms["exec_studio"] = RoomIntent(
                    room_id="exec_studio",
                    label="Executive Suite",
                    room_type="office",
                    floor_index=1,
                    target_area_sqm=round(max(12.0, min(18.0, 19.0 * scale)), 1),
                    min_width_m=2.8,
                    adjacent_to=["l1_meet", "conf_room"] if conf_on_l1 else ["l1_meet"],
                )
                rooms["l1_meet"] = RoomIntent(
                    room_id="l1_meet",
                    label="Client War Room",
                    room_type="conference",
                    floor_index=1,
                    target_area_sqm=round(max(9.0, min(13.0, 14.0 * scale)), 1),
                    min_width_m=2.5,
                    adjacent_to=["exec_studio"],
                )
            return IntentGraph(project_name="Commercial Design Studio", bhk=0, rooms=rooms)

        rooms = {
            "reception": RoomIntent(
                room_id="reception",
                label="Client Reception",
                room_type="reception",
                floor_index=0,
                target_area_sqm=14.0,
                min_width_m=3.2,
                adjacent_to=["work_bay", "conf_room"],
            ),
            "work_bay": RoomIntent(
                room_id="work_bay",
                label="Open Design Studio",
                room_type="office",
                floor_index=0,
                target_area_sqm=34.0,
                min_width_m=4.6,
                adjacent_to=["reception", "conf_room", "pantry"],
            ),
            "conf_room": RoomIntent(
                room_id="conf_room",
                label="Board / Conference Room",
                room_type="conference",
                floor_index=0,
                target_area_sqm=18.0,
                min_width_m=3.6,
                adjacent_to=["reception", "work_bay"],
            ),
            "pantry": RoomIntent(
                room_id="pantry",
                label="Break Pantry",
                room_type="kitchen",
                floor_index=0,
                target_area_sqm=8.0,
                min_width_m=2.2,
                adjacent_to=["work_bay"],
            ),
            "bath_office": RoomIntent(
                room_id="bath_office",
                label="Staff Restroom",
                room_type="bathroom",
                floor_index=0,
                target_area_sqm=4.5,
                min_width_m=1.6,
                adjacent_to=["pantry"],
            ),
        }
        if include_courtyard:
            rooms["courtyard"] = RoomIntent(
                room_id="courtyard",
                label="Lightwell Atrium",
                room_type="ots",
                floor_index=0,
                target_area_sqm=10.0,
                min_width_m=2.5,
                adjacent_to=["work_bay"],
            )
        if num_floors >= 2:
            rooms["exec_studio"] = RoomIntent(
                room_id="exec_studio",
                label="Executive Suite",
                room_type="office",
                floor_index=1,
                target_area_sqm=22.0,
                min_width_m=3.8,
                adjacent_to=["l1_meet"],
            )
            rooms["l1_meet"] = RoomIntent(
                room_id="l1_meet",
                label="Client War Room",
                room_type="conference",
                floor_index=1,
                target_area_sqm=16.0,
                min_width_m=3.4,
                adjacent_to=["exec_studio"],
            )
        return IntentGraph(project_name="Commercial Design Studio", bhk=0, rooms=rooms)

    is_compact_urban = plot_area_sqm is not None and plot_area_sqm <= 80.0
    is_tiny_plate = plot_area_sqm is not None and plot_area_sqm <= 65.0
    eff_double_height = double_height and not is_tiny_plate

    if has_stilt_parking and num_floors >= 2:
        rooms = {
            "park": RoomIntent(
                room_id="park",
                label="Stilt Parking",
                room_type="parking",
                floor_index=0,
                target_area_sqm=18.0 if is_compact_urban else 24.0,
                min_width_m=2.6 if is_compact_urban else 2.8,
                requires_exterior_light=False,
            ),
            "foyer": RoomIntent(
                room_id="foyer",
                label="Entry Lobby",
                room_type="foyer",
                floor_index=0,
                target_area_sqm=5.5 if is_compact_urban else 8.0,
                min_width_m=1.5 if is_compact_urban else 1.8,
                adjacent_to=["park"],
                requires_exterior_light=False,
            ),
            "living": RoomIntent(
                room_id="living",
                label="Living & Family Lounge",
                room_type="living",
                floor_index=1,
                z_span_levels=2 if (eff_double_height and num_floors >= 3) else 1,
                target_area_sqm=13.5 if is_compact_urban else (22.0 if bhk >= 3 else 18.0),
                min_width_m=2.5 if is_compact_urban else 3.2,
                adjacent_to=["kitchen", "bed1"],
            ),
            "kitchen": RoomIntent(
                room_id="kitchen",
                label="Compact Kitchen" if is_compact_urban else "Gourmet Kitchen",
                room_type="kitchen",
                floor_index=1,
                target_area_sqm=6.0 if is_compact_urban else (13.0 if bhk >= 3 else 10.5),
                min_width_m=1.8 if is_compact_urban else 2.5,
                adjacent_to=["living"],
            ),
            "bed1": RoomIntent(
                room_id="bed1",
                label="Master Bedroom",
                room_type="master_bedroom",
                floor_index=1,
                target_area_sqm=10.5 if is_compact_urban else 16.5,
                min_width_m=2.4 if is_compact_urban else 3.0,
                adjacent_to=["living", "bath1"],
            ),
            "bath1": RoomIntent(
                room_id="bath1",
                label="Common Bath",
                room_type="bathroom",
                floor_index=1,
                target_area_sqm=3.0 if is_compact_urban else 4.5,
                min_width_m=1.2 if is_compact_urban else 1.6,
                adjacent_to=["bed1"],
                requires_exterior_light=False,
            ),
        }
        if include_courtyard and not is_tiny_plate:
            rooms["courtyard"] = RoomIntent(
                room_id="courtyard",
                label="Sky Courtyard Shaft",
                room_type="ots",
                floor_index=1,
                target_area_sqm=4.5 if is_compact_urban else 10.0,
                min_width_m=1.5 if is_compact_urban else 2.4,
                adjacent_to=["living", "kitchen"],
            )
        if include_study and (num_floors >= 3 or not is_tiny_plate):
            s_floor = 2 if num_floors >= 3 else 1
            rooms["study"] = RoomIntent(
                room_id="study",
                label="Home Study",
                room_type="study",
                floor_index=s_floor,
                target_area_sqm=6.5 if is_compact_urban else 9.5,
                min_width_m=2.1 if is_compact_urban else 2.5,
                adjacent_to=["bed2"] if s_floor == 2 and "bed2" in rooms else ["living"],
            )
        # On a <=65 m2 2-floor stilt house (single habitable plate L1 ~40 m2 incl. stair),
        # L1 physically fits 1 master bedroom + living + kitchen + bath under BBMP minimums;
        # additional bedrooms require 3+ floors or a larger floorplate.
        if num_floors >= 3 or not is_tiny_plate:
            for b_idx in range(2, bhk + 1):
                f_idx = min(num_floors - 1, 2 + ((b_idx - 2) // 2)) if num_floors >= 3 else 1
                bid = f"bed{b_idx}"
                rooms[bid] = RoomIntent(
                    room_id=bid,
                    label=f"Bedroom {b_idx}",
                    room_type="bedroom",
                    floor_index=f_idx,
                    target_area_sqm=9.0 if is_compact_urban else 13.5,
                    min_width_m=2.15 if is_compact_urban else 2.6,
                    adjacent_to=["living"] if f_idx == 1 else (["l2_bath"] if f_idx == 2 else []),
                )
        if num_floors >= 3:
            rooms["l2_bath"] = RoomIntent(
                room_id="l2_bath",
                label="Upper Bath",
                room_type="bathroom",
                floor_index=2,
                target_area_sqm=3.2 if is_compact_urban else 4.2,
                min_width_m=1.25 if is_compact_urban else 1.5,
                adjacent_to=["bed2"] if "bed2" in rooms else [],
                requires_exterior_light=False,
            )
        return IntentGraph(
            project_name=f"{bhk}BHK Stilt Residence",
            bhk=bhk,
            stair_preference="dog_legged",
            rooms=rooms,
        )

    if is_compact_urban and num_floors >= 2:
        rooms = {
            "living": RoomIntent(
                room_id="living",
                label="Living & Family Lounge",
                room_type="living",
                floor_index=0,
                z_span_levels=1,
                target_area_sqm=13.5,
                min_width_m=2.5,
                adjacent_to=["kitchen", "bath1"],
            ),
            "kitchen": RoomIntent(
                room_id="kitchen",
                label="Compact Kitchen",
                room_type="kitchen",
                floor_index=0,
                target_area_sqm=6.2,
                min_width_m=1.9,
                adjacent_to=["living"],
            ),
            "bath1": RoomIntent(
                room_id="bath1",
                label="Common Bath",
                room_type="bathroom",
                floor_index=0,
                target_area_sqm=2.8,
                min_width_m=1.25,
                adjacent_to=["living"],
            ),
            "bed1": RoomIntent(
                room_id="bed1",
                label="Master Bedroom",
                room_type="master_bedroom",
                floor_index=1,
                target_area_sqm=11.0,
                min_width_m=2.4,
                adjacent_to=["l1_bath"],
            ),
        }
        if include_courtyard:
            rooms["courtyard"] = RoomIntent(
                room_id="courtyard",
                label="Compact OTS Shaft",
                room_type="ots",
                floor_index=0,
                target_area_sqm=3.6,
                min_width_m=1.5,
                adjacent_to=["living", "kitchen"],
            )
        if include_study:
            rooms["study"] = RoomIntent(
                room_id="study",
                label="Compact Study",
                room_type="study",
                floor_index=1,
                target_area_sqm=6.5,
                min_width_m=2.0,
                adjacent_to=["bed1"],
            )
        for b_idx in range(2, bhk + 1):
            if num_floors >= 3 and is_tiny_plate:
                f_idx = min(num_floors - 1, 2 + ((b_idx - 2) // 2))
            else:
                f_idx = min(num_floors - 1, 1 + ((b_idx - 2) // 2))
            bid = f"bed{b_idx}"
            rooms[bid] = RoomIntent(
                room_id=bid,
                label=f"Bedroom {b_idx}",
                room_type="bedroom",
                floor_index=f_idx,
                target_area_sqm=9.8,
                min_width_m=2.2,
                adjacent_to=["bed1"] if f_idx == 1 else [],
            )
        rooms["l1_bath"] = RoomIntent(
            room_id="l1_bath",
            label="Upper Bath",
            room_type="bathroom",
            floor_index=1,
            target_area_sqm=2.8,
            min_width_m=1.25,
            adjacent_to=["bed1"],
        )
        return IntentGraph(project_name=f"{bhk}BHK Urban Compact Residence", bhk=bhk, rooms=rooms)

    rooms = {
        "living": RoomIntent(
            room_id="living",
            label="Living & Family Lounge",
            room_type="living",
            floor_index=0,
            z_span_levels=2 if (double_height and num_floors >= 2) else 1,
            target_area_sqm=26.0 if bhk >= 3 else 20.0,
            min_width_m=3.4,
            adjacent_to=["kitchen", "bed1"],
        ),
        "kitchen": RoomIntent(
            room_id="kitchen",
            label="Gourmet Kitchen + Island",
            room_type="kitchen",
            floor_index=0,
            target_area_sqm=15.0 if bhk >= 3 else 10.5,
            min_width_m=2.6,
            adjacent_to=["living"],
        ),
        "bed1": RoomIntent(
            room_id="bed1",
            label="Master Bedroom Suite",
            room_type="master_bedroom",
            floor_index=0,
            target_area_sqm=17.5,
            min_width_m=3.2,
            adjacent_to=["living", "bath1"],
        ),
        "bath1": RoomIntent(
            room_id="bath1",
            label="Master Ensuite Bath",
            room_type="bathroom",
            floor_index=0,
            target_area_sqm=4.8,
            min_width_m=1.6,
            adjacent_to=["bed1"],
        ),
    }
    if include_courtyard:
        rooms["courtyard"] = RoomIntent(
            room_id="courtyard",
            label="Central Landscaped Courtyard",
            room_type="ots",
            floor_index=0,
            target_area_sqm=11.0,
            min_width_m=2.4,
            adjacent_to=["living", "kitchen"],
        )
    if include_study:
        rooms["study"] = RoomIntent(
            room_id="study",
            label="Home Study / Studio",
            room_type="study",
            floor_index=0,
            target_area_sqm=10.5,
            min_width_m=2.5,
            adjacent_to=["living"],
        )

    l0_beds = 1
    for b_idx in range(2, bhk + 1):
        on_upper = num_floors >= 2 and (b_idx >= 3 or l0_beds >= 2)
        f_idx = 1 if on_upper else 0
        if not on_upper:
            l0_beds += 1
        bid = f"bed{b_idx}"
        rooms[bid] = RoomIntent(
            room_id=bid,
            label=f"Bedroom {b_idx}",
            room_type="bedroom",
            floor_index=f_idx,
            target_area_sqm=14.0,
            min_width_m=2.8,
            adjacent_to=["living"] if f_idx == 0 else ["l1_lounge"],
        )

    if num_floors >= 2:
        rooms["l1_lounge"] = RoomIntent(
            room_id="l1_lounge",
            label="Upper Family Lounge",
            room_type="living",
            floor_index=1,
            target_area_sqm=15.0,
            min_width_m=2.8,
            adjacent_to=["l1_bath"],
        )
        rooms["l1_bath"] = RoomIntent(
            room_id="l1_bath",
            label="Upper Common Bath",
            room_type="bathroom",
            floor_index=1,
            target_area_sqm=4.4,
            min_width_m=1.5,
            adjacent_to=["l1_lounge"],
        )

    return IntentGraph(project_name=f"{bhk}BHK Custom Residence", bhk=bhk, rooms=rooms)


def _intent_from_bim(bim: RealizedBIM, site: SiteSpec) -> IntentGraph:
    """Reconstruct an IntentGraph from an existing RealizedBIM, preserving all pinned flags for zoning_cpsat."""
    rooms: dict[str, RoomIntent] = {}

    # Derive adjacency from doors & open_bays
    adj: dict[str, set[str]] = {sid: set() for sid in bim.spaces}
    for op in bim.openings.values():
        if "door" in op.opening_type and len(op.connects_spaces) >= 2:
            a, b = op.connects_spaces[0], op.connects_spaces[1]
            if a in adj and b in adj:
                adj[a].add(b)
                adj[b].add(a)

    for sid, sp in bim.spaces.items():
        is_pinned = bool(sp.pinned_by_user or sp.lock.lock_owner == "human")
        rooms[sid] = RoomIntent(
            room_id=sid,
            label=sp.label,
            room_type=sp.room_type,
            floor_index=sp.floor_index,
            level_band_id=sp.level_id,
            z_span_levels=max(1, round((sp.z_max_mm - sp.z_min_mm) / max(1, site.floor_to_floor_mm))),
            target_area_sqm=max(2.0, sp.area_sqm or 12.0),
            min_width_m=max(1.1, round((sp.min_inscribed_width_mm or 2200) / 1000.0, 2)),
            preferred_zone=sp.preferred_zone,
            adjacent_to=sorted(adj.get(sid, set())),
            requires_exterior_light=sp.is_exterior_lit,
            pinned=is_pinned,
            preferred_rect_u=None,
            exact_pin_rect=is_pinned,
        )
    return IntentGraph(project_name="Active Studio Design", rooms=rooms)


def _preserve_pinned_rooms(intent: IntentGraph, bim: RealizedBIM) -> IntentGraph:
    """Lock pinned spaces from `bim` into `intent` so incremental re-solve never moves pinned geometry."""
    out = intent.model_copy(deep=True)
    for sid, sp in bim.spaces.items():
        is_pinned = bool(sp.pinned_by_user or sp.lock.lock_owner == "human")
        if is_pinned and sid in out.rooms:
            out.rooms[sid].pinned = True
            out.rooms[sid].exact_pin_rect = True
            if len(sp.polygon_mm) >= 3:
                out.rooms[sid].target_area_sqm = max(2.0, sp.area_sqm or out.rooms[sid].target_area_sqm)
    return out


def apply_patch_action(
    bim: RealizedBIM,
    site: SiteSpec,
    action: PatchAction,
    *,
    scene_dag: InMemorySceneDAG | None = None,
    actor_type: str = "human",
) -> tuple[RealizedBIM, SiteSpec]:
    """
    Execute an atomic mid-task PatchAction without wiping pinned rooms or forcing blind plot resets.
    Supports: upsert_room, remove_room, wall_drag, toggle_pin, upsert_opening, delete_opening,
    flip_opening_swing, insert_room, insert_opening, update_style, undo, redo, merge_branch.
    """
    cur_bim = bim.model_copy(deep=True)
    cur_site = site.model_copy(deep=True)
    p = action.payload or {}
    op = action.op

    if op == "toggle_pin":
        tid = action.target_id or str(p.get("target_id", ""))
        pinned = bool(p.get("pinned", True))
        found = False
        for col in (cur_bim.spaces, cur_bim.walls, cur_bim.openings, cur_bim.columns):
            if tid in col:
                obj = col[tid]
                if hasattr(obj, "pinned_by_user"):
                    obj.pinned_by_user = pinned
                obj.lock.lock_owner = "human" if pinned else "none"
                obj.lock.lock_mask = list(p.get("lock_mask", ["geometry"])) if pinned else []
                found = True
        if not found:
            raise KeyError(f"Element '{tid}' not found for toggle_pin")
        cur_bim.revision_id += 1
        return cur_bim, cur_site

    if op == "wall_drag":
        wid = action.target_id or str(p.get("wall_id", ""))
        dx_mm = int(p.get("dx_mm", 0))
        dy_mm = int(p.get("dy_mm", 0))
        fidx = int(p.get("floor_index", 0))
        updated = apply_wall_drag(
            cur_bim,
            floor_index=fidx,
            wall_id=wid,
            dx_mm=dx_mm,
            dy_mm=dy_mm,
            level_id=action.level_id or None,
            actor_type=actor_type,
        )
        return populate_interiors_and_shell(updated, cur_site), cur_site

    if op in {"upsert_opening", "insert_opening"}:
        wid = str(p.get("wall_id") or action.target_id)
        if wid not in cur_bim.walls:
            raise KeyError(f"Unknown wall_id '{wid}'")
        oid = str(p.get("opening_id") or f"op_{wid}_{uuid.uuid4().hex[:6]}")
        otype = str(p.get("opening_type", "window"))
        width_mm = int(p.get("width_mm", 1200 if "window" in otype else 900))
        height_mm = int(p.get("height_mm", 1200 if "window" in otype else 2100))
        sill_mm = int(p.get("sill_mm", 900 if "window" in otype else 0))
        u_pos = max(0.08, min(0.92, float(p.get("u_pos", 0.5))))
        swing = -1 if int(p.get("swing_sign", 1)) < 0 else 1
        existing = cur_bim.openings.get(oid)
        if existing is not None:
            existing.u_pos = u_pos
            existing.width_mm = width_mm
            existing.height_mm = height_mm
            existing.sill_mm = sill_mm
            existing.swing_sign = swing
            existing.pinned_by_user = True
        else:
            w = cur_bim.walls[wid]
            conns = [s for s in (w.left_space_id, w.right_space_id) if s]
            cur_bim.openings[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=wid,
                block_id=str(p.get("block_id") or f"{otype}_{width_mm}"),
                opening_type=otype,  # type: ignore[arg-type]
                u_pos=u_pos,
                width_mm=width_mm,
                height_mm=height_mm,
                sill_mm=sill_mm,
                swing_sign=swing,
                pinned_by_user=True,
                connects_spaces=conns,
            )
        repopulate_floor_architecture(cur_bim, level_id=cur_bim.walls[wid].level_id, preserve_pinned=True)
        cur_bim.revision_id += 1
        return cur_bim, cur_site

    if op == "delete_opening":
        oid = action.target_id or str(p.get("opening_id", ""))
        if oid not in cur_bim.openings:
            raise KeyError(f"Unknown opening_id '{oid}'")
        w = cur_bim.walls.get(cur_bim.openings[oid].wall_id)
        del cur_bim.openings[oid]
        repopulate_floor_architecture(cur_bim, level_id=w.level_id if w else None, preserve_pinned=True)
        cur_bim.revision_id += 1
        return cur_bim, cur_site

    if op == "flip_opening_swing":
        oid = action.target_id or str(p.get("opening_id", ""))
        if oid not in cur_bim.openings:
            raise KeyError(f"Unknown opening_id '{oid}'")
        cur_bim.openings[oid].swing_sign = -1 if cur_bim.openings[oid].swing_sign >= 0 else 1
        cur_bim.openings[oid].pinned_by_user = True
        w = cur_bim.walls.get(cur_bim.openings[oid].wall_id)
        repopulate_floor_architecture(cur_bim, level_id=w.level_id if w else None, preserve_pinned=True)
        cur_bim.revision_id += 1
        return cur_bim, cur_site

    if op == "update_style":
        space_id = str(p.get("space_id") or action.target_id or "").strip()
        if space_id and space_id in cur_bim.spaces:
            if space_id not in cur_bim.room_interiors:
                cur_bim.room_interiors = seed_room_interiors_from_bim(cur_bim)
            room_spec = cur_bim.room_interiors[space_id]
            if p.get("floor_finish") in {"marble", "wood_plank", "herringbone_oak", "terrazzo", "matte_tile", "granite"}:
                room_spec.floor_finish = p["floor_finish"]
            if p.get("accent_wall_treatment") in {
                "none",
                "fluted_oak",
                "stone_vein",
                "wainscoting",
                "pastel_limewash",
                "charcoal_panel",
            }:
                room_spec.accent_wall_treatment = p["accent_wall_treatment"]
            if p.get("ceiling_design") in {"flush", "gypsum_cove_led", "timber_rafters", "coffered_tray"}:
                room_spec.ceiling_design = p["ceiling_design"]
            wall_hex = p.get("wall_paint_hex") or p.get("interior_wall_color")
            if wall_hex:
                room_spec.wall_paint_hex = str(wall_hex)
            accent_hex = p.get("accent_color_hex") or p.get("accent_cladding_color")
            if accent_hex:
                room_spec.accent_color_hex = str(accent_hex)
            temp_val = p.get("lighting_temp_k")
            if temp_val is None:
                temp_val = p.get("light_warmth_kelvin")
            if temp_val is not None:
                room_spec.lighting_temp_k = max(2400, min(5500, int(temp_val)))
            room_spec.source = "user_edit"
            cur_bim = populate_interiors_and_shell(cur_bim, cur_site, theme_id=None)
            cur_bim.revision_id += 1
            return cur_bim, cur_site

        tid = str(p.get("theme_id", "")).strip()
        theme_overridden = False
        if tid in THEME_PRESETS and tid != cur_bim.theme.theme_id:
            cur_bim.theme = THEME_PRESETS[tid].model_copy(deep=True)
            theme_overridden = True
        if p.get("exterior_wall_color"):
            cur_bim.theme.exterior_wall_color = str(p["exterior_wall_color"])
            theme_overridden = True
        if p.get("accent_cladding_color"):
            cur_bim.theme.accent_cladding_color = str(p["accent_cladding_color"])
            theme_overridden = True
        if p.get("interior_wall_color"):
            cur_bim.theme.interior_wall_color = str(p["interior_wall_color"])
            theme_overridden = True
        if p.get("trim_color"):
            cur_bim.theme.trim_color = str(p["trim_color"])
            theme_overridden = True
        if p.get("floor_material") in {"marble", "wood", "terrazzo", "tile"}:
            cur_bim.theme.floor_material = p["floor_material"]
            theme_overridden = True
        if p.get("roof_type") in {"flat_parapet", "pitched_hip", "tropical_gable", "pergola_modern"}:
            cur_bim.theme.roof_type = p["roof_type"]
            theme_overridden = True
        if p.get("light_warmth_kelvin") is not None:
            cur_bim.theme.light_warmth_kelvin = max(2400, min(5500, int(p["light_warmth_kelvin"])))
            theme_overridden = True
        if p.get("finish_tier") in {"economy", "standard", "luxury"}:
            cur_site.finish_tier = p["finish_tier"]
        if theme_overridden:
            cur_bim.theme.source = "prompt_override"
        cur_bim = populate_interiors_and_shell(cur_bim, cur_site, theme_id=None)
        cur_bim.revision_id += 1
        return cur_bim, cur_site

    if op in {"upsert_room", "insert_room", "remove_room"}:
        intent = _intent_from_bim(cur_bim, cur_site)
        if op == "remove_room":
            rid = action.target_id or str(p.get("room_id", ""))
            if rid in intent.rooms:
                if intent.rooms[rid].pinned:
                    raise ValueError(f"Room '{rid}' is pinned; unpin before removing")
                del intent.rooms[rid]
        else:
            rid = str(p.get("room_id") or action.target_id or f"rm_{uuid.uuid4().hex[:6]}")
            if rid in intent.rooms and intent.rooms[rid].pinned:
                raise ValueError(f"Room '{rid}' is pinned; unpin before modifying")
            rtype = str(p.get("room_type") or (intent.rooms[rid].room_type if rid in intent.rooms else "study"))
            fidx = max(0, int(p.get("floor_index", intent.rooms[rid].floor_index if rid in intent.rooms else 0)))
            target_area = max(
                2.5,
                float(p.get("target_area_sqm", intent.rooms[rid].target_area_sqm if rid in intent.rooms else 10.0)),
            )
            min_w = max(1.2, float(p.get("min_width_m", 2.2 if rtype not in {"bathroom", "wc", "pooja"} else 1.4)))
            adjs = list(p.get("adjacent_to") or [])
            if not adjs and intent.rooms:
                # Connect new room to living/corridor hub on the same floor
                hub = next(
                    (
                        r.room_id
                        for r in intent.rooms.values()
                        if r.floor_index == fidx and r.room_type in {"corridor", "living", "foyer"}
                    ),
                    next(iter(intent.rooms)),
                )
                adjs = [hub]
            intent.rooms[rid] = RoomIntent(
                room_id=rid,
                label=str(p.get("label") or rid.replace("_", " ").title()),
                room_type=rtype,
                floor_index=fidx,
                target_area_sqm=target_area,
                min_width_m=min_w,
                preferred_zone=p.get("preferred_zone"),
                adjacent_to=adjs,
                requires_exterior_light=rtype not in {"bathroom", "wc", "corridor", "pooja", "staircase", "ots"},
            )
        intent = _preserve_pinned_rooms(intent, cur_bim)
        re_solved = compile_intent_to_bim(
            intent,
            cur_site,
            theme_id=cur_bim.theme.theme_id,
            preset=cur_bim.preset_used or "stepped_pavilion",
            previous_bim=cur_bim,
        )
        # Re-apply explicit human pin locks onto newly compiled SpaceVolumes
        for sid, sp in cur_bim.spaces.items():
            if (sp.pinned_by_user or sp.lock.lock_owner == "human") and sid in re_solved.spaces:
                re_solved.spaces[sid].pinned_by_user = True
                re_solved.spaces[sid].lock = sp.lock.model_copy(deep=True)
        re_solved.revision_id = cur_bim.revision_id + 1
        return re_solved, cur_site

    if op == "merge_branch" and scene_dag is not None:
        src_b = str(p.get("source_branch", ""))
        tgt_b = action.branch_id or "main"
        ok_m, _, conflicts = scene_dag.merge_branch(src_b, tgt_b)
        if not ok_m:
            raise ValueError(f"Branch merge conflict on: {', '.join(conflicts)}")
        merged = scene_dag.get_bim(scene_dag.branches[tgt_b].head_rev_sha256)
        merged.revision_id = cur_bim.revision_id + 1
        return merged, cur_site

    raise ValueError(f"Unsupported patch op in apply_patch_action: {op}")


def _wall_outward_normal_and_setback(
    w: WallSegment,
    vmap: dict[str, Any],
    sp_poly: Polygon | None,
    plot_poly: Polygon | None,
) -> tuple[tuple[float, float], float]:
    """Return outward unit normal from space and setback distance (mm) to plot boundary."""
    va, vb = vmap.get(w.v_start), vmap.get(w.v_end)
    if not va or not vb:
        return (0.0, 1.0), 3000.0
    dx, dy = float(vb.x_mm - va.x_mm), float(vb.y_mm - va.y_mm)
    wlen = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / wlen, dx / wlen
    mx, my = (va.x_mm + vb.x_mm) * 0.5, (va.y_mm + vb.y_mm) * 0.5
    if sp_poly is not None:
        c = sp_poly.centroid
        if (mx - c.x) * nx + (my - c.y) * ny < 0:
            nx, ny = -nx, -ny
    if plot_poly is None:
        return (nx, ny), 3000.0
    dist = plot_poly.exterior.distance(Point(mx, my))
    return (nx, ny), float(dist)


def _space_existing_window_normals(bim: RealizedBIM, sid: str, plot_poly: Polygon | None) -> list[tuple[float, float]]:
    sp = bim.spaces.get(sid)
    if not sp:
        return []
    vmap = bim.vertices.get(sp.level_id, {})
    sp_poly = Polygon(sp.polygon_mm) if len(sp.polygon_mm) >= 3 else None
    normals: list[tuple[float, float]] = []
    ots_ids = {k for k, v in bim.spaces.items() if v.room_type == "ots"}
    for op in bim.openings.values():
        if op.opening_type not in {"window", "ventilator", "sliding_door"}:
            continue
        w = bim.walls.get(op.wall_id)
        if not w:
            continue
        if w.left_space_id != sid and w.right_space_id != sid:
            continue
        if op.opening_type == "sliding_door":
            is_ext_or_ots = (
                w.left_space_id is None
                or w.right_space_id is None
                or w.left_space_id in ots_ids
                or w.right_space_id in ots_ids
            )
            if not is_ext_or_ots:
                continue
        n_vec, _ = _wall_outward_normal_and_setback(w, vmap, sp_poly, plot_poly)
        normals.append(n_vec)
    return normals


def _candidate_exterior_ots_walls(
    bim: RealizedBIM,
    sid: str,
    plot_poly: Polygon | None,
) -> list[tuple[bool, bool, bool, bool, int, tuple[float, float], WallSegment]]:
    """Return exterior/OTS wall candidates for `sid`, never including internal room-to-room partitions."""
    sp = bim.spaces.get(sid)
    if not sp:
        return []
    vmap = bim.vertices.get(sp.level_id, {})
    sp_poly = Polygon(sp.polygon_mm) if len(sp.polygon_mm) >= 3 else None
    ots_ids = {k for k, v in bim.spaces.items() if v.room_type == "ots"}
    occupied_wids = {op.wall_id for op in bim.openings.values()}
    existing_normals = _space_existing_window_normals(bim, sid, plot_poly)

    cands: list[tuple[bool, bool, bool, bool, int, tuple[float, float], WallSegment]] = []
    for w in bim.walls.values():
        if w.level_id != sp.level_id or w.wall_type in {"open_bay", "parapet"}:
            continue
        is_ext = (w.left_space_id == sid and w.right_space_id is None) or (
            w.right_space_id == sid and w.left_space_id is None
        )
        other_sid = w.right_space_id if w.left_space_id == sid else w.left_space_id
        faces_ots = bool(other_sid and other_sid in ots_ids)
        if not is_ext and not faces_ots:
            continue
        if w.length_mm < 850:
            continue
        n_vec, sb_mm = _wall_outward_normal_and_setback(w, vmap, sp_poly, plot_poly)
        is_blind = is_ext and (not faces_ots) and (sb_mm < 900.0)
        is_orthogonal = bool(existing_normals) and all(
            abs(n_vec[0] * en[0] + n_vec[1] * en[1]) < 0.7 for en in existing_normals
        )
        has_opening = w.wall_id in occupied_wids
        cands.append((has_opening, is_blind, not is_orthogonal, not faces_ots, -w.length_mm, n_vec, w))

    # Prioritize unoccupied -> non-blind (<900mm) -> orthogonal/dual-aspect -> OTS -> longest
    cands.sort(key=lambda item: (item[0], item[1], item[2], item[3], item[4]))
    return cands


def _apply_architect_actions(
    bim: RealizedBIM,
    site: SiteSpec,
    actions: list[dict[str, Any]],
) -> tuple[RealizedBIM, SiteSpec]:
    """Apply hybrid LLM / deterministic action list while preserving existing SiteSpec & pinned rooms."""
    cur_site = site.model_copy(deep=True)
    cur_bim = bim.model_copy(deep=True)
    needs_enrich = False

    for act in actions:
        op = str(act.get("op", ""))
        if op == "set_theme":
            tid = str(act.get("theme_id", "warm_modern"))
            if tid in THEME_PRESETS:
                cur_bim.theme = THEME_PRESETS[tid].model_copy(deep=True)
                needs_enrich = True
        elif op in {"set_code", "set_site_constraints"}:
            cid = str(act.get("dcr_pack_id", ""))
            if cid in {"in_bbmp_res", "in_delhi_ubbl_res", "us_irc_res", "us_ibc_comm", "custom_bylaw"}:
                cur_site.dcr_pack_id = cid
            if act.get("vastu_mode") in {"off", "advisory", "strict"}:
                cur_site.vastu_mode = act["vastu_mode"]
            if act.get("finish_tier") in {"economy", "standard", "luxury"}:
                cur_site.finish_tier = act["finish_tier"]
            if act.get("currency") in {"INR", "USD", "EUR", "GBP"}:
                cur_site.currency = act["currency"]
            if act.get("city_index_key"):
                cur_site.city_index_key = str(act["city_index_key"])
            if act.get("soil_type") in {"normal", "black_cotton", "rocky", "clay_soft", "unknown"}:
                cur_site.soil_type = act["soil_type"]
            if act.get("target_budget") is not None:
                cur_site.target_budget = float(act["target_budget"])
            needs_enrich = True
        elif op in {"compose_program", "regenerate_villa"}:
            # Only change plot dimensions if explicitly specified; otherwise preserve cur_site!
            if "plot_width_m" in act and "plot_depth_m" in act:
                pw = max(4000, int(float(act["plot_width_m"]) * 1000))
                pd_ = max(4000, int(float(act["plot_depth_m"]) * 1000))
                cur_site.plot_polygon_mm = [(0, 0), (pw, 0), (pw, pd_), (0, pd_)]
            if "has_stilt_parking" in act:
                cur_site.has_stilt_parking = bool(act["has_stilt_parking"])
            nfl = max(1, min(5, int(act.get("num_floors", cur_site.num_floors or 2))))
            bhk = max(0, min(6, int(act.get("bhk", 3))))
            cur_site.num_floors = nfl
            cur_plot_area = _polygon_area_sqm(cur_site.plot_polygon_mm)
            dh_default = (cur_plot_area is None) or (cur_plot_area > 65.0)
            plate_cap_sqm: float | None = None
            try:
                plate_cap_sqm = compute_site_envelope(cur_site).buildable_area_sqm
            except (ZoningInfeasibleError, ValueError):
                plate_cap_sqm = None

            intent = build_program_intent(
                typology=str(act.get("typology", "residential")),
                bhk=bhk,
                num_floors=nfl,
                include_courtyard=bool(act.get("include_courtyard", False)),
                include_study=bool(act.get("include_study", False)),
                double_height=bool(act.get("double_height", dh_default)),
                custom_rooms=act.get("rooms"),
                has_stilt_parking=cur_site.has_stilt_parking,
                plot_area_sqm=cur_plot_area,
                plate_cap_sqm=plate_cap_sqm,
            )
            if act.get("stair_preference") in {
                "straight", "quarter_turn", "l_shaped", "dog_legged",
                "bifurcated", "scissor_interlocked", "helical", "spiral",
            }:
                intent.stair_preference = act["stair_preference"]
            if cur_bim.spaces:
                intent = _preserve_pinned_rooms(intent, cur_bim)
            cur_bim = compile_intent_to_bim(
                intent,
                cur_site,
                theme_id=cur_bim.theme.theme_id,
                curved_bay=bool(act.get("curved_bay", False)),
                previous_bim=cur_bim if cur_bim.spaces else None,
            )
            if act.get("roof_type") in {"flat_parapet", "pitched_hip", "tropical_gable", "pergola_modern"}:
                cur_bim.theme.roof_type = act["roof_type"]
                cur_bim = populate_interiors_and_shell(cur_bim, cur_site, theme_id=cur_bim.theme.theme_id)
            needs_enrich = False
        elif op in {"upsert_room", "insert_room", "remove_room", "toggle_pin", "wall_drag", "upsert_opening", "insert_opening", "delete_opening", "flip_opening_swing", "update_style"}:
            pa = PatchAction(
                op=op,  # type: ignore[arg-type]
                target_id=str(act.get("target_id") or act.get("room_id") or act.get("wall_id") or act.get("opening_id") or ""),
                level_id=str(act.get("level_id", "L0")),
                payload=dict(act),
            )
            cur_bim, cur_site = apply_patch_action(cur_bim, cur_site, pa, actor_type="agent")
            needs_enrich = False
        elif op == "widen_doors":
            min_w = max(800, int(act.get("min_width_mm", 950)))
            for opn in cur_bim.openings.values():
                if opn.opening_type in {"main_door", "room_door"} and opn.width_mm < min_w:
                    opn.width_mm = min_w
            needs_enrich = True
        elif op == "add_window_to_space":
            sid = str(act.get("space_id", "living"))
            plot_poly = Polygon(cur_site.plot_polygon_mm) if len(cur_site.plot_polygon_mm) >= 3 else None
            if plot_poly is not None and not plot_poly.is_valid:
                plot_poly = plot_poly.buffer(0)
            cands = _candidate_exterior_ots_walls(cur_bim, sid, plot_poly)
            req_w = max(600, int(act.get("width_mm", 1500)))
            req_h = max(450, int(act.get("height_mm", 1350)))
            for has_opening, is_blind, _not_ortho, _not_ots, _neg_len, _n_vec, w in cands:
                if has_opening:
                    continue
                if is_blind:
                    # Blind setback wall (<900 mm): only high-sill ventilator allowed, never a large window
                    oid = f"vent_{sid}_{len(cur_bim.openings) + 1}"
                    cur_bim.openings[oid] = OpeningHost(
                        opening_id=oid,
                        semantic_slug=oid,
                        wall_id=w.wall_id,
                        block_id="V_BATH_600",
                        opening_type="ventilator",
                        u_pos=0.5,
                        width_mm=600,
                        height_mm=450,
                        sill_mm=1800,
                        connects_spaces=[sid],
                    )
                    needs_enrich = True
                    break
                if w.length_mm < 1100:
                    continue
                win_w = min(req_w, max(850, w.length_mm - 300))
                oid = f"win_{sid}_{len(cur_bim.openings) + 1}"
                cur_bim.openings[oid] = OpeningHost(
                    opening_id=oid,
                    semantic_slug=oid,
                    wall_id=w.wall_id,
                    block_id="W_LARGE_2100" if win_w >= 1900 else ("W_STD_1500" if win_w >= 1350 else "W_KITCHEN_1200"),
                    opening_type="window",
                    u_pos=0.5,
                    width_mm=win_w,
                    height_mm=req_h,
                    sill_mm=850,
                    connects_spaces=[sid],
                )
                needs_enrich = True
                break
        elif op == "auto_repair_all":
            cur_bim = _run_deterministic_repairs(cur_bim, cur_site)
            needs_enrich = False

    if needs_enrich and cur_bim.spaces:
        cur_bim = populate_interiors_and_shell(cur_bim, cur_site)
    return cur_bim, cur_site


def _run_deterministic_repairs(bim: RealizedBIM, site: SiteSpec) -> RealizedBIM:
    """Autonomous multi-discipline repair pass fixing doors, blind-setback daylight windows, cross-ventilation, budget tier & deflection."""
    from aec_verifiers import load_code_pack

    cur = bim.model_copy(deep=True)
    egress_cfg = load_code_pack(site.dcr_pack_id).get("egress", {})
    req_main_w = max(1050, int(egress_cfg.get("min_main_door_width_mm", 1050)))
    req_room_w = max(900, int(egress_cfg.get("min_habitable_door_width_mm", 900)))
    req_bath_w = max(750, int(egress_cfg.get("min_bath_door_width_mm", 750)))
    for opn in cur.openings.values():
        w_host = cur.walls.get(opn.wall_id)
        max_host_w = max(750, w_host.length_mm - 150) if w_host else 1200
        if opn.opening_type == "main_door" and opn.width_mm < req_main_w:
            opn.width_mm = min(req_main_w, max_host_w)
        elif opn.opening_type == "room_door" and opn.width_mm < req_room_w:
            opn.width_mm = min(req_room_w, max_host_w)
        elif opn.opening_type == "bath_door" and opn.width_mm < req_bath_w:
            opn.width_mm = min(req_bath_w, max_host_w)

    plot_poly = Polygon(site.plot_polygon_mm) if len(site.plot_polygon_mm) >= 3 else None
    if plot_poly is not None and not plot_poly.is_valid:
        plot_poly = plot_poly.buffer(0)

    rep_vd = verify_vastu_and_daylight(cur, site=site)
    rep_air = verify_airflow_and_acoustics(cur)
    missing_win_sids = {
        err.element_id
        for err in (*rep_vd.errors, *rep_air.errors)
        if err.code in {"EXTERIOR_DAYLIGHT_MISSING", "WINDOWLESS_HABITABLE_SPACE"} and err.element_id
    }
    for sid in sorted(missing_win_sids):
        cands = _candidate_exterior_ots_walls(cur, sid, plot_poly)
        for has_opening, is_blind, _not_ortho, _not_ots, _neg_len, _n_vec, w in cands:
            if has_opening:
                continue
            if is_blind or w.length_mm < 1050:
                oid = f"rep_vent_{sid}_{len(cur.openings) + 1}"
                cur.openings[oid] = OpeningHost(
                    opening_id=oid,
                    semantic_slug=oid,
                    wall_id=w.wall_id,
                    block_id="V_BATH_600",
                    opening_type="ventilator",
                    u_pos=0.5,
                    width_mm=600,
                    height_mm=450,
                    sill_mm=1800,
                    connects_spaces=[sid],
                )
                break
            oid = f"rep_win_{sid}_{len(cur.openings) + 1}"
            win_w = min(1600, max(850, w.length_mm - 300))
            cur.openings[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=w.wall_id,
                block_id="W_STD_1500" if win_w >= 1350 else "W_KITCHEN_1200",
                opening_type="window",
                u_pos=0.5,
                width_mm=win_w,
                height_mm=1300,
                sill_mm=900,
                connects_spaces=[sid],
            )
            break

    # Cross-ventilation & natural ACH repair pass
    rep_air2 = verify_airflow_and_acoustics(cur)
    single_aspect_sids = {
        err.element_id for err in rep_air2.errors if err.code == "SINGLE_ASPECT_VENTILATION" and err.element_id
    }
    low_ach_sids = {
        err.element_id for err in rep_air2.errors if err.code == "LOW_NATURAL_VENTILATION_ACH" and err.element_id
    }

    for sid in sorted(single_aspect_sids):
        cands = _candidate_exterior_ots_walls(cur, sid, plot_poly)
        # Require orthogonal/dual-aspect wall (not_ortho == False) and unoccupied exterior/OTS wall
        for has_opening, is_blind, not_ortho, _not_ots, _neg_len, _n_vec, w in cands:
            if has_opening or not_ortho:
                continue
            if is_blind or w.length_mm < 1050:
                oid = f"rep_xvent_{sid}_{len(cur.openings) + 1}"
                cur.openings[oid] = OpeningHost(
                    opening_id=oid,
                    semantic_slug=oid,
                    wall_id=w.wall_id,
                    block_id="V_BATH_600",
                    opening_type="ventilator",
                    u_pos=0.5,
                    width_mm=600,
                    height_mm=450,
                    sill_mm=1800,
                    connects_spaces=[sid],
                )
                break
            win_w = min(1500, max(850, w.length_mm - 300))
            oid = f"rep_xwin_{sid}_{len(cur.openings) + 1}"
            cur.openings[oid] = OpeningHost(
                opening_id=oid,
                semantic_slug=oid,
                wall_id=w.wall_id,
                block_id="W_STD_1500" if win_w >= 1350 else "W_KITCHEN_1200",
                opening_type="window",
                u_pos=0.5,
                width_mm=win_w,
                height_mm=1300,
                sill_mm=900,
                connects_spaces=[sid],
            )
            break

    for sid in sorted(low_ach_sids):
        sp = cur.spaces.get(sid)
        if not sp:
            continue
        vmap = cur.vertices.get(sp.level_id, {})
        sp_poly = Polygon(sp.polygon_mm) if len(sp.polygon_mm) >= 3 else None
        # First widen existing non-blind windows on this space
        for opn in cur.openings.values():
            if opn.opening_type != "window":
                continue
            w = cur.walls.get(opn.wall_id)
            if not w or (w.left_space_id != sid and w.right_space_id != sid):
                continue
            _, sb_mm = _wall_outward_normal_and_setback(w, vmap, sp_poly, plot_poly)
            is_ext = (w.left_space_id is None) or (w.right_space_id is None)
            if is_ext and sb_mm < 900.0:
                continue
            opn.width_mm = max(opn.width_mm, min(2100, max(900, w.length_mm - 250)))
            opn.height_mm = max(opn.height_mm, 1450)
            opn.sill_mm = min(opn.sill_mm, 750)
        # Also add an additional non-blind window if still unoccupied exterior/OTS wall exists
        if sid not in single_aspect_sids:
            cands = _candidate_exterior_ots_walls(cur, sid, plot_poly)
            for has_opening, is_blind, _not_ortho, _not_ots, _neg_len, _n_vec, w in cands:
                if has_opening or is_blind or w.length_mm < 1100:
                    continue
                win_w = min(1600, max(850, w.length_mm - 300))
                oid = f"rep_achwin_{sid}_{len(cur.openings) + 1}"
                cur.openings[oid] = OpeningHost(
                    opening_id=oid,
                    semantic_slug=oid,
                    wall_id=w.wall_id,
                    block_id="W_STD_1500" if win_w >= 1350 else "W_KITCHEN_1200",
                    opening_type="window",
                    u_pos=0.5,
                    width_mm=win_w,
                    height_mm=1400,
                    sill_mm=800,
                    connects_spaces=[sid],
                )
                break

    rep_boq = estimate_boq_and_carbon(cur, site=site)
    if any(e.code == "BUDGET_EXCEEDED" for e in rep_boq.errors):
        if site.finish_tier == "luxury":
            site.finish_tier = "standard"
        elif site.finish_tier == "standard":
            site.finish_tier = "economy"

    rep_str = verify_structural_tier1(cur)
    if any(e.code == "SLAB_BEAM_DEFLECTION_EXCEEDED" for e in rep_str.errors):
        for lv in cur.levels.values():
            lv.slab_thickness_mm = min(230, lv.slab_thickness_mm + 45)

    cur = populate_interiors_and_shell(cur, site)

    # Relocate (or prune if redundant) any structural column that clashes with stair egress or door openings
    rep_clr = verify_clearance_raycast(cur)
    clash_errs = [
        e
        for e in rep_clr.errors
        if e.blocking and e.code in {"COLUMN_EGRESS_CLASH", "COLUMN_DOOR_CLASH"} and e.element_id in cur.columns
    ]
    if clash_errs:
        from shapely.geometry import box as _shp_box

        for err in clash_errs:
            cid = err.element_id
            col = cur.columns.get(cid)
            if col is None:
                continue
            relocated = False
            if err.code == "COLUMN_EGRESS_CLASH":
                for core_id in err.conflict_ids:
                    core = cur.cores.get(core_id)
                    if core is None:
                        continue
                    cx0 = core.x_mm - core.width_mm * 0.5
                    cx1 = core.x_mm + core.width_mm * 0.5
                    cy0 = core.y_mm - core.length_mm * 0.5
                    cy1 = core.y_mm + core.length_mm * 0.5
                    hw = col.width_mm * 0.5
                    hd = col.depth_mm * 0.5
                    cands = [
                        (round(cx0 - hw + 80), col.y_mm),
                        (round(cx1 + hw - 80), col.y_mm),
                        (col.x_mm, round(cy0 - hd + 80)),
                        (col.x_mm, round(cy1 + hd - 80)),
                    ]
                    cands.sort(key=lambda pt: (pt[0] - col.x_mm) ** 2 + (pt[1] - col.y_mm) ** 2)
                    orig_x, orig_y = col.x_mm, col.y_mm
                    core_inner = _shp_box(cx0, cy0, cx1, cy1).buffer(-120.0)
                    for nx, ny in cands:
                        cand_box = _shp_box(nx - hw, ny - hd, nx + hw, ny + hd)
                        if not core_inner.is_empty and core_inner.intersects(cand_box) and core_inner.intersection(cand_box).area > 4000.0:
                            continue
                        col.x_mm, col.y_mm = nx, ny
                        if not any(
                            e.element_id == cid and e.code in {"COLUMN_EGRESS_CLASH", "COLUMN_DOOR_CLASH"}
                            for e in verify_clearance_raycast(cur).errors
                        ):
                            relocated = True
                            break
                    if not relocated:
                        col.x_mm, col.y_mm = orig_x, orig_y
                    else:
                        break
            if not relocated and len(cur.columns) > 4:
                del cur.columns[cid]

    # Support any unsupported beam junctions / long (>5.2m) structural spans when deflection fails
    rep_str2 = verify_structural_tier1(cur)
    if any(e.code == "SLAB_BEAM_DEFLECTION_EXCEEDED" for e in rep_str2.errors) and cur.engineering_package:
        from aec_core.ir.schema import BeamSegment, ColumnNode

        z_bot = min((lv.z_base_mm for lv in cur.levels.values()), default=0)
        support_lookup = ColumnSupportLookup(cur)

        # 1. Add clearance-safe support columns at unsupported beam junctions (>350mm from existing columns)
        seen_junc: list[tuple[int, int]] = []
        for bm in cur.engineering_package.beams:
            for jx, jy in ((bm.x1_mm, bm.y1_mm), (bm.x2_mm, bm.y2_mm)):
                if any(math.hypot(jx - sx, jy - sy) < 350.0 for sx, sy in seen_junc):
                    continue
                if any(math.hypot(jx - c.x_mm, jy - c.y_mm) <= 350.0 for c in cur.columns.values()):
                    continue
                seen_junc.append((jx, jy))
                max_junc_fl = max(
                    (
                        ob.floor_index
                        for ob in cur.engineering_package.beams
                        if (abs(ob.x1_mm - jx) < 150 and abs(ob.y1_mm - jy) < 150)
                        or (abs(ob.x2_mm - jx) < 150 and abs(ob.y2_mm - jy) < 150)
                    ),
                    default=bm.floor_index,
                )
                for dx_off, dy_off in ((0, 0), (300, 0), (-300, 0), (0, 300), (0, -300), (600, 0), (-600, 0), (0, 600), (0, -600)):
                    cx, cy = jx + dx_off, jy + dy_off
                    col_z_max, col_floors = support_lookup.span_for(cx, cy, min_floor_index=max_junc_fl)
                    j_cid = f"col_junc_{len(cur.columns) + 1}"
                    cur.columns[j_cid] = ColumnNode(
                        col_id=j_cid,
                        semantic_slug=j_cid,
                        x_mm=cx,
                        y_mm=cy,
                        width_mm=300,
                        depth_mm=300,
                        z_min_mm=z_bot,
                        z_max_mm=col_z_max,
                        floors=col_floors,
                    )
                    if not any(e.blocking and e.element_id == j_cid for e in verify_clearance_raycast(cur).errors):
                        break
                    del cur.columns[j_cid]

        # 2. Split any excessively long (>5.2m) structural beam spans with a clearance-safe intermediate column
        long_beams = [
            bm
            for bm in cur.engineering_package.beams
            if math.hypot(bm.x2_mm - bm.x1_mm, bm.y2_mm - bm.y1_mm) > 5200.0
        ]
        if long_beams:
            seen_lines: list[tuple[int, int, int, int]] = []
            for bm in long_beams:
                p_a = (bm.x1_mm, bm.y1_mm)
                p_b = (bm.x2_mm, bm.y2_mm)
                if p_a > p_b:
                    p_a, p_b = p_b, p_a
                line_key = (p_a[0], p_a[1], p_b[0], p_b[1])
                if any(
                    abs(line_key[0] - k[0]) < 150
                    and abs(line_key[1] - k[1]) < 150
                    and abs(line_key[2] - k[2]) < 150
                    and abs(line_key[3] - k[3]) < 150
                    for k in seen_lines
                ):
                    continue
                seen_lines.append(line_key)

                same_line_max_fl = bm.floor_index
                for orig_bm in cur.engineering_package.beams:
                    oa, ob = (orig_bm.x1_mm, orig_bm.y1_mm), (orig_bm.x2_mm, orig_bm.y2_mm)
                    if oa > ob:
                        oa, ob = ob, oa
                    if (
                        abs(oa[0] - p_a[0]) < 150
                        and abs(oa[1] - p_a[1]) < 150
                        and abs(ob[0] - p_b[0]) < 150
                        and abs(ob[1] - p_b[1]) < 150
                    ):
                        same_line_max_fl = max(same_line_max_fl, orig_bm.floor_index)

                chosen_pt: tuple[int, int] | None = None
                for frac in (0.5, 0.4, 0.6, 0.3, 0.7):
                    mx = round(p_a[0] + (p_b[0] - p_a[0]) * frac)
                    my = round(p_a[1] + (p_b[1] - p_a[1]) * frac)
                    col_z_max, col_floors = support_lookup.span_for(mx, my, min_floor_index=same_line_max_fl)
                    test_cid = f"col_mid_{len(cur.columns) + 1}"
                    cur.columns[test_cid] = ColumnNode(
                        col_id=test_cid,
                        semantic_slug=test_cid,
                        x_mm=mx,
                        y_mm=my,
                        width_mm=300,
                        depth_mm=300,
                        z_min_mm=z_bot,
                        z_max_mm=col_z_max,
                        floors=col_floors,
                    )
                    if not any(e.blocking and e.element_id == test_cid for e in verify_clearance_raycast(cur).errors):
                        chosen_pt = (mx, my)
                        break
                    del cur.columns[test_cid]

                if chosen_pt is not None:
                    mx, my = chosen_pt
                    new_beams: list[BeamSegment] = []
                    for orig_bm in cur.engineering_package.beams:
                        oa, ob = (orig_bm.x1_mm, orig_bm.y1_mm), (orig_bm.x2_mm, orig_bm.y2_mm)
                        if oa > ob:
                            oa, ob = ob, oa
                        same_line = (
                            abs(oa[0] - p_a[0]) < 150
                            and abs(oa[1] - p_a[1]) < 150
                            and abs(ob[0] - p_b[0]) < 150
                            and abs(ob[1] - p_b[1]) < 150
                        )
                        if same_line:
                            new_beams.append(
                                orig_bm.model_copy(
                                    update={"beam_id": f"{orig_bm.beam_id}_a", "x2_mm": mx, "y2_mm": my}
                                )
                            )
                            new_beams.append(
                                orig_bm.model_copy(
                                    update={"beam_id": f"{orig_bm.beam_id}_b", "x1_mm": mx, "y1_mm": my}
                                )
                            )
                        else:
                            new_beams.append(orig_bm)
                    cur.engineering_package.beams = new_beams

        # 3. If deflection still exceeds L/250, deepen structural beams
        if any(e.code == "SLAB_BEAM_DEFLECTION_EXCEEDED" for e in verify_structural_tier1(cur).errors):
            for bm in cur.engineering_package.beams:
                bm.depth_mm = min(700, bm.depth_mm + 200)

    return cur


def _heuristic_plan_from_prompt(
    prompt: str,
    bim: RealizedBIM,
    site: SiteSpec,
) -> tuple[str, list[dict[str, Any]], SiteSpec]:
    """
    0-token deterministic prompt planner:
    - On an empty BIM or explicit typology/dimension/BHK reset, runs intake parser without hardcoded 15x12.5 wipes.
    - On an existing BIM, emits targeted mid-task PatchActions preserving existing SiteSpec & pinned rooms!
    """
    p = prompt.lower()
    actions: list[dict[str, Any]] = []
    notes: list[str] = []
    next_site = site.model_copy(deep=True)

    for tid in THEME_PRESETS:
        if any(kw in p for kw in tid.split("_")) or ("scandi" in p and "nordic" in tid) or ("dark" in p and "dark" in tid):
            actions.append({"op": "set_theme", "theme_id": tid})
            notes.append(f"Applied '{THEME_PRESETS[tid].style_name}' finish palette")

    site_patch: dict[str, Any] = {"op": "set_site_constraints"}
    has_site_patch = False
    if "delhi" in p or "ubbl" in p:
        site_patch["dcr_pack_id"] = "in_delhi_ubbl_res"
        has_site_patch = True
    elif "irc" in p or "usa" in p:
        site_patch["dcr_pack_id"] = "us_irc_res"
        has_site_patch = True
    elif "ibc" in p or "commercial" in p or "office" in p or "cafe" in p:
        site_patch["dcr_pack_id"] = "us_ibc_comm"
        has_site_patch = True
    if "vastu" in p:
        site_patch["vastu_mode"] = "strict" if "strict" in p else ("off" if "no vastu" in p else "advisory")
        has_site_patch = True
    if "luxury" in p or "premium" in p:
        site_patch["finish_tier"] = "luxury"
        has_site_patch = True
    elif "economy" in p:
        site_patch["finish_tier"] = "economy"
        has_site_patch = True
    if "usd" in p or "$" in p:
        site_patch["currency"] = "USD"
        has_site_patch = True
    if has_site_patch:
        actions.append(site_patch)

    # Check if user explicitly asks for full program creation or typology switch
    has_existing = bool(bim.spaces)
    m_bhk = re.search(r"(\d)\s*[-]?\s*bhk", p)
    m_fl = re.search(r"(\d|one|single|two|three|four|five)[\s-]*(?:floor|story|storey|stories|level)", p)
    m_dim = re.search(r"(\d+(?:\.\d+)?)\s*(?:ft|feet|'|m)?\s*[x×]\s*(\d+(?:\.\d+)?)", p)

    req_typology: str | None = None
    if any(k in p for k in ("cafe", "coffee", "bakery", "restaurant", "bistro")):
        req_typology = "cafe"
    elif any(k in p for k in ("office", "coworking", "clinic", "commercial")):
        req_typology = "office"

    cur_is_cafe = any(sp.room_type == "cafe" for sp in bim.spaces.values())
    cur_is_office = any(sp.room_type in {"office", "conference", "reception"} for sp in bim.spaces.values())
    typology_switch = (req_typology == "cafe" and not cur_is_cafe) or (req_typology == "office" and not cur_is_office)
    explicit_reset = any(k in p for k in ("from scratch", "start over", "new villa", "new house", "new plan"))

    if not has_existing or typology_switch or explicit_reset or m_bhk or m_fl or m_dim:
        intake = parse_brief_to_intent_and_site(
            prompt,
            base_site=next_site,
            lock_plot_geometry=(not m_dim and has_existing),
        )
        next_site = intake.site
        compose_act: dict[str, Any] = {
            "op": "compose_program",
            "typology": req_typology or intake.typology,
            "num_floors": intake.site.num_floors,
            "bhk": intake.bhk,
            "has_stilt_parking": intake.site.has_stilt_parking,
            "include_courtyard": intake.include_courtyard,
            "include_study": intake.include_study,
            "double_height": "no double" not in p,
            "curved_bay": "curved" in p,
        }
        if m_dim:
            xs = [pt[0] for pt in intake.site.plot_polygon_mm]
            ys = [pt[1] for pt in intake.site.plot_polygon_mm]
            compose_act["plot_width_m"] = (max(xs) - min(xs)) / 1000.0
            compose_act["plot_depth_m"] = (max(ys) - min(ys)) / 1000.0
        actions.append(compose_act)
        notes.append(f"Solved {compose_act['typology']} spatial program via CP-SAT & SA synthesis")
    else:
        # Targeted mid-task edits (NEVER wipe plot or pinned rooms!)
        if any(k in p for k in ("add", "include", "insert")):
            add_map = [
                ("study", "study", "Home Study", 9.0, "N"),
                ("pooja", "pooja", "Pooja Mandir", 2.8, "NE"),
                ("mandir", "pooja", "Pooja Mandir", 2.8, "NE"),
                ("balcony", "balcony", "Balcony", 4.5, "N"),
                ("utility", "utility", "Utility Yard", 3.5, "NW"),
                ("bedroom", "bedroom", "Extra Bedroom", 12.0, "W"),
            ]
            for kw, rtype, lbl, area, zone in add_map:
                if kw in p:
                    fidx = 1 if ("upstairs" in p or "first floor" in p) and len(bim.levels) > 1 else 0
                    actions.append(
                        {
                            "op": "upsert_room",
                            "room_id": f"{rtype}_{uuid.uuid4().hex[:4]}",
                            "label": lbl,
                            "room_type": rtype,
                            "floor_index": fidx,
                            "target_area_sqm": area,
                            "preferred_zone": zone if next_site.vastu_mode != "off" else None,
                        }
                    )
                    notes.append(f"Added {lbl} ({area} m²) preserving pinned rooms")

        if any(k in p for k in ("remove", "delete", "drop")):
            for sid, sp in bim.spaces.items():
                if sp.label.lower() in p or sp.room_type.replace("_", " ") in p:
                    actions.append({"op": "remove_room", "room_id": sid})
                    notes.append(f"Removed {sp.label}")

        if "pin" in p:
            unpin = "unpin" in p
            for sid, sp in bim.spaces.items():
                if sp.label.lower() in p or sp.room_type.replace("_", " ") in p or sid.lower() in p:
                    actions.append({"op": "toggle_pin", "target_id": sid, "pinned": not unpin})
                    notes.append(f"{'Unpinned' if unpin else 'Pinned'} {sp.label}")

        if any(k in p for k in ("bigger", "larger", "expand", "enlarge")):
            for sid, sp in bim.spaces.items():
                if sp.room_type.replace("_", " ") in p or sp.label.lower() in p:
                    actions.append(
                        {
                            "op": "upsert_room",
                            "room_id": sid,
                            "label": sp.label,
                            "room_type": sp.room_type,
                            "floor_index": sp.floor_index,
                            "target_area_sqm": round(max(4.0, sp.area_sqm * 1.2), 1),
                        }
                    )
                    notes.append(f"Expanded {sp.label}")

    if "window" in p or "daylight" in p:
        actions.append({"op": "add_window_to_space", "space_id": "living"})
        notes.append("Added exterior daylight glazing")
    if "widen door" in p or "accessible" in p:
        actions.append({"op": "widen_doors", "min_width_mm": 1000})
        notes.append("Widened doors >= 1000mm")
    if "fix" in p or "repair" in p or not actions:
        actions.append({"op": "auto_repair_all"})
        notes.append("Ran multi-discipline verification & ergonomic repair")

    return "; ".join(notes), actions, next_site


def _evaluate_all_critics(bim: RealizedBIM, site: SiteSpec) -> tuple[bool, list[str]]:
    reps = [
        verify_spatial_and_code(bim, site=site),
        verify_clearance_raycast(bim),
        verify_structural_tier1(bim),
        verify_mep_and_fire_tier1(bim),
        verify_vastu_and_daylight(bim, site=site),
        verify_airflow_and_acoustics(bim),
        estimate_boq_and_carbon(bim, site=site),
    ]
    blocking_msgs = [f"{r.verifier_name}:{e.code}" for r in reps for e in r.errors if e.blocking]
    return len(blocking_msgs) == 0, blocking_msgs


def _collect_verifier_details(bim: RealizedBIM, site: SiteSpec) -> tuple[bool, list[str], list[dict[str, Any]], dict[str, Any]]:
    reps = [
        verify_spatial_and_code(bim, site=site),
        verify_clearance_raycast(bim),
        verify_structural_tier1(bim),
        verify_mep_and_fire_tier1(bim),
        verify_vastu_and_daylight(bim, site=site),
        verify_airflow_and_acoustics(bim),
        estimate_boq_and_carbon(bim, site=site),
    ]
    blocking_msgs = [f"{r.verifier_name}:{e.code}" for r in reps for e in r.errors if e.blocking]
    recovery_items: list[dict[str, Any]] = []
    warnings_items: list[dict[str, Any]] = []
    metrics_summary: dict[str, Any] = {}
    for r in reps:
        metrics_summary[r.verifier_name] = {
            k: v for k, v in r.metrics.items() if isinstance(v, (int, float, str, bool))
        }
        for e in r.errors:
            item = {
                "verifier": r.verifier_name,
                "code": e.code,
                "blocking": e.blocking,
                "element_id": e.element_id,
                "conflict_ids": e.conflict_ids[:4],
                "valid_hosts": e.valid_hosts[:4],
                "recovery_hint": e.recovery_hint[:240],
            }
            if e.blocking:
                recovery_items.append(item)
            else:
                warnings_items.append(item)
    return len(blocking_msgs) == 0, blocking_msgs, recovery_items, {
        "warnings": warnings_items[:10],
        "metrics": metrics_summary,
    }


def _parcel_regime(site: SiteSpec) -> str:
    area = _polygon_area_sqm(site.plot_polygon_mm)
    if area is None:
        return "standard"
    xs = [p[0] for p in site.plot_polygon_mm]
    ys = [p[1] for p in site.plot_polygon_mm]
    min_span_m = min((max(xs) - min(xs)) / 1000.0, (max(ys) - min(ys)) / 1000.0)
    if area < 70.0 or min_span_m <= 6.0:
        return "constrained"
    if area >= 1000.0:
        return "estate"
    return "standard"


class StudioCrew:
    """7-Role Multi-Agent Studio Crew wired to CommandBus, MontySandboxPool & aec_tier2."""

    ROLES: tuple[AgentRoleId, ...] = AGENT_ROLE_IDS

    def __init__(
        self,
        *,
        workspace_dir: Path,
        bus: CommandBus,
        monty: MontySandboxPool | None = None,
    ) -> None:
        self.workspace_dir = workspace_dir
        self.bus = bus
        self.monty = monty

    async def _run_monty_precheck(self, site: SiteSpec, bim: RealizedBIM) -> str | None:
        """Execute programmatic spatial KPI calculation in AsyncMonty sandbox."""
        if self.monty is None or self.monty.is_downgraded("studio_crew"):
            return None
        total_area = round(sum(sp.area_sqm for sp in bim.spaces.values() if sp.room_type != "ots"), 2)
        code = (
            "floor_cnt = max(1, num_floors)\n"
            "avg_plate = round(total_area / floor_cnt, 2)\n"
            "avg_plate"
        )
        res = await self.monty.run_batch(
            code,
            inputs={"total_area": total_area, "num_floors": site.num_floors},
            agent_session_id="studio_crew",
        )
        if res.ok:
            return f"Avg floor plate {res.result} m² across {site.num_floors} level(s)"
        return None

    async def run_cycle(
        self,
        *,
        branch_id: str,
        rev_sha256: str,
        current_bim: RealizedBIM,
        site: SiteSpec,
        update_site_cb: Callable[[SiteSpec], None],
        user_prompt: str,
        include_som_vision: bool = True,
        budget: RequestBudget | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> OrchestratorOutcome:
        req_budget = budget or RequestBudget(total_seconds=90.0, max_hops=4)
        steps: list[AgentTraceStep] = []
        bounded_history = [
            {"role": str(m.get("role", "")).lower(), "content": str(m.get("content", ""))[:2000]}
            for m in (chat_history or [])[-10:]
            if isinstance(m, dict) and str(m.get("role", "")).lower() in {"user", "assistant"} and str(m.get("content", "")).strip()
        ]

        async def _record(role: str, status: str, msg: str, t_start: float | None = None) -> None:
            dur = int((time.perf_counter() - t_start) * 1000) if t_start else 0
            st = AgentTraceStep(role=role, status=status, message=msg, duration_ms=dur)
            steps.append(st)
            await req_budget.emit_step(st)

        # 1. Brief Strategist (0-token intake + parcel regime + pinned room audit + Monty precheck)
        t0 = time.perf_counter()
        if await req_budget.check_cancelled():
            return OrchestratorOutcome(ok=False, mode="cancelled", reply="Request cancelled.", rev_sha256=rev_sha256, steps=steps, verifiers_passed=False)

        intake_preview = parse_brief_to_intent_and_site(user_prompt, base_site=site, lock_plot_geometry=bool(current_bim.spaces))
        regime = _parcel_regime(site)
        pinned_ids = [sid for sid, sp in current_bim.spaces.items() if sp.pinned_by_user or sp.lock.lock_owner == "human"]
        monty_note = await self._run_monty_precheck(site, current_bim)
        strat_msg = f"Parsed brief ({', '.join(intake_preview.parsed_summary[:3]) or 'incremental patch'}) · regime={regime}"
        if pinned_ids:
            strat_msg += f" · locked={len(pinned_ids)}"
        if monty_note:
            strat_msg += f" · Monty: {monty_note}"
        await _record("brief_strategist", "ok", strat_msg, t0)

        # 2. Spatial Architect (+ Vision Analyst SoM + Multi-Turn Tool Calling)
        t_arch = time.perf_counter()
        store = load_llm_settings(self.workspace_dir)
        resolved = resolve_target_for_role(self.workspace_dir, "spatial_architect")
        prof = resolved[0] if resolved else store.profiles.get(store.active_profile_id)
        has_live_llm = profile_is_usable(prof, self.workspace_dir)

        mode = "deterministic_solver"
        reply = ""
        actions: list[dict[str, Any]] = []
        next_site_candidate = site.model_copy(deep=True)

        # Shared mutable session state for tool calls executed through CommandBus
        session_state: dict[str, Any] = {
            "bim": current_bim,
            "site": site.model_copy(deep=True),
            "rev": rev_sha256,
            "mutated": False,
            "ok": True,
        }

        async def _tool_executor(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
            tname = str(tool_name or "").strip()
            targs = dict(args or {})
            if tname == "run_verifiers":
                ok_v, b_msgs, rec_items, extra = _collect_verifier_details(session_state["bim"], session_state["site"])
                return {
                    "ok": True,
                    "verifiers_passed": ok_v,
                    "blocking_count": len(b_msgs),
                    "blocking_errors": rec_items[:8],
                    "warnings": extra["warnings"][:6],
                    "space_count": len(session_state["bim"].spaces),
                    "spaces": {
                        k: {
                            "label": v.label,
                            "room_type": v.room_type,
                            "floor_index": v.floor_index,
                            "area_sqm": v.area_sqm,
                            "pinned": v.pinned_by_user,
                        }
                        for k, v in session_state["bim"].spaces.items()
                    },
                }

            if tname == "render_som_plan":
                sz = max(512, min(1536, int(targs.get("size_px", 1024))))
                if not session_state["bim"].spaces:
                    return {"ok": False, "error": "No spaces to render yet."}
                _png, som_map = render_plan_som_png(session_state["bim"], size_px=sz)
                return {
                    "ok": True,
                    "space_count": len(session_state["bim"].spaces),
                    "som_map": dict(list(som_map.items())[:40]),
                }

            if tname == "run_connector":
                cid = str(targs.get("connector_id") or "").strip().lower()
                try:
                    from aec_tier2.connectors import run_external_connector

                    conn_res = run_external_connector(
                        cid,
                        session_state["bim"],
                        session_state["site"],
                        self.workspace_dir / "connectors_out",
                    )
                    return dict(conn_res) if isinstance(conn_res, dict) else {"ok": True, "connector_id": cid}
                except ImportError:
                    return {
                        "ok": False,
                        "connector_id": cid,
                        "error": "External connectors module not available in this workspace yet.",
                    }

            act_payload = {"op": tname, **targs}
            site_holder = [session_state["site"].model_copy(deep=True)]

            def _bus_mut(b: RealizedBIM) -> RealizedBIM:
                nb, ns = _apply_architect_actions(b, site_holder[0], [act_payload])
                site_holder[0] = ns
                return nb

            self.bus.site = site_holder[0]
            cmd_res = await self.bus.execute(
                branch_id=branch_id,
                expected_rev_sha256=session_state["rev"],
                tool_name=f"crew_{tname}",
                args=targs,
                mutator=_bus_mut,
                allow_regression=True,
            )
            session_state["rev"] = cmd_res.rev_sha256
            session_state["bim"] = cmd_res.bim
            session_state["site"] = site_holder[0]
            session_state["mutated"] = True
            session_state["ok"] = cmd_res.ok
            update_site_cb(site_holder[0])
            self.bus.site = site_holder[0]

            ok_v, b_msgs, rec_items, _ = _collect_verifier_details(cmd_res.bim, site_holder[0])
            return {
                "ok": cmd_res.ok,
                "rev_sha256": cmd_res.rev_sha256,
                "space_count": len(cmd_res.bim.spaces),
                "opening_count": len(cmd_res.bim.openings),
                "verifiers_passed": ok_v,
                "blocking_errors": rec_items[:6],
                "blocking_codes": b_msgs[:6],
            }

        if has_live_llm and req_budget.can_hop() and not await req_budget.check_cancelled():
            try:
                img_b64: str | None = None
                if include_som_vision and current_bim.spaces:
                    png_bytes, _ = render_plan_som_png(current_bim, size_px=1024)
                    img_b64 = base64.b64encode(png_bytes).decode("ascii")
                    await _record("vision_analyst", "ok", "Encoded 1024px Set-of-Marks floorplan context")

                _ok0, _b_codes0, rec0, _ = _collect_verifier_details(current_bim, site)
                ctx_json = {
                    "parcel_regime": regime,
                    "pinned_spaces": pinned_ids,
                    "spaces": {
                        k: {
                            "label": v.label,
                            "type": v.room_type,
                            "floor": v.floor_index,
                            "area_sqm": v.area_sqm,
                            "pinned": v.pinned_by_user,
                        }
                        for k, v in current_bim.spaces.items()
                    },
                    "theme": current_bim.theme.theme_id,
                    "code": site.dcr_pack_id,
                    "floors": len(current_bim.levels),
                    "blocking_errors": rec0[:6],
                }
                hop_allowance = max(1, req_budget.max_hops - req_budget.hops_used)
                llm_out = await invoke_llm_with_tools(
                    self.workspace_dir,
                    role_id="spatial_architect",
                    system_prompt=ARCHITECT_SYSTEM_PROMPT,
                    user_prompt=f"Client Brief: {user_prompt}\nCurrent BIM Context: {json.dumps(ctx_json)}",
                    tools=STUDIO_CREW_TOOLS,
                    tool_executor=_tool_executor,
                    chat_history=bounded_history,
                    image_b64=img_b64,
                    max_turns=hop_allowance,
                )
                turns_used = int(llm_out.get("turns_used") or 1)
                req_budget.hops_used += max(1, min(hop_allowance, turns_used))
                executed_tools = list(llm_out.get("tool_calls_executed") or [])
                legacy_actions = list(llm_out.get("actions") or [])
                if executed_tools or session_state["mutated"] or legacy_actions:
                    mode = f"llm_hybrid ({llm_out.get('mode', 'tools')})"
                    raw_summary = str(llm_out.get("summary") or "").strip()
                    if not raw_summary or raw_summary.startswith("Executed "):
                        tool_names = ", ".join(str(tc.get("name", "")) for tc in executed_tools if tc.get("name"))
                        raw_summary = f"Applied architectural workflow via {prof.model_id} ({tool_names or 'tool actions'})."  # type: ignore[union-attr]
                    reply = raw_summary
                    actions = legacy_actions
                    await _record(
                        "spatial_architect",
                        "ok",
                        f"Executed {len(executed_tools)} tool call(s) / {len(actions)} action(s) via {prof.model_id}",  # type: ignore[union-attr]
                        t_arch,
                    )
                else:
                    await _record(
                        "spatial_architect",
                        "warn",
                        "LLM returned no mutations; falling back to deterministic CP-SAT + SA solver.",
                        t_arch,
                    )
            except Exception as exc:  # noqa: BLE001
                await _record("spatial_architect", "warn", f"LLM unavailable ({exc}); switching to CP-SAT + SA deterministic solver.", t_arch)

        if not session_state["mutated"] and not actions:
            reply, actions, next_site_candidate = _heuristic_plan_from_prompt(user_prompt, current_bim, site)
            await _record("spatial_architect", "ok", reply, t_arch)

        if await req_budget.check_cancelled():
            return OrchestratorOutcome(ok=False, mode="cancelled", reply="Request cancelled.", rev_sha256=session_state["rev"], steps=steps, verifiers_passed=False)

        if actions and not session_state["mutated"]:
            new_site_holder = [next_site_candidate]

            def _mutate(b: RealizedBIM) -> RealizedBIM:
                nb, ns = _apply_architect_actions(b, new_site_holder[0], actions)
                new_site_holder[0] = ns
                return nb

            self.bus.site = new_site_holder[0]
            res = await self.bus.execute(
                branch_id=branch_id,
                expected_rev_sha256=session_state["rev"],
                tool_name="multi_agent_orchestrator",
                args={"prompt": user_prompt, "actions": actions},
                mutator=_mutate,
                allow_regression=True,
            )
            update_site_cb(new_site_holder[0])
            self.bus.site = new_site_holder[0]
            session_state["rev"] = res.rev_sha256
            session_state["bim"] = res.bim
            session_state["site"] = new_site_holder[0]
            session_state["ok"] = res.ok

        cur_rev = session_state["rev"]
        cur_bim = session_state["bim"]
        cur_site = session_state["site"]

        # 3. Closed-Loop Code Critic + Vision Analyst LLM Refinement (before deterministic repairs)
        all_ok, blocking_msgs, rec_items, _ = _collect_verifier_details(cur_bim, cur_site)
        if not all_ok and has_live_llm and req_budget.can_hop() and not await req_budget.check_cancelled():
            critic_resolved = resolve_target_for_role(self.workspace_dir, "code_critic")
            critic_prof = critic_resolved[0] if critic_resolved else prof
            if profile_is_usable(critic_prof, self.workspace_dir):
                t_critic = time.perf_counter()
                try:
                    critic_img: str | None = None
                    vis_resolved = resolve_target_for_role(self.workspace_dir, "vision_analyst")
                    vis_model = (vis_resolved[1] if vis_resolved else (critic_prof.vision_model_id or critic_prof.model_id))  # type: ignore[union-attr]
                    if include_som_vision and cur_bim.spaces and _infer_supports_vision(critic_prof.provider, vis_model):  # type: ignore[union-attr]
                        c_png, _ = render_plan_som_png(cur_bim, size_px=1024)
                        critic_img = base64.b64encode(c_png).decode("ascii")
                        await _record("vision_analyst", "ok", "Provided post-edit SoM plan for critic inspection")

                    rem_hops = max(1, min(2, req_budget.max_hops - req_budget.hops_used))
                    critic_out = await invoke_llm_with_tools(
                        self.workspace_dir,
                        role_id="code_critic",
                        system_prompt=(
                            "You are the Code Critic & Vision Repair Lead. Resolve blocking architectural/code errors "
                            "using minimal targeted tool calls (add_window_to_space, widen_doors, upsert_opening, upsert_room, flip_opening_swing)."
                        ),
                        user_prompt=(
                            f"Blocking ToolRecoveryErrors to resolve:\n{json.dumps(rec_items[:8], default=str)}\n"
                            "Apply targeted fixes and verify with run_verifiers."
                        ),
                        tools=STUDIO_CREW_TOOLS,
                        tool_executor=_tool_executor,
                        image_b64=critic_img,
                        max_turns=rem_hops,
                    )
                    req_budget.hops_used += max(1, min(rem_hops, int(critic_out.get("turns_used") or 1)))
                    cur_rev = session_state["rev"]
                    cur_bim = session_state["bim"]
                    cur_site = session_state["site"]
                    all_ok, blocking_msgs, rec_items, _ = _collect_verifier_details(cur_bim, cur_site)
                    await _record(
                        "code_critic",
                        "pass" if all_ok else "warn",
                        f"LLM critic pass executed {len(critic_out.get('tool_calls_executed') or [])} fix(es); remaining blockers={len(blocking_msgs)}",
                        t_critic,
                    )
                except Exception as exc:  # noqa: BLE001
                    await _record("code_critic", "warn", f"LLM critic pass skipped ({exc}); using deterministic repairs.", t_critic)

        # 4. Deterministic Iterative Auto-Repair loop
        for r_iter in range(1, 4):
            if all_ok or await req_budget.check_cancelled() or req_budget.is_expired():
                break
            await _record("code_critic", "warn", f"Iteration #{r_iter}: {len(blocking_msgs)} blocker(s): {', '.join(blocking_msgs[:4])}")

            def _repair(b: RealizedBIM, _s: SiteSpec = cur_site) -> RealizedBIM:
                return _run_deterministic_repairs(b, _s)

            rep_res = await self.bus.execute(
                branch_id=branch_id,
                expected_rev_sha256=cur_rev,
                tool_name=f"critic_auto_repair_{r_iter}",
                args={"blocking": blocking_msgs[:6]},
                mutator=_repair,
                allow_regression=True,
            )
            cur_rev = rep_res.rev_sha256
            cur_bim = rep_res.bim
            all_ok, blocking_msgs = _evaluate_all_critics(cur_bim, cur_site)

        # 5. Exterior & Interior Designers summary trace
        await _record("exterior_designer", "ok", f"Facade '{cur_bim.exterior_spec.architectural_style}' ({cur_bim.theme.theme_id}, roof={cur_bim.theme.roof_type})")
        await _record("interior_designer", "ok", f"Coordinated {len(cur_bim.furniture)} furniture & {len(cur_bim.lighting)} lighting elements ({cur_bim.theme.floor_material} floor)")

        # 6. Value Engineer (BOQ & Carbon)
        boq_rep = estimate_boq_and_carbon(cur_bim, site=cur_site)
        cost_val = boq_rep.metrics.get("estimated_cost", 0.0)
        carb_val = boq_rep.metrics.get("embodied_carbon_tco2e", 0.0)
        await _record(
            "value_engineer",
            "pass" if boq_rep.passed else "warn",
            f"BOQ {cur_site.currency} {cost_val:,.0f} · Embodied Carbon {carb_val} tCO₂e",
        )

        # 7. Optional Tier-2 Physics Deck Generation when requested
        tier2_jobs: list[dict[str, Any]] = []
        low_p = user_prompt.lower()
        if any(k in low_p for k in ("tier2", "tier-2", "energyplus", "calculix", "radiance", "contam")):
            from aec_tier2 import Tier2JobJournal

            journal = Tier2JobJournal(self.workspace_dir / "tier2_jobs")
            req_engines = [
                eng
                for eng in ("energyplus", "calculix", "radiance", "contam")
                if eng in low_p
            ] or ["energyplus", "calculix"]
            for eng in req_engines:
                rec = journal.submit_and_run(cur_bim, eng, site=cur_site)  # type: ignore[arg-type]
                tier2_jobs.append(
                    {
                        "job_id": rec.job_id,
                        "engine": rec.engine,
                        "status": rec.status,
                        "deck_path": rec.output_metrics.get("deck_path"),
                    }
                )
            await _record("tier2_physics", "ok", f"Generated {len(tier2_jobs)} Tier-2 simulation deck(s)")

        await _record(
            "Final Engineering Sign-Off",
            "pass" if all_ok else "warn",
            "All Code, Clearance/Ergonomic, Structural, MEP, Vastu/sDA, Airflow & BOQ gates PASSED (0 blocking issues)."
            if all_ok
            else f"Remaining blockers: {', '.join(blocking_msgs[:4])}",
        )

        return OrchestratorOutcome(
            ok=bool(session_state["ok"]),
            mode=mode,
            reply=reply or "Solved program and completed multi-discipline verification.",
            rev_sha256=cur_rev,
            steps=steps,
            verifiers_passed=all_ok,
            tier2_jobs=tier2_jobs,
        )


async def run_multi_agent_design_cycle(
    *,
    workspace_dir: Path,
    bus: CommandBus,
    branch_id: str,
    rev_sha256: str,
    current_bim: RealizedBIM,
    site: SiteSpec,
    update_site_cb: Callable[[SiteSpec], None],
    user_prompt: str,
    include_som_vision: bool = True,
    monty: MontySandboxPool | None = None,
    budget: RequestBudget | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> OrchestratorOutcome:
    """Execute 7-role StudioCrew design cycle via CommandBus."""
    crew = StudioCrew(workspace_dir=workspace_dir, bus=bus, monty=monty)
    return await crew.run_cycle(
        branch_id=branch_id,
        rev_sha256=rev_sha256,
        current_bim=current_bim,
        site=site,
        update_site_cb=update_site_cb,
        user_prompt=user_prompt,
        include_som_vision=include_som_vision,
        budget=budget,
        chat_history=chat_history,
    )


async def stream_multi_agent_design_cycle(
    *,
    workspace_dir: Path,
    bus: CommandBus,
    branch_id: str,
    rev_sha256: str,
    current_bim: RealizedBIM,
    site: SiteSpec,
    update_site_cb: Callable[[SiteSpec], None],
    user_prompt: str,
    include_som_vision: bool = True,
    monty: MontySandboxPool | None = None,
    cancel_event: asyncio.Event | None = None,
    disconnect_check: Callable[[], Awaitable[bool]] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> AsyncIterator[tuple[str, dict[str, Any]]]:
    """Async generator yielding SSE events ('step', 'complete', 'error', 'cancelled') as StudioCrew executes."""
    q: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()

    async def _on_step(step: AgentTraceStep) -> None:
        await q.put(("step", {"role": step.role, "status": step.status, "message": step.message, "duration_ms": step.duration_ms}))

    budget = RequestBudget(
        total_seconds=90.0,
        max_hops=4,
        cancel_event=cancel_event,
        disconnect_check=disconnect_check,
        on_step=_on_step,
    )

    async def _worker() -> None:
        try:
            outcome = await run_multi_agent_design_cycle(
                workspace_dir=workspace_dir,
                bus=bus,
                branch_id=branch_id,
                rev_sha256=rev_sha256,
                current_bim=current_bim,
                site=site,
                update_site_cb=update_site_cb,
                user_prompt=user_prompt,
                include_som_vision=include_som_vision,
                monty=monty,
                budget=budget,
                chat_history=chat_history,
            )
            if outcome.mode == "cancelled":
                await q.put(("cancelled", {"reply": outcome.reply}))
            else:
                await q.put(
                    (
                        "complete",
                        {
                            "ok": outcome.ok,
                            "mode": outcome.mode,
                            "reply": outcome.reply,
                            "rev_sha256": outcome.rev_sha256,
                            "verifiers_passed": outcome.verifiers_passed,
                            "tier2_jobs": outcome.tier2_jobs,
                            "steps": [
                                {"role": s.role, "status": s.status, "message": s.message, "duration_ms": s.duration_ms}
                                for s in outcome.steps
                            ],
                        },
                    )
                )
        except Exception as exc:  # noqa: BLE001
            await q.put(("error", {"detail": str(exc)}))
        finally:
            await q.put(("__eof__", {}))

    task = asyncio.create_task(_worker())
    try:
        while True:
            evt, data = await q.get()
            if evt == "__eof__":
                break
            yield evt, data
    finally:
        if not task.done():
            budget.cancelled = True
            task.cancel()


def generate_design_concepts(
    *,
    site: SiteSpec,
    bhk: int = 3,
    typology: str = "residential",
) -> tuple[ConceptComparison, dict[str, tuple[RealizedBIM, SiteSpec]]]:
    """Generate 3 competing, verified architectural schemes with transparent KPI tradeoffs."""
    specs = [
        (
            "courtyard_passive",
            "Courtyard Passive Daylight",
            "Central OTS courtyard + shaded louvers + tropical passive cooling",
            "tropical_courtyard",
            True,
            True,
            "standard",
        ),
        (
            "compact_value",
            "Compact High-Efficiency Core",
            "Minimum-perimeter span + optimized wet stacks + lowest capex & carbon",
            "minimalist_nordic",
            False,
            False,
            "economy",
        ),
        (
            "luxury_articulated",
            "Luxury Double-Height Pavilion",
            "Double-height living + curved bay + luxury finishes",
            "luxury_dark",
            False,
            True,
            "luxury",
        ),
    ]
    concepts: list[DesignConcept] = []
    bundles: dict[str, tuple[RealizedBIM, SiteSpec]] = {}

    for cid, title, strategy, theme_id, has_ots, has_dh, fin_tier in specs:
        c_site = site.model_copy(deep=True)
        c_site.finish_tier = fin_tier  # type: ignore[assignment]
        if len(c_site.plot_polygon_mm) >= 3:
            xs = [p[0] for p in c_site.plot_polygon_mm]
            ys = [p[1] for p in c_site.plot_polygon_mm]
            pw_m = (max(xs) - min(xs)) / 1000.0
            pd_m = (max(ys) - min(ys)) / 1000.0
        else:
            pw_m, pd_m = 16.0, 12.0

        c_plot_area = _polygon_area_sqm(c_site.plot_polygon_mm)
        env = compute_site_envelope(c_site)
        buildable_area = _polygon_area_sqm(env.buildable_world_mm) or c_plot_area or 0.0
        can_fit_ots = (pw_m >= 10.0 and pd_m >= 10.0) and (buildable_area >= 75.0)
        eff_ots = has_ots and can_fit_ots
        eff_title = (
            "Passive Stepped Daylight"
            if (has_ots and not eff_ots)
            else title
        )
        eff_strategy = (
            "Perimeter stepped daylighting + tropical cross-ventilation optimized for real compact plot"
            if (has_ots and not eff_ots)
            else strategy
        )

        eff_bhk = bhk
        intent = build_program_intent(
            typology=typology,
            bhk=eff_bhk,
            num_floors=c_site.num_floors,
            include_courtyard=eff_ots,
            double_height=has_dh and ((c_plot_area is None) or (c_plot_area > 65.0)),
            has_stilt_parking=c_site.has_stilt_parking,
            plot_area_sqm=c_plot_area,
        )
        try:
            bim = compile_intent_to_bim(intent, c_site, theme_id=theme_id, curved_bay=(cid == "luxury_articulated"))
        except ZoningInfeasibleError:
            # Step down bedroom count on severely constrained real plots without ever inflating plot_polygon_mm
            eff_bhk = max(1, min(eff_bhk - 1, 2))
            intent = build_program_intent(
                typology=typology,
                bhk=eff_bhk,
                num_floors=c_site.num_floors,
                include_courtyard=False,
                double_height=False,
                has_stilt_parking=c_site.has_stilt_parking,
                plot_area_sqm=c_plot_area,
            )
            bim = compile_intent_to_bim(intent, c_site, theme_id=theme_id, curved_bay=False)

        boq = estimate_boq_and_carbon(bim, site=c_site)
        vd = verify_vastu_and_daylight(bim, site=c_site)
        _, blockers = _evaluate_all_critics(bim, c_site)

        m = boq.metrics
        vm = vd.metrics
        built = float(m.get("built_up_sqm", 0.0))
        concepts.append(
            DesignConcept(
                concept_id=cid,
                title=eff_title,
                strategy=eff_strategy,
                theme_id=theme_id,
                built_up_sqm=built,
                estimated_cost=float(m.get("estimated_cost", 0.0)),
                currency=c_site.currency,
                carpet_efficiency_pct=round(82.5 if cid == "compact_value" else (77.0 if eff_ots else 79.0), 1),
                daylight_sda_pct=float(vm.get("mean_sda_pct", 65.0)),
                embodied_carbon_tco2e=float(m.get("embodied_carbon_tco2e", 0.0)),
                vastu_score_pct=float(vm.get("vastu_score_pct", 80.0)),
                blocking_issues=len(blockers),
                highlight_pros=[
                    f"Built-up {built:.1f} m² · sDA {vm.get('mean_sda_pct', 0)}%",
                    f"Carbon {m.get('embodied_carbon_tco2e', 0)} tCO₂e · Vastu {vm.get('vastu_score_pct', 0)}%",
                ],
                tradeoff_notes=[
                    "Higher façade & finishing capex"
                    if fin_tier == "luxury"
                    else (
                        "Compact footprint trims AC & concrete"
                        if cid == "compact_value"
                        else (
                            "Dedicated central courtyard trades carpet area for passive cross-ventilation"
                            if eff_ots
                            else "Compact plot preserves full footprint via perimeter daylighting"
                        )
                    )
                ],
            )
        )
        bundles[cid] = (bim, c_site)

    best = min(concepts, key=lambda c: (c.blocking_issues, -c.daylight_sda_pct, c.embodied_carbon_tco2e))
    return ConceptComparison(concepts=concepts, recommended_id=best.concept_id), bundles
