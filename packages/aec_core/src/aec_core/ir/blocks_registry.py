"""Parametric Multi-Part Architectural Furniture, Opening & MEP Block Registry (2D Primitives + 3D SubBoxes)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

from shapely.affinity import rotate as shapely_rotate
from shapely.geometry import Point, Polygon, box

from aec_core.ir.schema import (
    WALL_OPEN_BAY,
    ArchitecturalTheme,
    ColumnNode,
    DCELVertex,
    FurnitureItem,
    LightingFixture,
    MEPFixtureRun,
    OpeningHost,
    RoomInteriorSpec,
    SpaceVolume,
    WallSegment,
)


@dataclass(frozen=True)
class WallAssemblySpec:
    assembly_id: str
    name: str
    thickness_mm: int
    wall_type: Literal["exterior", "interior_load", "partition", "parapet", "open_bay"]
    hatch_pattern: str
    color_hex: str
    boq_rate_key: str


@dataclass(frozen=True)
class OpeningBlockSpec:
    block_id: str
    name: str
    opening_type: Literal[
        "main_door",
        "room_door",
        "bath_door",
        "sliding_door",
        "fire_door",
        "window",
        "ventilator",
    ]
    width_mm: int
    height_mm: int
    sill_mm: int
    is_door: bool
    frame_color_hex: str
    leaf_color_hex: str


@dataclass(frozen=True)
class Primitive2D:
    kind: Literal["rect", "line", "circle"]
    # Coords in mm relative to block top-left (0, 0) .. (width_mm, depth_mm)
    coords: tuple[float, ...]


@dataclass(frozen=True)
class SubBox3D:
    # Local offsets in mm from block center-bottom
    x_mm: float
    y_mm: float
    z_mm: float
    w_mm: float
    d_mm: float
    h_mm: float
    color_hex: str
    roughness: float = 0.65
    shape: Literal["box", "cylinder", "cone", "sphere"] = "box"
    rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    metalness: float = 0.08
    opacity: float = 1.0
    emissive_hex: str = ""
    material_tag: Literal[
        "wood", "fabric", "ceramic", "metal", "glass", "stone", "foliage", "emissive", "paint"
    ] = "wood"


@dataclass(frozen=True)
class FurnitureBlockSpec:
    block_id: str
    label: str
    category: str
    room_types: tuple[str, ...]
    width_mm: int
    depth_mm: int
    height_mm: int
    front_clearance_mm: int
    color_hex: str = "#8B6F4E"
    primitives_2d: tuple[Primitive2D, ...] = field(default_factory=tuple)
    boxes_3d: tuple[SubBox3D, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class FixtureBlockSpec:
    block_id: str
    label: str
    mount_type: Literal["floor", "wall", "ceiling"]
    width_mm: int
    depth_mm: int
    height_mm: int
    clearance_mm: int = 100
    primitives_2d: tuple[Primitive2D, ...] = field(default_factory=tuple)
    boxes_3d: tuple[SubBox3D, ...] = field(default_factory=tuple)


WALL_ASSEMBLIES: dict[str, WallAssemblySpec] = {
    "WALL_EXT_230": WallAssemblySpec(
        assembly_id="WALL_EXT_230",
        name="230mm Brick/AAC Masonry Exterior Wall",
        thickness_mm=230,
        wall_type="exterior",
        hatch_pattern="ANSI31",
        color_hex="#EAE6DF",
        boq_rate_key="masonry_230mm_sqm",
    ),
    "WALL_LOAD_230": WallAssemblySpec(
        assembly_id="WALL_LOAD_230",
        name="230mm Structural/Core Wall",
        thickness_mm=230,
        wall_type="interior_load",
        hatch_pattern="ANSI31",
        color_hex="#E2DDD5",
        boq_rate_key="masonry_230mm_sqm",
    ),
    "WALL_INT_115": WallAssemblySpec(
        assembly_id="WALL_INT_115",
        name="115mm Half-Brick/AAC Partition Wall",
        thickness_mm=115,
        wall_type="partition",
        hatch_pattern="SOLID_GRAY",
        color_hex="#F4F1EC",
        boq_rate_key="masonry_115mm_sqm",
    ),
    "WALL_PARAPET_150": WallAssemblySpec(
        assembly_id="WALL_PARAPET_150",
        name="150mm Terrace/Balcony Parapet",
        thickness_mm=150,
        wall_type="parapet",
        hatch_pattern="SOLID_GRAY",
        color_hex="#D8D2C8",
        boq_rate_key="masonry_115mm_sqm",
    ),
    WALL_OPEN_BAY: WallAssemblySpec(
        assembly_id=WALL_OPEN_BAY,
        name="Stilt Open Structural Bay (Columns + Drop Beam)",
        thickness_mm=230,
        wall_type="open_bay",
        hatch_pattern="NONE",
        color_hex="#CBD5E1",
        boq_rate_key="masonry_230mm_sqm",
    ),
}

OPENING_BLOCKS: dict[str, OpeningBlockSpec] = {
    "D_MAIN_1050": OpeningBlockSpec(
        block_id="D_MAIN_1050",
        name="Main Teak Entrance Door (1050x2100)",
        opening_type="main_door",
        width_mm=1050,
        height_mm=2100,
        sill_mm=0,
        is_door=True,
        frame_color_hex="#5A3921",
        leaf_color_hex="#7A4F2B",
    ),
    "D_MAIN_1100": OpeningBlockSpec(
        block_id="D_MAIN_1100",
        name="Main Teak Entrance Door (1100x2150)",
        opening_type="main_door",
        width_mm=1100,
        height_mm=2150,
        sill_mm=0,
        is_door=True,
        frame_color_hex="#5A3921",
        leaf_color_hex="#7A4F2B",
    ),
    "D_ROOM_900": OpeningBlockSpec(
        block_id="D_ROOM_900",
        name="Internal Flush Door (900x2100)",
        opening_type="room_door",
        width_mm=900,
        height_mm=2100,
        sill_mm=0,
        is_door=True,
        frame_color_hex="#6E4B32",
        leaf_color_hex="#A47449",
    ),
    "D_ROOM_950": OpeningBlockSpec(
        block_id="D_ROOM_950",
        name="Internal Flush Door (950x2100)",
        opening_type="room_door",
        width_mm=950,
        height_mm=2100,
        sill_mm=0,
        is_door=True,
        frame_color_hex="#6E4B32",
        leaf_color_hex="#A47449",
    ),
    "D_BATH_750": OpeningBlockSpec(
        block_id="D_BATH_750",
        name="Toilet/Utility WPC Door (750x2100)",
        opening_type="bath_door",
        width_mm=750,
        height_mm=2100,
        sill_mm=0,
        is_door=True,
        frame_color_hex="#697077",
        leaf_color_hex="#949BA2",
    ),
    "D_BATH_800": OpeningBlockSpec(
        block_id="D_BATH_800",
        name="Toilet/Utility WPC Door (800x2100)",
        opening_type="bath_door",
        width_mm=800,
        height_mm=2100,
        sill_mm=0,
        is_door=True,
        frame_color_hex="#697077",
        leaf_color_hex="#949BA2",
    ),
    "D_SLIDE_2400": OpeningBlockSpec(
        block_id="D_SLIDE_2400",
        name="3-Track Sliding Glass Door (2400x2100)",
        opening_type="sliding_door",
        width_mm=2400,
        height_mm=2100,
        sill_mm=0,
        is_door=True,
        frame_color_hex="#2B303A",
        leaf_color_hex="#8BBAD6",
    ),
    "W_LARGE_2100": OpeningBlockSpec(
        block_id="W_LARGE_2100",
        name="Living/Master Picture Window (2100x1350)",
        opening_type="window",
        width_mm=2100,
        height_mm=1350,
        sill_mm=750,
        is_door=False,
        frame_color_hex="#2B303A",
        leaf_color_hex="#9AC6DF",
    ),
    "W_1800": OpeningBlockSpec(
        block_id="W_1800",
        name="Wide Casement Window (1800x1350)",
        opening_type="window",
        width_mm=1800,
        height_mm=1350,
        sill_mm=850,
        is_door=False,
        frame_color_hex="#2B303A",
        leaf_color_hex="#9AC6DF",
    ),
    "W_STD_1500": OpeningBlockSpec(
        block_id="W_STD_1500",
        name="UPVC Casement Window (1500x1200)",
        opening_type="window",
        width_mm=1500,
        height_mm=1200,
        sill_mm=900,
        is_door=False,
        frame_color_hex="#2B303A",
        leaf_color_hex="#9AC6DF",
    ),
    "W_KITCHEN_1200": OpeningBlockSpec(
        block_id="W_KITCHEN_1200",
        name="Kitchen Counter Window (1200x1050)",
        opening_type="window",
        width_mm=1200,
        height_mm=1050,
        sill_mm=1050,
        is_door=False,
        frame_color_hex="#2B303A",
        leaf_color_hex="#9AC6DF",
    ),
    "W_COMPACT_900": OpeningBlockSpec(
        block_id="W_COMPACT_900",
        name="Compact Casement Window (900x1200)",
        opening_type="window",
        width_mm=900,
        height_mm=1200,
        sill_mm=900,
        is_door=False,
        frame_color_hex="#2B303A",
        leaf_color_hex="#9AC6DF",
    ),
    "V_BATH_600": OpeningBlockSpec(
        block_id="V_BATH_600",
        name="Bath/High-Sill Exhaust Ventilator (600x600)",
        opening_type="ventilator",
        width_mm=600,
        height_mm=600,
        sill_mm=1800,
        is_door=False,
        frame_color_hex="#2B303A",
        leaf_color_hex="#BBD7E6",
    ),
    "V_600": OpeningBlockSpec(
        block_id="V_600",
        name="High-Sill Exhaust Ventilator (650x600)",
        opening_type="ventilator",
        width_mm=650,
        height_mm=600,
        sill_mm=1800,
        is_door=False,
        frame_color_hex="#2B303A",
        leaf_color_hex="#BBD7E6",
    ),
}

# 28+ Multi-Part Furniture Blocks with 2D Primitives and 3D SubBox Assemblies
FURNITURE_BLOCKS: dict[str, FurnitureBlockSpec] = {
    "BED_KING": FurnitureBlockSpec(
        block_id="BED_KING",
        label="King Bed + Side Tables",
        category="bed_queen",
        room_types=("master_bedroom",),
        width_mm=2400,
        depth_mm=2050,
        height_mm=1050,
        front_clearance_mm=700,
        color_hex="#C8B9A6",
        primitives_2d=(
            Primitive2D("rect", (250, 0, 1900, 2000)),
            Primitive2D("rect", (320, 80, 750, 420)),
            Primitive2D("rect", (1330, 80, 750, 420)),
            Primitive2D("rect", (0, 50, 240, 420)),
            Primitive2D("rect", (2160, 50, 240, 420)),
        ),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1900, 2020, 220, "#6E4F37", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 20, 220, 1820, 1940, 280, "#ECE7DD", 0.85, "box", material_tag="fabric"),
            SubBox3D(0, 320, 470, 1840, 1340, 60, "#B8C4CC", 0.88, "box", material_tag="fabric"),
            SubBox3D(0, -960, 150, 1960, 110, 900, "#5C402C", 0.55, "box", material_tag="wood"),
            SubBox3D(-430, -720, 500, 700, 380, 130, "#F8FAFC", 0.90, "box", material_tag="fabric"),
            SubBox3D(430, -720, 500, 700, 380, 130, "#F8FAFC", 0.90, "box", material_tag="fabric"),
            SubBox3D(-1080, -760, 0, 260, 400, 480, "#6E4F37", 0.55, "box", material_tag="wood"),
            SubBox3D(1080, -760, 0, 260, 400, 480, "#6E4F37", 0.55, "box", material_tag="wood"),
            SubBox3D(-1080, -760, 480, 130, 130, 180, "#B48A4E", 0.25, "cylinder", metalness=0.75, material_tag="metal"),
            SubBox3D(1080, -760, 480, 130, 130, 180, "#B48A4E", 0.25, "cylinder", metalness=0.75, material_tag="metal"),
            SubBox3D(-1080, -760, 660, 220, 220, 190, "#FFF3D1", 0.50, "cone", emissive_hex="#FDE68A", material_tag="emissive"),
            SubBox3D(1080, -760, 660, 220, 220, 190, "#FFF3D1", 0.50, "cone", emissive_hex="#FDE68A", material_tag="emissive"),
        ),
    ),
    "BED_QUEEN": FurnitureBlockSpec(
        block_id="BED_QUEEN",
        label="Queen Bed + Side Table",
        category="bed_queen",
        room_types=("master_bedroom", "bedroom", "study"),
        width_mm=1850,
        depth_mm=1980,
        height_mm=980,
        front_clearance_mm=600,
        color_hex="#C8B9A6",
        primitives_2d=(
            Primitive2D("rect", (220, 0, 1550, 1950)),
            Primitive2D("rect", (290, 80, 620, 380)),
            Primitive2D("rect", (1080, 80, 620, 380)),
            Primitive2D("rect", (0, 40, 200, 380)),
        ),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1600, 1960, 210, "#7D5A3C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 20, 210, 1520, 1880, 260, "#EFEAE0", 0.85, "box", material_tag="fabric"),
            SubBox3D(0, 320, 440, 1540, 1260, 55, "#A3B1BE", 0.88, "box", material_tag="fabric"),
            SubBox3D(0, -910, 140, 1640, 100, 840, "#6E4F37", 0.55, "box", material_tag="wood"),
            SubBox3D(-360, -680, 470, 580, 350, 120, "#F8FAFC", 0.90, "box", material_tag="fabric"),
            SubBox3D(360, -680, 470, 580, 350, 120, "#F8FAFC", 0.90, "box", material_tag="fabric"),
            SubBox3D(-820, -720, 0, 220, 380, 460, "#7D5A3C", 0.55, "box", material_tag="wood"),
            SubBox3D(-820, -720, 460, 170, 170, 190, "#FFF3D1", 0.5, "cone", emissive_hex="#FDE68A", material_tag="emissive"),
        ),
    ),
    "BED_DOUBLE_COMPACT": FurnitureBlockSpec(
        block_id="BED_DOUBLE_COMPACT",
        label="Compact Double Bed",
        category="bed_queen",
        room_types=("master_bedroom", "bedroom", "study"),
        width_mm=1450,
        depth_mm=1900,
        height_mm=920,
        front_clearance_mm=500,
        color_hex="#C8B9A6",
        primitives_2d=(
            Primitive2D("rect", (0, 0, 1450, 1900)),
            Primitive2D("rect", (100, 80, 560, 340)),
            Primitive2D("rect", (790, 80, 560, 340)),
        ),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1450, 1900, 210, "#7D5A3C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 20, 210, 1380, 1820, 250, "#EFEAE0", 0.85, "box", material_tag="fabric"),
            SubBox3D(0, -880, 140, 1450, 100, 780, "#6E4F37", 0.55, "box", material_tag="wood"),
            SubBox3D(-330, -660, 460, 540, 320, 120, "#F8FAFC", 0.90, "box", material_tag="fabric"),
            SubBox3D(330, -660, 460, 540, 320, 120, "#F8FAFC", 0.90, "box", material_tag="fabric"),
        ),
    ),
    "NIGHTSTAND_SIDE": FurnitureBlockSpec(
        block_id="NIGHTSTAND_SIDE",
        label="Bedside Nightstand + Lamp",
        category="nightstand",
        room_types=("master_bedroom", "bedroom"),
        width_mm=450,
        depth_mm=420,
        height_mm=650,
        front_clearance_mm=150,
        color_hex="#6E4F37",
        primitives_2d=(Primitive2D("rect", (0, 0, 450, 420)), Primitive2D("circle", (225, 210, 90))),
        boxes_3d=(
            SubBox3D(0, 0, 0, 450, 420, 480, "#6E4F37", 0.55, "box", material_tag="wood"),
            SubBox3D(0, 0, 480, 120, 120, 150, "#B48A4E", 0.25, "cylinder", metalness=0.75, material_tag="metal"),
            SubBox3D(0, 0, 630, 200, 200, 170, "#FFF3D1", 0.50, "cone", emissive_hex="#FDE68A", material_tag="emissive"),
        ),
    ),
    "SOFA_L_SET": FurnitureBlockSpec(
        block_id="SOFA_L_SET",
        label="L-Sofa + Coffee Table",
        category="sofa",
        room_types=("living", "lobby"),
        width_mm=2450,
        depth_mm=1950,
        height_mm=840,
        front_clearance_mm=500,
        color_hex="#9A8C7E",
        primitives_2d=(
            Primitive2D("rect", (0, 0, 2400, 850)),
            Primitive2D("rect", (0, 850, 880, 1100)),
            Primitive2D("rect", (1100, 1100, 1000, 620)),
        ),
        boxes_3d=(
            SubBox3D(0, -550, 100, 2400, 850, 330, "#7E8994", 0.85, "box", material_tag="fabric"),
            SubBox3D(-760, 400, 100, 880, 1100, 330, "#7E8994", 0.85, "box", material_tag="fabric"),
            SubBox3D(0, -880, 120, 2400, 190, 720, "#68737E", 0.85, "box", material_tag="fabric"),
            SubBox3D(1090, -550, 120, 200, 850, 560, "#68737E", 0.85, "box", material_tag="fabric"),
            SubBox3D(-650, -700, 430, 380, 150, 340, "#D97706", 0.85, "box", rot_deg=(0, 0, 10), material_tag="fabric"),
            SubBox3D(380, -700, 430, 380, 150, 340, "#E5E7EB", 0.85, "box", rot_deg=(0, 0, -8), material_tag="fabric"),
            SubBox3D(160, 200, 2, 2100, 1600, 18, "#D6CFC3", 0.95, "box", material_tag="fabric"),
            SubBox3D(320, 420, 0, 980, 600, 360, "#5C402C", 0.45, "box", material_tag="wood"),
            SubBox3D(320, 420, 360, 1010, 630, 25, "#CBD5E1", 0.08, "box", opacity=0.45, material_tag="glass"),
        ),
    ),
    "SOFA_3_COMPACT": FurnitureBlockSpec(
        block_id="SOFA_3_COMPACT",
        label="3-Seater Sofa",
        category="sofa",
        room_types=("living", "lobby", "foyer"),
        width_mm=1850,
        depth_mm=840,
        height_mm=820,
        front_clearance_mm=450,
        color_hex="#9A8C7E",
        primitives_2d=(Primitive2D("rect", (0, 0, 1850, 840)),),
        boxes_3d=(
            SubBox3D(0, 0, 90, 1850, 840, 320, "#7E8994", 0.85, "box", material_tag="fabric"),
            SubBox3D(0, -320, 110, 1850, 180, 700, "#68737E", 0.85, "box", material_tag="fabric"),
            SubBox3D(-480, -180, 410, 340, 140, 320, "#D97706", 0.85, "box", material_tag="fabric"),
        ),
    ),
    "COFFEE_TABLE_MOD": FurnitureBlockSpec(
        block_id="COFFEE_TABLE_MOD",
        label="Walnut & Glass Coffee Table",
        category="coffee_table",
        room_types=("living", "lobby"),
        width_mm=1050,
        depth_mm=620,
        height_mm=420,
        front_clearance_mm=250,
        color_hex="#6B4F35",
        primitives_2d=(Primitive2D("rect", (0, 0, 1050, 620)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 980, 560, 380, "#5C402C", 0.45, "box", material_tag="wood"),
            SubBox3D(0, 0, 380, 1050, 620, 30, "#CBD5E1", 0.08, "box", opacity=0.45, material_tag="glass"),
        ),
    ),
    "TV_WALL_UNIT": FurnitureBlockSpec(
        block_id="TV_WALL_UNIT",
        label="Media Console & OLED TV",
        category="media_console",
        room_types=("living",),
        width_mm=1600,
        depth_mm=380,
        height_mm=1550,
        front_clearance_mm=450,
        color_hex="#5C402C",
        primitives_2d=(Primitive2D("rect", (0, 0, 1600, 380)),),
        boxes_3d=(
            SubBox3D(0, 0, 220, 1600, 360, 360, "#5C402C", 0.40, "box", material_tag="wood"),
            SubBox3D(0, -100, 820, 1280, 45, 740, "#0F172A", 0.15, "box", emissive_hex="#1E293B", material_tag="emissive"),
        ),
    ),
    "DINING_6": FurnitureBlockSpec(
        block_id="DINING_6",
        label="6-Seater Dining Set",
        category="dining_table",
        room_types=("dining", "living"),
        width_mm=1850,
        depth_mm=1350,
        height_mm=780,
        front_clearance_mm=400,
        color_hex="#7C5836",
        primitives_2d=(
            Primitive2D("rect", (180, 250, 1490, 850)),
            Primitive2D("rect", (320, 0, 390, 220)),
            Primitive2D("rect", (1050, 0, 390, 220)),
            Primitive2D("rect", (320, 1130, 390, 220)),
            Primitive2D("rect", (1050, 1130, 390, 220)),
        ),
        boxes_3d=(
            SubBox3D(0, 0, 710, 1500, 860, 50, "#6D4C35", 0.35, "box", material_tag="wood"),
            SubBox3D(-600, -300, 0, 70, 70, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(600, -300, 0, 70, 70, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(-600, 300, 0, 70, 70, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(600, 300, 0, 70, 70, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(-380, -520, 0, 400, 380, 450, "#9CA3AF", 0.8, "box", material_tag="fabric"),
            SubBox3D(380, -520, 0, 400, 380, 450, "#9CA3AF", 0.8, "box", material_tag="fabric"),
            SubBox3D(-380, 520, 0, 400, 380, 450, "#9CA3AF", 0.8, "box", material_tag="fabric"),
            SubBox3D(380, 520, 0, 400, 380, 450, "#9CA3AF", 0.8, "box", material_tag="fabric"),
            SubBox3D(-380, -680, 450, 400, 65, 380, "#6D4C35", 0.5, "box", material_tag="wood"),
            SubBox3D(380, -680, 450, 400, 65, 380, "#6D4C35", 0.5, "box", material_tag="wood"),
            SubBox3D(-380, 680, 450, 400, 65, 380, "#6D4C35", 0.5, "box", material_tag="wood"),
            SubBox3D(380, 680, 450, 400, 65, 380, "#6D4C35", 0.5, "box", material_tag="wood"),
        ),
    ),
    "DINING_4": FurnitureBlockSpec(
        block_id="DINING_4",
        label="4-Seater Dining Table",
        category="dining_table",
        room_types=("dining", "living"),
        width_mm=1280,
        depth_mm=1060,
        height_mm=780,
        front_clearance_mm=380,
        color_hex="#7C5836",
        primitives_2d=(
            Primitive2D("rect", (190, 150, 900, 760)),
            Primitive2D("rect", (300, 0, 310, 135)),
            Primitive2D("rect", (670, 0, 310, 135)),
            Primitive2D("rect", (300, 925, 310, 135)),
            Primitive2D("rect", (670, 925, 310, 135)),
        ),
        boxes_3d=(
            SubBox3D(0, 0, 710, 940, 760, 45, "#6D4C35", 0.35, "box", material_tag="wood"),
            SubBox3D(-380, -300, 0, 65, 65, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(380, -300, 0, 65, 65, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(-380, 300, 0, 65, 65, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(380, 300, 0, 65, 65, 710, "#27272A", 0.4, "cylinder", metalness=0.65, material_tag="metal"),
            SubBox3D(-210, -430, 0, 360, 340, 450, "#9CA3AF", 0.8, "box", material_tag="fabric"),
            SubBox3D(210, 430, 0, 360, 340, 450, "#9CA3AF", 0.8, "box", material_tag="fabric"),
        ),
    ),
    "KIT_L_KITCHEN": FurnitureBlockSpec(
        block_id="KIT_L_KITCHEN",
        label="L-Shape Kitchen Counter + Sink + Hob",
        category="kitchen_counter",
        room_types=("kitchen",),
        width_mm=2200,
        depth_mm=1650,
        height_mm=2050,
        front_clearance_mm=750,
        color_hex="#475569",
        primitives_2d=(
            Primitive2D("rect", (0, 0, 2200, 600)),
            Primitive2D("rect", (0, 600, 600, 1050)),
            Primitive2D("rect", (1320, 90, 500, 400)),
            Primitive2D("circle", (300, 1100, 105)),
            Primitive2D("circle", (300, 1380, 105)),
        ),
        boxes_3d=(
            SubBox3D(0, -525, 0, 2180, 580, 820, "#D6CFC3", 0.55, "box", material_tag="wood"),
            SubBox3D(-800, 290, 0, 580, 1050, 820, "#D6CFC3", 0.55, "box", material_tag="wood"),
            SubBox3D(0, -525, 820, 2200, 600, 45, "#27272A", 0.22, "box", material_tag="stone"),
            SubBox3D(-800, 290, 820, 600, 1050, 45, "#27272A", 0.22, "box", material_tag="stone"),
            SubBox3D(480, -525, 865, 500, 380, 25, "#94A3B8", 0.20, "box", metalness=0.80, material_tag="metal"),
            SubBox3D(-800, 420, 865, 400, 640, 30, "#111827", 0.15, "box", material_tag="glass"),
            SubBox3D(180, -640, 1450, 1650, 330, 600, "#EAE5DC", 0.45, "box", material_tag="wood"),
            SubBox3D(-800, 420, 1500, 460, 680, 540, "#64748B", 0.25, "cone", metalness=0.75, material_tag="metal"),
        ),
    ),
    "KIT_STRAIGHT_2000": FurnitureBlockSpec(
        block_id="KIT_STRAIGHT_2000",
        label="Galley Kitchen Counter + Sink + Hob",
        category="kitchen_counter",
        room_types=("kitchen",),
        width_mm=1800,
        depth_mm=620,
        height_mm=2050,
        front_clearance_mm=700,
        color_hex="#475569",
        primitives_2d=(
            Primitive2D("rect", (0, 0, 1800, 600)),
            Primitive2D("rect", (1050, 90, 460, 400)),
            Primitive2D("circle", (380, 300, 105)),
        ),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1780, 580, 820, "#D6CFC3", 0.55, "box", material_tag="wood"),
            SubBox3D(0, 0, 820, 1800, 600, 45, "#27272A", 0.22, "box", material_tag="stone"),
            SubBox3D(400, 0, 865, 460, 360, 25, "#94A3B8", 0.20, "box", metalness=0.80, material_tag="metal"),
            SubBox3D(-400, 0, 865, 540, 400, 30, "#111827", 0.15, "box", material_tag="glass"),
            SubBox3D(0, -130, 1450, 1550, 320, 580, "#EAE5DC", 0.45, "box", material_tag="wood"),
        ),
    ),
    "KIT_ISLAND": FurnitureBlockSpec(
        block_id="KIT_ISLAND",
        label="Stone Waterfall Kitchen Island",
        category="kitchen_island",
        room_types=("kitchen",),
        width_mm=1550,
        depth_mm=800,
        height_mm=900,
        front_clearance_mm=650,
        color_hex="#E2E8F0",
        primitives_2d=(Primitive2D("rect", (0, 0, 1550, 800)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1480, 720, 850, "#5C402C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 0, 850, 1550, 800, 50, "#F1F5F9", 0.18, "box", material_tag="stone"),
        ),
    ),
    "REFRIGERATOR_DBL": FurnitureBlockSpec(
        block_id="REFRIGERATOR_DBL",
        label="Double-Door Refrigerator",
        category="kitchen_counter",
        room_types=("kitchen",),
        width_mm=820,
        depth_mm=680,
        height_mm=1850,
        front_clearance_mm=500,
        color_hex="#CBD5E1",
        primitives_2d=(Primitive2D("rect", (0, 0, 820, 680)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 820, 660, 1850, "#CBD5E1", 0.25, "box", metalness=0.75, material_tag="metal"),
            SubBox3D(0, 335, 950, 30, 30, 680, "#475569", 0.20, "box", metalness=0.8, material_tag="metal"),
        ),
    ),
    "BATH_WET_POD": FurnitureBlockSpec(
        block_id="BATH_WET_POD",
        label="Bathroom Fixture Kit (WC + Basin + Shower)",
        category="wc",
        room_types=("bathroom",),
        width_mm=1650,
        depth_mm=1100,
        height_mm=2050,
        front_clearance_mm=400,
        color_hex="#F8FAFC",
        primitives_2d=(
            Primitive2D("rect", (70, 70, 400, 600)),
            Primitive2D("rect", (600, 45, 460, 400)),
            Primitive2D("rect", (1120, 40, 490, 1020)),
        ),
        boxes_3d=(
            SubBox3D(-550, -160, 0, 370, 500, 420, "#F8FAFC", 0.18, "cylinder", material_tag="ceramic"),
            SubBox3D(-550, -400, 380, 380, 170, 410, "#F8FAFC", 0.18, "box", material_tag="ceramic"),
            SubBox3D(0, -320, 580, 580, 420, 240, "#8B5E3C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, -300, 820, 380, 340, 120, "#FFFFFF", 0.15, "cylinder", material_tag="ceramic"),
            SubBox3D(320, 0, 0, 25, 1040, 2000, "#BAE6FD", 0.06, "box", opacity=0.35, material_tag="glass"),
            SubBox3D(590, -320, 1950, 220, 220, 30, "#CBD5E1", 0.15, "cylinder", metalness=0.85, material_tag="metal"),
        ),
    ),
    "BATH_COMPACT_900": FurnitureBlockSpec(
        block_id="BATH_COMPACT_900",
        label="Compact Bathroom WC + Basin + Shower",
        category="wc",
        room_types=("bathroom", "wc"),
        width_mm=1450,
        depth_mm=800,
        height_mm=2000,
        front_clearance_mm=320,
        color_hex="#F8FAFC",
        primitives_2d=(
            Primitive2D("rect", (50, 50, 380, 560)),
            Primitive2D("rect", (520, 40, 420, 360)),
            Primitive2D("rect", (1020, 40, 380, 720)),
        ),
        boxes_3d=(
            SubBox3D(-480, 0, 0, 350, 480, 420, "#F8FAFC", 0.18, "cylinder", material_tag="ceramic"),
            SubBox3D(-480, -220, 380, 360, 150, 390, "#F8FAFC", 0.18, "box", material_tag="ceramic"),
            SubBox3D(0, -160, 580, 450, 360, 240, "#8B5E3C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, -140, 820, 320, 280, 120, "#FFFFFF", 0.15, "cylinder", material_tag="ceramic"),
            SubBox3D(300, 0, 0, 25, 740, 1950, "#BAE6FD", 0.06, "box", opacity=0.35, material_tag="glass"),
        ),
    ),
    "BATH_SLIM_700": FurnitureBlockSpec(
        block_id="BATH_SLIM_700",
        label="Slim WC + Vanity Basin",
        category="wc",
        room_types=("bathroom", "wc"),
        width_mm=1050,
        depth_mm=660,
        height_mm=850,
        front_clearance_mm=300,
        color_hex="#F8FAFC",
        primitives_2d=(
            Primitive2D("rect", (50, 50, 360, 540)),
            Primitive2D("rect", (540, 50, 420, 360)),
        ),
        boxes_3d=(
            SubBox3D(-310, 0, 0, 340, 460, 410, "#F8FAFC", 0.18, "cylinder", material_tag="ceramic"),
            SubBox3D(-310, -200, 380, 340, 140, 380, "#F8FAFC", 0.18, "box", material_tag="ceramic"),
            SubBox3D(240, -90, 580, 420, 340, 240, "#8B5E3C", 0.50, "box", material_tag="wood"),
            SubBox3D(240, -80, 820, 280, 260, 110, "#FFFFFF", 0.15, "cylinder", material_tag="ceramic"),
        ),
    ),
    "WC_POD": FurnitureBlockSpec(
        block_id="WC_POD",
        label="WC + Corner Basin",
        category="wc",
        room_types=("wc", "bathroom"),
        width_mm=800,
        depth_mm=980,
        height_mm=850,
        front_clearance_mm=300,
        color_hex="#F8FAFC",
        primitives_2d=(
            Primitive2D("rect", (180, 50, 400, 580)),
            Primitive2D("rect", (40, 660, 300, 280)),
        ),
        boxes_3d=(
            SubBox3D(0, -140, 0, 360, 500, 420, "#F8FAFC", 0.18, "cylinder", material_tag="ceramic"),
            SubBox3D(0, -370, 380, 380, 170, 400, "#F8FAFC", 0.18, "box", material_tag="ceramic"),
            SubBox3D(-200, 260, 650, 300, 260, 150, "#FFFFFF", 0.18, "cylinder", material_tag="ceramic"),
        ),
    ),
    "VANITY_BASIN": FurnitureBlockSpec(
        block_id="VANITY_BASIN",
        label="Floating Vanity + Basin",
        category="vanity",
        room_types=("bathroom", "wc"),
        width_mm=680,
        depth_mm=440,
        height_mm=840,
        front_clearance_mm=300,
        color_hex="#E2E8F0",
        primitives_2d=(Primitive2D("rect", (0, 0, 680, 440)), Primitive2D("circle", (340, 220, 130))),
        boxes_3d=(
            SubBox3D(0, 0, 540, 660, 420, 260, "#8B5E3C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 0, 800, 420, 340, 120, "#FFFFFF", 0.15, "cylinder", material_tag="ceramic"),
        ),
    ),
    "WARDROBE_2000": FurnitureBlockSpec(
        block_id="WARDROBE_2000",
        label="2.0m Sliding Wardrobe",
        category="wardrobe",
        room_types=("master_bedroom", "bedroom"),
        width_mm=1950,
        depth_mm=580,
        height_mm=2100,
        front_clearance_mm=500,
        color_hex="#5C4033",
        primitives_2d=(Primitive2D("rect", (0, 0, 1950, 580)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1950, 560, 2100, "#DFD8CD", 0.45, "box", material_tag="wood"),
            SubBox3D(-480, 285, 20, 940, 30, 2040, "#EAE4DB", 0.40, "box", material_tag="wood"),
            SubBox3D(480, 285, 20, 940, 30, 2040, "#DFD8CD", 0.40, "box", material_tag="wood"),
            SubBox3D(-40, 305, 1000, 40, 20, 500, "#B48A4E", 0.20, "box", metalness=0.8, material_tag="metal"),
        ),
    ),
    "WARDROBE_1500": FurnitureBlockSpec(
        block_id="WARDROBE_1500",
        label="1.5m Bedroom Wardrobe",
        category="wardrobe",
        room_types=("master_bedroom", "bedroom"),
        width_mm=1450,
        depth_mm=560,
        height_mm=2100,
        front_clearance_mm=450,
        color_hex="#5C4033",
        primitives_2d=(Primitive2D("rect", (0, 0, 1450, 560)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1450, 540, 2100, "#DFD8CD", 0.45, "box", material_tag="wood"),
            SubBox3D(0, 280, 1000, 60, 20, 480, "#B48A4E", 0.20, "box", metalness=0.8, material_tag="metal"),
        ),
    ),
    "STUDY_DESK": FurnitureBlockSpec(
        block_id="STUDY_DESK",
        label="Workstation Desk + Chair",
        category="desk",
        room_types=("study", "office", "bedroom"),
        width_mm=1380,
        depth_mm=980,
        height_mm=1150,
        front_clearance_mm=450,
        color_hex="#785A3C",
        primitives_2d=(Primitive2D("rect", (0, 0, 1380, 620)), Primitive2D("circle", (690, 810, 200))),
        boxes_3d=(
            SubBox3D(0, -180, 710, 1380, 620, 45, "#7C583B", 0.45, "box", material_tag="wood"),
            SubBox3D(-620, -180, 0, 60, 550, 710, "#27272A", 0.4, "box", metalness=0.6, material_tag="metal"),
            SubBox3D(620, -180, 0, 60, 550, 710, "#27272A", 0.4, "box", metalness=0.6, material_tag="metal"),
            SubBox3D(0, -340, 830, 640, 45, 360, "#0F172A", 0.25, "box", emissive_hex="#1E3A8A", material_tag="emissive"),
            SubBox3D(0, 300, 0, 460, 460, 460, "#374151", 0.70, "cylinder", material_tag="fabric"),
            SubBox3D(0, 490, 460, 420, 85, 520, "#1F2937", 0.70, "box", material_tag="fabric"),
        ),
    ),
    "BOOKSHELF_TALL": FurnitureBlockSpec(
        block_id="BOOKSHELF_TALL",
        label="Oak Library Bookshelf",
        category="bookshelf",
        room_types=("study", "living", "office"),
        width_mm=1200,
        depth_mm=360,
        height_mm=2050,
        front_clearance_mm=350,
        color_hex="#6E4F37",
        primitives_2d=(Primitive2D("rect", (0, 0, 1200, 360)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1200, 360, 2050, "#6E4F37", 0.55, "box", material_tag="wood"),
            SubBox3D(0, 20, 450, 1120, 300, 40, "#8B5E3C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 20, 950, 1120, 300, 40, "#8B5E3C", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 20, 1450, 1120, 300, 40, "#8B5E3C", 0.50, "box", material_tag="wood"),
        ),
    ),
    "POOJA_MANDIR": FurnitureBlockSpec(
        block_id="POOJA_MANDIR",
        label="Carved Teak Pooja Mandir",
        category="bookshelf",
        room_types=("pooja",),
        width_mm=850,
        depth_mm=520,
        height_mm=1900,
        front_clearance_mm=500,
        color_hex="#7A4B2A",
        primitives_2d=(Primitive2D("rect", (0, 0, 850, 520)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 850, 520, 620, "#7A4B2A", 0.45, "box", material_tag="wood"),
            SubBox3D(0, -180, 620, 810, 110, 780, "#6E4223", 0.45, "box", material_tag="wood"),
            SubBox3D(-340, 170, 620, 60, 60, 780, "#D97706", 0.25, "cylinder", metalness=0.80, material_tag="metal"),
            SubBox3D(340, 170, 620, 60, 60, 780, "#D97706", 0.25, "cylinder", metalness=0.80, material_tag="metal"),
            SubBox3D(0, 0, 1400, 880, 550, 460, "#8B5E3C", 0.40, "cone", material_tag="wood"),
            SubBox3D(0, 110, 690, 100, 100, 120, "#FBBF24", 0.2, "sphere", emissive_hex="#F59E0B", material_tag="emissive"),
        ),
    ),
    "POOJA_COMPACT_700": FurnitureBlockSpec(
        block_id="POOJA_COMPACT_700",
        label="Compact Carved Pooja Mandir",
        category="bookshelf",
        room_types=("pooja",),
        width_mm=650,
        depth_mm=400,
        height_mm=1800,
        front_clearance_mm=400,
        color_hex="#7A4B2A",
        primitives_2d=(Primitive2D("rect", (0, 0, 650, 400)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 650, 400, 580, "#7A4B2A", 0.45, "box", material_tag="wood"),
            SubBox3D(0, -130, 580, 610, 100, 720, "#6E4223", 0.45, "box", material_tag="wood"),
            SubBox3D(0, 0, 1300, 670, 420, 400, "#8B5E3C", 0.40, "cone", material_tag="wood"),
            SubBox3D(0, 75, 640, 95, 95, 110, "#FBBF24", 0.2, "sphere", emissive_hex="#F59E0B", material_tag="emissive"),
        ),
    ),
    "ESPRESSO_BAR": FurnitureBlockSpec(
        block_id="ESPRESSO_BAR",
        label="Specialty Espresso Counter",
        category="espresso_bar",
        room_types=("cafe",),
        width_mm=2600,
        depth_mm=750,
        height_mm=1050,
        front_clearance_mm=700,
        color_hex="#78350F",
        primitives_2d=(Primitive2D("rect", (0, 0, 2600, 750)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 2580, 720, 980, "#78350F", 0.50, "box", material_tag="wood"),
            SubBox3D(0, 0, 980, 2600, 750, 70, "#F8FAFC", 0.20, "box", material_tag="stone"),
            SubBox3D(-650, 0, 1050, 620, 460, 480, "#CBD5E1", 0.22, "box", metalness=0.82, material_tag="metal"),
        ),
    ),
    "CAFE_TABLE": FurnitureBlockSpec(
        block_id="CAFE_TABLE",
        label="Bistro Cafe Table + Chairs",
        category="cafe_table",
        room_types=("cafe", "balcony"),
        width_mm=800,
        depth_mm=800,
        height_mm=740,
        front_clearance_mm=350,
        color_hex="#92400E",
        primitives_2d=(Primitive2D("circle", (400, 400, 320)),),
        boxes_3d=(
            SubBox3D(0, 0, 700, 720, 720, 40, "#6D4C35", 0.40, "cylinder", material_tag="wood"),
            SubBox3D(0, 0, 0, 90, 90, 700, "#27272A", 0.40, "cylinder", metalness=0.70, material_tag="metal"),
            SubBox3D(-420, 0, 0, 360, 360, 450, "#9CA3AF", 0.80, "box", material_tag="fabric"),
            SubBox3D(420, 0, 0, 360, 360, 450, "#9CA3AF", 0.80, "box", material_tag="fabric"),
        ),
    ),
    "WORKSTATION": FurnitureBlockSpec(
        block_id="WORKSTATION",
        label="Ergonomic Office Workstation",
        category="workstation",
        room_types=("office", "workspace"),
        width_mm=1350,
        depth_mm=720,
        height_mm=1150,
        front_clearance_mm=450,
        color_hex="#64748B",
        primitives_2d=(Primitive2D("rect", (0, 0, 1350, 720)),),
        boxes_3d=(
            SubBox3D(0, -100, 720, 1350, 650, 40, "#E2E8F0", 0.45, "box", material_tag="wood"),
            SubBox3D(-600, -100, 0, 50, 560, 720, "#334155", 0.40, "box", metalness=0.70, material_tag="metal"),
            SubBox3D(600, -100, 0, 50, 560, 720, "#334155", 0.40, "box", metalness=0.70, material_tag="metal"),
            SubBox3D(0, -250, 820, 640, 40, 360, "#0F172A", 0.25, "box", emissive_hex="#1E3A8A", material_tag="emissive"),
        ),
    ),
    "CONFERENCE_TABLE": FurnitureBlockSpec(
        block_id="CONFERENCE_TABLE",
        label="Executive Conference Table",
        category="conference_table",
        room_types=("conference", "office"),
        width_mm=2400,
        depth_mm=1150,
        height_mm=750,
        front_clearance_mm=500,
        color_hex="#475569",
        primitives_2d=(Primitive2D("rect", (0, 0, 2400, 1150)),),
        boxes_3d=(
            SubBox3D(0, 0, 710, 2380, 1120, 45, "#5C402C", 0.35, "box", material_tag="wood"),
            SubBox3D(-800, 0, 0, 120, 700, 710, "#1E293B", 0.45, "box", metalness=0.65, material_tag="metal"),
            SubBox3D(800, 0, 0, 120, 700, 710, "#1E293B", 0.45, "box", metalness=0.65, material_tag="metal"),
        ),
    ),
    "RECEPTION_DESK": FurnitureBlockSpec(
        block_id="RECEPTION_DESK",
        label="Architectural Reception Counter",
        category="reception_desk",
        room_types=("reception", "lobby"),
        width_mm=1900,
        depth_mm=780,
        height_mm=1050,
        front_clearance_mm=600,
        color_hex="#1E293B",
        primitives_2d=(Primitive2D("rect", (0, 0, 1900, 780)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1900, 760, 1020, "#334155", 0.45, "box", material_tag="wood"),
            SubBox3D(0, -180, 1020, 1920, 380, 45, "#F8FAFC", 0.20, "box", material_tag="stone"),
        ),
    ),
    "CAR_BAY": FurnitureBlockSpec(
        block_id="CAR_BAY",
        label="Sedan / SUV Parking Bay",
        category="stair_flight",
        room_types=("parking",),
        width_mm=2200,
        depth_mm=4300,
        height_mm=1500,
        front_clearance_mm=250,
        color_hex="#475569",
        primitives_2d=(
            Primitive2D("rect", (160, 150, 1880, 4000)),
            Primitive2D("rect", (360, 960, 1480, 2000)),
        ),
        boxes_3d=(
            SubBox3D(0, 0, 2, 2140, 4240, 12, "#E2E8F0", 0.90, "box", material_tag="paint"),
            SubBox3D(0, 0, 240, 1820, 3960, 620, "#475569", 0.24, "box", metalness=0.65, material_tag="metal"),
            SubBox3D(0, 130, 860, 1540, 2050, 540, "#64748B", 0.20, "box", metalness=0.55, material_tag="metal"),
            SubBox3D(0, 130, 890, 1560, 1780, 430, "#BAE6FD", 0.08, "box", opacity=0.55, material_tag="glass"),
        ),
    ),
    "INDOOR_BOTANICAL": FurnitureBlockSpec(
        block_id="INDOOR_BOTANICAL",
        label="Indoor Fiddle Leaf Botanical",
        category="bookshelf",
        room_types=("living", "dining", "master_bedroom", "bedroom", "study"),
        width_mm=460,
        depth_mm=460,
        height_mm=1420,
        front_clearance_mm=50,
        color_hex="#4E7A51",
        primitives_2d=(Primitive2D("circle", (230, 230, 195)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 320, 320, 380, "#C26D4A", 0.72, "cylinder", material_tag="ceramic"),
            SubBox3D(0, 0, 380, 50, 50, 500, "#6E4F37", 0.75, "cylinder", material_tag="wood"),
            SubBox3D(-70, 45, 840, 280, 280, 270, "#4E7A51", 0.85, "sphere", material_tag="foliage"),
            SubBox3D(80, -35, 960, 300, 300, 290, "#5B8C5E", 0.85, "sphere", material_tag="foliage"),
            SubBox3D(0, 0, 1120, 250, 250, 240, "#3F6A44", 0.85, "sphere", material_tag="foliage"),
        ),
    ),
    "RUG_WOVEN": FurnitureBlockSpec(
        block_id="RUG_WOVEN",
        label="Handwoven Area Rug",
        category="coffee_table",
        room_types=("living", "master_bedroom", "bedroom", "study"),
        width_mm=1900,
        depth_mm=1300,
        height_mm=16,
        front_clearance_mm=0,
        color_hex="#D6CFC3",
        primitives_2d=(Primitive2D("rect", (0, 0, 1900, 1300)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 1900, 1300, 12, "#D6CFC3", 0.92, "box", material_tag="fabric"),
            SubBox3D(0, 0, 12, 1680, 1080, 6, "#B9AA95", 0.94, "box", material_tag="fabric"),
        ),
    ),
    "FLOOR_LAMP_ARC": FurnitureBlockSpec(
        block_id="FLOOR_LAMP_ARC",
        label="Brass Arc Floor Lamp",
        category="nightstand",
        room_types=("living", "master_bedroom", "study"),
        width_mm=420,
        depth_mm=420,
        height_mm=1720,
        front_clearance_mm=50,
        color_hex="#B48A4E",
        primitives_2d=(Primitive2D("circle", (210, 210, 170)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 300, 300, 35, "#334155", 0.35, "cylinder", material_tag="stone"),
            SubBox3D(0, 0, 35, 34, 34, 1500, "#B48A4E", 0.25, "cylinder", metalness=0.80, material_tag="metal"),
            SubBox3D(0, 100, 1460, 320, 320, 210, "#FEF3C7", 0.40, "cone", emissive_hex="#FDE68A", material_tag="emissive"),
        ),
    ),
}

FIXTURE_BLOCKS: dict[str, FixtureBlockSpec] = {
    "SPLIT_AC_WALL": FixtureBlockSpec(
        block_id="SPLIT_AC_WALL",
        label="Inverter Split AC Unit",
        mount_type="wall",
        width_mm=920,
        depth_mm=230,
        height_mm=310,
        clearance_mm=250,
        primitives_2d=(Primitive2D("rect", (0, 0, 920, 230)),),
        boxes_3d=(
            SubBox3D(0, 115, 0, 920, 220, 300, "#F8FAFC", 0.22, "box", material_tag="paint"),
            SubBox3D(0, 225, 35, 860, 15, 45, "#CBD5E1", 0.35, "box", material_tag="metal"),
            SubBox3D(320, 228, 120, 90, 12, 30, "#38BDF8", 0.2, "box", emissive_hex="#38BDF8", material_tag="emissive"),
        ),
    ),
    "CEILING_FAN": FixtureBlockSpec(
        block_id="CEILING_FAN",
        label="BLDC 3-Blade Ceiling Fan",
        mount_type="ceiling",
        width_mm=1200,
        depth_mm=1200,
        height_mm=360,
        clearance_mm=700,
        primitives_2d=(Primitive2D("circle", (600, 600, 480)),),
        boxes_3d=(
            SubBox3D(0, 0, 140, 50, 50, 240, "#475569", 0.3, "cylinder", metalness=0.7, material_tag="metal"),
            SubBox3D(0, 0, 40, 210, 210, 110, "#B48A4E", 0.25, "cylinder", metalness=0.8, material_tag="metal"),
            SubBox3D(290, 0, 70, 520, 120, 20, "#6E4F37", 0.4, "box", rot_deg=(0, 0, 0), material_tag="wood"),
            SubBox3D(-145, 251, 70, 520, 120, 20, "#6E4F37", 0.4, "box", rot_deg=(0, 0, 120), material_tag="wood"),
            SubBox3D(-145, -251, 70, 520, 120, 20, "#6E4F37", 0.4, "box", rot_deg=(0, 0, 240), material_tag="wood"),
        ),
    ),
    "CEILING_PENDANT_LIGHT": FixtureBlockSpec(
        block_id="CEILING_PENDANT_LIGHT",
        label="Architectural Pendant Luminaire",
        mount_type="ceiling",
        width_mm=420,
        depth_mm=420,
        height_mm=480,
        clearance_mm=350,
        primitives_2d=(Primitive2D("circle", (210, 210, 180)),),
        boxes_3d=(
            SubBox3D(0, 0, 210, 24, 24, 260, "#1F2937", 0.5, "cylinder", material_tag="metal"),
            SubBox3D(0, 0, 60, 400, 400, 160, "#D97706", 0.25, "cone", metalness=0.65, material_tag="metal"),
            SubBox3D(0, 0, 20, 130, 130, 130, "#FEF3C7", 0.1, "sphere", emissive_hex="#FDE68A", material_tag="emissive"),
        ),
    ),
    "VANITY_MIRROR_LIGHT": FixtureBlockSpec(
        block_id="VANITY_MIRROR_LIGHT",
        label="Backlit Bath Vanity Mirror",
        mount_type="wall",
        width_mm=650,
        depth_mm=80,
        height_mm=750,
        clearance_mm=150,
        primitives_2d=(Primitive2D("rect", (0, 0, 650, 80)),),
        boxes_3d=(
            SubBox3D(0, 40, 0, 640, 35, 720, "#E0F2FE", 0.05, "box", metalness=0.90, material_tag="glass"),
            SubBox3D(0, 60, 740, 540, 50, 45, "#FEF3C7", 0.2, "box", emissive_hex="#FEF08A", material_tag="emissive"),
        ),
    ),
    "PLUMBING_STACK": FixtureBlockSpec(
        block_id="PLUMBING_STACK",
        label="110mm uPVC Soil/Waste Stack + CPVC Riser",
        mount_type="wall",
        width_mm=220,
        depth_mm=220,
        height_mm=3000,
        clearance_mm=100,
        primitives_2d=(Primitive2D("circle", (110, 110, 90)),),
        boxes_3d=(
            SubBox3D(0, 0, 0, 110, 110, 3000, "#64748B", 0.5, "cylinder", material_tag="metal"),
        ),
    ),
    "ELECTRICAL_DB": FixtureBlockSpec(
        block_id="ELECTRICAL_DB",
        label="3-Phase TPN Distribution Board",
        mount_type="wall",
        width_mm=420,
        depth_mm=140,
        height_mm=520,
        clearance_mm=600,
        primitives_2d=(Primitive2D("rect", (0, 0, 420, 140)),),
        boxes_3d=(
            SubBox3D(0, 70, 0, 420, 130, 520, "#E2E8F0", 0.35, "box", metalness=0.6, material_tag="metal"),
        ),
    ),
}


def get_block_spec_for_item(item: FurnitureItem) -> FurnitureBlockSpec | None:
    """Resolve the richest multi-part FurnitureBlockSpec matching a FurnitureItem."""
    lbl = (item.label or "").lower()
    for spec in FURNITURE_BLOCKS.values():
        if spec.label.lower() == lbl:
            return spec
    for spec in FURNITURE_BLOCKS.values():
        if spec.category == item.category and abs(spec.width_mm - item.width_mm) < 350:
            return spec
    for spec in FURNITURE_BLOCKS.values():
        if spec.category == item.category:
            return spec
    return None


def _opening_world_zone(
    op: OpeningHost,
    wall: WallSegment,
    vertices_map: dict[str, DCELVertex],
    room_centroid: tuple[float, float],
    inward_depth_mm: float,
) -> Polygon | None:
    vs = vertices_map.get(wall.v_start)
    ve = vertices_map.get(wall.v_end)
    if vs is None or ve is None:
        return None
    dx, dy = float(ve.x_mm - vs.x_mm), float(ve.y_mm - vs.y_mm)
    wlen = math.hypot(dx, dy)
    if wlen < 1.0:
        return None
    ux, uy = dx / wlen, dy / wlen
    ox = vs.x_mm + dx * op.u_pos
    oy = vs.y_mm + dy * op.u_pos
    nx, ny = -uy, ux
    if (room_centroid[0] - ox) * nx + (room_centroid[1] - oy) * ny < 0:
        nx, ny = -nx, -ny
    hw = op.width_mm * 0.5 + 80.0
    back = 60.0
    return Polygon([
        (ox - ux * hw - nx * back, oy - uy * hw - ny * back),
        (ox + ux * hw - nx * back, oy + uy * hw - ny * back),
        (ox + ux * hw + nx * inward_depth_mm, oy + uy * hw + ny * inward_depth_mm),
        (ox - ux * hw + nx * inward_depth_mm, oy - uy * hw + ny * inward_depth_mm),
    ])


def _cand_dim(spec: FurnitureBlockSpec | FixtureBlockSpec, rot_deg: float) -> tuple[int, int]:
    norm = round(rot_deg) % 180
    if norm == 0:
        return spec.width_mm, spec.depth_mm
    if norm == 90:
        return spec.depth_mm, spec.width_mm
    rad = math.radians(rot_deg)
    c, s = abs(math.cos(rad)), abs(math.sin(rad))
    return round(spec.width_mm * c + spec.depth_mm * s), round(spec.width_mm * s + spec.depth_mm * c)


def _oriented_cand_poly(cx: float, cy: float, w_mm: int, d_mm: int, rot_deg: float) -> Polygon:
    if abs(rot_deg % 90.0) < 0.25:
        bw = w_mm if round(rot_deg) % 180 == 0 else d_mm
        bd = d_mm if round(rot_deg) % 180 == 0 else w_mm
        return box(cx - bw * 0.5, cy - bd * 0.5, cx + bw * 0.5, cy + bd * 0.5)
    base_b = box(cx - w_mm * 0.5, cy - d_mm * 0.5, cx + w_mm * 0.5, cy + d_mm * 0.5)
    return shapely_rotate(base_b, rot_deg, origin=(cx, cy))


def _find_collision_free_placement(
    room: SpaceVolume,
    spec: FurnitureBlockSpec,
    inner_poly: Polygon,
    obstacles: list[Polygon],
    rotations: list[float],
    wall_hug: bool = True,
    walls_map: dict[str, WallSegment] | None = None,
    vertices_map: dict[str, DCELVertex] | None = None,
    prefer_open_bay: bool = False,
) -> tuple[int, int, float, Polygon] | None:
    if inner_poly.is_empty:
        return None
    minx, miny, maxx, maxy = inner_poly.bounds
    rc = inner_poly.centroid
    best: tuple[float, int, int, float, Polygon] | None = None

    for rot in rotations:
        bw, bd = _cand_dim(spec, rot)
        if (maxx - minx) < bw - 10 or (maxy - miny) < bd - 10:
            continue
        x_lo, x_hi = minx + bw * 0.5, maxx - bw * 0.5
        y_lo, y_hi = miny + bd * 0.5, maxy - bd * 0.5
        if x_lo > x_hi + 1 or y_lo > y_hi + 1:
            continue

        xs_cands = sorted({x_lo + (x_hi - x_lo) * (k / 8.0) for k in range(9)})
        ys_cands = sorted({y_lo + (y_hi - y_lo) * (k / 8.0) for k in range(9)})

        for cx in xs_cands:
            for cy in ys_cands:
                b_poly = _oriented_cand_poly(cx, cy, spec.width_mm, spec.depth_mm, rot)
                if not inner_poly.buffer(15.0).covers(b_poly):
                    continue
                if any(b_poly.intersects(obs) for obs in obstacles):
                    continue

                edge_dist = min(cx - x_lo, x_hi - cx, cy - y_lo, y_hi - cy)
                score = 0.0
                if wall_hug:
                    score -= edge_dist * 0.6
                    if abs(rot % 90.0) < 0.25:
                        rmod = round(rot) % 360
                        if rmod == 0 and abs(cy - y_lo) < 60 or rmod == 180 and abs(cy - y_hi) < 60 or rmod == 90 and abs(cx - x_hi) < 60 or rmod == 270 and abs(cx - x_lo) < 60:
                            score += 220.0
                    else:
                        score -= inner_poly.exterior.distance(b_poly) * 0.5
                else:
                    score -= math.hypot(cx - rc.x, cy - rc.y) * 0.4

                if prefer_open_bay and walls_map and vertices_map:
                    for wid in room.wall_ids:
                        w = walls_map.get(wid)
                        if w and w.wall_type == "open_bay":
                            vs, ve = vertices_map.get(w.v_start), vertices_map.get(w.v_end)
                            if vs and ve:
                                wmx = (vs.x_mm + ve.x_mm) * 0.5
                                wmy = (vs.y_mm + ve.y_mm) * 0.5
                                score -= math.hypot(cx - wmx, cy - wmy) * 0.25

                if best is None or score > best[0]:
                    best = (score, round(cx), round(cy), float(rot), b_poly)

    if best is None:
        return None
    return best[1], best[2], best[3], best[4]


def populate_room_architecture(
    room: SpaceVolume,
    walls: dict[str, WallSegment],
    openings: dict[str, OpeningHost],
    columns: dict[str, ColumnNode],
    theme: ArchitecturalTheme | None = None,
    floor_height_mm: int = 3150,
    vertices: dict[str, DCELVertex] | None = None,
    room_interior: RoomInteriorSpec | None = None,
    dominant_axis_deg: float = 0.0,
    existing_obstacles: list[Polygon] | None = None,
) -> tuple[dict[str, FurnitureItem], dict[str, LightingFixture], dict[str, MEPFixtureRun]]:
    """
    Deterministic collision-free placement of multi-part architectural furniture, lighting, and MEP runs,
    strictly avoiding walls, RCC columns, 90-degree door swing sectors, stair cores, and window sill zones.
    """
    if not room.polygon_mm or len(room.polygon_mm) < 3:
        return {}, {}, {}

    room_poly = Polygon(room.polygon_mm)
    if not room_poly.is_valid:
        room_poly = room_poly.buffer(0)
    if room_poly.is_empty:
        return {}, {}, {}

    b = room_poly.bounds
    w_mm = round(b[2] - b[0])
    d_mm = round(b[3] - b[1])
    rc = room_poly.centroid
    z0 = room.z_min_mm
    z_ceil = z0 + floor_height_mm

    inset = 105.0 if min(w_mm, d_mm) >= 1600 else 75.0
    inner_poly = room_poly.buffer(-inset, join_style=2)
    if inner_poly.is_empty:
        inner_poly = room_poly.buffer(-55.0, join_style=2)
    if inner_poly.is_empty:
        inner_poly = room_poly
    if inner_poly.geom_type == "MultiPolygon":
        inner_poly = max(inner_poly.geoms, key=lambda g: g.area)

    low_obstacles: list[Polygon] = list(existing_obstacles or [])
    window_obstacles: list[Polygon] = []

    for col in columns.values():
        if room.floor_index in col.floors:
            c_box = box(
                col.x_mm - col.width_mm * 0.5 - 40.0,
                col.y_mm - col.depth_mm * 0.5 - 40.0,
                col.x_mm + col.width_mm * 0.5 + 40.0,
                col.y_mm + col.depth_mm * 0.5 + 40.0,
            )
            if c_box.intersects(room_poly):
                low_obstacles.append(c_box)

    if vertices:
        wall_set = set(room.wall_ids)
        for op in openings.values():
            if op.wall_id not in wall_set:
                continue
            w = walls.get(op.wall_id)
            if w is None:
                continue
            if "door" in op.opening_type:
                vs_o, ve_o = vertices.get(w.v_start), vertices.get(w.v_end)
                swings_into_room = True
                if vs_o is not None and ve_o is not None:
                    dx_o, dy_o = float(ve_o.x_mm - vs_o.x_mm), float(ve_o.y_mm - vs_o.y_mm)
                    snx, sny = -dy_o * op.swing_sign, dx_o * op.swing_sign
                    swings_into_room = ((rc.x - vs_o.x_mm) * snx + (rc.y - vs_o.y_mm) * sny) >= 0.0
                if op.opening_type == "sliding_door":
                    depth = 450.0
                elif room.area_sqm <= 2.6:
                    depth = 460.0 if swings_into_room else 380.0
                elif swings_into_room:
                    depth = max(720.0, min(920.0, float(op.width_mm) * 0.90 + 40.0))
                else:
                    depth = 520.0
                z_poly = _opening_world_zone(op, w, vertices, (rc.x, rc.y), depth)
                if z_poly is not None:
                    low_obstacles.append(z_poly)
            else:
                # Keep tall wardrobes, bed headboards, and kitchen hobs clear of window zones
                z_win = _opening_world_zone(op, w, vertices, (rc.x, rc.y), 420.0)
                if z_win is not None:
                    window_obstacles.append(z_win)

    tall_obstacles = list(low_obstacles) + list(window_obstacles)

    furn_out: dict[str, FurnitureItem] = {}
    light_out: dict[str, LightingFixture] = {}
    mep_out: dict[str, MEPFixtureRun] = {}

    if room.room_type in ("ots", "staircase"):
        return furn_out, light_out, mep_out

    # Ceiling Lighting Grid
    warm_k = (room_interior.lighting_temp_k if room_interior else (theme.light_warmth_kelvin if theme else 3000))
    lux_n = 1 if room.area_sqm < 10 else (2 if room.area_sqm < 22 else 4)
    if lux_n == 1:
        lid_f = f"lt_{room.space_id}_1"
        light_out[lid_f] = LightingFixture(
            fixture_id=lid_f,
            space_id=room.space_id,
            level_id=room.level_id,
            kind="pendant_dining" if room.room_type in {"dining", "cafe"} else "ambient_downlight",
            x_mm=round(rc.x),
            y_mm=round(rc.y),
            z_mm=z_ceil - 160,
            wattage_w=12.0,
            lumens=1200.0,
            kelvin=warm_k,
        )
    else:
        gx_n = 2
        gy_n = 2 if lux_n == 4 else 1
        for ix in range(gx_n):
            for iy in range(gy_n):
                lx = round(b[0] + w_mm * (ix + 1) / (gx_n + 1))
                ly = round(b[1] + d_mm * (iy + 1) / (gy_n + 1))
                lid_f = f"lt_{room.space_id}_{ix}_{iy}"
                light_out[lid_f] = LightingFixture(
                    fixture_id=lid_f,
                    space_id=room.space_id,
                    level_id=room.level_id,
                    kind="pendant_dining" if room.room_type in {"dining", "cafe"} else "ambient_downlight",
                    x_mm=lx,
                    y_mm=ly,
                    z_mm=z_ceil - 160,
                    wattage_w=14.0,
                    lumens=1400.0,
                    kelvin=warm_k,
                )

    # Coordinated MEP Fixture Run
    if room.room_type in {"bathroom", "wc", "kitchen", "utility"}:
        mid = f"plumb_{room.space_id}"
        mep_out[mid] = MEPFixtureRun(
            mep_id=mid,
            space_id=room.space_id,
            level_id=room.level_id,
            kind="plumbing_stack",
            x_mm=round(b[0]) + 250,
            y_mm=round(b[1]) + 250,
            z_mm=z_ceil - 200,
            capacity_label="110mm uPVC Stack + 20mm CPVC",
            flow_lps=1.8 if room.room_type in {"bathroom", "wc"} else 0.9,
        )
    elif room.room_type in {"living", "master_bedroom", "bedroom", "cafe", "office", "conference"}:
        cfm = round(max(180.0, room.area_sqm * 18.5))
        mid = f"hvac_{room.space_id}"
        mep_out[mid] = MEPFixtureRun(
            mep_id=mid,
            space_id=room.space_id,
            level_id=room.level_id,
            kind="hvac_cassette",
            x_mm=round(rc.x),
            y_mm=round(rc.y),
            z_mm=z_ceil - 180,
            capacity_label=f"{cfm} CFM Split/VRF",
            cooling_cfm=float(cfm),
        )

    if room.room_type in ("corridor", "foyer"):
        return furn_out, light_out, mep_out

    primary_map: dict[str, list[str]] = {
        "master_bedroom": ["BED_KING", "BED_QUEEN", "BED_DOUBLE_COMPACT"],
        "bedroom": ["BED_QUEEN", "BED_DOUBLE_COMPACT"],
        "living": ["SOFA_L_SET", "SOFA_3_COMPACT"],
        "dining": ["DINING_6", "DINING_4"],
        "kitchen": ["KIT_L_KITCHEN", "KIT_STRAIGHT_2000"],
        "bathroom": ["BATH_WET_POD", "BATH_COMPACT_900", "BATH_SLIM_700"],
        "wc": ["WC_POD", "BATH_SLIM_700"],
        "study": ["STUDY_DESK", "BED_DOUBLE_COMPACT"],
        "pooja": ["POOJA_MANDIR", "POOJA_COMPACT_700"],
        "cafe": ["ESPRESSO_BAR"],
        "office": ["WORKSTATION"],
        "workspace": ["WORKSTATION"],
        "conference": ["CONFERENCE_TABLE"],
        "reception": ["RECEPTION_DESK"],
        "parking": ["CAR_BAY"],
        "balcony": ["CAFE_TABLE"],
    }

    primary_cands = [FURNITURE_BLOCKS[bid] for bid in primary_map.get(room.room_type, []) if bid in FURNITURE_BLOCKS]
    placed_primary_boxes: list[Polygon] = []

    for cand_spec in primary_cands:
        wall_hug = room.room_type not in ("dining", "conference")
        # Avoid placing bed headboards, kitchen counters, and pooja shrines across windows
        respects_windows = room.room_type in ("master_bedroom", "bedroom", "kitchen", "pooja")
        obs_list = (tall_obstacles if respects_windows else low_obstacles) + placed_primary_boxes
        rots = [0.0, 180.0, 90.0, 270.0] if wall_hug else [0.0, 90.0]
        if abs(dominant_axis_deg % 90.0) > 1.0:
            rots = [((dominant_axis_deg + off) % 360.0) for off in rots] + rots

        placed = _find_collision_free_placement(
            room,
            cand_spec,
            inner_poly,
            obs_list,
            rots,
            wall_hug=wall_hug,
            walls_map=walls,
            vertices_map=vertices,
            prefer_open_bay=(room.room_type == "parking"),
        )
        if placed is not None:
            px, py, prot, pbox = placed
            iid = f"f_{room.space_id}"
            furn_out[iid] = FurnitureItem(
                item_id=iid,
                space_id=room.space_id,
                level_id=room.level_id,
                category=cand_spec.category,  # type: ignore[arg-type]
                label=cand_spec.label,
                x_mm=px,
                y_mm=py,
                z_mm=z0,
                width_mm=cand_spec.width_mm,
                depth_mm=cand_spec.depth_mm,
                height_mm=cand_spec.height_mm,
                rotation_deg=prot,
                color_hex=cand_spec.color_hex,
            )
            placed_primary_boxes.append(pbox)
            low_obstacles.append(pbox)
            tall_obstacles.append(pbox)
            break

    # Secondary furnishings (wardrobe, TV console, kitchen island/fridge, cafe seating, coffee table)
    secondary_cands: list[tuple[str, FurnitureBlockSpec]] = []
    if room.room_type in ("master_bedroom", "bedroom"):
        secondary_cands = [
            ("wardrobe", FURNITURE_BLOCKS["WARDROBE_2000"]),
            ("wardrobe", FURNITURE_BLOCKS["WARDROBE_1500"]),
        ]
    elif room.room_type == "living":
        secondary_cands = [
            ("coffee", FURNITURE_BLOCKS["COFFEE_TABLE_MOD"]),
            ("tv_unit", FURNITURE_BLOCKS["TV_WALL_UNIT"]),
        ]
    elif room.room_type == "kitchen":
        secondary_cands = [
            ("fridge", FURNITURE_BLOCKS["REFRIGERATOR_DBL"]),
            ("island", FURNITURE_BLOCKS["KIT_ISLAND"]),
        ]
    elif room.room_type == "cafe":
        secondary_cands = [
            ("cafe_1", FURNITURE_BLOCKS["CAFE_TABLE"]),
            ("cafe_2", FURNITURE_BLOCKS["CAFE_TABLE"]),
        ]
    elif room.room_type in ("office", "workspace"):
        secondary_cands = [
            ("ws_2", FURNITURE_BLOCKS["WORKSTATION"]),
            ("shelf", FURNITURE_BLOCKS["BOOKSHELF_TALL"]),
        ]
    elif room.room_type == "study":
        secondary_cands = [("shelf", FURNITURE_BLOCKS["BOOKSHELF_TALL"])]

    placed_tags: set[str] = set()
    for tag, sec_spec in secondary_cands:
        if tag in placed_tags:
            continue
        sec_obs = [o.buffer(160.0) if i >= len(tall_obstacles) - len(placed_primary_boxes) else o for i, o in enumerate(tall_obstacles)]
        placed_s = _find_collision_free_placement(
            room,
            sec_spec,
            inner_poly,
            sec_obs,
            [0.0, 180.0, 90.0, 270.0],
            wall_hug=(sec_spec.category not in ("coffee_table", "kitchen_island", "cafe_table")),
        )
        if placed_s is not None:
            sx, sy, srot, sbox = placed_s
            iid_s = f"f_{room.space_id}_{tag}"
            furn_out[iid_s] = FurnitureItem(
                item_id=iid_s,
                space_id=room.space_id,
                level_id=room.level_id,
                category=sec_spec.category,  # type: ignore[arg-type]
                label=sec_spec.label,
                x_mm=sx,
                y_mm=sy,
                z_mm=z0,
                width_mm=sec_spec.width_mm,
                depth_mm=sec_spec.depth_mm,
                height_mm=sec_spec.height_mm,
                rotation_deg=srot,
                color_hex=sec_spec.color_hex,
            )
            tall_obstacles.append(sbox)
            low_obstacles.append(sbox)
            placed_tags.add(tag)

    return furn_out, light_out, mep_out


def _fallback_point(poly: Polygon) -> tuple[int, int]:
    pt: Point = poly.representative_point()
    return round(pt.x), round(pt.y)


__all__ = [
    "FIXTURE_BLOCKS",
    "FURNITURE_BLOCKS",
    "OPENING_BLOCKS",
    "WALL_ASSEMBLIES",
    "FixtureBlockSpec",
    "FurnitureBlockSpec",
    "OpeningBlockSpec",
    "Primitive2D",
    "SubBox3D",
    "WallAssemblySpec",
    "get_block_spec_for_item",
    "populate_room_architecture",
]
