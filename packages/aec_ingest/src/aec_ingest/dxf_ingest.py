"""Sandboxed DXF Plot & Multi-Floor Architectural Plan Importer (mm/cm/m/ft/in inference)."""
from __future__ import annotations

import io
import math
import re
from typing import Any, Literal

import ezdxf
from aec_core.ir.arrangement_dcel import compile_arrangement_level
from aec_core.ir.schema import (
    DCELVertex,
    IntentGraph,
    LevelBand,
    OpeningHost,
    RealizedBIM,
    RoomIntent,
    SiteSpec,
    SpaceVolume,
    WallSegment,
)
from aec_core.ir.semantic_registry import SemanticSlugRegistry
from aec_core.security.import_quarantine import quarantine_dxf, sanitize_untrusted_label
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

MAX_DXF_IMPORT_BYTES = 50 * 1024 * 1024  # 50 MB CAD cap
MAX_IMPORT_ENTITIES = 50_000
MAX_IMPORT_LINES = 600_000
MAX_IMPORT_INSERTS = 4000

_DXF_UNIT_MULTIPLIER: dict[str, float] = {
    "in": 25.4,
    "ft": 304.8,
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
}


def _prevalidate_dxf_stream(text: str) -> None:
    if text.startswith("AutoCAD Binary DXF") or "\x00" in text[:256]:
        raise ValueError("Binary DXF files are not supported; please export ASCII DXF")
    lines = text.splitlines()
    if len(lines) > MAX_IMPORT_LINES:
        raise ValueError(f"DXF exceeds streaming line limit ({MAX_IMPORT_LINES})")
    in_entities = False
    entity_count = 0
    insert_count = 0
    for idx in range(0, len(lines) - 1, 2):
        code = lines[idx].strip()
        val = lines[idx + 1].strip()
        if code == "2" and val == "ENTITIES":
            in_entities = True
            continue
        if code == "0":
            if val == "ENDSEC":
                in_entities = False
            elif in_entities and val not in ("SEQEND", "VERTEX"):
                entity_count += 1
                if entity_count > MAX_IMPORT_ENTITIES:
                    raise ValueError(f"DXF exceeds streaming entity limit ({MAX_IMPORT_ENTITIES})")
                if val == "INSERT":
                    insert_count += 1
                    if insert_count > MAX_IMPORT_INSERTS:
                        raise ValueError("DXF exceeds INSERT block reference safety limit")


def _load_dxf_document(raw_bytes: bytes) -> tuple[Any, list[str]]:
    if len(raw_bytes) > MAX_DXF_IMPORT_BYTES:
        raise ValueError(f"DXF exceeds {MAX_DXF_IMPORT_BYTES // (1024 * 1024)} MB safety limit")
    # Run security quarantine first (on smaller files within quarantine cap, or stream-check)
    warnings: list[str] = []
    if len(raw_bytes) <= 15 * 1024 * 1024:
        q = quarantine_dxf(raw_bytes, max_entities=MAX_IMPORT_ENTITIES)
        warnings.extend(q.stripped_threats)
    text = raw_bytes.decode("utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
    _prevalidate_dxf_stream(text)
    try:
        return ezdxf.read(io.StringIO(text)), warnings
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted DXF file: {exc}") from exc


def _infer_scale_to_mm(doc: Any, msp: Any, unit_override: str | None = None) -> tuple[float, int]:
    insunits = int(doc.header.get("$INSUNITS", 0) or 0)
    if unit_override and unit_override in _DXF_UNIT_MULTIPLIER:
        return _DXF_UNIT_MULTIPLIER[unit_override], insunits
    explicit = {1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0}
    if insunits in explicit:
        return explicit[insunits], insunits

    # Heuristic unit inference when $INSUNITS == 0
    xs: list[float] = []
    ys: list[float] = []
    for ent in msp:
        et = ent.dxftype()
        if et == "LINE":
            xs.extend([float(ent.dxf.start.x), float(ent.dxf.end.x)])
            ys.extend([float(ent.dxf.start.y), float(ent.dxf.end.y)])
        elif et == "LWPOLYLINE":
            for px, py in ent.get_points("xy"):
                xs.append(float(px))
                ys.append(float(py))
        if len(xs) > 400:
            break
    if xs and ys:
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        if span >= 2000.0:
            return 1.0, insunits      # mm
        if span >= 200.0:
            return 10.0, insunits     # cm
        if span >= 35.0:
            return 304.8, insunits    # feet
        return 1000.0, insunits       # meters
    return 1000.0, insunits


def parse_plot_dxf_with_meta(
    raw_bytes: bytes,
    unit_override: Literal["mm", "cm", "m", "ft", "in"] | None = None,
) -> tuple[list[tuple[int, int]], int]:
    """Sandboxed DXF plot importer returning (ccw_polygon_mm, detected_insunits)."""
    doc, _ = _load_dxf_document(raw_bytes)
    msp = doc.modelspace()
    scale_to_mm, insunits = _infer_scale_to_mm(doc, msp, unit_override)

    best_poly: list[tuple[int, int]] = []
    best_signed_area = 0.0
    best_abs_area = 0.0
    line_segments: list[tuple[tuple[float, float], tuple[float, float]]] = []

    for entity in msp:
        etype = entity.dxftype()
        if etype in ("LWPOLYLINE", "POLYLINE"):
            pts_raw = (
                list(entity.get_points("xy"))
                if etype == "LWPOLYLINE"
                else [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
            )
            if len(pts_raw) < 3:
                continue
            is_closed = bool(getattr(entity, "closed", getattr(entity, "is_closed", False)))
            endpoint_gap = math.hypot(pts_raw[0][0] - pts_raw[-1][0], pts_raw[0][1] - pts_raw[-1][1])
            if not is_closed and endpoint_gap > 1e-3:
                continue
            if len(pts_raw) >= 4 and endpoint_gap <= 1e-6:
                pts_raw = pts_raw[:-1]
            if len(pts_raw) < 3:
                continue
            pts_mm = [(round(x * scale_to_mm), round(y * scale_to_mm)) for x, y in pts_raw]
            signed_area = 0.5 * sum(
                pts_mm[i][0] * pts_mm[(i + 1) % len(pts_mm)][1]
                - pts_mm[(i + 1) % len(pts_mm)][0] * pts_mm[i][1]
                for i in range(len(pts_mm))
            )
            area = abs(signed_area)
            if area > best_abs_area:
                best_abs_area = area
                best_signed_area = signed_area
                best_poly = pts_mm
        elif etype == "LINE":
            s = entity.dxf.start
            e = entity.dxf.end
            line_segments.append(((float(s.x), float(s.y)), (float(e.x), float(e.y))))

    if len(best_poly) < 3 and 3 <= len(line_segments) <= 64:
        unused = list(line_segments)
        loop: list[tuple[float, float]] = [unused[0][0], unused[0][1]]
        unused.pop(0)
        while unused:
            last = loop[-1]
            found_idx = -1
            rev = False
            for idx_s, (a, b) in enumerate(unused):
                if math.hypot(a[0] - last[0], a[1] - last[1]) <= 1e-2:
                    found_idx = idx_s
                    break
                if math.hypot(b[0] - last[0], b[1] - last[1]) <= 1e-2:
                    found_idx = idx_s
                    rev = True
                    break
            if found_idx < 0:
                break
            a, b = unused.pop(found_idx)
            loop.append(a if rev else b)
        if len(loop) >= 4 and math.hypot(loop[0][0] - loop[-1][0], loop[0][1] - loop[-1][1]) <= 1e-2:
            loop = loop[:-1]
            pts_mm = [(round(x * scale_to_mm), round(y * scale_to_mm)) for x, y in loop]
            signed_area = 0.5 * sum(
                pts_mm[i][0] * pts_mm[(i + 1) % len(pts_mm)][1]
                - pts_mm[(i + 1) % len(pts_mm)][0] * pts_mm[i][1]
                for i in range(len(pts_mm))
            )
            if abs(signed_area) >= 1_000_000:
                best_poly = pts_mm
                best_signed_area = signed_area

    if len(best_poly) < 3:
        raise ValueError("No closed LWPOLYLINE/POLYLINE plot boundary found in DXF modelspace")

    if best_signed_area < 0:
        best_poly = list(reversed(best_poly))

    min_x = min(p[0] for p in best_poly)
    min_y = min(p[1] for p in best_poly)
    return [(x - min_x, y - min_y) for x, y in best_poly], insunits


def parse_plot_polygon_from_dxf_bytes(
    raw_bytes: bytes,
    unit_override: Literal["mm", "cm", "m", "ft", "in"] | None = None,
) -> list[tuple[int, int]]:
    poly, _ = parse_plot_dxf_with_meta(raw_bytes, unit_override=unit_override)
    return poly


def _classify_dxf_room_label(label: str, layer: str, has_living: bool) -> str:
    txt = f"{label} {layer}".lower()
    if any(k in txt for k in ("ots", "sky court", "courtyard", "shaft")):
        return "ots"
    if any(k in txt for k in ("stair", "steps")):
        return "staircase"
    if any(k in txt for k in ("lift", "elev")):
        return "elevator"
    if any(k in txt for k in ("park", "garage", "stilt", "car")):
        return "parking"
    if any(k in txt for k in ("master", "m.bed", "mbr")):
        return "master_bedroom"
    if any(k in txt for k in ("bath", "toilet", "wc", "washroom")):
        return "bathroom"
    if any(k in txt for k in ("kitchen", "pantry")):
        return "kitchen"
    if "dining" in txt:
        return "dining"
    if any(k in txt for k in ("living", "lounge", "drawing", "family")):
        return "living"
    if any(k in txt for k in ("pooja", "mandir", "prayer")):
        return "pooja"
    if any(k in txt for k in ("study", "office", "den", "library")):
        return "study"
    if any(k in txt for k in ("utility", "laundry", "store")):
        return "utility"
    if any(k in txt for k in ("balcony", "sitout", "deck", "veranda")):
        return "balcony"
    if any(k in txt for k in ("corridor", "passage", "hallway")):
        return "corridor"
    if any(k in txt for k in ("foyer", "lobby", "porch", "entry")):
        return "foyer"
    if "bed" in txt or "room" in txt:
        return "bedroom"
    return "living" if not has_living else "bedroom"


def _extract_dxf_plan_entities(
    raw_bytes: bytes,
    unit_override: Literal["mm", "cm", "m", "ft", "in"] | None = None,
) -> tuple[list[tuple[int, int]], int, dict[int, list[dict[str, Any]]], list[dict[str, Any]], list[str]]:
    doc, warnings = _load_dxf_document(raw_bytes)
    msp = doc.modelspace()
    scale_to_mm, insunits = _infer_scale_to_mm(doc, msp, unit_override)

    closed_polys: list[tuple[Polygon, str, list[tuple[int, int]]]] = []
    texts: list[tuple[float, float, str, str]] = []
    inserts: list[dict[str, Any]] = []

    for entity in msp:
        et = entity.dxftype()
        layer = str(getattr(entity.dxf, "layer", "0") or "0")
        if et in ("LWPOLYLINE", "POLYLINE"):
            pts_raw = (
                list(entity.get_points("xy"))
                if et == "LWPOLYLINE"
                else [(v.dxf.location.x, v.dxf.location.y) for v in entity.vertices]
            )
            if len(pts_raw) < 3:
                continue
            is_closed = bool(getattr(entity, "closed", getattr(entity, "is_closed", False)))
            gap = math.hypot(pts_raw[0][0] - pts_raw[-1][0], pts_raw[0][1] - pts_raw[-1][1])
            if not is_closed and gap > 1e-3:
                continue
            if len(pts_raw) >= 4 and gap <= 1e-6:
                pts_raw = pts_raw[:-1]
            pts_mm = [(round(x * scale_to_mm), round(y * scale_to_mm)) for x, y in pts_raw]
            poly = Polygon(pts_mm).buffer(0)
            if poly.geom_type == "Polygon" and poly.area >= 1_200_000:
                closed_polys.append((orient(poly, sign=1.0), layer, pts_mm))
        elif et in ("TEXT", "MTEXT"):
            raw_txt = entity.dxf.text if et == "TEXT" else entity.text
            cleaned = re.sub(r"\{\\[^;]*;|\\[A-Za-z][^;]*;|[{}]", "", str(raw_txt or "")).strip()
            cleaned = sanitize_untrusted_label(cleaned.replace("\\P", " "))
            if not cleaned:
                continue
            ins = getattr(entity.dxf, "insert", None)
            if ins is not None:
                texts.append((float(ins.x) * scale_to_mm, float(ins.y) * scale_to_mm, cleaned, layer))
        elif et == "INSERT":
            bname = sanitize_untrusted_label(str(getattr(entity.dxf, "name", "")))
            ins = getattr(entity.dxf, "insert", None)
            if ins is not None and any(k in (bname + " " + layer).lower() for k in ("door", "win", "glaz", "opening")):
                inserts.append({
                    "name": bname,
                    "layer": layer,
                    "x_mm": float(ins.x) * scale_to_mm,
                    "y_mm": float(ins.y) * scale_to_mm,
                    "is_door": "door" in (bname + " " + layer).lower(),
                })

    if len(closed_polys) < 2:
        raise ValueError("CAD plan DXF must contain a closed plot boundary plus at least 2 closed room polylines.")

    plot_cands = [p for p in closed_polys if any(k in p[1].upper() for k in ("PLOT", "BOUNDARY", "A-SITE"))]
    outer_poly, _, outer_pts = max(plot_cands or closed_polys, key=lambda item: item[0].area)

    pmin_x, pmin_y, pmax_x, _pmax_y = outer_poly.bounds
    base_plot_mm = [(round(x - pmin_x), round(y - pmin_y)) for x, y in outer_pts]

    floors_specs: dict[int, list[dict[str, Any]]] = {}
    has_living = False

    for idx_r, (poly, layer, _) in enumerate(closed_polys):
        if poly.equals(outer_poly) or poly.area >= outer_poly.area * 0.92:
            continue
        if any(k in layer.upper() for k in ("PLOT", "BOUNDARY", "A-SITE", "FOOTING", "COL", "WALL", "SETBACK")):
            continue

        cx, cy = poly.centroid.x, poly.centroid.y
        f_idx = 0
        offset_x = pmin_x
        m_fl = re.search(r"F(?:L|LOOR)?[_-]?(\d+)", layer.upper())
        if m_fl:
            f_idx = max(0, min(4, int(m_fl.group(1))))
        if cx > pmax_x + 1500.0 and len(plot_cands) >= 2:
            for cand_i, (cp, _, _) in enumerate(sorted(plot_cands, key=lambda x: x[0].bounds[0])):
                if cp.contains(Point(cx, cy)):
                    f_idx = max(0, min(4, cand_i))
                    offset_x = cp.bounds[0]
                    break

        lbl = ""
        for tx, ty, txt, _ in texts:
            if poly.contains(Point(tx, ty)):
                lbl = txt
                break
        if not lbl:
            best_d = float("inf")
            for tx, ty, txt, _ in texts:
                d = poly.distance(Point(tx, ty))
                if d < 350.0 and d < best_d:
                    best_d = d
                    lbl = txt
        if not lbl:
            lbl = re.sub(r"^(?:A-|RM-|ROOM[_-]?)", "", layer).strip() or f"Room {idx_r + 1}"
            warnings.append(f"Room on layer '{layer}' lacked enclosed text label; auto-tagged as '{lbl}'.")

        rtype = _classify_dxf_room_label(lbl, layer, has_living)
        if rtype == "living":
            has_living = True

        norm_coords = [
            (round(px - offset_x), round(py - pmin_y))
            for px, py in list(poly.exterior.coords)[:-1]
        ]
        if Polygon(norm_coords).intersection(Polygon(base_plot_mm)).area < Polygon(norm_coords).area * 0.4:
            continue

        floors_specs.setdefault(f_idx, []).append(
            {
                "room_id": f"dxf_f{f_idx}_{idx_r}",
                "space_id": f"dxf_f{f_idx}_{idx_r}",
                "label": lbl[:36],
                "room_type": rtype,
                "polygon_mm": norm_coords,
                "requires_exterior_light": rtype not in (
                    "bathroom", "wc", "corridor", "foyer", "pooja", "staircase", "parking", "ots"
                ),
            }
        )

    total_rooms = sum(len(v) for v in floors_specs.values())
    if total_rooms < 2:
        raise ValueError("Found plot boundary, but fewer than 2 closed interior room polylines inside DXF.")
    return base_plot_mm, insunits, floors_specs, inserts, warnings


def inspect_dxf_plan_preview(
    raw_bytes: bytes,
    unit_override: Literal["mm", "cm", "m", "ft", "in"] | None = None,
) -> dict[str, Any]:
    plot_mm, insunits, floors_specs, inserts, warnings = _extract_dxf_plan_entities(raw_bytes, unit_override)
    rooms_out = []
    for f_idx, rlist in sorted(floors_specs.items()):
        for r in rlist:
            rooms_out.append(
                {
                    "room_id": r["room_id"],
                    "label": r["label"],
                    "room_type": r["room_type"],
                    "floor_index": f_idx,
                    "area_sqm": round(Polygon(r["polygon_mm"]).area / 1_000_000.0, 2),
                }
            )
    return {
        "plot_polygon_mm": plot_mm,
        "detected_insunits": insunits,
        "floors_detected": max(floors_specs.keys(), default=0) + 1,
        "rooms": rooms_out,
        "opening_inserts": len(inserts),
        "warnings": warnings,
    }


def parse_plan_dxf_bundle(
    raw_bytes: bytes,
    *,
    project_name: str = "Imported CAD Plan",
    unit_override: Literal["mm", "cm", "m", "ft", "in"] | None = None,
    dcr_pack_id: str = "in_bbmp_res",
    vastu_mode: Literal["off", "advisory", "strict"] = "advisory",
    city_index_key: str = "bengaluru",
    soil_type: Literal["normal", "black_cotton", "rocky", "clay_soft", "unknown"] = "normal",
    finish_tier: Literal["economy", "standard", "luxury"] = "standard",
    currency: Literal["INR", "USD", "EUR", "GBP"] = "INR",
    unit_system: Literal["metric", "imperial"] = "metric",
    north_angle_deg: float = 0.0,
    road_width_m: float = 9.0,
) -> tuple[SiteSpec, IntentGraph, RealizedBIM, list[str]]:
    from aec_core.ir.architectural_enricher import populate_interiors_and_shell

    plot_mm, _, floors_specs, _inserts, warnings = _extract_dxf_plan_entities(raw_bytes, unit_override)
    num_floors = max(1, min(5, max(floors_specs.keys(), default=0) + 1))
    site = SiteSpec(
        plot_polygon_mm=plot_mm,
        dcr_pack_id=dcr_pack_id,
        num_floors=num_floors,
        vastu_mode=vastu_mode,
        city_index_key=city_index_key,
        soil_type=soil_type,
        finish_tier=finish_tier,
        currency=currency,
        unit_system=unit_system,
        north_angle_deg=north_angle_deg,
        road_width_m=road_width_m,
    )

    reg = SemanticSlugRegistry()
    levels: dict[str, LevelBand] = {}
    all_spaces: dict[str, SpaceVolume] = {}
    all_verts: dict[str, dict[str, DCELVertex]] = {}
    all_walls: dict[str, WallSegment] = {}
    all_ops: dict[str, OpeningHost] = {}
    rooms_intent: dict[str, RoomIntent] = {}

    for f_idx, rlist in sorted(floors_specs.items()):
        lid = f"L{f_idx}"
        z0 = f_idx * site.floor_to_floor_mm
        lv = LevelBand(level_id=lid, label="Ground Floor" if f_idx == 0 else f"Level {f_idx}", floor_index=f_idx, z_base_mm=z0, z_top_mm=z0 + site.floor_to_floor_mm)
        levels[lid] = lv

        sp_l, v_l, w_l, op_l = compile_arrangement_level(level=lv, space_specs=rlist, door_pairs=[], registry=reg)
        all_spaces.update(sp_l)
        all_verts[lid] = v_l
        all_walls.update(w_l)
        all_ops.update(op_l)

        for r in rlist:
            poly = Polygon(r["polygon_mm"])
            minx, miny, maxx, maxy = poly.bounds
            rooms_intent[r["room_id"]] = RoomIntent(
                room_id=r["room_id"],
                label=r["label"],
                room_type=r["room_type"],
                floor_index=f_idx,
                target_area_sqm=max(1.5, round(poly.area / 1_000_000.0, 2)),
                min_width_m=round(min(maxx - minx, maxy - miny) / 1000.0, 2),
                preferred_rect_u=(
                    round(minx / 100.0),
                    round(miny / 100.0),
                    max(10, round((maxx - minx) / 100.0)),
                    max(10, round((maxy - miny) / 100.0)),
                ),
                exact_pin_rect=True,
                pinned=True,
                requires_exterior_light=bool(r.get("requires_exterior_light", True)),
            )

    intent = IntentGraph(project_name=project_name, rooms=rooms_intent)
    bim = RealizedBIM(
        archetype="custom_imported",
        levels=levels,
        spaces=all_spaces,
        vertices=all_verts,
        walls=all_walls,
        openings=all_ops,
        semantic_to_uuid=reg.export_map(),
        source_origin="dxf_2d",
    )
    bim = populate_interiors_and_shell(bim, site)
    return site, intent, bim, warnings


def ingest_generic_dxf_to_bim(
    filename: str,
    raw_bytes: bytes,
    unit_override: Literal["mm", "cm", "m", "ft", "in"] | None = None,
) -> tuple[RealizedBIM, SiteSpec, list[str]]:
    """Universal DXF ingestor: tries structured plan bundle first, then wall/pier linework + polygonize."""
    from aec_core.ir.architectural_enricher import populate_interiors_and_shell

    try:
        site, _intent, bim, warnings = parse_plan_dxf_bundle(
            raw_bytes, project_name=filename, unit_override=unit_override
        )
        return bim, site, warnings
    except ValueError:
        pass

    doc, warnings = _load_dxf_document(raw_bytes)
    msp = doc.modelspace()
    scale_to_mm, _ins = _infer_scale_to_mm(doc, msp, unit_override)

    lv = LevelBand(level_id="L0", label="Imported CAD L0", floor_index=0, z_base_mm=0, z_top_mm=3150)
    verts: dict[str, DCELVertex] = {}
    walls: dict[str, WallSegment] = {}
    line_geoms: list[LineString] = []
    labels: list[tuple[float, float, str]] = []
    xs: list[int] = []
    ys: list[int] = []

    def _get_v(x: float, y: float) -> str:
        ix, iy = round(x * scale_to_mm), round(y * scale_to_mm)
        xs.append(ix)
        ys.append(iy)
        vid = f"v_{ix}_{iy}"
        if vid not in verts:
            verts[vid] = DCELVertex(vertex_id=vid, x_mm=ix, y_mm=iy)
        return vid

    skip_layers = {"A-FURN", "A-FURN-MOVE", "A-ROOF-OTLN", "A-ANNO-DIMS", "A-DIMS", "S-GRID", "S-COLS", "S-COLS-GRID", "A-AREA-IDEN", "A-SITE", "A-SETBACK", "DEFPOINTS"}
    all_lines = list(msp.query("LINE"))
    all_polys = list(msp.query("LWPOLYLINE"))
    wall_lines = [e for e in all_lines if str(getattr(e.dxf, "layer", "")).upper() not in skip_layers]
    wall_polys = [e for e in all_polys if str(getattr(e.dxf, "layer", "")).upper() not in skip_layers]
    if not wall_lines and not wall_polys:
        wall_lines, wall_polys = all_lines, all_polys

    for ent in wall_lines:
        p0, p1 = ent.dxf.start, ent.dxf.end
        va, vb = _get_v(p0.x, p0.y), _get_v(p1.x, p1.y)
        if va != vb:
            wid = f"dxf_w_{len(walls) + 1}"
            length = round(math.hypot(verts[vb].x_mm - verts[va].x_mm, verts[vb].y_mm - verts[va].y_mm))
            walls[wid] = WallSegment(wall_id=wid, semantic_slug=wid, level_id="L0", v_start=va, v_end=vb, length_mm=length)
            line_geoms.append(LineString([(verts[va].x_mm, verts[va].y_mm), (verts[vb].x_mm, verts[vb].y_mm)]))

    for ent in wall_polys:
        pts = list(ent.get_points("xy"))
        if not pts:
            continue
        # If closed thin wall pier rectangle (exported double-line wall), extract its centerline
        layer_u = str(getattr(ent.dxf, "layer", "")).upper()
        if ent.closed and len(pts) == 4 and "WALL" in layer_u:
            p_mm = [(px * scale_to_mm, py * scale_to_mm) for px, py in pts]
            e0 = math.hypot(p_mm[1][0] - p_mm[0][0], p_mm[1][1] - p_mm[0][1])
            e1 = math.hypot(p_mm[2][0] - p_mm[1][0], p_mm[2][1] - p_mm[1][1])
            if min(e0, e1) <= 350.0 and max(e0, e1) >= 200.0:
                if e0 >= e1:
                    c0 = ((p_mm[0][0] + p_mm[3][0]) * 0.5 / scale_to_mm, (p_mm[0][1] + p_mm[3][1]) * 0.5 / scale_to_mm)
                    c1 = ((p_mm[1][0] + p_mm[2][0]) * 0.5 / scale_to_mm, (p_mm[1][1] + p_mm[2][1]) * 0.5 / scale_to_mm)
                else:
                    c0 = ((p_mm[0][0] + p_mm[1][0]) * 0.5 / scale_to_mm, (p_mm[0][1] + p_mm[1][1]) * 0.5 / scale_to_mm)
                    c1 = ((p_mm[2][0] + p_mm[3][0]) * 0.5 / scale_to_mm, (p_mm[2][1] + p_mm[3][1]) * 0.5 / scale_to_mm)
                va, vb = _get_v(c0[0], c0[1]), _get_v(c1[0], c1[1])
                if va != vb:
                    wid = f"dxf_w_{len(walls) + 1}"
                    length = round(math.hypot(verts[vb].x_mm - verts[va].x_mm, verts[vb].y_mm - verts[va].y_mm))
                    walls[wid] = WallSegment(wall_id=wid, semantic_slug=wid, level_id="L0", v_start=va, v_end=vb, length_mm=length)
                    line_geoms.append(LineString([(verts[va].x_mm, verts[va].y_mm), (verts[vb].x_mm, verts[vb].y_mm)]))
                continue

        for i in range(len(pts) - (0 if ent.closed else 1)):
            p0, p1 = pts[i], pts[(i + 1) % len(pts)]
            va, vb = _get_v(p0[0], p0[1]), _get_v(p1[0], p1[1])
            if va != vb:
                wid = f"dxf_w_{len(walls) + 1}"
                length = round(math.hypot(verts[vb].x_mm - verts[va].x_mm, verts[vb].y_mm - verts[va].y_mm))
                walls[wid] = WallSegment(wall_id=wid, semantic_slug=wid, level_id="L0", v_start=va, v_end=vb, length_mm=length)
                line_geoms.append(LineString([(verts[va].x_mm, verts[va].y_mm), (verts[vb].x_mm, verts[vb].y_mm)]))

    for txt in msp.query("TEXT"):
        ins = getattr(txt.dxf, "insert", None)
        if ins is not None:
            labels.append((float(ins.x) * scale_to_mm, float(ins.y) * scale_to_mm, sanitize_untrusted_label(str(txt.dxf.text))))
    for mtxt in msp.query("MTEXT"):
        ins = getattr(mtxt.dxf, "insert", None)
        if ins is not None:
            labels.append((float(ins.x) * scale_to_mm, float(ins.y) * scale_to_mm, sanitize_untrusted_label(str(mtxt.text))))

    spaces: dict[str, SpaceVolume] = {}
    cycles = list(polygonize(unary_union(line_geoms))) if line_geoms else []
    for idx, poly in enumerate([p for p in cycles if p.area >= 1_500_000.0]):
        area_sqm = round(poly.area / 1_000_000.0, 2)
        lbl = f"CAD Room {idx + 1}"
        for lx, ly, ltxt in labels:
            if poly.contains(Point(lx, ly)) and ltxt:
                lbl = ltxt.split("(")[0].strip() or lbl
                break
        sid = f"dxf_sp_{idx + 1}"
        coords = [(round(px), round(py)) for px, py in list(poly.exterior.coords)[:-1]]
        spaces[sid] = SpaceVolume(
            space_id=sid,
            semantic_slug=sid,
            label=lbl,
            room_type=_classify_dxf_room_label(lbl, "", False),
            level_id="L0",
            polygon_mm=coords,
            area_sqm=area_sqm,
        )

    min_x, max_x = (min(xs), max(xs)) if xs else (0, 10000)
    min_y, max_y = (min(ys), max(ys)) if ys else (0, 8000)
    if not spaces:
        area = round(max(1.0, (max_x - min_x) * (max_y - min_y) / 1_000_000.0), 2)
        spaces["dxf_envelope"] = SpaceVolume(
            space_id="dxf_envelope",
            semantic_slug="dxf_envelope",
            label="Imported CAD Envelope",
            room_type="living",
            level_id="L0",
            polygon_mm=[(min_x, min_y), (max_x, min_y), (max_x, max_y), (min_x, max_y)],
            area_sqm=area,
        )
    site = SiteSpec(
        plot_polygon_mm=[(min_x - 1000, min_y - 1000), (max_x + 1000, min_y - 1000), (max_x + 1000, max_y + 1000), (min_x - 1000, max_y + 1000)]
    )
    bim = RealizedBIM(levels={"L0": lv}, vertices={"L0": verts}, walls=walls, spaces=spaces, source_origin="dxf_2d")
    return populate_interiors_and_shell(bim, site), site, warnings


__all__ = [
    "ingest_generic_dxf_to_bim",
    "inspect_dxf_plan_preview",
    "parse_plan_dxf_bundle",
    "parse_plot_dxf_with_meta",
    "parse_plot_polygon_from_dxf_bytes",
]
