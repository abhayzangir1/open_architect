"""Portable .archproj Archive Export/Import with Safe ZIP Extraction & Legacy Migration."""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import uuid
import zipfile
from datetime import UTC, datetime
from typing import Any

import apsw  # type: ignore[import-untyped]
import zstandard as zstd

from aec_core.ir.scene_dag import compute_rev_sha256
from aec_core.ir.schema import (
    ArchitecturalTheme,
    AuditEventRecord,
    CoreAssembly,
    DCELVertex,
    EngineeringPackage,
    ExteriorFacadeSpec,
    IntentGraph,
    LandscapeFeature,
    LevelBand,
    OpeningHost,
    RealizedBIM,
    RoofAssembly,
    RoomInteriorSpec,
    RoomRationale,
    SiteSpec,
    SlabVoid,
    SpaceVolume,
    WallSegment,
    seed_room_interiors_from_bim,
    sync_exterior_spec_from_theme,
)
from aec_core.security.import_quarantine import safe_read_zip_entries
from aec_core.storage.sqlite_actor import (
    MAX_SNAPSHOTS_PER_BRANCH,
    SCHEMA_VERSION,
    SqliteDbActor,
)

ARCHIVE_MAGIC = "AGENTIC_AEC_PROJECT"
LEGACY_ARCHIVE_MAGIC = "AUTOMATE_ARCHITECT_PROJECT"
SUPPORTED_ARCHIVE_MAGICS = (ARCHIVE_MAGIC, LEGACY_ARCHIVE_MAGIC)
MAX_ARCHPROJ_COMPRESSED_BYTES = 50 * 1024 * 1024
MAX_ARCHPROJ_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_ARCHPROJ_ENTRIES = 512


def _parse_major_version(ver: Any) -> int:
    try:
        return int(str(ver or "2.0.0").split(".")[0])
    except (ValueError, TypeError, AttributeError):
        return 2


def migrate_site_dict(raw: dict[str, Any], schema_ver: str = "2.0.0") -> dict[str, Any]:
    if _parse_major_version(schema_ver) > 5:
        raise ValueError(f"Project uses unsupported future schema {schema_ver}; upgrade Agentic AEC Studio")
    data = dict(raw)
    if "code_id" in data and "dcr_pack_id" not in data:
        data["dcr_pack_id"] = data.pop("code_id")
    data.setdefault("dcr_pack_id", "in_bbmp_res")
    data.setdefault("diagonal_vastu_policy", "align_plot")
    data.setdefault("has_stilt_parking", False)
    data.setdefault("floor_to_floor_mm", 3150)
    data.setdefault("floor_heights_mm", {})
    data.setdefault("additional_road_edges", [])
    data.setdefault("include_garden", True)
    data.setdefault("unit_system", "metric")
    data.setdefault("currency", "INR")
    data.setdefault("city_index_key", "bengaluru")
    if data.get("climate_zone") is None:
        data["climate_zone"] = "tropical_moderate"
    return data


def migrate_intent_dict(raw: dict[str, Any], schema_ver: str = "2.0.0") -> dict[str, Any]:
    if _parse_major_version(schema_ver) > 5:
        raise ValueError(f"Intent uses unsupported future schema {schema_ver}; upgrade Agentic AEC Studio")
    data = dict(raw)
    data.setdefault("project_name", "Custom Residence")
    rooms_raw = data.get("rooms")
    if rooms_raw is None and isinstance(data.get("spaces"), dict):
        rooms_raw = data.pop("spaces")
    rooms_out: dict[str, Any] = {}
    if isinstance(rooms_raw, dict):
        for rid, rval in rooms_raw.items():
            if not isinstance(rval, dict):
                continue
            nr = dict(rval)
            if "adjacent_room_ids" in nr and "adjacent_to" not in nr:
                nr["adjacent_to"] = list(nr["adjacent_room_ids"])
            elif "adjacent_to" in nr and "adjacent_room_ids" not in nr:
                nr["adjacent_room_ids"] = list(nr["adjacent_to"])
            rooms_out[str(rid)] = nr
    data["rooms"] = rooms_out
    return data


def _translate_legacy_v4_bim_to_v5(data: dict[str, Any]) -> dict[str, Any]:
    """Translate automate_architect v2-v4 RealizedBIM (floors-keyed) into canonical v5.1 RealizedBIM."""
    levels: dict[str, Any] = {}
    spaces: dict[str, Any] = {}
    vertices: dict[str, dict[str, Any]] = {}
    walls: dict[str, Any] = {}
    openings: dict[str, Any] = {}
    slab_voids: dict[str, Any] = {}

    floors_raw = data.get("floors") or {}
    for fkey, fl in sorted(floors_raw.items()):
        if not isinstance(fl, dict):
            continue
        fidx = int(fl.get("floor_index", int(fkey) if str(fkey).lstrip("-").isdigit() else 0))
        lid = f"L{fidx}"
        z_base = int(fl.get("elevation_mm", fidx * 3150))
        f_height = int(fl.get("floor_height_mm", 3150))
        z_top = z_base + f_height
        levels[lid] = LevelBand(
            level_id=lid,
            floor_index=fidx,
            label=str(fl.get("label") or f"Level {fidx}"),
            z_base_mm=z_base,
            z_top_mm=z_top,
            slab_thickness_mm=int(fl.get("slab_thickness_mm", 150)),
        ).model_dump(mode="json")

        vmap: dict[str, Any] = {}
        for vid, v in (fl.get("vertices") or {}).items():
            if isinstance(v, dict):
                vmap[str(vid)] = DCELVertex(
                    vertex_id=str(v.get("vertex_id", vid)),
                    x_mm=int(v["x_mm"]),
                    y_mm=int(v["y_mm"]),
                ).model_dump(mode="json")
        vertices[lid] = vmap

        for wid, w in (fl.get("walls") or {}).items():
            if not isinstance(w, dict):
                continue
            wtype = str(w.get("wall_type", "partition"))
            walls[str(wid)] = WallSegment(
                wall_id=str(w.get("wall_id", wid)),
                level_id=lid,
                v_start=str(w["v_start"]),
                v_end=str(w["v_end"]),
                z_min_mm=z_base,
                z_max_mm=z_base + int(w.get("height_mm", f_height)),
                left_space_id=w.get("left_room_id"),
                right_space_id=w.get("right_room_id"),
                thickness_mm=int(w.get("thickness_mm", 230)),
                wall_type=wtype,  # type: ignore[arg-type]
                assembly_id=str(w.get("assembly_id", "WALL_INT_115")),
                pinned_by_user=bool(w.get("pinned_by_user", False)),
                split_from_id=w.get("split_from_id"),
            ).model_dump(mode="json")

        for oid, op in (fl.get("openings") or {}).items():
            if not isinstance(op, dict):
                continue
            conns = [c for c in (op.get("connects_rooms") or []) if c]
            openings[str(oid)] = OpeningHost(
                opening_id=str(op.get("opening_id", oid)),
                wall_id=str(op["wall_id"]),
                block_id=str(op.get("block_id", "D_900")),
                opening_type=str(op.get("opening_type", "room_door")),  # type: ignore[arg-type]
                u_pos=float(op.get("u_pos", 0.5)),
                width_mm=int(op.get("width_mm", 900)),
                height_mm=int(op.get("height_mm", 2100)),
                sill_mm=int(op.get("sill_mm", 0)),
                swing_sign=int(op.get("swing_sign", 1)),
                schedule_tag=op.get("schedule_tag"),
                pinned_by_user=bool(op.get("pinned_by_user", False)),
                connects_spaces=conns,
            ).model_dump(mode="json")

        for rid, rm in (fl.get("rooms") or {}).items():
            if not isinstance(rm, dict):
                continue
            spaces[str(rid)] = SpaceVolume(
                space_id=str(rm.get("room_id", rid)),
                label=str(rm.get("label", rid)),
                room_type=str(rm.get("room_type", "living")),
                level_id=lid,
                floor_index=fidx,
                z_min_mm=z_base,
                z_max_mm=z_top,
                polygon_mm=[tuple(p) for p in rm.get("polygon_mm", [])],
                wall_ids=list(rm.get("wall_ids") or []),
                area_sqm=float(rm.get("area_sqm", 0.0)),
                min_inscribed_width_mm=int(min(rm.get("width_mm", 0), rm.get("depth_mm", 0))),
                vastu_zone=str(rm.get("vastu_zone", "CENTER")),
                is_exterior_lit=bool(rm.get("is_exterior_lit", True)),
                is_wet_room=bool(rm.get("is_wet_room", False)),
                pinned_by_user=bool(rm.get("pinned_by_user", False)),
            ).model_dump(mode="json")

        for svid, sv in (fl.get("slab_voids") or {}).items():
            if not isinstance(sv, dict):
                continue
            slab_voids[str(svid)] = SlabVoid(
                void_id=str(sv.get("void_id", svid)),
                level_id=lid,
                polygon_mm=[tuple(p) for p in sv.get("polygon_mm", [])],
                reason=str(sv.get("reason", "stairwell")),  # type: ignore[arg-type]
            ).model_dump(mode="json")

    cores: dict[str, Any] = {}
    for stid, st in (data.get("stairs") or {}).items():
        if not isinstance(st, dict):
            continue
        cores[str(stid)] = CoreAssembly(
            core_id=str(st.get("stair_id", stid)),
            kind="stair",
            stair_kind=str(st.get("stair_type", "dog_legged")),  # type: ignore[arg-type]
            x_mm=int(st["x_mm"]),
            y_mm=int(st["y_mm"]),
            width_mm=int(st["width_mm"]),
            length_mm=int(st["length_mm"]),
            floors=list(st.get("floors") or [0]),
            riser_mm=int(st.get("riser_mm", 175)),
            tread_mm=int(st.get("tread_mm", 275)),
            num_risers=int(st.get("num_risers", 18)),
            clockwise=bool(st.get("clockwise", True)),
        ).model_dump(mode="json")

    th_raw = data.get("theme") if isinstance(data.get("theme"), dict) else {}
    filtered_th = {k: v for k, v in th_raw.items() if k in ArchitecturalTheme.model_fields}
    if filtered_th.get("source") not in ("architect_reasoner", "photo_extract", "prompt_override", "default"):
        filtered_th["source"] = "prompt_override" if th_raw.get("source") else "architect_reasoner"
    theme = ArchitecturalTheme.model_validate(filtered_th)

    ext_raw = data.get("exterior_spec") if isinstance(data.get("exterior_spec"), dict) else None
    if ext_raw is not None:
        ext_spec = ExteriorFacadeSpec.model_validate(ext_raw)
    else:
        ext_spec = sync_exterior_spec_from_theme(theme)

    rationales: dict[str, Any] = {}
    for rkey, rval in (data.get("design_rationales") or {}).items():
        if isinstance(rval, dict):
            rationales[str(rkey)] = RoomRationale(
                space_id=str(rval.get("room_id", rkey)),
                placement_reason=str(rval.get("placement_reason", "")),
                daylight_reason=str(rval.get("daylight_reason", "")),
                ventilation_note=str(rval.get("ventilation_note", "")),
                vastu_or_acoustic_note=str(rval.get("vastu_or_acoustic_note", "")),
            ).model_dump(mode="json")

    roof_assembly = None
    if isinstance(data.get("roof"), dict):
        roof_assembly = RoofAssembly.model_validate(data["roof"]).model_dump(mode="json")

    landscape_features = [
        LandscapeFeature.model_validate(lf).model_dump(mode="json")
        for lf in (data.get("landscape_items") or [])
        if isinstance(lf, dict)
    ]

    engineering_package = None
    if isinstance(data.get("engineering"), dict):
        engineering_package = EngineeringPackage.model_validate(data["engineering"]).model_dump(mode="json")

    room_interiors = {}
    for rk, rv in (data.get("room_interiors") or {}).items():
        if isinstance(rv, dict):
            room_interiors[str(rk)] = RoomInteriorSpec.model_validate(rv).model_dump(mode="json")

    out = {
        "schema_version": SCHEMA_VERSION,
        "revision_id": int(data.get("revision_id", 1)),
        "branch_id": str(data.get("branch_id", "main")),
        "preset_used": str(data.get("preset_used", "vastu_optimal")),
        "archetype": str(data.get("archetype", "stepped_pavilion")),
        "dominant_axis_deg": float(data.get("dominant_axis_deg", 0.0)),
        "buildable_envelope_mm": data.get("buildable_envelope_mm") or [],
        "levels": levels,
        "spaces": spaces,
        "vertices": vertices,
        "walls": walls,
        "openings": openings,
        "slab_voids": slab_voids,
        "columns": data.get("columns") or {},
        "cores": cores,
        "theme": theme.model_dump(mode="json"),
        "exterior_spec": ext_spec.model_dump(mode="json"),
        "room_interiors": room_interiors,
        "roof_assembly": roof_assembly,
        "landscape_features": landscape_features,
        "rationales": rationales,
        "engineering_package": engineering_package,
        "boq_summary": data.get("cost_summary") or {},
        "efficiency_report": data.get("efficiency_report"),
        "agent_traces": data.get("agent_traces") or [],
        "source_origin": "migrated_v4_archproj",
    }
    hydrated = RealizedBIM.model_validate(out)
    if not hydrated.room_interiors and hydrated.spaces:
        hydrated.room_interiors = seed_room_interiors_from_bim(hydrated)
    return hydrated.model_dump(mode="json")


def migrate_bim_dict(raw: dict[str, Any], schema_ver: str = "5.0.0") -> dict[str, Any]:
    if _parse_major_version(schema_ver) > 5:
        raise ValueError(f"BIM uses unsupported future schema {schema_ver}; upgrade Agentic AEC Studio")
    data = dict(raw)
    if "floors" in data and "levels" not in data:
        return _translate_legacy_v4_bim_to_v5(data)

    data["schema_version"] = SCHEMA_VERSION
    data.setdefault("revision_id", 1)
    data.setdefault("preset_used", "vastu_optimal")
    data.setdefault("archetype", "stepped_pavilion")
    data.setdefault("boq_summary", {})
    data.setdefault("efficiency_notes", [])
    data.setdefault("landscape_features", [])
    data.setdefault("room_interiors", {})
    if "exterior_spec" not in data or not isinstance(data.get("exterior_spec"), dict):
        th = ArchitecturalTheme.model_validate(data.get("theme") or {})
        data["exterior_spec"] = sync_exterior_spec_from_theme(th).model_dump(mode="json")
    return data


def migrate_archive_payload(payload: dict[str, Any]) -> dict[str, Any]:
    schema_ver = str(payload.get("schema_version") or "2.0.0")
    if _parse_major_version(schema_ver) > 5:
        raise ValueError(f"Archive schema_version {schema_ver} requires a newer version of Agentic AEC Studio")
    out = dict(payload)
    out["schema_version"] = SCHEMA_VERSION
    if isinstance(out.get("site"), dict):
        out["site"] = migrate_site_dict(out["site"], schema_ver)
    branches = out.get("branches")
    if isinstance(branches, dict):
        migrated_branches: dict[str, Any] = {}
        for bid, br in branches.items():
            if not isinstance(br, dict):
                continue
            nbr = dict(br)
            if isinstance(nbr.get("intent"), dict):
                nbr["intent"] = migrate_intent_dict(nbr["intent"], schema_ver)
            if isinstance(nbr.get("bim"), dict):
                nbr["bim"] = migrate_bim_dict(nbr["bim"], schema_ver)
            migrated_branches[str(bid)] = nbr
        out["branches"] = migrated_branches
    snaps = out.get("snapshots")
    if isinstance(snaps, list):
        migrated_snaps = []
        for sn in snaps:
            if not isinstance(sn, dict):
                continue
            nsn = dict(sn)
            if isinstance(nsn.get("intent"), dict):
                nsn["intent"] = migrate_intent_dict(nsn["intent"], schema_ver)
            if isinstance(nsn.get("bim"), dict):
                nsn["bim"] = migrate_bim_dict(nsn["bim"], schema_ver)
            if isinstance(nsn.get("site"), dict):
                nsn["site"] = migrate_site_dict(nsn["site"], schema_ver)
            migrated_snaps.append(nsn)
        out["snapshots"] = migrated_snaps
    return out


def _canonical_archive_digest(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def export_project_archproj_bytes(
    actor: SqliteDbActor,
    project_id: str,
    *,
    tenant_id: str = "local",
    as_zip: bool = True,
) -> bytes:
    """Export full project (site, branches, RealizedBIM snapshots, chat) as portable .archproj bytes."""
    zdecomp = zstd.ZstdDecompressor()

    def _read_proj(conn: apsw.Connection) -> dict[str, Any]:
        proj = conn.execute(
            "SELECT project_id, name, site_json, active_branch_id, schema_version FROM projects WHERE tenant_id = ? AND project_id = ?",
            (tenant_id, project_id),
        ).fetchone()
        if proj is None:
            raise KeyError(f"Project not found: {project_id}")

        site_dict = json.loads(bytes(proj[2]).decode("utf-8"))
        br_rows = conn.execute(
            """
            SELECT branch_id, head_rev_sha256, protected, label, preset_used, intent_json, revision_id, preview_svg
            FROM branches WHERE tenant_id = ? AND project_id = ? ORDER BY branch_id ASC
            """,
            (tenant_id, project_id),
        ).fetchall()

        branches: dict[str, Any] = {}
        for br in br_rows:
            bid = str(br[0])
            head_sha = str(br[1])
            c_row = conn.execute("SELECT payload_zstd FROM dag_commits WHERE rev_sha256 = ?", (head_sha,)).fetchone()
            if c_row is None:
                continue
            bim_dict = json.loads(zdecomp.decompress(bytes(c_row[0])).decode("utf-8"))
            intent_raw = bytes(br[5] or b"{}").decode("utf-8").strip() or "{}"
            branches[bid] = {
                "branch_id": bid,
                "label": str(br[3] or bid),
                "preset_used": str(br[4] or ""),
                "protected": bool(br[2]),
                "intent": json.loads(intent_raw),
                "bim": bim_dict,
                "revision_id": int(br[6]),
                "preview_svg": str(br[7] or ""),
            }

        snap_rows = conn.execute(
            """
            SELECT branch_id, revision_id, summary, intent_json, bim_zstd, site_json, created_at
            FROM snapshots
            WHERE tenant_id = ? AND project_id = ? AND is_undone = 0
            ORDER BY snapshot_id ASC
            """,
            (tenant_id, project_id),
        ).fetchall()
        by_branch: dict[str, list[Any]] = {}
        for sr in snap_rows:
            by_branch.setdefault(str(sr[0]), []).append(sr)
        snapshots: list[dict[str, Any]] = []
        for b_rows in by_branch.values():
            for sr in b_rows[-MAX_SNAPSHOTS_PER_BRANCH:]:
                s_intent_raw = bytes(sr[3] or b"{}").decode("utf-8").strip() or "{}"
                s_bim_dict = json.loads(zdecomp.decompress(bytes(sr[4])).decode("utf-8"))
                s_site_raw = bytes(sr[5] or b"").decode("utf-8").strip()
                snapshots.append(
                    {
                        "branch_id": str(sr[0]),
                        "revision_id": int(sr[1]),
                        "summary": str(sr[2]),
                        "intent": json.loads(s_intent_raw),
                        "bim": s_bim_dict,
                        "site": json.loads(s_site_raw) if s_site_raw and s_site_raw != "{}" else site_dict,
                        "created_at": str(sr[6]),
                    }
                )

        chat_rows = conn.execute(
            "SELECT role, content, created_at FROM chat_messages WHERE tenant_id = ? AND project_id = ? ORDER BY msg_id ASC",
            (tenant_id, project_id),
        ).fetchall()
        chat = [{"role": str(c[0]), "content": str(c[1]), "created_at": str(c[2])} for c in chat_rows]

        return {
            "name": str(proj[1]),
            "schema_version": SCHEMA_VERSION,
            "active_branch_id": str(proj[3]),
            "site": site_dict,
            "branches": branches,
            "snapshots": snapshots,
            "chat": chat,
        }

    payload = await actor.read(_read_proj)
    envelope = {
        "magic": ARCHIVE_MAGIC,
        "archive_version": 2,
        "sha256": _canonical_archive_digest(payload),
        "payload": payload,
    }
    raw_json = json.dumps(envelope, indent=2, ensure_ascii=False).encode("utf-8")
    if not as_zip:
        return raw_json

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("project.json", raw_json)
        zf.writestr(
            "manifest.json",
            json.dumps(
                {
                    "magic": ARCHIVE_MAGIC,
                    "archive_version": 2,
                    "schema_version": SCHEMA_VERSION,
                    "sha256": envelope["sha256"],
                },
                indent=2,
            ),
        )
    return buf.getvalue()


async def import_project_archproj_bytes(
    actor: SqliteDbActor,
    raw_bytes: bytes,
    *,
    tenant_id: str = "local",
    new_project_id: str | None = None,
) -> str:
    """Import .archproj (ZIP or JSON, including legacy AUTOMATE_ARCHITECT_PROJECT) with safe zip limits."""
    if len(raw_bytes) > MAX_ARCHPROJ_COMPRESSED_BYTES:
        raise ValueError("Archive exceeds 50 MB size limit")

    if raw_bytes[:2] == b"PK":
        entries = safe_read_zip_entries(
            raw_bytes,
            max_compressed_bytes=MAX_ARCHPROJ_COMPRESSED_BYTES,
            max_uncompressed_bytes=MAX_ARCHPROJ_UNCOMPRESSED_BYTES,
            max_entries=MAX_ARCHPROJ_ENTRIES,
        )
        proj_bytes = entries.get("project.json")
        if proj_bytes is None:
            json_names = sorted(n for n in entries if n.endswith(".json") and n != "manifest.json")
            if not json_names:
                raise ValueError("ZIP .archproj archive is missing project.json")
            proj_bytes = entries[json_names[0]]
        raw_text = proj_bytes.decode("utf-8")
    else:
        raw_text = raw_bytes.decode("utf-8")

    try:
        archive = json.loads(raw_text)
    except Exception as exc:
        raise ValueError(f"Invalid .archproj archive JSON: {exc}") from exc

    if not isinstance(archive, dict) or archive.get("magic") not in SUPPORTED_ARCHIVE_MAGICS:
        raise ValueError("Not a valid Agentic AEC Studio (.archproj) project archive")

    arch_ver = int(archive.get("archive_version", 1))
    if arch_ver > 2:
        raise ValueError(f"Unsupported .archproj archive version {arch_ver}")

    payload = archive.get("payload")
    digest = str(archive.get("sha256", ""))
    if not isinstance(payload, dict) or not digest:
        raise ValueError("Archive is missing payload or integrity checksum")

    expected = _canonical_archive_digest(payload)
    if not hmac.compare_digest(digest, expected):
        raise ValueError("Archive integrity checksum mismatch — file may be corrupted or altered")

    migrated = migrate_archive_payload(payload)
    site = SiteSpec.model_validate(migrated["site"])
    site_bytes = site.model_dump_json().encode("utf-8")

    branches = migrated.get("branches")
    if not isinstance(branches, dict) or not branches:
        raise ValueError("Archive contains no design branches")

    zcomp = zstd.ZstdCompressor(level=3)
    validated_branches: list[tuple[str, str, str, bool, bytes, str, bytes, int, str]] = []
    for bid, br in branches.items():
        intent_d = br.get("intent") or {}
        intent = IntentGraph.model_validate(intent_d) if intent_d.get("rooms") or intent_d.get("project_name") else None
        intent_bytes = intent.model_dump_json().encode("utf-8") if intent else b"{}"
        bim = RealizedBIM.model_validate(br["bim"])
        sha = compute_rev_sha256(bim)
        bim = bim.model_copy(update={"rev_sha256": sha, "branch_id": str(bid)})
        bim_zstd = zcomp.compress(bim.model_dump_json().encode("utf-8"))
        validated_branches.append(
            (
                str(bid),
                str(br.get("label", bid)),
                str(br.get("preset_used", bim.preset_used)),
                bool(br.get("protected", False)),
                intent_bytes,
                sha,
                bim_zstd,
                int(br.get("revision_id", bim.revision_id)),
                str(br.get("preview_svg", "")),
            )
        )

    active_bid = str(migrated.get("active_branch_id", validated_branches[0][0]))
    if active_bid not in branches:
        active_bid = validated_branches[0][0]

    snapshots = migrated.get("snapshots") or []
    validated_snaps: list[tuple[str, int, str, str, bytes, bytes, bytes, str]] = []
    for sn in snapshots:
        s_intent_d = sn.get("intent") or {}
        s_intent_bytes = (
            IntentGraph.model_validate(s_intent_d).model_dump_json().encode("utf-8")
            if s_intent_d.get("rooms") or s_intent_d.get("project_name")
            else b"{}"
        )
        s_bim = RealizedBIM.model_validate(sn["bim"])
        s_sha = compute_rev_sha256(s_bim)
        s_bim_zstd = zcomp.compress(s_bim.model_copy(update={"rev_sha256": s_sha}).model_dump_json().encode("utf-8"))
        s_site = SiteSpec.model_validate(sn["site"]) if isinstance(sn.get("site"), dict) else site
        validated_snaps.append(
            (
                str(sn["branch_id"]),
                int(sn.get("revision_id", s_bim.revision_id)),
                s_sha,
                str(sn.get("summary", "Imported snapshot")),
                s_intent_bytes,
                s_bim_zstd,
                s_site.model_dump_json().encode("utf-8"),
                str(sn.get("created_at") or datetime.now(UTC).isoformat()),
            )
        )

    pid = new_project_id or f"proj_{uuid.uuid4().hex[:10]}"
    now = datetime.now(UTC).isoformat()
    proj_name = str(migrated.get("name", "Imported Residence"))
    chat_rows = migrated.get("chat") or []

    def _write_proj(conn: apsw.Connection) -> None:
        with conn:
            conn.execute(
                """
                INSERT INTO projects (
                    tenant_id, project_id, name, site_json, active_branch_id, created_at, updated_at, schema_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (tenant_id, pid, proj_name, site_bytes, active_bid, now, now, SCHEMA_VERSION),
            )
            for bid, lbl, preset, prot, i_bytes, sha, b_zstd, rev_id, svg in validated_branches:
                conn.execute(
                    """
                    INSERT INTO branches (
                        tenant_id, project_id, branch_id, head_rev_sha256, protected,
                        lease_owner, lease_expires_at_utc, label, preset_used, intent_json, revision_id, preview_svg
                    ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?)
                    """,
                    (tenant_id, pid, bid, sha, 1 if prot else 0, lbl, preset, i_bytes, rev_id, svg),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO dag_commits VALUES (?, '', NULL, ?, ?, ?, 1, ?, ?)",
                    (sha, tenant_id, pid, bid, b_zstd, now),
                )
            if validated_snaps:
                for s_bid, s_rev, s_sha, s_sum, s_int, s_zstd, s_site_b, s_ts in validated_snaps:
                    conn.execute(
                        """
                        INSERT INTO snapshots (
                            tenant_id, project_id, branch_id, revision_id, rev_sha256, summary,
                            intent_json, bim_zstd, site_json, is_undone, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                        """,
                        (tenant_id, pid, s_bid, s_rev, s_sha, s_sum, s_int, s_zstd, s_site_b, s_ts),
                    )
            else:
                for bid, _, _, _, i_bytes, sha, b_zstd, rev_id, _ in validated_branches:
                    conn.execute(
                        """
                        INSERT INTO snapshots (
                            tenant_id, project_id, branch_id, revision_id, rev_sha256, summary,
                            intent_json, bim_zstd, site_json, is_undone, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                        """,
                        (tenant_id, pid, bid, rev_id, sha, "Imported project", i_bytes, b_zstd, site_bytes, now),
                    )
            for msg in chat_rows:
                conn.execute(
                    "INSERT INTO chat_messages (tenant_id, project_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                    (tenant_id, pid, str(msg.get("role", "assistant")), str(msg.get("content", "")), str(msg.get("created_at") or now)),
                )
            head_sha = next((b[5] for b in validated_branches if b[0] == active_bid), validated_branches[0][5])
            actor._append_audit_sync(
                conn,
                AuditEventRecord(
                    event_id=str(uuid.uuid4()),
                    tenant_id=tenant_id,
                    project_id=pid,
                    branch_id=active_bid,
                    rev_sha256=head_sha,
                    parent_rev_sha256="",
                    actor_type="human",
                    actor_sub="local-user",
                    tool_name="import_archproj",
                    args_sha256=digest,
                    diff_sha256=head_sha,
                    decision="committed",
                    ts_utc=now,
                ),
            )

    await actor.write(_write_proj)
    return pid
