"""Clean-Room Apache-2.0 BCF 2.1 / 3.0 (.bcfzip) Reader & Writer (Zero GPL bcf-client)."""
from __future__ import annotations

import io
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from xml.etree import ElementTree as ET

import defusedxml.ElementTree as DefusedET
from lxml import etree as lxml_et  # type: ignore[import-untyped]

from aec_core.security.import_quarantine import safe_read_zip_entries

MAX_BCF_ZIP_BYTES = 25 * 1024 * 1024
MAX_BCF_ENTRIES = 512


@dataclass
class BcfTopic:
    guid: str = field(default_factory=lambda: str(uuid.uuid4()))
    title: str = ""
    description: str = ""
    topic_type: str = "Clash"
    topic_status: str = "Open"
    priority: str = "Normal"
    assigned_to: str = ""
    creation_author: str = "agentic-aec-studio"
    camera_pos_m: tuple[float, float, float] = (10.0, -10.0, 8.0)
    camera_dir: tuple[float, float, float] = (-0.577, 0.577, -0.577)
    camera_up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    ifc_guids: list[str] = field(default_factory=list)
    snapshot_png: bytes = b""


def write_bcfzip(topics: list[BcfTopic], *, version: str = "2.1") -> bytes:
    """Serialize BcfTopic list into a compliant .bcfzip archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        ver_el = lxml_et.Element("Version", VersionId=version)
        zf.writestr(
            "bcf.version",
            lxml_et.tostring(ver_el, xml_declaration=True, encoding="UTF-8", pretty_print=True),
        )
        now_iso = datetime.now(UTC).isoformat()
        for t in topics:
            markup = lxml_et.Element("Markup")
            topic_el = lxml_et.SubElement(
                markup, "Topic", Guid=t.guid, TopicType=t.topic_type, TopicStatus=t.topic_status
            )
            lxml_et.SubElement(topic_el, "Title").text = t.title
            lxml_et.SubElement(topic_el, "Priority").text = t.priority
            lxml_et.SubElement(topic_el, "CreationDate").text = now_iso
            lxml_et.SubElement(topic_el, "CreationAuthor").text = t.creation_author
            if t.assigned_to:
                lxml_et.SubElement(topic_el, "AssignedTo").text = t.assigned_to
            lxml_et.SubElement(topic_el, "Description").text = t.description

            vp_guid = str(uuid.uuid4())
            vps_el = lxml_et.SubElement(markup, "Viewpoints", Guid=vp_guid)
            lxml_et.SubElement(vps_el, "Viewpoint").text = "viewpoint.bcfv"
            if t.snapshot_png:
                lxml_et.SubElement(vps_el, "Snapshot").text = "snapshot.png"
                zf.writestr(f"{t.guid}/snapshot.png", t.snapshot_png)

            zf.writestr(
                f"{t.guid}/markup.bcf",
                lxml_et.tostring(markup, xml_declaration=True, encoding="UTF-8", pretty_print=True),
            )

            vis = lxml_et.Element("VisualizationInfo", Guid=vp_guid)
            if t.ifc_guids:
                comps = lxml_et.SubElement(vis, "Components")
                sel = lxml_et.SubElement(comps, "Selection")
                for g in t.ifc_guids:
                    lxml_et.SubElement(sel, "Component", IfcGuid=g)
            cam = lxml_et.SubElement(vis, "PerspectiveCamera")
            for tag, vec in (
                ("CameraViewPoint", t.camera_pos_m),
                ("CameraDirection", t.camera_dir),
                ("CameraUpVector", t.camera_up),
            ):
                cel = lxml_et.SubElement(cam, tag)
                lxml_et.SubElement(cel, "X").text = str(vec[0])
                lxml_et.SubElement(cel, "Y").text = str(vec[1])
                lxml_et.SubElement(cel, "Z").text = str(vec[2])
            lxml_et.SubElement(cam, "FieldOfView").text = "60.0"

            zf.writestr(
                f"{t.guid}/viewpoint.bcfv",
                lxml_et.tostring(vis, xml_declaration=True, encoding="UTF-8", pretty_print=True),
            )
    return buf.getvalue()


def read_bcfzip(raw_bytes: bytes) -> list[BcfTopic]:
    """Safely parse .bcfzip using zip-bomb/traversal checks and defusedxml (zero XXE)."""
    entries = safe_read_zip_entries(
        raw_bytes,
        max_compressed_bytes=MAX_BCF_ZIP_BYTES,
        max_uncompressed_bytes=MAX_BCF_ZIP_BYTES * 4,
        max_entries=MAX_BCF_ENTRIES,
    )
    topics: list[BcfTopic] = []
    for name, payload in entries.items():
        if not name.endswith("markup.bcf"):
            continue
        folder = name.rsplit("/", 1)[0] if "/" in name else ""
        root: ET.Element = DefusedET.fromstring(payload)
        topic_el = root.find("Topic")
        if topic_el is None:
            continue
        guid = str(topic_el.attrib.get("Guid") or folder)
        title = (topic_el.findtext("Title") or "").strip()
        desc = (topic_el.findtext("Description") or "").strip()
        ttype = str(topic_el.attrib.get("TopicType") or "Issue")
        tstat = str(topic_el.attrib.get("TopicStatus") or "Open")
        priority = (topic_el.findtext("Priority") or "Normal").strip()
        assigned_to = (topic_el.findtext("AssignedTo") or "").strip()
        ifc_guids: list[str] = []
        vp_path = f"{folder}/viewpoint.bcfv" if folder else "viewpoint.bcfv"
        if vp_path in entries:
            vroot = DefusedET.fromstring(entries[vp_path])
            for comp in vroot.findall(".//Component"):
                ig = comp.attrib.get("IfcGuid")
                if ig:
                    ifc_guids.append(ig)
        snap_path = f"{folder}/snapshot.png" if folder else "snapshot.png"
        snap_png = entries.get(snap_path, b"")
        topics.append(
            BcfTopic(
                guid=guid,
                title=title,
                description=desc,
                topic_type=ttype,
                topic_status=tstat,
                priority=priority,
                assigned_to=assigned_to,
                ifc_guids=ifc_guids,
                snapshot_png=snap_png,
            )
        )
    return topics
