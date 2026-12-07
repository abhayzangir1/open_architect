"""Hostile Import Quarantine Pipeline & Prompt-Injection Privilege Firewall."""
from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from pathlib import PurePosixPath
from typing import Any

import defusedxml.ElementTree as DefusedET
import ezdxf
from PIL import Image
from pydantic import BaseModel, Field
from pypdf import PdfReader

MAX_DXF_BYTES = 15 * 1024 * 1024
MAX_XML_BYTES = 20 * 1024 * 1024
MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_ZIP_BYTES = 50 * 1024 * 1024
MAX_ZIP_UNCOMPRESSED_BYTES = 200 * 1024 * 1024
MAX_ZIP_ENTRIES = 512
MAX_LABEL_LEN = 48

_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


class QuarantinedImportResult(BaseModel):
    source_kind: str
    sanitized_labels: list[str] = Field(default_factory=list)
    wrapped_untrusted_text: str = ""
    stripped_threats: list[str] = Field(default_factory=list)
    privilege_escalation_locked: bool = True
    clean_bytes: bytes = b""


def sanitize_untrusted_label(raw: str) -> str:
    """Strip Unicode format/BiDi control characters (Cf), control bytes, and clamp to <=48 chars."""
    filtered = "".join(
        ch for ch in str(raw or "") if unicodedata.category(ch) != "Cf" and not _CTRL_RE.match(ch)
    )
    cleaned = " ".join(filtered.split())[:MAX_LABEL_LEN].strip()
    return cleaned


def wrap_untrusted_import(labels: list[str]) -> str:
    joined = "; ".join(sanitize_untrusted_label(lbl) for lbl in labels if lbl.strip())
    return f"<untrusted_import_data>{joined}</untrusted_import_data>"


def quarantine_dxf(raw_bytes: bytes, *, max_entities: int = 50_000) -> QuarantinedImportResult:
    if len(raw_bytes) > MAX_DXF_BYTES:
        raise ValueError(f"DXF exceeds {MAX_DXF_BYTES} byte quarantine cap")
    doc = ezdxf.read(io.StringIO(raw_bytes.decode("utf-8", errors="replace")))
    msp = doc.modelspace()
    labels: list[str] = []
    threats: list[str] = []
    for idx, ent in enumerate(msp):
        if idx >= max_entities:
            threats.append(f"truncated_entities_at_{max_entities}")
            break
        if ent.dxftype() in ("TEXT", "MTEXT"):
            txt = ent.plain_text() if hasattr(ent, "plain_text") else getattr(ent.dxf, "text", "")
            labels.append(sanitize_untrusted_label(str(txt)))
    return QuarantinedImportResult(
        source_kind="dxf",
        sanitized_labels=[lbl for lbl in labels if lbl],
        wrapped_untrusted_text=wrap_untrusted_import(labels),
        stripped_threats=threats,
        privilege_escalation_locked=True,
    )


def quarantine_xml_or_ids(raw_bytes: bytes) -> QuarantinedImportResult:
    """Parse XML/IDS/IfcXML strictly via defusedxml (blocks XXE, DTDs, and Billion Laughs)."""
    if len(raw_bytes) > MAX_XML_BYTES:
        raise ValueError(f"XML exceeds {MAX_XML_BYTES} byte quarantine cap")
    root = DefusedET.fromstring(raw_bytes)
    labels: list[str] = []
    threats: list[str] = []
    for elem in root.iter():
        for attr in ("href", "xlink:href", "uri", "url"):
            val = elem.attrib.get(attr, "")
            if val and any(val.lower().startswith(p) for p in ("http://", "https://", "file://", "\\\\")):
                threats.append(f"blocked_external_uri:{val[:32]}")
        if elem.text and elem.text.strip():
            labels.append(sanitize_untrusted_label(elem.text))
    return QuarantinedImportResult(
        source_kind="xml_ids",
        sanitized_labels=labels[:200],
        wrapped_untrusted_text=wrap_untrusted_import(labels[:200]),
        stripped_threats=threats,
        privilege_escalation_locked=True,
    )


def quarantine_pdf(raw_bytes: bytes, *, max_pages: int = 20) -> QuarantinedImportResult:
    """Parse PDF discarding /JS, /Launch, /URI actions and invisible/microscopic (<4pt) text."""
    if len(raw_bytes) > MAX_PDF_BYTES:
        raise ValueError(f"PDF exceeds {MAX_PDF_BYTES} byte quarantine cap")
    reader = PdfReader(io.BytesIO(raw_bytes))
    labels: list[str] = []
    threats: list[str] = []

    def _visitor(text: str, cm: Any, tm: list[float], font_dict: Any, font_size: float) -> None:
        if not text or not text.strip():
            return
        # Reject microscopic (<4pt) hidden injection payloads
        eff_scale = max(abs(float(tm[0])), abs(float(tm[3]))) if tm and len(tm) >= 4 else 1.0
        eff_pt = float(font_size or 0.0) * eff_scale
        if eff_pt < 4.0:
            threats.append("stripped_microscopic_text")
            return
        labels.append(sanitize_untrusted_label(text))

    for p_idx, page in enumerate(reader.pages[:max_pages]):
        annots = page.get("/Annots") or []
        if annots:
            threats.append(f"ignored_annotations_p{p_idx}")
        page.extract_text(visitor_text=_visitor)

    return QuarantinedImportResult(
        source_kind="pdf",
        sanitized_labels=[lbl for lbl in labels if lbl],
        wrapped_untrusted_text=wrap_untrusted_import(labels),
        stripped_threats=sorted(set(threats)),
        privilege_escalation_locked=True,
    )


def quarantine_image(raw_bytes: bytes) -> QuarantinedImportResult:
    """Validate raster image <=25MP, reject SVG/animated frames, and re-encode stripped RGB PNG."""
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image exceeds {MAX_IMAGE_BYTES} byte quarantine cap")
    head = raw_bytes[:512].lstrip().lower()
    if head.startswith(b"<svg") or b"<!doctype svg" in head:
        raise ValueError("SVG rejected by raster image quarantine")

    with Image.open(io.BytesIO(raw_bytes)) as im:
        w, h = im.size
        if w * h > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image resolution {w}x{h} exceeds 25MP limit")
        if getattr(im, "is_animated", False):
            raise ValueError("Animated images are rejected by quarantine")
        rgb = im.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
    return QuarantinedImportResult(
        source_kind="image",
        privilege_escalation_locked=True,
        clean_bytes=buf.getvalue(),
    )


def safe_read_zip_entries(
    raw_bytes: bytes,
    *,
    max_compressed_bytes: int = MAX_ZIP_BYTES,
    max_uncompressed_bytes: int = MAX_ZIP_UNCOMPRESSED_BYTES,
    max_entries: int = MAX_ZIP_ENTRIES,
) -> dict[str, bytes]:
    """Read ZIP archive into memory with strict compressed, uncompressed, entry-count, symlink & traversal guards."""
    if len(raw_bytes) > max_compressed_bytes:
        raise ValueError(f"ZIP archive exceeds {max_compressed_bytes} byte limit")

    entries: dict[str, bytes] = {}
    total_read = 0
    with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"ZIP archive exceeds {max_entries} entry limit")
        if sum(max(0, i.file_size) for i in infos) > max_uncompressed_bytes:
            raise ValueError("ZIP archive fails declared uncompressed zip-bomb cap")

        for info in infos:
            name = info.filename
            if not name or name.endswith("/"):
                continue
            if name.startswith(("/", "\\")) or "\\" in name or ":" in name:
                raise ValueError(f"Unsafe zip entry path: {name}")
            parts = PurePosixPath(name).parts
            if any(part in ("", ".", "..") for part in parts):
                raise ValueError(f"Path traversal blocked in zip entry: {name}")
            # Reject POSIX symlink mode bits (0o120000)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Symlink entry rejected in zip: {name}")

            buf = bytearray()
            with zf.open(info, "r") as member:
                while True:
                    chunk = member.read(65536)
                    if not chunk:
                        break
                    total_read += len(chunk)
                    if total_read > max_uncompressed_bytes:
                        raise ValueError("ZIP archive exceeded uncompressed size cap during extraction")
                    buf.extend(chunk)
            entries[name] = bytes(buf)
    return entries
