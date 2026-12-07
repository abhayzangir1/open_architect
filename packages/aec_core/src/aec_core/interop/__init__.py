"""Interoperability Formats (BCF 2.1/3.0 & Portable .archproj Archives)."""
from aec_core.interop.archproj import (
    ARCHIVE_MAGIC,
    LEGACY_ARCHIVE_MAGIC,
    SUPPORTED_ARCHIVE_MAGICS,
    export_project_archproj_bytes,
    import_project_archproj_bytes,
    migrate_archive_payload,
    migrate_bim_dict,
    migrate_intent_dict,
    migrate_site_dict,
)
from aec_core.interop.bcf_zip import BcfTopic, read_bcfzip, write_bcfzip

__all__ = [
    "ARCHIVE_MAGIC",
    "LEGACY_ARCHIVE_MAGIC",
    "SUPPORTED_ARCHIVE_MAGICS",
    "BcfTopic",
    "export_project_archproj_bytes",
    "import_project_archproj_bytes",
    "migrate_archive_payload",
    "migrate_bim_dict",
    "migrate_intent_dict",
    "migrate_site_dict",
    "read_bcfzip",
    "write_bcfzip",
]
