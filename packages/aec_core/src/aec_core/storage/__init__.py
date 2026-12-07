"""Encrypted WAL Storage, CAS Binary Store, Append-Only Signed Audit Ledger & .archproj."""
from __future__ import annotations

from typing import Any

from aec_core.storage.cas_blobs import CasBlobStore
from aec_core.storage.sqlite_actor import (
    ProtectedBranchError,
    RevisionConflictError,
    SqliteDbActor,
)

__all__ = [
    "ARCHIVE_MAGIC",
    "LEGACY_ARCHIVE_MAGIC",
    "CasBlobStore",
    "ProtectedBranchError",
    "RevisionConflictError",
    "SqliteDbActor",
    "export_project_archproj_bytes",
    "import_project_archproj_bytes",
]


def __getattr__(name: str) -> Any:
    if name in {
        "ARCHIVE_MAGIC",
        "LEGACY_ARCHIVE_MAGIC",
        "export_project_archproj_bytes",
        "import_project_archproj_bytes",
    }:
        from aec_core.interop import archproj

        return getattr(archproj, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
