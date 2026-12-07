"""Encrypted APSW-SQLite3MC WAL Storage, Single-Writer Async Actor & Persistent Ed25519 Audit Ledger."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import hashlib
import json
import logging
import os
import queue
import sys
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import apsw  # type: ignore[import-untyped]
import keyring
import zstandard as zstd
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from keyring.errors import KeyringError

from aec_core.ir.scene_dag import compute_rev_sha256
from aec_core.ir.schema import (
    AuditEventRecord,
    BranchState,
    IntentGraph,
    RealizedBIM,
    SiteSpec,
)

LOGGER = logging.getLogger("aec_core.storage")

SCHEMA_VERSION = "5.1.0"
DB_USER_VERSION = 5
MAX_SNAPSHOTS_PER_BRANCH = 60
KEYRING_SERVICE = "agentic-aec-studio"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    name TEXT NOT NULL,
    site_json BLOB NOT NULL,
    active_branch_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    schema_version TEXT NOT NULL DEFAULT '5.1.0',
    PRIMARY KEY (tenant_id, project_id)
);

CREATE TABLE IF NOT EXISTS branches (
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    head_rev_sha256 TEXT NOT NULL,
    protected INTEGER NOT NULL DEFAULT 0,
    lease_owner TEXT,
    lease_expires_at_utc TEXT,
    label TEXT NOT NULL DEFAULT '',
    preset_used TEXT NOT NULL DEFAULT '',
    intent_json BLOB NOT NULL DEFAULT X'7B7D',
    revision_id INTEGER NOT NULL DEFAULT 1,
    preview_svg TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (tenant_id, project_id, branch_id)
);

CREATE TABLE IF NOT EXISTS dag_commits (
    rev_sha256 TEXT PRIMARY KEY,
    parent_rev_sha256 TEXT NOT NULL,
    second_parent_rev_sha256 TEXT,
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    is_keyframe INTEGER NOT NULL,
    payload_zstd BLOB NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    revision_id INTEGER NOT NULL,
    rev_sha256 TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    intent_json BLOB NOT NULL DEFAULT X'7B7D',
    bim_zstd BLOB NOT NULL,
    site_json BLOB NOT NULL DEFAULT X'7B7D',
    is_undone INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS workspace_state (
    state_key TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_messages (
    msg_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger_meta (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_events (
    seq_no INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    branch_id TEXT NOT NULL,
    rev_sha256 TEXT NOT NULL,
    parent_rev_sha256 TEXT NOT NULL,
    actor_type TEXT NOT NULL,
    actor_sub TEXT NOT NULL,
    agent_model_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_sha256 TEXT NOT NULL,
    diff_sha256 TEXT NOT NULL,
    verifier_score_json TEXT NOT NULL,
    decision TEXT NOT NULL,
    ts_utc TEXT NOT NULL,
    prev_event_hash TEXT NOT NULL,
    event_hash TEXT NOT NULL,
    signature_b64 TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS audit_events_no_update
BEFORE UPDATE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only');
END;

CREATE TRIGGER IF NOT EXISTS audit_events_no_delete
BEFORE DELETE ON audit_events
BEGIN
    SELECT RAISE(ABORT, 'audit_events is append-only');
END;
"""


class RevisionConflictError(Exception):
    """Raised on atomic CAS mismatch against branch head_rev_sha256 or revision_id."""

    def __init__(self, expected: str | int, actual: str | int) -> None:
        super().__init__(f"Revision conflict: expected '{expected}', current '{actual}'")
        self.expected = expected
        self.actual = actual


class ProtectedBranchError(PermissionError):
    """Raised when attempting direct agent mutation on protected main/issued/* branches."""


# Win32 DPAPI helpers for restricted workspace keyfile fallback
if sys.platform == "win32":

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

    _crypt32 = ctypes.windll.crypt32
    _kernel32 = ctypes.windll.kernel32

    def _dpapi_protect(plaintext: str) -> str | None:
        raw = plaintext.encode("utf-8")
        if not raw:
            return ""
        buf = ctypes.create_string_buffer(raw, len(raw))
        in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
        out_blob = _DATA_BLOB()
        if not _crypt32.CryptProtectData(
            ctypes.byref(in_blob), "AgenticAecLedgerKey", None, None, None, 0x01, ctypes.byref(out_blob)
        ):
            return None
        try:
            enc = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return "dpapi:" + base64.b64encode(enc).decode("ascii")
        finally:
            _kernel32.LocalFree(out_blob.pbData)

    def _dpapi_unprotect(stored: str) -> str | None:
        if not stored.startswith("dpapi:"):
            return stored
        enc = base64.b64decode(stored[6:])
        if not enc:
            return ""
        buf = ctypes.create_string_buffer(enc, len(enc))
        in_blob = _DATA_BLOB(len(enc), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
        out_blob = _DATA_BLOB()
        if not _crypt32.CryptUnprotectData(
            ctypes.byref(in_blob), None, None, None, None, 0x01, ctypes.byref(out_blob)
        ):
            return None
        try:
            dec = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return dec.decode("utf-8")
        finally:
            _kernel32.LocalFree(out_blob.pbData)
else:

    def _dpapi_protect(plaintext: str) -> str | None:
        return None

    def _dpapi_unprotect(stored: str) -> str | None:
        return stored


def _encode_ed25519_key(key: Ed25519PrivateKey) -> str:
    raw = key.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())
    return base64.b64encode(raw).decode("ascii")


def _decode_ed25519_key(b64_str: str) -> Ed25519PrivateKey:
    raw = base64.b64decode(b64_str.strip())
    return Ed25519PrivateKey.from_private_bytes(raw)


def _write_restricted_keyfile(key_path: Path, secret_b64: str) -> None:
    protected = _dpapi_protect(secret_b64)
    payload = (protected if protected is not None else secret_b64).encode("utf-8")
    tmp = key_path.with_suffix(".tmp")
    if os.name == "posix":
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload)
        finally:
            os.close(fd)
        os.replace(tmp, key_path)
        os.chmod(key_path, 0o600)
    else:
        tmp.write_bytes(payload)
        os.replace(tmp, key_path)


def _read_restricted_keyfile(key_path: Path) -> Ed25519PrivateKey | None:
    if not key_path.exists():
        return None
    try:
        raw_txt = key_path.read_text(encoding="utf-8").strip()
        if not raw_txt:
            return None
        unprot = _dpapi_unprotect(raw_txt)
        if not unprot:
            return None
        return _decode_ed25519_key(unprot)
    except (OSError, ValueError):
        return None


def _load_or_create_workspace_signing_key(db_path: Path) -> tuple[Ed25519PrivateKey, str]:
    """Load or create a persistent Ed25519 signing key via OS keyring with DPAPI/0600 fallback."""
    ws_hash = hashlib.sha256(str(db_path.resolve()).encode("utf-8")).hexdigest()[:16]
    kr_user = f"ledger_key_{ws_hash}"
    keyfile = db_path.parent / f".ledger_key_{ws_hash}.key"

    # 1. Try OS keyring first
    try:
        stored = keyring.get_password(KEYRING_SERVICE, kr_user)
        if stored:
            return _decode_ed25519_key(stored), "keyring"
    except (KeyringError, OSError, RuntimeError, ValueError) as exc:
        LOGGER.debug("Keyring read skipped for %s (%s)", kr_user, type(exc).__name__)

    # 2. Try restricted workspace keyfile fallback
    from_file = _read_restricted_keyfile(keyfile)
    if from_file is not None:
        return from_file, "keyfile"

    # 3. Generate new workspace signing key and persist
    new_key = Ed25519PrivateKey.generate()
    encoded = _encode_ed25519_key(new_key)
    try:
        keyring.set_password(KEYRING_SERVICE, kr_user, encoded)
        # Verify roundtrip read in case backend is a null/noop backend
        check = keyring.get_password(KEYRING_SERVICE, kr_user)
        if check and check.strip() == encoded:
            return new_key, "keyring+generated"
    except (KeyringError, OSError, RuntimeError, ValueError) as exc:
        LOGGER.info("OS keyring unavailable for ledger key (%s); using restricted keyfile.", type(exc).__name__)

    _write_restricted_keyfile(keyfile, encoded)
    return new_key, "keyfile+generated"


def _open_encrypted_conn(
    db_path: Path,
    encryption_key: str | None,
    *,
    readonly: bool = False,
) -> apsw.Connection:
    flags = apsw.SQLITE_OPEN_READONLY if readonly else (apsw.SQLITE_OPEN_READWRITE | apsw.SQLITE_OPEN_CREATE)
    conn = apsw.Connection(str(db_path), flags=flags)
    if encryption_key:
        # Enforce ChaCha20-Poly1305 AEAD page cipher via sqlite3mc before accessing any pages
        escaped = encryption_key.replace("'", "''")
        conn.execute("PRAGMA cipher = 'chacha20';")
        conn.execute(f"PRAGMA key = '{escaped}';")
    conn.execute("PRAGMA busy_timeout = 10000;")
    if not readonly:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA wal_autocheckpoint = 1000;")
        conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _run_migrations(conn: apsw.Connection) -> None:
    """Idempotent schema migrations up to DB_USER_VERSION."""
    conn.execute(SCHEMA_SQL)
    cur_ver_row = conn.execute("PRAGMA user_version;").fetchone()
    cur_ver = int(cur_ver_row[0]) if cur_ver_row else 0

    proj_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(projects);").fetchall()}
    if "schema_version" not in proj_cols:
        conn.execute(f"ALTER TABLE projects ADD COLUMN schema_version TEXT NOT NULL DEFAULT '{SCHEMA_VERSION}';")

    br_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(branches);").fetchall()}
    if "label" not in br_cols:
        conn.execute("ALTER TABLE branches ADD COLUMN label TEXT NOT NULL DEFAULT '';")
    if "preset_used" not in br_cols:
        conn.execute("ALTER TABLE branches ADD COLUMN preset_used TEXT NOT NULL DEFAULT '';")
    if "intent_json" not in br_cols:
        conn.execute("ALTER TABLE branches ADD COLUMN intent_json BLOB NOT NULL DEFAULT X'7B7D';")
    if "revision_id" not in br_cols:
        conn.execute("ALTER TABLE branches ADD COLUMN revision_id INTEGER NOT NULL DEFAULT 1;")
    if "preview_svg" not in br_cols:
        conn.execute("ALTER TABLE branches ADD COLUMN preview_svg TEXT NOT NULL DEFAULT '';")

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_snapshots_proj_branch ON snapshots (tenant_id, project_id, branch_id, snapshot_id);"
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chat_proj ON chat_messages (tenant_id, project_id, msg_id);")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_proj ON audit_events (tenant_id, project_id, seq_no);")

    if cur_ver < DB_USER_VERSION:
        conn.execute(f"PRAGMA user_version = {DB_USER_VERSION};")


class SqliteDbActor:
    """Non-blocking single-writer SQLite actor + KDF-cached thread-local read pool."""

    def __init__(
        self,
        db_path: Path,
        *,
        encryption_key: str | None = None,
        signing_key: Ed25519PrivateKey | None = None,
        max_queue: int = 256,
        read_workers: int = 4,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._encryption_key = encryption_key
        if signing_key is not None:
            self._signing_key = signing_key
            self.ledger_key_source = "explicit"
        else:
            self._signing_key, self.ledger_key_source = _load_or_create_workspace_signing_key(self.db_path)
        self.verify_key: Ed25519PublicKey = self._signing_key.public_key()
        self._write_q: queue.Queue[tuple[Callable[[apsw.Connection], Any], Any, asyncio.AbstractEventLoop] | None] = (
            queue.Queue(maxsize=max_queue)
        )
        self._writer_conn = _open_encrypted_conn(self.db_path, self._encryption_key, readonly=False)
        _run_migrations(self._writer_conn)
        pub_b64 = base64.b64encode(
            self.verify_key.public_bytes(Encoding.Raw, PublicFormat.Raw)
        ).decode("ascii")
        self._writer_conn.execute(
            "INSERT OR IGNORE INTO ledger_meta (meta_key, meta_value) VALUES ('verify_key_b64', ?)",
            (pub_b64,),
        )
        self._writer_thread = threading.Thread(target=self._writer_loop, name="aec-sqlite-writer", daemon=True)
        self._writer_thread.start()
        self._local = threading.local()
        self._ro_conns: list[apsw.Connection] = []
        self._ro_lock = threading.Lock()
        self._read_pool = ThreadPoolExecutor(max_workers=read_workers, thread_name_prefix="aec-sqlite-ro")
        self._closed = False

    def _writer_loop(self) -> None:
        writes_since_chk = 0
        while True:
            item = self._write_q.get()
            if item is None:
                break
            fn, fut, loop = item
            try:
                res = fn(self._writer_conn)
                writes_since_chk += 1
                if writes_since_chk >= 50:
                    writes_since_chk = 0
                    wal_file = Path(f"{self.db_path}-wal")
                    if wal_file.exists() and wal_file.stat().st_size > 32 * 1024 * 1024:
                        self._writer_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                    else:
                        self._writer_conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
                loop.call_soon_threadsafe(fut.set_result, res)
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(fut.set_exception, exc)
            finally:
                self._write_q.task_done()

    def _get_ro_conn(self) -> apsw.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = _open_encrypted_conn(self.db_path, self._encryption_key, readonly=True)
            self._local.conn = conn
            with self._ro_lock:
                self._ro_conns.append(conn)
        return conn

    async def write(self, fn: Callable[[apsw.Connection], Any]) -> Any:
        if self._closed:
            raise RuntimeError("SqliteDbActor is closed")
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        try:
            self._write_q.put_nowait((fn, fut, loop))
        except queue.Full as exc:
            raise RuntimeError("Write queue saturated (503 Retry-After)") from exc
        return await fut

    async def read(self, fn: Callable[[apsw.Connection], Any]) -> Any:
        if self._closed:
            raise RuntimeError("SqliteDbActor is closed")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._read_pool, lambda: fn(self._get_ro_conn()))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._write_q.put(None)
        self._writer_thread.join(timeout=5.0)
        self._read_pool.shutdown(wait=True)
        with self._ro_lock:
            for c in self._ro_conns:
                with contextlib.suppress(apsw.Error):
                    c.close()
            self._ro_conns.clear()
        with contextlib.suppress(apsw.Error):
            self._writer_conn.close()

    def _append_audit_sync(self, conn: apsw.Connection, rec: AuditEventRecord) -> AuditEventRecord:
        row = conn.execute("SELECT event_hash FROM audit_events ORDER BY seq_no DESC LIMIT 1").fetchone()
        prev_hash = str(row[0]) if row else ("0" * 64)
        payload = {
            "event_id": rec.event_id,
            "tenant_id": rec.tenant_id,
            "project_id": rec.project_id,
            "branch_id": rec.branch_id,
            "rev_sha256": rec.rev_sha256,
            "parent_rev_sha256": rec.parent_rev_sha256,
            "actor_type": rec.actor_type,
            "actor_sub": rec.actor_sub,
            "agent_model_id": rec.agent_model_id,
            "tool_name": rec.tool_name,
            "args_sha256": rec.args_sha256,
            "diff_sha256": rec.diff_sha256,
            "verifier_score_tuple": rec.verifier_score_tuple,
            "decision": rec.decision,
            "ts_utc": rec.ts_utc,
            "prev_event_hash": prev_hash,
        }
        canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        event_hash = hashlib.sha256(canon).hexdigest()
        sig_b64 = base64.b64encode(self._signing_key.sign(event_hash.encode("ascii"))).decode("ascii")
        conn.execute(
            """
            INSERT INTO audit_events (
                event_id, tenant_id, project_id, branch_id, rev_sha256, parent_rev_sha256,
                actor_type, actor_sub, agent_model_id, tool_name, args_sha256, diff_sha256,
                verifier_score_json, decision, ts_utc, prev_event_hash, event_hash, signature_b64
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec.event_id,
                rec.tenant_id,
                rec.project_id,
                rec.branch_id,
                rec.rev_sha256,
                rec.parent_rev_sha256,
                rec.actor_type,
                rec.actor_sub,
                rec.agent_model_id,
                rec.tool_name,
                rec.args_sha256,
                rec.diff_sha256,
                json.dumps(rec.verifier_score_tuple),
                rec.decision,
                rec.ts_utc,
                prev_hash,
                event_hash,
                sig_b64,
            ),
        )
        seq = int(conn.last_insert_rowid())
        return rec.model_copy(
            update={
                "seq_no": seq,
                "prev_event_hash": prev_hash,
                "event_hash": event_hash,
                "signature_b64": sig_b64,
            }
        )

    async def create_project_and_branch(
        self,
        *,
        tenant_id: str,
        project_id: str,
        name: str,
        site_json: bytes,
        branch_id: str,
        rev_sha256: str,
        payload_zstd: bytes,
        actor_sub: str = "local-user",
        protected_main: bool = True,
        intent_json: bytes = b"{}",
        label: str = "Main",
        preset_used: str = "",
        revision_id: int = 1,
        preview_svg: str = "",
    ) -> None:
        now = datetime.now(UTC).isoformat()

        def _op(conn: apsw.Connection) -> None:
            with conn:
                conn.execute(
                    """
                    INSERT INTO projects (
                        tenant_id, project_id, name, site_json, active_branch_id, created_at, updated_at, schema_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (tenant_id, project_id, name, site_json, branch_id, now, now, SCHEMA_VERSION),
                )
                conn.execute(
                    """
                    INSERT INTO branches (
                        tenant_id, project_id, branch_id, head_rev_sha256, protected,
                        lease_owner, lease_expires_at_utc, label, preset_used, intent_json, revision_id, preview_svg
                    ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?)
                    """,
                    (
                        tenant_id,
                        project_id,
                        branch_id,
                        rev_sha256,
                        1 if protected_main else 0,
                        label,
                        preset_used,
                        intent_json,
                        revision_id,
                        preview_svg,
                    ),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO dag_commits VALUES (?, '', NULL, ?, ?, ?, 1, ?, ?)",
                    (rev_sha256, tenant_id, project_id, branch_id, payload_zstd, now),
                )
                conn.execute(
                    """
                    INSERT INTO snapshots (
                        tenant_id, project_id, branch_id, revision_id, rev_sha256, summary,
                        intent_json, bim_zstd, site_json, is_undone, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        tenant_id,
                        project_id,
                        branch_id,
                        revision_id,
                        rev_sha256,
                        "Initial design",
                        intent_json,
                        payload_zstd,
                        site_json,
                        now,
                    ),
                )
                self._append_audit_sync(
                    conn,
                    AuditEventRecord(
                        event_id=str(uuid.uuid4()),
                        tenant_id=tenant_id,
                        project_id=project_id,
                        branch_id=branch_id,
                        rev_sha256=rev_sha256,
                        parent_rev_sha256="",
                        actor_type="human",
                        actor_sub=actor_sub,
                        tool_name="init_site",
                        args_sha256=hashlib.sha256(site_json).hexdigest(),
                        diff_sha256=rev_sha256,
                        decision="committed",
                        ts_utc=now,
                    ),
                )

        await self.write(_op)

    async def commit_branch_cas(
        self,
        *,
        tenant_id: str,
        project_id: str,
        branch_id: str,
        expected_rev_sha256: str,
        new_rev_sha256: str,
        is_keyframe: bool,
        payload_zstd: bytes,
        audit_record: AuditEventRecord,
        second_parent_rev_sha256: str | None = None,
        allow_protected: bool = False,
    ) -> AuditEventRecord:
        now = datetime.now(UTC).isoformat()

        def _op(conn: apsw.Connection) -> AuditEventRecord:
            with conn:
                br = conn.execute(
                    "SELECT head_rev_sha256, protected, revision_id, intent_json FROM branches WHERE tenant_id = ? AND project_id = ? AND branch_id = ?",
                    (tenant_id, project_id, branch_id),
                ).fetchone()
                if br is None:
                    raise KeyError(f"Branch not found: {branch_id}")
                cur_head, is_prot, cur_rev_id, cur_intent = str(br[0]), bool(br[1]), int(br[2]), bytes(br[3] or b"{}")
                if is_prot and not allow_protected:
                    raise ProtectedBranchError(f"Branch '{branch_id}' is protected; edit on a work branch.")

                next_rev_id = cur_rev_id + 1
                updated = conn.execute(
                    """
                    UPDATE branches
                    SET head_rev_sha256 = ?, revision_id = ?
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND head_rev_sha256 = ?
                    RETURNING head_rev_sha256
                    """,
                    (new_rev_sha256, next_rev_id, tenant_id, project_id, branch_id, expected_rev_sha256),
                ).fetchone()
                if updated is None:
                    raise RevisionConflictError(expected_rev_sha256, cur_head)

                conn.execute(
                    "INSERT OR IGNORE INTO dag_commits VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        new_rev_sha256,
                        expected_rev_sha256,
                        second_parent_rev_sha256,
                        tenant_id,
                        project_id,
                        branch_id,
                        1 if is_keyframe else 0,
                        payload_zstd,
                        now,
                    ),
                )
                conn.execute(
                    "DELETE FROM snapshots WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 1",
                    (tenant_id, project_id, branch_id),
                )
                proj_site_row = conn.execute(
                    "SELECT site_json FROM projects WHERE tenant_id = ? AND project_id = ?",
                    (tenant_id, project_id),
                ).fetchone()
                site_blob = bytes(proj_site_row[0]) if proj_site_row else b"{}"
                conn.execute(
                    """
                    INSERT INTO snapshots (
                        tenant_id, project_id, branch_id, revision_id, rev_sha256, summary,
                        intent_json, bim_zstd, site_json, is_undone, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        tenant_id,
                        project_id,
                        branch_id,
                        next_rev_id,
                        new_rev_sha256,
                        audit_record.tool_name,
                        cur_intent,
                        payload_zstd,
                        site_blob,
                        now,
                    ),
                )
                conn.execute(
                    """
                    DELETE FROM snapshots
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 0
                      AND snapshot_id NOT IN (
                        SELECT snapshot_id FROM snapshots
                        WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 0
                        ORDER BY snapshot_id DESC LIMIT ?
                    )
                    """,
                    (tenant_id, project_id, branch_id, tenant_id, project_id, branch_id, MAX_SNAPSHOTS_PER_BRANCH),
                )
                conn.execute(
                    "UPDATE projects SET updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                    (now, tenant_id, project_id),
                )
                return self._append_audit_sync(conn, audit_record)

        return await self.write(_op)

    async def save_site(
        self,
        project_id: str,
        site: SiteSpec,
        *,
        tenant_id: str = "local",
        name: str | None = None,
    ) -> None:
        now = datetime.now(UTC).isoformat()
        site_bytes = site.model_dump_json().encode("utf-8")

        def _op(conn: apsw.Connection) -> None:
            with conn:
                if name is not None:
                    cur = conn.execute(
                        "UPDATE projects SET site_json = ?, name = ?, schema_version = ?, updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (site_bytes, name, SCHEMA_VERSION, now, tenant_id, project_id),
                    )
                else:
                    cur = conn.execute(
                        "UPDATE projects SET site_json = ?, schema_version = ?, updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (site_bytes, SCHEMA_VERSION, now, tenant_id, project_id),
                    )
                if conn.changes() == 0:
                    raise KeyError(f"Project not found: {project_id}")
                _ = cur

        await self.write(_op)

    async def get_site(self, project_id: str, *, tenant_id: str = "local") -> SiteSpec | None:
        def _q(conn: apsw.Connection) -> SiteSpec | None:
            row = conn.execute(
                "SELECT site_json FROM projects WHERE tenant_id = ? AND project_id = ?",
                (tenant_id, project_id),
            ).fetchone()
            if row is None:
                return None
            raw = bytes(row[0]).decode("utf-8")
            if not raw or raw == "{}":
                return None
            return SiteSpec.model_validate_json(raw)

        return await self.read(_q)

    async def save_intent(
        self,
        project_id: str,
        branch_id: str,
        intent: IntentGraph,
        *,
        tenant_id: str = "local",
    ) -> None:
        now = datetime.now(UTC).isoformat()
        intent_bytes = intent.model_dump_json().encode("utf-8")

        def _op(conn: apsw.Connection) -> None:
            with conn:
                conn.execute(
                    "UPDATE branches SET intent_json = ? WHERE tenant_id = ? AND project_id = ? AND branch_id = ?",
                    (intent_bytes, tenant_id, project_id, branch_id),
                )
                if conn.changes() == 0:
                    raise KeyError(f"Branch not found: {branch_id}")
                conn.execute(
                    "UPDATE projects SET updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                    (now, tenant_id, project_id),
                )

        await self.write(_op)

    async def get_intent(
        self,
        project_id: str,
        branch_id: str = "main",
        *,
        tenant_id: str = "local",
    ) -> IntentGraph | None:
        def _q(conn: apsw.Connection) -> IntentGraph | None:
            row = conn.execute(
                "SELECT intent_json FROM branches WHERE tenant_id = ? AND project_id = ? AND branch_id = ?",
                (tenant_id, project_id, branch_id),
            ).fetchone()
            if row is None:
                return None
            raw = bytes(row[0] or b"").decode("utf-8").strip()
            if not raw or raw == "{}":
                return None
            return IntentGraph.model_validate_json(raw)

        return await self.read(_q)

    async def save_branch_snapshot(
        self,
        project_id: str,
        branch_id: str,
        *,
        bim: RealizedBIM,
        intent: IntentGraph | None = None,
        site: SiteSpec | None = None,
        summary: str = "Snapshot",
        label: str = "",
        preview_svg: str = "",
        expected_revision_id: int | None = None,
        tenant_id: str = "local",
        actor_sub: str = "local-user",
    ) -> RealizedBIM:
        """Persist a branch RealizedBIM snapshot with revision_id CAS + undo/redo stack update."""
        now = datetime.now(UTC).isoformat()
        zcomp = zstd.ZstdCompressor(level=3)

        def _op(conn: apsw.Connection) -> RealizedBIM:
            with conn:
                br = conn.execute(
                    "SELECT head_rev_sha256, revision_id, label, preset_used, intent_json FROM branches WHERE tenant_id = ? AND project_id = ? AND branch_id = ?",
                    (tenant_id, project_id, branch_id),
                ).fetchone()
                if br is None:
                    raise KeyError(f"Branch not found: {branch_id}")
                prev_sha = str(br[0])
                cur_rev_id = int(br[1])
                cur_label = label or str(br[2] or branch_id)
                cur_preset = bim.preset_used or str(br[3] or "")
                intent_bytes = (
                    intent.model_dump_json().encode("utf-8")
                    if intent is not None
                    else bytes(br[4] or b"{}")
                )

                if expected_revision_id is not None and cur_rev_id != expected_revision_id:
                    raise RevisionConflictError(expected_revision_id, cur_rev_id)

                next_rev_id = (
                    bim.revision_id
                    if bim.revision_id > cur_rev_id
                    else cur_rev_id + 1
                )
                stamped = bim.model_copy(update={"revision_id": next_rev_id, "branch_id": branch_id})
                new_sha = compute_rev_sha256(stamped)
                stamped = stamped.model_copy(update={"rev_sha256": new_sha})
                payload_zstd = zcomp.compress(stamped.model_dump_json().encode("utf-8"))

                conn.execute(
                    """
                    UPDATE branches
                    SET head_rev_sha256 = ?, revision_id = ?, label = ?, preset_used = ?,
                        intent_json = ?, preview_svg = ?
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ?
                    """,
                    (
                        new_sha,
                        next_rev_id,
                        cur_label,
                        cur_preset,
                        intent_bytes,
                        preview_svg,
                        tenant_id,
                        project_id,
                        branch_id,
                    ),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO dag_commits VALUES (?, ?, NULL, ?, ?, ?, 1, ?, ?)",
                    (new_sha, prev_sha, tenant_id, project_id, branch_id, payload_zstd, now),
                )
                if site is not None:
                    site_bytes = site.model_dump_json().encode("utf-8")
                    conn.execute(
                        "UPDATE projects SET site_json = ?, schema_version = ?, updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (site_bytes, SCHEMA_VERSION, now, tenant_id, project_id),
                    )
                else:
                    row_s = conn.execute(
                        "SELECT site_json FROM projects WHERE tenant_id = ? AND project_id = ?",
                        (tenant_id, project_id),
                    ).fetchone()
                    site_bytes = bytes(row_s[0]) if row_s else b"{}"
                    conn.execute(
                        "UPDATE projects SET updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (now, tenant_id, project_id),
                    )

                # Clear redo stack on new forward commit
                conn.execute(
                    "DELETE FROM snapshots WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 1",
                    (tenant_id, project_id, branch_id),
                )
                conn.execute(
                    """
                    INSERT INTO snapshots (
                        tenant_id, project_id, branch_id, revision_id, rev_sha256, summary,
                        intent_json, bim_zstd, site_json, is_undone, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        tenant_id,
                        project_id,
                        branch_id,
                        next_rev_id,
                        new_sha,
                        summary,
                        intent_bytes,
                        payload_zstd,
                        site_bytes,
                        now,
                    ),
                )
                conn.execute(
                    """
                    DELETE FROM snapshots
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 0
                      AND snapshot_id NOT IN (
                        SELECT snapshot_id FROM snapshots
                        WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 0
                        ORDER BY snapshot_id DESC LIMIT ?
                    )
                    """,
                    (tenant_id, project_id, branch_id, tenant_id, project_id, branch_id, MAX_SNAPSHOTS_PER_BRANCH),
                )
                self._append_audit_sync(
                    conn,
                    AuditEventRecord(
                        event_id=str(uuid.uuid4()),
                        tenant_id=tenant_id,
                        project_id=project_id,
                        branch_id=branch_id,
                        rev_sha256=new_sha,
                        parent_rev_sha256=prev_sha,
                        actor_type="human",
                        actor_sub=actor_sub,
                        tool_name="save_snapshot",
                        args_sha256=hashlib.sha256(summary.encode("utf-8")).hexdigest(),
                        diff_sha256=new_sha,
                        decision="committed",
                        ts_utc=now,
                    ),
                )
                return stamped

        return await self.write(_op)

    async def undo_branch(
        self,
        project_id: str,
        branch_id: str,
        *,
        tenant_id: str = "local",
    ) -> tuple[IntentGraph | None, RealizedBIM] | None:
        now = datetime.now(UTC).isoformat()
        zdecomp = zstd.ZstdDecompressor()

        def _op(conn: apsw.Connection) -> tuple[IntentGraph | None, RealizedBIM] | None:
            with conn:
                rows = conn.execute(
                    """
                    SELECT snapshot_id, revision_id, rev_sha256, intent_json, bim_zstd, site_json
                    FROM snapshots
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 0
                    ORDER BY snapshot_id DESC LIMIT 2
                    """,
                    (tenant_id, project_id, branch_id),
                ).fetchall()
                if len(rows) < 2:
                    return None
                latest_id = int(rows[0][0])
                prev_rev_id = int(rows[1][1])
                prev_sha = str(rows[1][2])
                prev_intent_raw = bytes(rows[1][3] or b"{}").decode("utf-8").strip()
                prev_bim_raw = zdecomp.decompress(bytes(rows[1][4])).decode("utf-8")
                prev_site_raw = bytes(rows[1][5] or b"")

                intent_obj = (
                    IntentGraph.model_validate_json(prev_intent_raw)
                    if prev_intent_raw and prev_intent_raw != "{}"
                    else None
                )
                bim_obj = RealizedBIM.model_validate_json(prev_bim_raw)
                bim_obj = bim_obj.model_copy(update={"rev_sha256": prev_sha, "revision_id": prev_rev_id})

                conn.execute("UPDATE snapshots SET is_undone = 1 WHERE snapshot_id = ?", (latest_id,))
                conn.execute(
                    """
                    UPDATE branches
                    SET head_rev_sha256 = ?, revision_id = ?, intent_json = ?
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ?
                    """,
                    (prev_sha, prev_rev_id, rows[1][3], tenant_id, project_id, branch_id),
                )
                if prev_site_raw and prev_site_raw != b"{}":
                    conn.execute(
                        "UPDATE projects SET site_json = ?, updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (prev_site_raw, now, tenant_id, project_id),
                    )
                else:
                    conn.execute(
                        "UPDATE projects SET updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (now, tenant_id, project_id),
                    )
                return intent_obj, bim_obj

        return await self.write(_op)

    async def redo_branch(
        self,
        project_id: str,
        branch_id: str,
        *,
        tenant_id: str = "local",
    ) -> tuple[IntentGraph | None, RealizedBIM] | None:
        now = datetime.now(UTC).isoformat()
        zdecomp = zstd.ZstdDecompressor()

        def _op(conn: apsw.Connection) -> tuple[IntentGraph | None, RealizedBIM] | None:
            with conn:
                row = conn.execute(
                    """
                    SELECT snapshot_id, revision_id, rev_sha256, intent_json, bim_zstd, site_json
                    FROM snapshots
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ? AND is_undone = 1
                    ORDER BY snapshot_id ASC LIMIT 1
                    """,
                    (tenant_id, project_id, branch_id),
                ).fetchone()
                if row is None:
                    return None
                snap_id = int(row[0])
                rev_id = int(row[1])
                sha = str(row[2])
                intent_raw = bytes(row[3] or b"{}").decode("utf-8").strip()
                bim_raw = zdecomp.decompress(bytes(row[4])).decode("utf-8")
                site_raw = bytes(row[5] or b"")

                intent_obj = (
                    IntentGraph.model_validate_json(intent_raw)
                    if intent_raw and intent_raw != "{}"
                    else None
                )
                bim_obj = RealizedBIM.model_validate_json(bim_raw)
                bim_obj = bim_obj.model_copy(update={"rev_sha256": sha, "revision_id": rev_id})

                conn.execute("UPDATE snapshots SET is_undone = 0 WHERE snapshot_id = ?", (snap_id,))
                conn.execute(
                    """
                    UPDATE branches
                    SET head_rev_sha256 = ?, revision_id = ?, intent_json = ?
                    WHERE tenant_id = ? AND project_id = ? AND branch_id = ?
                    """,
                    (sha, rev_id, row[3], tenant_id, project_id, branch_id),
                )
                if site_raw and site_raw != b"{}":
                    conn.execute(
                        "UPDATE projects SET site_json = ?, updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (site_raw, now, tenant_id, project_id),
                    )
                else:
                    conn.execute(
                        "UPDATE projects SET updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                        (now, tenant_id, project_id),
                    )
                return intent_obj, bim_obj

        return await self.write(_op)

    async def save_workspace_state(
        self,
        payload: dict[str, Any],
        state_key: str = "default",
    ) -> dict[str, Any]:
        now = datetime.now(UTC).isoformat()
        clean_payload = {k: v for k, v in payload.items() if k != "_updated_at"}
        payload_s = json.dumps(clean_payload)

        def _op(conn: apsw.Connection) -> None:
            with conn:
                conn.execute(
                    """
                    INSERT INTO workspace_state (state_key, payload_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(state_key) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (state_key, payload_s, now),
                )

        await self.write(_op)
        return {**clean_payload, "_updated_at": now}

    async def get_workspace_state(self, state_key: str = "default") -> dict[str, Any] | None:
        def _q(conn: apsw.Connection) -> dict[str, Any] | None:
            row = conn.execute(
                "SELECT payload_json, updated_at FROM workspace_state WHERE state_key = ?",
                (state_key,),
            ).fetchone()
            if row is None:
                return None
            data = json.loads(str(row[0]))
            if isinstance(data, dict):
                data["_updated_at"] = str(row[1])
            return data

        return await self.read(_q)

    async def append_chat(
        self,
        project_id: str,
        role: str,
        content: str,
        *,
        tenant_id: str = "local",
    ) -> None:
        now = datetime.now(UTC).isoformat()

        def _op(conn: apsw.Connection) -> None:
            with conn:
                conn.execute(
                    "INSERT INTO chat_messages (tenant_id, project_id, role, content, created_at) VALUES (?, ?, ?, ?, ?)",
                    (tenant_id, project_id, role, content, now),
                )

        await self.write(_op)

    async def get_chat_history(
        self,
        project_id: str,
        *,
        tenant_id: str = "local",
    ) -> list[dict[str, str]]:
        def _q(conn: apsw.Connection) -> list[dict[str, str]]:
            rows = conn.execute(
                "SELECT role, content, created_at FROM chat_messages WHERE tenant_id = ? AND project_id = ? ORDER BY msg_id ASC",
                (tenant_id, project_id),
            ).fetchall()
            return [{"role": str(r[0]), "content": str(r[1]), "created_at": str(r[2])} for r in rows]

        return await self.read(_q)

    async def list_projects(self, *, tenant_id: str = "local") -> list[dict[str, Any]]:
        def _q(conn: apsw.Connection) -> list[dict[str, Any]]:
            rows = conn.execute(
                "SELECT project_id, name, active_branch_id, schema_version, updated_at FROM projects WHERE tenant_id = ? ORDER BY updated_at DESC",
                (tenant_id,),
            ).fetchall()
            return [
                {
                    "project_id": str(r[0]),
                    "name": str(r[1]),
                    "active_branch_id": str(r[2]),
                    "schema_version": str(r[3]),
                    "updated_at": str(r[4]),
                }
                for r in rows
            ]

        return await self.read(_q)

    async def set_active_branch(
        self,
        project_id: str,
        branch_id: str,
        *,
        tenant_id: str = "local",
    ) -> None:
        now = datetime.now(UTC).isoformat()

        def _op(conn: apsw.Connection) -> None:
            with conn:
                conn.execute(
                    "UPDATE projects SET active_branch_id = ?, updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                    (branch_id, now, tenant_id, project_id),
                )

        await self.write(_op)

    async def delete_project(self, project_id: str, *, tenant_id: str = "local") -> bool:
        def _op(conn: apsw.Connection) -> bool:
            with conn:
                conn.execute("DELETE FROM snapshots WHERE tenant_id = ? AND project_id = ?", (tenant_id, project_id))
                conn.execute("DELETE FROM chat_messages WHERE tenant_id = ? AND project_id = ?", (tenant_id, project_id))
                conn.execute("DELETE FROM branches WHERE tenant_id = ? AND project_id = ?", (tenant_id, project_id))
                conn.execute("DELETE FROM dag_commits WHERE tenant_id = ? AND project_id = ?", (tenant_id, project_id))
                conn.execute("DELETE FROM projects WHERE tenant_id = ? AND project_id = ?", (tenant_id, project_id))
                return conn.changes() > 0

        return await self.write(_op)

    async def create_branch(
        self,
        tenant_id: str,
        project_id: str,
        branch_id: str,
        rev_sha256: str,
        *,
        protected_main: bool = False,
    ) -> BranchState:
        now = datetime.now(UTC).isoformat()

        def _op(conn: apsw.Connection) -> BranchState:
            with conn:
                existing = conn.execute(
                    "SELECT 1 FROM branches WHERE tenant_id = ? AND project_id = ? AND branch_id = ?",
                    (tenant_id, project_id, branch_id),
                ).fetchone()
                if existing is not None:
                    raise ValueError(f"Branch already exists: {branch_id}")
                conn.execute(
                    """
                    INSERT INTO branches (
                        tenant_id, project_id, branch_id, head_rev_sha256, protected,
                        lease_owner, lease_expires_at_utc, label
                    ) VALUES (?, ?, ?, ?, ?, NULL, NULL, ?)
                    """,
                    (tenant_id, project_id, branch_id, rev_sha256, int(protected_main), branch_id),
                )
                conn.execute(
                    "UPDATE projects SET updated_at = ? WHERE tenant_id = ? AND project_id = ?",
                    (now, tenant_id, project_id),
                )
            return BranchState(
                branch_id=branch_id,
                head_rev_sha256=rev_sha256,
                protected=bool(protected_main),
            )

        return await self.write(_op)

    async def list_branches(self, tenant_id: str, project_id: str) -> list[BranchState]:
        def _q(conn: apsw.Connection) -> list[BranchState]:
            rows = conn.execute(
                """
                SELECT branch_id, head_rev_sha256, protected, lease_owner, lease_expires_at_utc
                FROM branches
                WHERE tenant_id = ? AND project_id = ?
                ORDER BY branch_id ASC
                """,
                (tenant_id, project_id),
            ).fetchall()
            return [
                BranchState(
                    branch_id=str(r[0]),
                    head_rev_sha256=str(r[1]),
                    protected=bool(r[2]),
                    lease_owner=r[3],
                    lease_expires_at_utc=r[4],
                )
                for r in rows
            ]

        return await self.read(_q)

    async def get_branch_state(self, tenant_id: str, project_id: str, branch_id: str) -> BranchState:
        def _q(conn: apsw.Connection) -> BranchState:
            row = conn.execute(
                "SELECT branch_id, head_rev_sha256, protected, lease_owner, lease_expires_at_utc FROM branches WHERE tenant_id=? AND project_id=? AND branch_id=?",
                (tenant_id, project_id, branch_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"Branch not found: {branch_id}")
            return BranchState(
                branch_id=str(row[0]),
                head_rev_sha256=str(row[1]),
                protected=bool(row[2]),
                lease_owner=row[3],
                lease_expires_at_utc=row[4],
            )

        return await self.read(_q)

    async def get_commit_payload(self, rev_sha256: str) -> bytes | None:
        def _q(conn: apsw.Connection) -> bytes | None:
            row = conn.execute(
                "SELECT payload_zstd FROM dag_commits WHERE rev_sha256 = ?",
                (rev_sha256,),
            ).fetchone()
            return bytes(row[0]) if row is not None else None

        return await self.read(_q)

    async def verify_audit_chain(self, project_id: str | None = None) -> tuple[bool, int]:
        def _q(conn: apsw.Connection) -> tuple[bool, int]:
            rows = conn.execute(
                """
                SELECT seq_no, event_id, tenant_id, project_id, branch_id, rev_sha256,
                       parent_rev_sha256, actor_type, actor_sub, agent_model_id, tool_name,
                       args_sha256, diff_sha256, verifier_score_json, decision, ts_utc,
                       prev_event_hash, event_hash, signature_b64
                FROM audit_events
                ORDER BY seq_no ASC
                """
            ).fetchall()
            expected_prev = "0" * 64
            count = 0
            for r in rows:
                payload = {
                    "event_id": r[1],
                    "tenant_id": r[2],
                    "project_id": r[3],
                    "branch_id": r[4],
                    "rev_sha256": r[5],
                    "parent_rev_sha256": r[6],
                    "actor_type": r[7],
                    "actor_sub": r[8],
                    "agent_model_id": r[9],
                    "tool_name": r[10],
                    "args_sha256": r[11],
                    "diff_sha256": r[12],
                    "verifier_score_tuple": json.loads(r[13]),
                    "decision": r[14],
                    "ts_utc": r[15],
                    "prev_event_hash": r[16],
                }
                if r[16] != expected_prev:
                    return False, count
                canon = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
                calc_hash = hashlib.sha256(canon).hexdigest()
                if calc_hash != r[17]:
                    return False, count
                try:
                    self.verify_key.verify(base64.b64decode(r[18]), calc_hash.encode("ascii"))
                except (InvalidSignature, ValueError):
                    return False, count
                expected_prev = r[17]
                if project_id is None or r[3] == project_id:
                    count += 1
            return True, count

        return await self.read(_q)
