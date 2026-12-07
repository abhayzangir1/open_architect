"""SHA-256 Content-Addressed Storage (CAS) Binary Store & Range Streaming."""
from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path


class CasBlobStore:
    """Atomic, content-addressed binary store for meshes, textures, EPWs, and renders."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)
        self.blobs_dir = self.root_dir / "blobs" / "sha256"
        self.blobs_dir.mkdir(parents=True, exist_ok=True)

    def _blob_path(self, digest: str) -> Path:
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA-256 digest: {digest}")
        return self.blobs_dir / digest[:2] / digest[2:4] / digest

    def put_bytes(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        target = self._blob_path(digest)
        if target.exists():
            return digest
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        return digest

    def get_bytes(self, digest: str) -> bytes:
        path = self._blob_path(digest)
        if not path.exists():
            raise FileNotFoundError(f"Missing CAS blob: {digest}")
        return path.read_bytes()

    def exists(self, digest: str) -> bool:
        return self._blob_path(digest).exists()

    def size_bytes(self, digest: str) -> int:
        path = self._blob_path(digest)
        if not path.exists():
            raise FileNotFoundError(f"Missing CAS blob: {digest}")
        return path.stat().st_size

    def read_range(self, digest: str, start: int = 0, end: int | None = None, chunk_size: int = 65536) -> Iterator[bytes]:
        path = self._blob_path(digest)
        if not path.exists():
            raise FileNotFoundError(f"Missing CAS blob: {digest}")
        total = path.stat().st_size
        stop = total if end is None else min(total, end + 1)
        pos = max(0, start)
        with open(path, "rb") as f:
            f.seek(pos)
            while pos < stop:
                to_read = min(chunk_size, stop - pos)
                chunk = f.read(to_read)
                if not chunk:
                    break
                pos += len(chunk)
                yield chunk

    def sweep_unreferenced(self, keep_digests: set[str]) -> int:
        """Mark-and-sweep GC removing unreferenced blobs while preserving reachable digests."""
        removed = 0
        if not self.blobs_dir.exists():
            return 0
        for p in self.blobs_dir.rglob("*"):
            if p.is_file() and p.suffix != ".tmp" and p.name not in keep_digests:
                p.unlink(missing_ok=True)
                removed += 1
        return removed
