"""Deterministic Semantic Slug <-> UUID Bidirectional Registry."""
from __future__ import annotations

import re
import uuid
from collections.abc import Iterable

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def normalize_slug(raw: str) -> str:
    cleaned = _SLUG_CLEAN_RE.sub("_", raw.strip().lower()).strip("_")
    return cleaned or "elem"


class SemanticSlugRegistry:
    """Maintains deterministic, human/LLM-readable IDs mapped 1:1 to canonical UUIDs."""

    def __init__(self, initial_map: dict[str, str] | None = None) -> None:
        self._slug_to_uid: dict[str, str] = dict(initial_map or {})
        self._uid_to_slug: dict[str, str] = {v: k for k, v in self._slug_to_uid.items()}

    def register(self, preferred_slug: str, existing_uid: str | None = None) -> tuple[str, str]:
        """Register or resolve a unique deterministic semantic slug and UUID."""
        base = normalize_slug(preferred_slug)
        if existing_uid and existing_uid in self._uid_to_slug:
            return self._uid_to_slug[existing_uid], existing_uid

        slug = base
        idx = 2
        while slug in self._slug_to_uid:
            if existing_uid and self._slug_to_uid[slug] == existing_uid:
                return slug, existing_uid
            slug = f"{base}_{idx}"
            idx += 1

        uid = existing_uid or str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aec.studio/{slug}"))
        self._slug_to_uid[slug] = uid
        self._uid_to_slug[uid] = slug
        return slug, uid

    def resolve_uid(self, slug_or_uid: str) -> str:
        if slug_or_uid in self._slug_to_uid:
            return self._slug_to_uid[slug_or_uid]
        if slug_or_uid in self._uid_to_slug:
            return slug_or_uid
        raise KeyError(f"Unknown semantic element reference: {slug_or_uid}")

    def resolve_slug(self, uid_or_slug: str) -> str:
        if uid_or_slug in self._uid_to_slug:
            return self._uid_to_slug[uid_or_slug]
        if uid_or_slug in self._slug_to_uid:
            return uid_or_slug
        raise KeyError(f"Unknown element UUID: {uid_or_slug}")

    def export_map(self) -> dict[str, str]:
        return dict(sorted(self._slug_to_uid.items()))

    def prune_unused(self, active_uids: Iterable[str]) -> None:
        keep = set(active_uids)
        self._slug_to_uid = {s: u for s, u in self._slug_to_uid.items() if u in keep}
        self._uid_to_slug = {u: s for s, u in self._slug_to_uid.items()}
