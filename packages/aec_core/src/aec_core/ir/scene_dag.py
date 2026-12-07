"""Content-Addressable Scene DAG with Zstd Keyframe/Delta Compression & 3-Way Semantic Merge."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import zstandard as zstd

from aec_core.ir.schema import BranchState, RealizedBIM, SceneDiffResult

KEYFRAME_INTERVAL = 20


def canonical_bim_bytes(bim: RealizedBIM) -> bytes:
    data = bim.model_dump(mode="json")
    data["rev_sha256"] = ""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def compute_rev_sha256(bim: RealizedBIM) -> str:
    return hashlib.sha256(canonical_bim_bytes(bim)).hexdigest()


def _compute_dict_delta(old_d: dict[str, Any], new_d: dict[str, Any]) -> dict[str, Any]:
    """Compact structural delta encoding modified/added/removed top-level & nested entity keys."""
    set_fields: dict[str, Any] = {}
    del_fields: list[str] = []
    for k, new_val in new_d.items():
        if k == "rev_sha256":
            continue
        if k not in old_d:
            set_fields[k] = new_val
        elif old_d[k] != new_val:
            if isinstance(old_d[k], dict) and isinstance(new_val, dict):
                sub_set: dict[str, Any] = {}
                sub_del: list[str] = []
                for sk, sv in new_val.items():
                    if sk not in old_d[k] or old_d[k][sk] != sv:
                        sub_set[sk] = sv
                for sk in old_d[k]:
                    if sk not in new_val:
                        sub_del.append(sk)
                set_fields[k] = {"__dict_patch__": True, "set": sub_set, "del": sub_del}
            else:
                set_fields[k] = new_val
    for k in old_d:
        if k != "rev_sha256" and k not in new_d:
            del_fields.append(k)
    return {"set": set_fields, "del": del_fields}


def _apply_dict_delta(base_d: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    out = dict(base_d)
    for k in delta.get("del", []):
        out.pop(k, None)
    for k, val in delta.get("set", {}).items():
        if isinstance(val, dict) and val.get("__dict_patch__"):
            sub = dict(out.get(k) or {})
            for sk in val.get("del", []):
                sub.pop(sk, None)
            for sk, sv in val.get("set", {}).items():
                sub[sk] = sv
            out[k] = sub
        else:
            out[k] = val
    return out


class InMemorySceneDAG:
    """Fast in-memory content-addressable Scene DAG with Zstd snapshots/deltas & 3-way merge."""

    def __init__(self, initial_bim: RealizedBIM, branch_id: str = "main", protected: bool = False) -> None:
        self._zcomp = zstd.ZstdCompressor(level=3)
        self._zdecomp = zstd.ZstdDecompressor()
        self._commits: dict[str, tuple[str, str | None, bool, bytes]] = {}
        self._depths: dict[str, int] = {}
        self.branches: dict[str, BranchState] = {}

        rev = compute_rev_sha256(initial_bim)
        bim_copy = initial_bim.model_copy(update={"rev_sha256": rev, "branch_id": branch_id})
        raw = json.dumps(bim_copy.model_dump(mode="json"), separators=(",", ":")).encode("utf-8")
        self._commits[rev] = ("", None, True, self._zcomp.compress(raw))
        self._depths[rev] = 0
        self.branches[branch_id] = BranchState(
            branch_id=branch_id,
            head_rev_sha256=rev,
            protected=protected,
        )

    def get_bim(self, rev_sha256: str) -> RealizedBIM:
        if rev_sha256 not in self._commits:
            raise KeyError(f"Unknown revision: {rev_sha256}")
        chain: list[tuple[bool, bytes]] = []
        cur = rev_sha256
        while cur:
            parent, _, is_kf, payload = self._commits[cur]
            chain.append((is_kf, payload))
            if is_kf:
                break
            cur = parent
        chain.reverse()
        _, kf_bytes = chain[0]
        state_d = json.loads(self._zdecomp.decompress(kf_bytes))
        for _, d_bytes in chain[1:]:
            delta = json.loads(self._zdecomp.decompress(d_bytes))
            state_d = _apply_dict_delta(state_d, delta)
        state_d["rev_sha256"] = rev_sha256
        return RealizedBIM.model_validate(state_d)

    def commit(
        self,
        branch_id: str,
        next_bim: RealizedBIM,
        *,
        expected_rev_sha256: str | None = None,
        second_parent: str | None = None,
    ) -> SceneDiffResult:
        if branch_id not in self.branches:
            raise KeyError(f"Unknown branch: {branch_id}")
        br = self.branches[branch_id]
        if expected_rev_sha256 is not None and br.head_rev_sha256 != expected_rev_sha256:
            raise ValueError(
                f"CAS mismatch on branch '{branch_id}': expected {expected_rev_sha256}, current {br.head_rev_sha256}"
            )
        parent_rev = br.head_rev_sha256
        prev_bim = self.get_bim(parent_rev)
        new_rev = compute_rev_sha256(next_bim)
        bim_stamped = next_bim.model_copy(update={"rev_sha256": new_rev, "branch_id": branch_id})

        depth = self._depths.get(parent_rev, 0) + 1
        is_kf = (depth % KEYFRAME_INTERVAL == 0) or (second_parent is not None)
        if new_rev not in self._commits:
            if is_kf:
                raw = json.dumps(bim_stamped.model_dump(mode="json"), separators=(",", ":")).encode("utf-8")
                blob = self._zcomp.compress(raw)
            else:
                delta = _compute_dict_delta(prev_bim.model_dump(mode="json"), bim_stamped.model_dump(mode="json"))
                blob = self._zcomp.compress(json.dumps(delta, separators=(",", ":")).encode("utf-8"))
            self._commits[new_rev] = (parent_rev, second_parent, is_kf, blob)
            self._depths[new_rev] = depth

        br.head_rev_sha256 = new_rev
        return self.diff(parent_rev, new_rev)

    def create_branch(self, new_branch_id: str, from_rev_sha256: str, *, protected: bool = False) -> BranchState:
        if from_rev_sha256 not in self._commits:
            raise KeyError(f"Unknown base revision: {from_rev_sha256}")
        br = BranchState(branch_id=new_branch_id, head_rev_sha256=from_rev_sha256, protected=protected)
        self.branches[new_branch_id] = br
        return br

    def rollback(self, branch_id: str, target_rev_sha256: str) -> RealizedBIM:
        if branch_id not in self.branches:
            raise KeyError(f"Unknown branch: {branch_id}")
        if target_rev_sha256 not in self._commits:
            raise KeyError(f"Unknown revision: {target_rev_sha256}")
        self.branches[branch_id].head_rev_sha256 = target_rev_sha256
        return self.get_bim(target_rev_sha256)

    def diff(self, rev_a: str, rev_b: str) -> SceneDiffResult:
        a = self.get_bim(rev_a)
        b = self.get_bim(rev_b)
        added: list[str] = []
        modified: list[str] = []
        removed: list[str] = []
        for field in (
            "levels",
            "spaces",
            "walls",
            "openings",
            "columns",
            "cores",
            "roofs",
            "curtain_walls",
            "ramps",
            "slab_voids",
            "furniture",
            "exterior_features",
            "lighting",
            "mep_runs",
            "room_interiors",
            "rationales",
        ):
            da = getattr(a, field)
            db = getattr(b, field)
            for k in db:
                if k not in da:
                    added.append(f"{field}:{k}")
                elif da[k] != db[k]:
                    modified.append(f"{field}:{k}")
            for k in da:
                if k not in db:
                    removed.append(f"{field}:{k}")
        return SceneDiffResult(
            base_rev_id=rev_a,
            head_rev_id=rev_b,
            committed=True,
            added_elements=added,
            modified_elements=modified,
            removed_elements=removed,
            tier1_audit=b.last_audit,
        )

    def _ancestors(self, rev: str) -> list[str]:
        seen: list[str] = []
        cur = rev
        while cur:
            seen.append(cur)
            cur = self._commits[cur][0]
        return seen

    def find_lca(self, rev_a: str, rev_b: str) -> str:
        anc_a = set(self._ancestors(rev_a))
        for r in self._ancestors(rev_b):
            if r in anc_a:
                return r
        return self._ancestors(rev_a)[-1]

    def merge_branch(
        self,
        source_branch: str,
        target_branch: str,
    ) -> tuple[bool, SceneDiffResult, list[str]]:
        """3-way LCA semantic merge on entity collections; rejects overlapping entity conflicts."""
        src_rev = self.branches[source_branch].head_rev_sha256
        tgt_rev = self.branches[target_branch].head_rev_sha256
        lca_rev = self.find_lca(src_rev, tgt_rev)
        base = self.get_bim(lca_rev)
        src = self.get_bim(src_rev)
        tgt = self.get_bim(tgt_rev)

        merged_dict = tgt.model_dump(mode="json")
        conflicts: list[str] = []
        for coll in (
            "levels",
            "spaces",
            "walls",
            "openings",
            "columns",
            "cores",
            "roofs",
            "curtain_walls",
            "ramps",
            "slab_voids",
            "furniture",
            "exterior_features",
            "lighting",
            "mep_runs",
            "room_interiors",
            "rationales",
        ):
            b_map = getattr(base, coll)
            s_map = getattr(src, coll)
            t_map = getattr(tgt, coll)
            out_map = dict(merged_dict[coll])

            all_keys = set(b_map.keys()) | set(s_map.keys()) | set(t_map.keys())
            for k in sorted(all_keys):
                bv, sv, tv = b_map.get(k), s_map.get(k), t_map.get(k)
                if sv == bv:
                    continue
                if tv == bv or tv == sv:
                    if sv is None:
                        out_map.pop(k, None)
                    else:
                        out_map[k] = sv.model_dump(mode="json")
                else:
                    conflicts.append(f"{coll}:{k}")
            merged_dict[coll] = out_map

        if conflicts:
            return False, self.diff(tgt_rev, src_rev), conflicts

        merged_bim = RealizedBIM.model_validate(merged_dict)
        res = self.commit(target_branch, merged_bim, expected_rev_sha256=tgt_rev, second_parent=src_rev)
        return True, res, []

    def list_branch_history(self, branch_id: str, limit: int = 60) -> list[str]:
        """Return ordered revision SHA-256 history (newest first) for a branch."""
        if branch_id not in self.branches:
            raise KeyError(f"Unknown branch: {branch_id}")
        head = self.branches[branch_id].head_rev_sha256
        return self._ancestors(head)[:limit]

    def has_revision(self, rev_sha256: str) -> bool:
        return rev_sha256 in self._commits
