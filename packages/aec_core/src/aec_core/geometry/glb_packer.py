"""Clean-Room <10ms Binary GLB 2.0 Packer over Manifold3D NumPy Mesh Buffers."""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GlbMeshInput:
    name: str
    vertices_m: np.ndarray  # (N, 3) float32 in glTF Y-up meters
    indices: np.ndarray  # (M, 3) or (3*M,) uint32
    base_color_rgba: tuple[float, float, float, float] = (0.9, 0.88, 0.84, 1.0)
    metallic: float = 0.05
    roughness: float = 0.72


def pack_meshes_to_glb(meshes: list[GlbMeshInput]) -> bytes:
    """Serialize list of GlbMeshInput directly to glTF 2.0 binary (.glb) without trimesh import cost."""
    bin_buf = bytearray()
    buffer_views: list[dict] = []
    accessors: list[dict] = []
    materials: list[dict] = []
    gltf_meshes: list[dict] = []
    nodes: list[dict] = []

    def _append_aligned(raw: bytes) -> tuple[int, int]:
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        offset = len(bin_buf)
        bin_buf.extend(raw)
        return offset, len(raw)

    for idx, item in enumerate(meshes):
        verts = np.ascontiguousarray(item.vertices_m, dtype=np.float32)
        inds = np.ascontiguousarray(item.indices.reshape(-1), dtype=np.uint32)
        if len(verts) == 0 or len(inds) == 0:
            continue

        vmin = verts.min(axis=0).tolist()
        vmax = verts.max(axis=0).tolist()
        v_off, v_len = _append_aligned(verts.tobytes())
        v_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": v_off, "byteLength": v_len, "target": 34962})
        v_acc = len(accessors)
        accessors.append(
            {
                "bufferView": v_bv,
                "componentType": 5126,  # FLOAT
                "count": len(verts),
                "type": "VEC3",
                "min": [float(x) for x in vmin],
                "max": [float(x) for x in vmax],
            }
        )

        i_off, i_len = _append_aligned(inds.tobytes())
        i_bv = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": i_off, "byteLength": i_len, "target": 34963})
        i_acc = len(accessors)
        accessors.append(
            {
                "bufferView": i_bv,
                "componentType": 5125,  # UNSIGNED_INT
                "count": len(inds),
                "type": "SCALAR",
            }
        )

        mat_idx = len(materials)
        materials.append(
            {
                "name": f"mat_{idx}_{item.name}",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [float(c) for c in item.base_color_rgba],
                    "metallicFactor": float(item.metallic),
                    "roughnessFactor": float(item.roughness),
                },
            }
        )
        mesh_idx = len(gltf_meshes)
        gltf_meshes.append(
            {
                "name": item.name,
                "primitives": [{"attributes": {"POSITION": v_acc}, "indices": i_acc, "material": mat_idx}],
            }
        )
        nodes.append({"name": item.name, "mesh": mesh_idx})

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf_doc = {
        "asset": {"version": "2.0", "generator": "agentic-aec-studio-glb-packer"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
    }
    json_bytes = bytearray(json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8"))
    while len(json_bytes) % 4 != 0:
        json_bytes.extend(b" ")

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    out = bytearray()
    out.extend(struct.pack("<III", 0x46546C67, 2, total_len))  # 'glTF', v2
    out.extend(struct.pack("<II", len(json_bytes), 0x4E4F534A))  # JSON chunk
    out.extend(json_bytes)
    out.extend(struct.pack("<II", len(bin_buf), 0x004E4942))  # BIN chunk
    out.extend(bin_buf)
    return bytes(out)
