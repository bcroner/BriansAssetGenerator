"""
BriansAssetGenerator — Discrete Differential Geometry (DEC) & BriansDB (.bdb / BDB1) Exporter
Computes dual Voronoi vertex areas (Hodge star_0), cotangent edge weights (Hodge star_1),
and mean curvature magnitudes, and packs delta-encoded 3D manifolds into .bdb archives.
"""

import math
import struct
from typing import Dict, List, Sequence, Tuple

Vec3 = Tuple[float, float, float]
Tri = Tuple[int, int, int]

BDB_DDG_MAGIC = 0x31424442  # "BDB1"
STREAM_TYPE_DDG_MANIFOLD = 0x0044
BDB_FLAG_ATOMIC_NUMBERS = 0x0004

def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])

def _scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)

def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )

def _norm(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))

def _cotan(u: Vec3, v: Vec3) -> float:
    s = _norm(_cross(u, v))
    return (_dot(u, v) / s) if s > 1e-6 else 0.0

def compute_ddg_manifold(vertices: Sequence[Vec3], faces: Sequence[Tri]) -> Dict[str, object]:
    nv = len(vertices)
    dual_areas = [0.0] * nv
    edge_weights: Dict[Tuple[int, int], float] = {}

    for i0, i1, i2 in faces:
        p0, p1, p2 = vertices[i0], vertices[i1], vertices[i2]
        area = 0.5 * _norm(_cross(_sub(p1, p0), _sub(p2, p0)))
        for idx in (i0, i1, i2):
            dual_areas[idx] += area / 3.0

        c0 = _cotan(_sub(p1, p0), _sub(p2, p0))
        c1 = _cotan(_sub(p2, p1), _sub(p0, p1))
        c2 = _cotan(_sub(p0, p2), _sub(p1, p2))

        for u, v, w in ((i1, i2, 0.5 * c0), (i2, i0, 0.5 * c1), (i0, i1, 0.5 * c2)):
            key = (u, v) if u < v else (v, u)
            edge_weights[key] = edge_weights.get(key, 0.0) + w

    laplacian_x: List[Vec3] = [(0.0, 0.0, 0.0)] * nv
    cotan_edges: List[Tuple[int, int, float]] = []
    for (u, v), w in sorted(edge_weights.items()):
        cotan_edges.append((u, v, w))
        diff = _sub(vertices[v], vertices[u])
        laplacian_x[u] = _add(laplacian_x[u], _scale(diff, w))
        laplacian_x[v] = _sub(laplacian_x[v], _scale(diff, w))

    mean_curvature = [
        _norm(laplacian_x[i]) / (2.0 * max(1e-6, dual_areas[i]))
        for i in range(nv)
    ]

    return {
        "vertices": list(vertices),
        "faces": list(faces),
        "dual_vertex_areas": dual_areas,
        "cotan_edges": cotan_edges,
        "mean_curvature": mean_curvature,
    }

def export_ddg_to_bdb(manifold: Dict[str, object], out_path: str, atomic_numbers: Sequence[int] = ()) -> bytes:
    verts: List[Vec3] = manifold["vertices"]  # type: ignore[assignment]
    faces: List[Tri] = manifold["faces"]  # type: ignore[assignment]
    edges: List[Tuple[int, int, float]] = manifold["cotan_edges"]  # type: ignore[assignment]

    if verts:
        xs = [v[0] for v in verts]
        ys = [v[1] for v in verts]
        zs = [v[2] for v in verts]
        bmin = (min(xs), min(ys), min(zs))
        bmax = (max(xs), max(ys), max(zs))
    else:
        bmin = bmax = (0.0, 0.0, 0.0)

    # Matches BdbDdgHeader in BWGFGraphics/include/ddg_bdb_adapter.hpp (44 bytes)
    z_list = list(atomic_numbers) if atomic_numbers else list(manifold.get("atomic_numbers", []))  # type: ignore[arg-type]
    has_z = (len(z_list) == len(verts) and len(verts) > 0)
    flags = 0x0003 | (BDB_FLAG_ATOMIC_NUMBERS if has_z else 0)
    header = struct.pack(
        "<IHHIII6f",
        BDB_DDG_MAGIC,
        STREAM_TYPE_DDG_MANIFOLD,
        flags,
        len(verts),
        len(faces),
        len(edges),
        bmin[0], bmin[1], bmin[2],
        bmax[0], bmax[1], bmax[2],
    )

    chunks = [header]
    prev = (0.0, 0.0, 0.0)
    for v in verts:
        chunks.append(struct.pack("<3f", v[0] - prev[0], v[1] - prev[1], v[2] - prev[2]))
        prev = v
    for f in faces:
        chunks.append(struct.pack("<3I", f[0], f[1], f[2]))
    for u, v, w in edges:
        chunks.append(struct.pack("<IIf", u, v, w))

    if has_z:
        chunks.append(struct.pack(f"<{len(z_list)}B", *[max(0, min(255, int(z))) for z in z_list]))
    blob = b"".join(chunks)
    with open(out_path, "wb") as f_out:
        f_out.write(blob)
    return blob
