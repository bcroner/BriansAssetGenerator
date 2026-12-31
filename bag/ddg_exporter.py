"""
BriansAssetGenerator — Discrete Differential Geometry (DEC) & BriansDB (.bdb / BDB1) Exporter
Computes barycentric dual vertex areas (Hodge star_0), cotangent edge weights (Hodge star_1),
and mean curvature magnitudes, and packs delta-encoded 3D manifolds into .bdb archives.

BriansGameEngine runs bag/cif_importer.py with the system python3, outside any virtualenv, so
this module must keep working with the standard library alone. NumPy is used only when present.
"""

import math
import struct
from array import array
from typing import Dict, List, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # plain system python3
    np = None  # type: ignore[assignment]

Vec3 = Tuple[float, float, float]
Tri = Tuple[int, int, int]

BDB_DDG_MAGIC = 0x31424442  # "BDB1"
STREAM_TYPE_DDG_MANIFOLD = 0x0044
BDB_FLAG_DELTA_ENCODED = 0x0001
BDB_FLAG_COTAN_WEIGHTS = 0x0002
BDB_FLAG_ATOMIC_NUMBERS = 0x0004

# Matches BdbDdgHeader in BWGFGraphics/include/ddg_bdb_adapter.hpp (44 bytes)
BDB_HEADER = struct.Struct("<IHHIII6f")

# sin(angle) below this counts as a degenerate corner and contributes no cotangent
_MIN_SIN = 1e-6
_MIN_AREA = 1e-12


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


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
    # Relative test: fine meshes have tiny but perfectly healthy triangles
    return (_dot(u, v) / s) if s > _MIN_SIN * _norm(u) * _norm(v) else 0.0


def compute_ddg_manifold(vertices: Sequence[Vec3], faces: Sequence[Tri]) -> Dict[str, object]:
    if np is not None and len(faces) > 256:
        return _compute_numpy(vertices, faces)
    return _compute_python(vertices, faces)


def _compute_python(vertices: Sequence[Vec3], faces: Sequence[Tri]) -> Dict[str, object]:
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

    lap = [[0.0, 0.0, 0.0] for _ in range(nv)]
    cotan_edges: List[Tuple[int, int, float]] = []
    for (u, v), w in sorted(edge_weights.items()):
        cotan_edges.append((u, v, w))
        for k in range(3):
            d = w * (vertices[v][k] - vertices[u][k])
            lap[u][k] += d
            lap[v][k] -= d

    mean_curvature = [
        _norm(tuple(lap[i])) / (2.0 * max(_MIN_AREA, dual_areas[i])) for i in range(nv)
    ]
    return {
        "vertices": [tuple(v) for v in vertices],
        "faces": [tuple(f) for f in faces],
        "dual_vertex_areas": dual_areas,
        "cotan_edges": cotan_edges,
        "mean_curvature": mean_curvature,
    }


def _compute_numpy(vertices: Sequence[Vec3], faces: Sequence[Tri]) -> Dict[str, object]:
    """Vectorised twin of _compute_python; same results, usable on 256^3 marching-cubes output."""
    V = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    nv = len(V)

    P = V[F]
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    dual = np.bincount(F.ravel(), weights=np.repeat(area / 3.0, 3), minlength=nv)

    keys, weights = [], []
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        a, b = P[:, i] - P[:, k], P[:, j] - P[:, k]
        s = np.linalg.norm(np.cross(a, b), axis=1)
        ok = s > _MIN_SIN * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        cot = np.zeros(len(F))
        np.divide(np.einsum("ij,ij->i", a, b), s, out=cot, where=ok)
        lo, hi = np.minimum(F[:, i], F[:, j]), np.maximum(F[:, i], F[:, j])
        keys.append(lo * nv + hi)
        weights.append(0.5 * cot)

    uniq, inverse = np.unique(np.concatenate(keys), return_inverse=True)
    w = np.bincount(inverse.ravel(), weights=np.concatenate(weights), minlength=len(uniq))
    u, v = uniq // nv, uniq % nv

    diff = (V[v] - V[u]) * w[:, None]
    lap = np.stack(
        [np.bincount(u, diff[:, k], nv) - np.bincount(v, diff[:, k], nv) for k in range(3)], axis=1
    )
    curvature = np.linalg.norm(lap, axis=1) / (2.0 * np.maximum(_MIN_AREA, dual))
    return {
        "vertices": list(map(tuple, V.tolist())),
        "faces": list(map(tuple, F.tolist())),
        "dual_vertex_areas": dual.tolist(),
        "cotan_edges": list(zip(u.tolist(), v.tolist(), w.tolist())),
        "mean_curvature": curvature.tolist(),
    }


def _delta_encode(verts: Sequence[Vec3]) -> bytes:
    """
    Float32 deltas measured from what the reader will have accumulated so far, not from the
    exact previous vertex. The engine sums deltas in float32, so rounding would otherwise drift
    along the stream. The byte layout is unchanged.
    """
    pack, unpack = struct.Struct("<3f").pack, struct.Struct("<3f").unpack
    out = []
    ax = ay = az = 0.0
    for x, y, z in verts:
        raw = pack(x - ax, y - ay, z - az)
        dx, dy, dz = unpack(raw)
        ax, ay, az = unpack(pack(ax + dx, ay + dy, az + dz))
        out.append(raw)
    return b"".join(out)


def export_ddg_to_bdb(manifold: Dict[str, object], out_path: str, atomic_numbers: Sequence[int] = ()) -> bytes:
    verts: List[Vec3] = manifold["vertices"]  # type: ignore[assignment]
    faces: List[Tri] = manifold["faces"]  # type: ignore[assignment]
    edges: List[Tuple[int, int, float]] = manifold["cotan_edges"]  # type: ignore[assignment]

    if len(verts):
        xs, ys, zs = zip(*verts)
        bbox = (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))
    else:
        bbox = (0.0,) * 6

    z_list = list(atomic_numbers) or list(manifold.get("atomic_numbers", ()))  # type: ignore[call-overload]
    if z_list and len(z_list) != len(verts):
        raise ValueError(f"atomic_numbers has {len(z_list)} entries for {len(verts)} vertices")
    flags = BDB_FLAG_DELTA_ENCODED | BDB_FLAG_COTAN_WEIGHTS
    if z_list:
        flags |= BDB_FLAG_ATOMIC_NUMBERS

    chunks = [
        BDB_HEADER.pack(
            BDB_DDG_MAGIC, STREAM_TYPE_DDG_MANIFOLD, flags, len(verts), len(faces), len(edges), *bbox
        ),
        _delta_encode(verts),
    ]
    tri, edge = struct.Struct("<3I").pack, struct.Struct("<IIf").pack
    chunks.extend(tri(*f) for f in faces)
    chunks.extend(edge(*e) for e in edges)
    if z_list:
        chunks.append(bytes(max(0, min(255, int(z))) for z in z_list))

    blob = b"".join(chunks)
    with open(out_path, "wb") as f_out:
        f_out.write(blob)
    return blob


def load_bdb(path: str) -> Dict[str, object]:
    """Read a BDB1 DDG archive the way the engine does (float32 accumulation)."""
    with open(path, "rb") as f_in:
        blob = f_in.read()
    if len(blob) < BDB_HEADER.size:
        raise ValueError("BDB1 archive is smaller than its 44-byte header")
    magic, stream, flags, nv, nf, ne, *bbox = BDB_HEADER.unpack_from(blob)
    if magic != BDB_DDG_MAGIC or stream != STREAM_TYPE_DDG_MANIFOLD:
        raise ValueError("Not a BDB1 DDG manifold archive")
    has_z = bool(flags & BDB_FLAG_ATOMIC_NUMBERS)
    if len(blob) < BDB_HEADER.size + 12 * (nv + nf + ne) + (nv if has_z else 0):
        raise ValueError("Truncated BDB1 archive")

    off = BDB_HEADER.size
    verts: List[Vec3] = []
    acc = array("f", (0.0, 0.0, 0.0))
    for d in struct.iter_unpack("<3f", blob[off:off + 12 * nv]):
        for k in range(3):
            acc[k] = acc[k] + d[k]
        verts.append((acc[0], acc[1], acc[2]))
    off += 12 * nv
    faces = list(struct.iter_unpack("<3I", blob[off:off + 12 * nf]))
    off += 12 * nf
    edges = list(struct.iter_unpack("<IIf", blob[off:off + 12 * ne]))
    off += 12 * ne
    return {
        "flags": flags,
        "vertices": verts,
        "faces": faces,
        "cotan_edges": edges,
        "atomic_numbers": list(blob[off:off + nv]) if has_z else [],
        "bbox_min": tuple(bbox[:3]),
        "bbox_max": tuple(bbox[3:]),
    }
