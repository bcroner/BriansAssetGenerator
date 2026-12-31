"""Isosurface extraction, UV unwrapping, texture baking and GLB export."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, Union

import numpy as np
import trimesh
import xatlas
from PIL import Image
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from skimage.measure import marching_cubes

from bag.ddg_exporter import compute_ddg_manifold, export_ddg_to_bdb
from bag.rigging.auto_rigger import inject_gltf_skin_and_animations

# Maps (N, 3) points in [-1, 1]^3 to (N, 3) RGB in [0, 1]
ColorField = Callable[[np.ndarray], np.ndarray]


def volume_color_field(color_volume: np.ndarray) -> ColorField:
    """Trilinear sampler over a (X, Y, Z, 3) colour grid spanning [-1, 1]^3."""
    shape = np.array(color_volume.shape[:3])

    def sample(points: np.ndarray) -> np.ndarray:
        coords = ((points + 1.0) * 0.5 * (shape - 1)).T
        return np.stack(
            [map_coordinates(color_volume[..., c], coords, order=1, mode="nearest") for c in range(3)],
            axis=1,
        )

    return sample


def extract_surface(sdf: np.ndarray, min_component: float = 0.01) -> tuple[np.ndarray, np.ndarray]:
    """
    Closed, outward-facing surface of the region where sdf < 0, in [-1, 1]^3.
    Pieces with less than `min_component` of the largest piece's faces are dropped as floaters.
    """
    sdf = np.nan_to_num(np.asarray(sdf, dtype=np.float32), nan=1.0, posinf=1e4, neginf=-1e4)
    if not (sdf.min() < 0.0 < sdf.max()):
        raise ValueError("Reconstruction is empty: the volume has no surface crossing.")

    # Pad with an outside value so shapes touching the grid border are still capped
    outside = max(float(np.abs(sdf).max()) * 1e-3, 1e-4)
    padded = np.pad(sdf, 1, constant_values=outside)
    verts, faces, _, _ = marching_cubes(padded, level=0.0, allow_degenerate=False)
    verts = (verts - 1.0) / (np.array(sdf.shape) - 1) * 2.0 - 1.0
    faces = faces.astype(np.int64)

    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    graph = coo_matrix((np.ones(len(edges), dtype=bool), edges.T), shape=(len(verts),) * 2)
    _, label = connected_components(graph, directed=False)
    face_label = label[faces[:, 0]]
    counts = np.bincount(face_label)
    return _compact(verts, faces[counts[face_label] >= min_component * counts.max()])


def _compact(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(faces, return_inverse=True)
    return verts[used], inverse.reshape(-1, 3)


def decimate(verts: np.ndarray, faces: np.ndarray, target_faces: Optional[int]) -> tuple[np.ndarray, np.ndarray]:
    if not target_faces or len(faces) <= target_faces:
        return verts, faces
    import fast_simplification

    v, f = fast_simplification.simplify(
        verts.astype(np.float32), faces.astype(np.int32), target_count=int(target_faces)
    )
    f = np.asarray(f, dtype=np.int64)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    return _compact(np.asarray(v, dtype=np.float64), f)


def rasterize_atlas(uvs: np.ndarray, faces: np.ndarray, size: int, batch: int = 4_000_000):
    """
    Yield (row, col, face, barycentric) for every texel whose centre lies in a UV triangle.
    Row 0 is the top of the image, i.e. v = 1.
    """
    tri = uvs[faces].astype(np.float64)
    px = np.stack([tri[..., 0] * size - 0.5, (1.0 - tri[..., 1]) * size - 0.5], axis=-1)
    lo = np.clip(np.ceil(px.min(axis=1) - 1e-6), 0, size).astype(np.int64)
    hi = np.clip(np.floor(px.max(axis=1) + 1e-6), -1, size - 1).astype(np.int64)
    span = np.maximum(hi - lo + 1, 0)
    n_texels = span[:, 0] * span[:, 1]

    a, e1, e2 = px[:, 0], px[:, 1] - px[:, 0], px[:, 2] - px[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    live = np.flatnonzero((n_texels > 0) & (np.abs(det) > 1e-12))
    batch_id = np.cumsum(n_texels[live]) // batch
    for b in np.unique(batch_id):
        ids = live[batch_id == b]
        n = n_texels[ids]
        face = np.repeat(ids, n)
        local = np.arange(len(face)) - np.repeat(np.cumsum(n) - n, n)
        col = lo[face, 0] + local % span[face, 0]
        row = lo[face, 1] + local // span[face, 0]
        dx, dy = col - a[face, 0], row - a[face, 1]
        w1 = (dx * e2[face, 1] - dy * e2[face, 0]) / det[face]
        w2 = (dy * e1[face, 0] - dx * e1[face, 1]) / det[face]
        bary = np.stack([1.0 - w1 - w2, w1, w2], axis=1)
        inside = (bary >= -1e-6).all(axis=1)
        yield row[inside], col[inside], face[inside], bary[inside]


def bake_texture(
    verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray, color_field: ColorField, size: int
) -> np.ndarray:
    """Evaluate the colour field at the 3D position of every covered texel, then pad the gutters."""
    tex = np.zeros((size, size, 3), dtype=np.float32)
    covered = np.zeros((size, size), dtype=bool)
    for row, col, face, bary in rasterize_atlas(uvs, faces, size):
        points = np.einsum("nk,nkd->nd", bary, verts[faces[face]])
        tex[row, col] = color_field(points)
        covered[row, col] = True
    if not covered.any():  # atlas finer than the texture: fall back to vertex samples
        col = np.clip((uvs[:, 0] * size).astype(int), 0, size - 1)
        row = np.clip(((1.0 - uvs[:, 1]) * size).astype(int), 0, size - 1)
        tex[row, col] = color_field(verts)
        covered[row, col] = True
    nearest = distance_transform_edt(~covered, return_distances=False, return_indices=True)
    return (np.clip(tex[tuple(nearest)], 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def unwrap(verts: np.ndarray, faces: np.ndarray, texture_size: int):
    atlas = xatlas.Atlas()
    atlas.add_mesh(verts.astype(np.float32), faces.astype(np.uint32))
    pack = xatlas.PackOptions()
    pack.padding = 2
    pack.resolution = texture_size
    atlas.generate(pack_options=pack)
    if atlas.atlas_count > 1:  # did not fit one page at that density: let xatlas choose the scale
        return xatlas.parametrize(verts.astype(np.float32), faces.astype(np.uint32))
    return atlas[0]


def bake_mesh_to_glb(
    verts: np.ndarray,
    faces: np.ndarray,
    color_field: ColorField,
    output_path: str,
    texture_size: int = 1024,
    auto_rig: bool = False,
    rig_type: str = "humanoid",
    bdb_output_path: Optional[str] = None,
    target_faces: Optional[int] = None,
) -> str:
    verts, faces = decimate(np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), target_faces)

    # The DEC manifold is exported before UV seams split the vertices
    if bdb_output_path:
        Path(bdb_output_path).parent.mkdir(parents=True, exist_ok=True)
        export_ddg_to_bdb(compute_ddg_manifold(verts, faces), bdb_output_path)

    normals = np.array(trimesh.Trimesh(verts, faces, process=False).vertex_normals)
    vmapping, indices, uvs = unwrap(verts, faces, texture_size)
    seam_verts = verts[vmapping]
    indices = indices.astype(np.int64)
    texture = bake_texture(seam_verts, indices, uvs, color_field, texture_size)

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(texture),
        metallicFactor=0.05,
        roughnessFactor=0.65,
    )
    mesh = trimesh.Trimesh(
        vertices=seam_verts,
        faces=indices,
        vertex_normals=normals[vmapping],
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
        process=False,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    # BriansGameEngine does not generate missing normals, so always write them
    mesh.export(output_path, file_type="glb", include_normals=True)

    if auto_rig:
        inject_gltf_skin_and_animations(output_path, seam_verts, rig_type=rig_type)
    return output_path


def extract_and_bake_glb(
    sdf: np.ndarray,
    color_volume: Union[np.ndarray, ColorField],
    output_path: str,
    texture_size: int = 1024,
    auto_rig: bool = False,
    rig_type: str = "humanoid",
    bdb_output_path: Optional[str] = None,
    target_faces: Optional[int] = None,
) -> str:
    verts, faces = extract_surface(sdf)
    field = color_volume if callable(color_volume) else volume_color_field(color_volume)
    return bake_mesh_to_glb(
        verts, faces, field, output_path,
        texture_size=texture_size, auto_rig=auto_rig, rig_type=rig_type,
        bdb_output_path=bdb_output_path, target_faces=target_faces,
    )
