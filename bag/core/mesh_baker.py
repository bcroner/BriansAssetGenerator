from __future__ import annotations
import numpy as np
import trimesh
import xatlas
from PIL import Image
from skimage.measure import marching_cubes
from bag.rigging.auto_rigger import inject_gltf_skin_and_animations

def extract_and_bake_glb(
    sdf: np.ndarray,
    color_volume: np.ndarray,
    output_path: str,
    texture_size: int = 1024,
    auto_rig: bool = False,
    rig_type: str = "humanoid",
):
    res = sdf.shape[0]
    level = 0.0
    if not (sdf.min() < level < sdf.max()):
        level = float(np.median(sdf))

    verts, faces, normals, _ = marching_cubes(sdf, level=level, spacing=(2.0 / res, 2.0 / res, 2.0 / res))
    verts -= 1.0

    idx = np.clip(((verts + 1.0) * 0.5 * (res - 1)).astype(np.int32), 0, res - 1)
    vert_colors = np.clip(color_volume[idx[:, 0], idx[:, 1], idx[:, 2]] * 255.0, 0, 255).astype(np.uint8)

    vmapping, indices, uvs = xatlas.parametrize(verts.astype(np.float32), faces.astype(np.uint32))
    remapped_verts = verts[vmapping]
    remapped_colors = vert_colors[vmapping]

    tex = np.zeros((texture_size, texture_size, 3), dtype=np.uint8)
    tex[:] = remapped_colors.mean(axis=0).astype(np.uint8)
    px = np.clip((uvs[:, 0] * (texture_size - 1)).astype(np.int32), 0, texture_size - 1)
    py = np.clip(((1.0 - uvs[:, 1]) * (texture_size - 1)).astype(np.int32), 0, texture_size - 1)
    tex[py, px] = remapped_colors

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(tex),
        metallicFactor=0.05,
        roughnessFactor=0.65,
    )
    mesh = trimesh.Trimesh(
        vertices=remapped_verts,
        faces=indices,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
        process=False,
    )
    mesh.export(output_path)

    if auto_rig:
        inject_gltf_skin_and_animations(output_path, remapped_verts, rig_type=rig_type)

    return output_path
