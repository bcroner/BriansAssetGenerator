from __future__ import annotations
import numpy as np
import trimesh

HUMANOID_BONES = [
    ("Hips", None, (0.0, 0.50, 0.0)),
    ("Spine", "Hips", (0.0, 0.62, 0.0)),
    ("Chest", "Spine", (0.0, 0.75, 0.0)),
    ("Head", "Chest", (0.0, 0.90, 0.0)),
    ("LeftArm", "Chest", (-0.25, 0.78, 0.0)),
    ("RightArm", "Chest", (0.25, 0.78, 0.0)),
    ("LeftLeg", "Hips", (-0.12, 0.25, 0.0)),
    ("RightLeg", "Hips", (0.12, 0.25, 0.0)),
]

def compute_heat_skin_weights(vertices: np.ndarray) -> tuple[list[dict], np.ndarray, np.ndarray]:
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-5)

    joints = []
    joint_positions = []
    for idx, (name, parent_name, rel_pos) in enumerate(HUMANOID_BONES):
        rel_shifted = np.array([rel_pos[0] + 0.5, rel_pos[1], rel_pos[2] + 0.5], dtype=np.float32)
        world_pos = vmin + rel_shifted * span
        joint_positions.append(world_pos)
        joints.append({
            "index": idx,
            "name": name,
            "parent": parent_name,
            "position": world_pos.tolist(),
        })

    j_arr = np.array(joint_positions, dtype=np.float32)
    dists = np.linalg.norm(vertices[:, None, :] - j_arr[None, :, :], axis=-1)
    inv_weights = 1.0 / np.maximum(dists ** 3, 1e-6)

    top4_idx = np.argsort(-inv_weights, axis=1)[:, :4]
    top4_val = np.take_along_axis(inv_weights, top4_idx, axis=1)
    top4_val /= np.sum(top4_val, axis=1, keepdims=True)

    return joints, top4_idx.astype(np.uint16), top4_val.astype(np.float32)

def attach_rig_metadata(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    joints, bone_indices, bone_weights = compute_heat_skin_weights(mesh.vertices)
    mesh.metadata["bag_skeleton"] = {
        "rig_type": "humanoid_8_bone",
        "joints": joints,
        "vertex_count": int(len(mesh.vertices)),
    }
    mesh.vertex_attributes["JOINTS_0"] = bone_indices
    mesh.vertex_attributes["WEIGHTS_0"] = bone_weights
    return mesh