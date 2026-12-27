from __future__ import annotations
import struct
import numpy as np
import trimesh

HUMANOID_BONES = [
    ("Hips", -1, (0.0, 0.50, 0.0)),
    ("Spine", 0, (0.0, 0.62, 0.0)),
    ("Chest", 1, (0.0, 0.75, 0.0)),
    ("Head", 2, (0.0, 0.90, 0.0)),
    ("LeftArm", 2, (-0.25, 0.78, 0.0)),
    ("RightArm", 2, (0.25, 0.78, 0.0)),
    ("LeftLeg", 0, (-0.12, 0.25, 0.0)),
    ("RightLeg", 0, (0.12, 0.25, 0.0)),
]

def _quat_from_euler_x(rad: float) -> list[float]:
    half = 0.5 * rad
    return [float(np.sin(half)), 0.0, 0.0, float(np.cos(half))]

def compute_skin_data(vertices: np.ndarray) -> dict:
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-5)

    world_positions = []
    for _, _, rel_pos in HUMANOID_BONES:
        rel_shifted = np.array([rel_pos[0] + 0.5, rel_pos[1], rel_pos[2] + 0.5], dtype=np.float32)
        world_positions.append(vmin + rel_shifted * span)
    j_arr = np.array(world_positions, dtype=np.float32)

    # Local joint translations relative to parent
    local_translations = []
    inv_bind_matrices = []
    for idx, (_, parent_idx, _) in enumerate(HUMANOID_BONES):
        if parent_idx < 0:
            local_t = j_arr[idx]
        else:
            local_t = j_arr[idx] - j_arr[parent_idx]
        local_translations.append(local_t.tolist())

        # Column-major 4x4 inverse bind matrix (translation = -world_pos)
        ibm = np.eye(4, dtype=np.float32)
        ibm[:3, 3] = -j_arr[idx]
        inv_bind_matrices.append(ibm.T.flatten())

    dists = np.linalg.norm(vertices[:, None, :] - j_arr[None, :, :], axis=-1)
    inv_weights = 1.0 / np.maximum(dists ** 3, 1e-6)
    top4_idx = np.argsort(-inv_weights, axis=1)[:, :4]
    top4_val = np.take_along_axis(inv_weights, top4_idx, axis=1)
    top4_val /= np.sum(top4_val, axis=1, keepdims=True)

    return {
        "local_translations": local_translations,
        "inv_bind_matrices": np.array(inv_bind_matrices, dtype=np.float32),
        "joints_0": top4_idx.astype(np.uint16),
        "weights_0": top4_val.astype(np.float32),
    }

def inject_gltf_skin_and_animations(glb_path: str, vertices: np.ndarray):
    """Appends a glTF 2.0 skeleton, JOINTS_0/WEIGHTS_0, and Walk + Idle keyframe clips to a .glb file."""
    import pygltflib

    gltf = pygltflib.GLTF2().load(glb_path)
    skin_info = compute_skin_data(vertices)
    blob = bytearray(gltf.binary_blob() or b"")

    def append_buffer(arr: np.ndarray, target: int | None = None) -> int:
        while len(blob) % 4 != 0:
            blob.append(0)
        offset = len(blob)
        raw = arr.tobytes()
        blob.extend(raw)
        bv = pygltflib.BufferView(buffer=0, byteOffset=offset, byteLength=len(raw), target=target)
        gltf.bufferViews.append(bv)
        return len(gltf.bufferViews) - 1

    def add_accessor(bv_idx: int, comp_type: int, count: int, acc_type: str, vmin=None, vmax=None) -> int:
        acc = pygltflib.Accessor(
            bufferView=bv_idx,
            componentType=comp_type,
            count=count,
            type=acc_type,
            min=vmin,
            max=vmax,
        )
        gltf.accessors.append(acc)
        return len(gltf.accessors) - 1

    # 1. Attach JOINTS_0 and WEIGHTS_0 to primary mesh primitive
    prim = gltf.meshes[0].primitives[0]
    v_count = len(vertices)
    j_bv = append_buffer(skin_info["joints_0"], target=34962)
    w_bv = append_buffer(skin_info["weights_0"], target=34962)
    prim.attributes.JOINTS_0 = add_accessor(j_bv, 5123, v_count, "VEC4")   # UNSIGNED_SHORT
    prim.attributes.WEIGHTS_0 = add_accessor(w_bv, 5126, v_count, "VEC4")  # FLOAT

    # 2. Build skeleton nodes
    joint_node_indices = []
    base_node_idx = len(gltf.nodes)
    for i, (name, parent_idx, _) in enumerate(HUMANOID_BONES):
        node = pygltflib.Node(
            name=name,
            translation=skin_info["local_translations"][i],
            rotation=[0.0, 0.0, 0.0, 1.0],
            scale=[1.0, 1.0, 1.0],
            children=[],
        )
        gltf.nodes.append(node)
        joint_node_indices.append(base_node_idx + i)

    for i, (_, parent_idx, _) in enumerate(HUMANOID_BONES):
        if parent_idx >= 0:
            gltf.nodes[base_node_idx + parent_idx].children.append(base_node_idx + i)

    ibm_bv = append_buffer(skin_info["inv_bind_matrices"])
    ibm_acc = add_accessor(ibm_bv, 5126, len(HUMANOID_BONES), "MAT4")

    skin = pygltflib.Skin(
        name="HumanoidRig",
        inverseBindMatrices=ibm_acc,
        joints=joint_node_indices,
        skeleton=joint_node_indices[0],
    )
    gltf.skins.append(skin)
    mesh_node = gltf.nodes[0]
    mesh_node.skin = len(gltf.skins) - 1
    if mesh_node.children is None:
        mesh_node.children = []
    mesh_node.children.append(joint_node_indices[0])

    # 3. Build Looping Walk + Idle Keyframe Animations (1.0s cycle, 5 keyframes)
    times = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    t_bv = append_buffer(times)
    t_acc = add_accessor(t_bv, 5126, len(times), "SCALAR", vmin=[0.0], vmax=[1.0])

    def build_clip(name: str, leg_amp: float, arm_amp: float, bob_amp: float) -> pygltflib.Animation:
        samplers = []
        channels = []
        hip_base = np.array(skin_info["local_translations"][0], dtype=np.float32)
        hip_keys = np.array([
            hip_base,
            hip_base + np.array([0.0, bob_amp, 0.0], dtype=np.float32),
            hip_base,
            hip_base + np.array([0.0, bob_amp, 0.0], dtype=np.float32),
            hip_base,
        ], dtype=np.float32)
        h_acc = add_accessor(append_buffer(hip_keys), 5126, 5, "VEC3")
        samplers.append(pygltflib.AnimationSampler(input=t_acc, output=h_acc, interpolation="LINEAR"))
        channels.append(pygltflib.AnimationChannel(
            sampler=len(samplers) - 1,
            target=pygltflib.AnimationChannelTarget(node=joint_node_indices[0], path="translation"),
        ))

        limb_specs = [
            (4, -arm_amp),  # LeftArm
            (5, arm_amp),   # RightArm
            (6, leg_amp),   # LeftLeg
            (7, -leg_amp),  # RightLeg
        ]
        for bone_i, amp in limb_specs:
            rots = np.array([
                _quat_from_euler_x(0.0),
                _quat_from_euler_x(amp),
                _quat_from_euler_x(0.0),
                _quat_from_euler_x(-amp),
                _quat_from_euler_x(0.0),
            ], dtype=np.float32)
            r_acc = add_accessor(append_buffer(rots), 5126, 5, "VEC4")
            samplers.append(pygltflib.AnimationSampler(input=t_acc, output=r_acc, interpolation="LINEAR"))
            channels.append(pygltflib.AnimationChannel(
                sampler=len(samplers) - 1,
                target=pygltflib.AnimationChannelTarget(node=joint_node_indices[bone_i], path="rotation"),
            ))
        return pygltflib.Animation(name=name, samplers=samplers, channels=channels)

    gltf.animations.append(build_clip("Walk", leg_amp=0.55, arm_amp=0.45, bob_amp=0.03))
    gltf.animations.append(build_clip("Idle", leg_amp=0.03, arm_amp=0.06, bob_amp=0.015))

    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    gltf.save(glb_path)
