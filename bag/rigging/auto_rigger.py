from __future__ import annotations
import numpy as np

RIG_PRESETS = {
    "humanoid": [
        ("Hips", -1, (0.0, 0.50, 0.0)),
        ("Spine", 0, (0.0, 0.62, 0.0)),
        ("Chest", 1, (0.0, 0.75, 0.0)),
        ("Head", 2, (0.0, 0.90, 0.0)),
        ("LeftArm", 2, (-0.25, 0.78, 0.0)),
        ("RightArm", 2, (0.25, 0.78, 0.0)),
        ("LeftLeg", 0, (-0.12, 0.25, 0.0)),
        ("RightLeg", 0, (0.12, 0.25, 0.0)),
    ],
    "quadruped": [
        ("Pelvis", -1, (0.0, 0.45, -0.25)),
        ("Spine", 0, (0.0, 0.48, 0.0)),
        ("Chest", 1, (0.0, 0.50, 0.25)),
        ("NeckHead", 2, (0.0, 0.68, 0.40)),
        ("FrontLeftLeg", 2, (-0.15, 0.25, 0.25)),
        ("FrontRightLeg", 2, (0.15, 0.25, 0.25)),
        ("BackLeftLeg", 0, (-0.15, 0.25, -0.25)),
        ("BackRightLeg", 0, (0.15, 0.25, -0.25)),
    ],
    "prop": [
        ("Root", -1, (0.0, 0.50, 0.0)),
        ("TurretOrSpin", 0, (0.0, 0.70, 0.0)),
    ],
}

def _quat_euler_x(rad: float) -> list[float]:
    h = 0.5 * rad
    return [float(np.sin(h)), 0.0, 0.0, float(np.cos(h))]

def _quat_euler_y(rad: float) -> list[float]:
    h = 0.5 * rad
    return [0.0, float(np.sin(h)), 0.0, float(np.cos(h))]

def compute_skin_data(vertices: np.ndarray, rig_type: str = "humanoid") -> dict:
    bones = RIG_PRESETS.get(rig_type, RIG_PRESETS["humanoid"])
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-5)

    world_positions = []
    for _, _, rel_pos in bones:
        rel_shifted = np.array([rel_pos[0] + 0.5, rel_pos[1], rel_pos[2] + 0.5], dtype=np.float32)
        world_positions.append(vmin + rel_shifted * span)
    j_arr = np.array(world_positions, dtype=np.float32)

    local_translations = []
    inv_bind_matrices = []
    for idx, (_, parent_idx, _) in enumerate(bones):
        local_t = j_arr[idx] if parent_idx < 0 else (j_arr[idx] - j_arr[parent_idx])
        local_translations.append(local_t.tolist())
        ibm = np.eye(4, dtype=np.float32)
        ibm[:3, 3] = -j_arr[idx]
        inv_bind_matrices.append(ibm.T.flatten())

    dists = np.linalg.norm(vertices[:, None, :] - j_arr[None, :, :], axis=-1)
    inv_weights = 1.0 / np.maximum(dists ** 3, 1e-6)
    k = min(4, len(bones))
    top_idx = np.argsort(-inv_weights, axis=1)[:, :k]
    top_val = np.take_along_axis(inv_weights, top_idx, axis=1)
    top_val /= np.sum(top_val, axis=1, keepdims=True)

    joints_0 = np.zeros((len(vertices), 4), dtype=np.uint16)
    weights_0 = np.zeros((len(vertices), 4), dtype=np.float32)
    joints_0[:, :k] = top_idx.astype(np.uint16)
    weights_0[:, :k] = top_val.astype(np.float32)

    return {
        "bones": bones,
        "local_translations": local_translations,
        "inv_bind_matrices": np.array(inv_bind_matrices, dtype=np.float32),
        "joints_0": joints_0,
        "weights_0": weights_0,
    }

def inject_gltf_skin_and_animations(glb_path: str, vertices: np.ndarray, rig_type: str = "humanoid"):
    import pygltflib

    gltf = pygltflib.GLTF2().load(glb_path)
    skin_info = compute_skin_data(vertices, rig_type=rig_type)
    bones = skin_info["bones"]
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

    prim = gltf.meshes[0].primitives[0]
    v_count = len(vertices)
    prim.attributes.JOINTS_0 = add_accessor(append_buffer(skin_info["joints_0"], target=34962), 5123, v_count, "VEC4")
    prim.attributes.WEIGHTS_0 = add_accessor(append_buffer(skin_info["weights_0"], target=34962), 5126, v_count, "VEC4")

    joint_node_indices = []
    base_node_idx = len(gltf.nodes)
    for i, (name, _, _) in enumerate(bones):
        node = pygltflib.Node(
            name=name,
            translation=skin_info["local_translations"][i],
            rotation=[0.0, 0.0, 0.0, 1.0],
            scale=[1.0, 1.0, 1.0],
            children=[],
        )
        gltf.nodes.append(node)
        joint_node_indices.append(base_node_idx + i)

    for i, (_, parent_idx, _) in enumerate(bones):
        if parent_idx >= 0:
            gltf.nodes[base_node_idx + parent_idx].children.append(base_node_idx + i)

    ibm_acc = add_accessor(append_buffer(skin_info["inv_bind_matrices"]), 5126, len(bones), "MAT4")
    gltf.skins.append(pygltflib.Skin(
        name=f"Rig_{rig_type}",
        inverseBindMatrices=ibm_acc,
        joints=joint_node_indices,
        skeleton=joint_node_indices[0],
    ))
    mesh_node = gltf.nodes[0]
    mesh_node.skin = len(gltf.skins) - 1
    if mesh_node.children is None:
        mesh_node.children = []
    mesh_node.children.append(joint_node_indices[0])

    times = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    t_acc = add_accessor(append_buffer(times), 5126, 5, "SCALAR", vmin=[0.0], vmax=[1.0])

    def build_character_clip(name: str, leg_amp: float, arm_amp: float, bob_amp: float) -> pygltflib.Animation:
        samplers, channels = [], []
        root_base = np.array(skin_info["local_translations"][0], dtype=np.float32)
        root_keys = np.array([
            root_base,
            root_base + np.array([0.0, bob_amp, 0.0], dtype=np.float32),
            root_base,
            root_base + np.array([0.0, bob_amp, 0.0], dtype=np.float32),
            root_base,
        ], dtype=np.float32)
        samplers.append(pygltflib.AnimationSampler(input=t_acc, output=add_accessor(append_buffer(root_keys), 5126, 5, "VEC3"), interpolation="LINEAR"))
        channels.append(pygltflib.AnimationChannel(sampler=0, target=pygltflib.AnimationChannelTarget(node=joint_node_indices[0], path="translation")))

        limb_specs = [(4, -arm_amp), (5, arm_amp), (6, leg_amp), (7, -leg_amp)]
        for bone_i, amp in limb_specs:
            rots = np.array([
                _quat_euler_x(0.0),
                _quat_euler_x(amp),
                _quat_euler_x(0.0),
                _quat_euler_x(-amp),
                _quat_euler_x(0.0),
            ], dtype=np.float32)
            samplers.append(pygltflib.AnimationSampler(input=t_acc, output=add_accessor(append_buffer(rots), 5126, 5, "VEC4"), interpolation="LINEAR"))
            channels.append(pygltflib.AnimationChannel(sampler=len(samplers) - 1, target=pygltflib.AnimationChannelTarget(node=joint_node_indices[bone_i], path="rotation")))
        return pygltflib.Animation(name=name, samplers=samplers, channels=channels)

    def build_prop_clip(name: str, bob_amp: float, spin_rad: float) -> pygltflib.Animation:
        samplers, channels = [], []
        root_base = np.array(skin_info["local_translations"][0], dtype=np.float32)
        root_keys = np.array([
            root_base,
            root_base + np.array([0.0, bob_amp, 0.0], dtype=np.float32),
            root_base,
            root_base - np.array([0.0, bob_amp, 0.0], dtype=np.float32),
            root_base,
        ], dtype=np.float32)
        samplers.append(pygltflib.AnimationSampler(input=t_acc, output=add_accessor(append_buffer(root_keys), 5126, 5, "VEC3"), interpolation="LINEAR"))
        channels.append(pygltflib.AnimationChannel(sampler=0, target=pygltflib.AnimationChannelTarget(node=joint_node_indices[0], path="translation")))

        rots = np.array([
            _quat_euler_y(0.0),
            _quat_euler_y(0.25 * spin_rad),
            _quat_euler_y(0.50 * spin_rad),
            _quat_euler_y(0.75 * spin_rad),
            _quat_euler_y(spin_rad),
        ], dtype=np.float32)
        samplers.append(pygltflib.AnimationSampler(input=t_acc, output=add_accessor(append_buffer(rots), 5126, 5, "VEC4"), interpolation="LINEAR"))
        channels.append(pygltflib.AnimationChannel(sampler=1, target=pygltflib.AnimationChannelTarget(node=joint_node_indices[1], path="rotation")))
        return pygltflib.Animation(name=name, samplers=samplers, channels=channels)

    if rig_type == "prop":
        gltf.animations.append(build_prop_clip("Walk", bob_amp=0.05, spin_rad=6.283185))
        gltf.animations.append(build_prop_clip("Idle", bob_amp=0.025, spin_rad=1.570796))
    else:
        gltf.animations.append(build_character_clip("Walk", leg_amp=0.55, arm_amp=0.45, bob_amp=0.03))
        gltf.animations.append(build_character_clip("Idle", leg_amp=0.03, arm_amp=0.06, bob_amp=0.015))

    gltf.buffers[0].byteLength = len(blob)
    gltf.set_binary_blob(bytes(blob))
    gltf.save(glb_path)
