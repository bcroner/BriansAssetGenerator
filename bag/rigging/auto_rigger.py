from __future__ import annotations
import numpy as np

# (name, parent, joint, tail) in bounding-box units: x and z from the centre, y from the floor.
# The subject faces +Z with +Y up, so its own left side is +X. A joint is where the bone pivots;
# the joint-to-tail segment is what attracts vertices.
RIG_PRESETS = {
    "humanoid": [
        ("Hips", -1, (0.0, 0.50, 0.0), (0.0, 0.58, 0.0)),
        ("Spine", 0, (0.0, 0.62, 0.0), (0.0, 0.70, 0.0)),
        ("Chest", 1, (0.0, 0.75, 0.0), (0.0, 0.80, 0.0)),
        ("Head", 2, (0.0, 0.86, 0.0), (0.0, 1.00, 0.0)),
        ("LeftArm", 2, (0.25, 0.78, 0.0), (0.48, 0.62, 0.0)),
        ("RightArm", 2, (-0.25, 0.78, 0.0), (-0.48, 0.62, 0.0)),
        ("LeftLeg", 0, (0.12, 0.46, 0.0), (0.12, 0.00, 0.0)),
        ("RightLeg", 0, (-0.12, 0.46, 0.0), (-0.12, 0.00, 0.0)),
    ],
    "quadruped": [
        ("Pelvis", -1, (0.0, 0.55, -0.25), (0.0, 0.60, -0.10)),
        ("Spine", 0, (0.0, 0.60, 0.0), (0.0, 0.60, 0.12)),
        ("Chest", 1, (0.0, 0.60, 0.25), (0.0, 0.66, 0.32)),
        ("NeckHead", 2, (0.0, 0.70, 0.36), (0.0, 0.92, 0.48)),
        ("FrontLeftLeg", 2, (0.22, 0.46, 0.25), (0.22, 0.00, 0.25)),
        ("FrontRightLeg", 2, (-0.22, 0.46, 0.25), (-0.22, 0.00, 0.25)),
        ("BackLeftLeg", 0, (0.22, 0.46, -0.25), (0.22, 0.00, -0.25)),
        ("BackRightLeg", 0, (-0.22, 0.46, -0.25), (-0.22, 0.00, -0.25)),
    ],
    "prop": [
        ("Root", -1, (0.0, 0.00, 0.0), (0.0, 0.45, 0.0)),
        ("TurretOrSpin", 0, (0.0, 0.70, 0.0), (0.0, 1.00, 0.0)),
    ],
}

# Limb bones that swing in Walk/Idle, with the sign of their swing. Diagonal limbs move together.
_SWING = {"humanoid": ((4, -1, "arm"), (5, 1, "arm"), (6, 1, "leg"), (7, -1, "leg")),
          "quadruped": ((4, -1, "arm"), (5, 1, "arm"), (6, 1, "leg"), (7, -1, "leg"))}

_NECK = 0.82  # height of the humanoid preset's neck


def _quat_axis(axis: np.ndarray, rad: float) -> list[float]:
    x, y, z = np.sin(0.5 * rad) * axis
    return [float(x), float(y), float(z), float(np.cos(0.5 * rad))]

def _quat_euler_y(rad: float) -> list[float]:
    h = 0.5 * rad
    return [0.0, float(np.sin(h)), 0.0, float(np.cos(h))]

def _segment_distance(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    # einsum rather than @: NumPy's Accelerate matmul on Apple Silicon emits false overflow warnings
    t = np.clip(np.einsum("ij,j->i", points - a, ab) / max(float(np.sum(ab * ab)), 1e-12), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def _find_neck(unit: np.ndarray) -> float | None:
    """
    Height (0..1) of a clear pinch in the silhouette with wider parts above and below, or None.
    `unit` holds vertices scaled to their bounding box.
    """
    bins = 48
    row = np.minimum((unit[:, 1] * bins).astype(int), bins - 1)
    lo, hi = np.full(bins, np.inf), np.full(bins, -np.inf)
    np.minimum.at(lo, row, unit[:, 0])
    np.maximum.at(hi, row, unit[:, 0])
    width = np.where(hi >= lo, hi - lo, np.nan)
    best, best_ratio = None, 0.6
    for i in range(int(0.30 * bins), int(0.92 * bins)):
        ratio = width[i] / min(np.nanmax(width[:i]), np.nanmax(width[i + 1:]))
        if ratio < best_ratio:
            best, best_ratio = (i + 0.5) / bins, ratio
    return best


def _heading(vertices: np.ndarray, rig_type: str) -> np.ndarray:
    """
    Which way the subject faces: +Z, except for quadrupeds pictured from the side, which come out
    longer in X than in Z. Their head is taken to be at the end that reaches higher.
    """
    span = np.ptp(vertices, axis=0)
    if rig_type != "quadruped" or span[0] <= 1.2 * span[2]:
        return np.array([0.0, 0.0, 1.0])
    x0, x1 = vertices[:, 0].min(), vertices[:, 0].max()
    left_top = vertices[vertices[:, 0] < x0 + 0.25 * span[0], 1].max()
    right_top = vertices[vertices[:, 0] > x1 - 0.25 * span[0], 1].max()
    return np.array([1.0 if right_top >= left_top else -1.0, 0.0, 0.0])


def _legs_fused(vertices: np.ndarray, side: np.ndarray) -> bool:
    """
    True when feet straddle the body's centre plane, as they do in a shape inflated from a side view.
    Left and right leg bones then share the same legs, and opposite swings would tear them apart.
    """
    across = np.einsum("ij,j->i", vertices, side)
    height = vertices[:, 1] - vertices[:, 1].min()
    feet = across[height < 0.15 * np.ptp(vertices[:, 1])]
    middle = 0.5 * (across.min() + across.max())
    return bool((np.abs(feet - middle) < 0.05 * np.ptp(across)).mean() > 0.05)


def compute_skin_data(vertices: np.ndarray, rig_type: str = "humanoid") -> dict:
    bones = RIG_PRESETS[rig_type]
    vertices = np.asarray(vertices, dtype=np.float64)
    vmin = vertices.min(axis=0)
    span = np.maximum(vertices.max(axis=0) - vmin, 1e-5)
    heading = _heading(vertices, rig_type)
    side = np.cross([0.0, 1.0, 0.0], heading)  # the subject's own left

    neck, body_mid, body_width = None, 0.5, 1.0
    if rig_type == "humanoid":
        unit = (vertices - vmin) / span
        neck = _find_neck(unit)
        if neck is not None:  # big-headed or bust proportions: fit the body bones to the body
            body_x = unit[unit[:, 1] < neck, 0]
            body_mid, body_width = 0.5 * (body_x.min() + body_x.max()), np.ptp(body_x)

    def place(rel) -> np.ndarray:
        x, y, z = rel
        if neck is not None:
            y = y * neck / _NECK if y <= _NECK else neck + (y - _NECK) * (1.0 - neck) / (1.0 - _NECK)
            x = x * body_width + body_mid - 0.5
        return vmin + (np.array([0.5, y, 0.5]) + x * side + z * heading) * span

    joints = np.array([place(b[2]) for b in bones])
    tails = np.array([place(b[3]) for b in bones])

    local_translations = []
    inv_bind_matrices = []
    for idx, bone in enumerate(bones):
        parent = bone[1]
        local_translations.append((joints[idx] - (joints[parent] if parent >= 0 else 0.0)).tolist())
        ibm = np.eye(4, dtype=np.float32)
        ibm[:3, 3] = -joints[idx]
        inv_bind_matrices.append(ibm.T.flatten())  # glTF matrices are column-major

    dists = np.stack([_segment_distance(vertices, joints[i], tails[i]) for i in range(len(bones))], axis=1)
    weights = 1.0 / np.maximum(dists / span.max(), 1e-3) ** 4
    weights /= weights.sum(axis=1, keepdims=True)
    order = np.argsort(-weights, axis=1)
    k = min(4, len(bones))
    top_idx = order[:, :k]
    top_val = np.take_along_axis(weights, top_idx, axis=1)
    if len(bones) > k:
        # Subtract the strongest discarded weight instead of cutting it off, so weights reach zero
        # before a bone drops out of the top four. A hard cut shows up as creases when posed.
        top_val = top_val - np.take_along_axis(weights, order[:, k:k + 1], axis=1)
    total = top_val.sum(axis=1, keepdims=True)
    top_val = np.where(total > 1e-9, top_val / np.maximum(total, 1e-9), 1.0 / k)
    top_idx = np.where(top_val > 0.0, top_idx, 0)  # glTF: unused slots must name joint 0

    joints_0 = np.zeros((len(vertices), 4), dtype=np.uint16)
    weights_0 = np.zeros((len(vertices), 4), dtype=np.float32)
    joints_0[:, :k] = top_idx
    weights_0[:, :k] = top_val

    return {
        "bones": bones,
        "local_translations": local_translations,
        "inv_bind_matrices": np.array(inv_bind_matrices, dtype=np.float32),
        "joints_0": joints_0,
        "weights_0": weights_0,
        "side": side,
        "legs_in_pairs": rig_type == "quadruped" and _legs_fused(vertices, side),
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
    if gltf.accessors[prim.attributes.POSITION].count != v_count:
        raise ValueError("The GLB's vertex count does not match the vertices being skinned.")
    prim.attributes.JOINTS_0 = add_accessor(append_buffer(skin_info["joints_0"], target=34962), 5123, v_count, "VEC4")
    prim.attributes.WEIGHTS_0 = add_accessor(append_buffer(skin_info["weights_0"], target=34962), 5126, v_count, "VEC4")

    joint_node_indices = []
    base_node_idx = len(gltf.nodes)
    for i, (name, *_) in enumerate(bones):
        node = pygltflib.Node(
            name=name,
            translation=skin_info["local_translations"][i],
            rotation=[0.0, 0.0, 0.0, 1.0],
            scale=[1.0, 1.0, 1.0],
            children=[],
        )
        gltf.nodes.append(node)
        joint_node_indices.append(base_node_idx + i)

    for i, (_, parent_idx, *_) in enumerate(bones):
        if parent_idx >= 0:
            gltf.nodes[base_node_idx + parent_idx].children.append(base_node_idx + i)

    ibm_acc = add_accessor(append_buffer(skin_info["inv_bind_matrices"]), 5126, len(bones), "MAT4")
    gltf.skins.append(pygltflib.Skin(
        name=f"Rig_{rig_type}",
        inverseBindMatrices=ibm_acc,
        joints=joint_node_indices,
        skeleton=joint_node_indices[0],
    ))
    # trimesh writes a "world" root node above the node that holds the mesh
    mesh_idx = next(i for i, n in enumerate(gltf.nodes) if n.mesh is not None)
    gltf.nodes[mesh_idx].skin = len(gltf.skins) - 1
    # Beside the mesh, not under it: a skinned node's own transform is ignored
    gltf.scenes[gltf.scene or 0].nodes.append(joint_node_indices[0])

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

        amps = {"arm": arm_amp, "leg": leg_amp}
        for bone_i, sign, limb in _SWING[rig_type]:
            if skin_info["legs_in_pairs"]:
                sign = -1 if limb == "arm" else 1  # front pair against back pair
            amp = sign * amps[limb]
            rots = np.array([
                _quat_axis(skin_info["side"], 0.0),
                _quat_axis(skin_info["side"], amp),
                _quat_axis(skin_info["side"], 0.0),
                _quat_axis(skin_info["side"], -amp),
                _quat_axis(skin_info["side"], 0.0),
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

        # A full turn loops as it is; anything less has to swing out and back
        full_turn = abs(spin_rad) > 6.28
        phase = (0.0, 0.25, 0.5, 0.75, 1.0) if full_turn else (0.0, 0.5, 0.0, -0.5, 0.0)
        rots = np.array([_quat_euler_y(p * spin_rad) for p in phase], dtype=np.float32)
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
