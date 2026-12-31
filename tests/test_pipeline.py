import io
from pathlib import Path

import numpy as np
import pygltflib
import pytest
import torch
import trimesh
from PIL import Image, ImageDraw

from bag import config
from bag.backends.dispatcher import BackendDispatcher
from bag.cli import main as cli
from bag.core import voxel_generator as vg
from bag.core.mesh_baker import extract_and_bake_glb, extract_surface
from bag.core.multiview_diffusion import split_view_sheet
from bag.core.preprocessor import key_flat_background, prepare_reference_image
from bag.rigging.auto_rigger import RIG_PRESETS, compute_skin_data

SAMPLE = str(Path(__file__).resolve().parent.parent / "sample_concept.png")
RED, GREEN, BLUE = (1, 0, 0), (0, 1, 0), (0, 0, 1)


@pytest.fixture
def dispatcher():
    return BackendDispatcher(config.make_config("cpu", "low"))


def read(gltf, index):
    a = gltf.accessors[index]
    bv = gltf.bufferViews[a.bufferView]
    dtype = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a.componentType]
    n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a.type]
    off = (bv.byteOffset or 0) + (a.byteOffset or 0)
    return np.frombuffer(gltf.binary_blob(), dtype, a.count * n, off).reshape(a.count, n)


def texture(gltf):
    bv = gltf.bufferViews[gltf.images[0].bufferView]
    data = gltf.binary_blob()[bv.byteOffset:bv.byteOffset + bv.byteLength]
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=float) / 255.0


def octants(points):
    """A colour that depends on position, so misplaced texels show."""
    return (np.asarray(points) > 0).astype(float)


# ---- surfaces and textures

def test_surface_is_closed_outward_and_in_place_even_at_the_border():
    lin = np.linspace(-1, 1, 33)
    x, y, z = np.meshgrid(lin, lin, lin, indexing="ij")
    v, f = extract_surface(np.sqrt(x * x + y * y + z * z) - 0.5)
    m = trimesh.Trimesh(v, f, process=False)
    assert m.is_watertight and m.volume == pytest.approx(4 / 3 * np.pi * 0.125, rel=0.02)
    assert np.allclose(m.bounds, [[-0.5] * 3, [0.5] * 3], atol=1e-3)
    v, f = extract_surface(np.abs(x) - 0.5)  # slab running off the grid
    assert trimesh.Trimesh(v, f, process=False).is_watertight


def test_floaters_are_dropped_and_empty_volumes_rejected():
    lin = np.linspace(-1, 1, 64)
    p = np.stack(np.meshgrid(lin, lin, lin, indexing="ij"), axis=-1)
    big = np.linalg.norm(p, axis=-1) - 0.5
    speck = np.linalg.norm(p - 0.9, axis=-1) - 0.04
    v, _ = extract_surface(np.minimum(big, speck))
    assert v.max() < 0.6
    with pytest.raises(ValueError, match="empty"):
        extract_surface(np.ones((8, 8, 8)))


def test_glb_texture_lands_where_it_should(tmp_path):
    lin = np.linspace(-1, 1, 32)
    x, y, z = np.meshgrid(lin, lin, lin, indexing="ij")
    out = str(tmp_path / "new" / "s.glb")
    extract_and_bake_glb(np.sqrt(x * x + y * y + z * z) - 0.7, octants, out, texture_size=512)
    g = pygltflib.GLTF2().load(out)
    attr = g.meshes[0].primitives[0].attributes
    pos, uv, normal, tex = read(g, attr.POSITION), read(g, attr.TEXCOORD_0), read(g, attr.NORMAL), texture(g)
    faces = read(g, g.meshes[0].primitives[0].indices).reshape(-1, 3)
    centre, mid = pos[faces].mean(axis=1), uv[faces].mean(axis=1)  # glTF: v = 0 is the top row
    got = tex[(mid[:, 1] * 512).astype(int), (mid[:, 0] * 512).astype(int)]
    clear = np.abs(centre).min(axis=1) > 0.05
    assert np.abs(got - octants(centre))[clear].max() < 0.02
    assert (np.einsum("ij,ij->i", normal, pos / np.linalg.norm(pos, axis=1, keepdims=True)) > 0.95).all()


def test_face_budget_keeps_the_mesh_closed(tmp_path):
    lin = np.linspace(-1, 1, 48)
    x, y, z = np.meshgrid(lin, lin, lin, indexing="ij")
    out = str(tmp_path / "s.glb")
    extract_and_bake_glb(np.sqrt(x * x + y * y + z * z) - 0.7, np.ones((48, 48, 48, 3)), out, 128, target_faces=1000)
    m = trimesh.load(out, force="mesh")
    assert 800 <= len(m.faces) <= 1000
    m.merge_vertices(merge_tex=True, merge_norm=True)
    assert m.is_watertight


# ---- preparing the picture

def test_plain_background_is_keyed_without_eating_the_subject():
    img = Image.new("RGB", (100, 100), "white")
    ImageDraw.Draw(img).ellipse((20, 20, 80, 80), fill="red")
    ImageDraw.Draw(img).ellipse((45, 45, 55, 55), fill="white")
    alpha = np.asarray(key_flat_background(img))[:, :, 3]
    assert alpha[5, 5] == 0 and alpha[50, 30] == 255 and alpha[50, 50] == 255
    noise = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8))
    assert key_flat_background(noise) is None


def test_subject_is_centred_and_blank_images_are_rejected():
    img = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle((150, 10, 169, 49), fill="blue")
    a = np.asarray(prepare_reference_image(img))[:, :, 3] > 127
    ys, xs = np.where(a)
    assert a.shape == (512, 512) and abs(xs.mean() - 255.5) < 8 and abs(ys.mean() - 255.5) < 8
    with pytest.raises(ValueError, match="No subject"):
        prepare_reference_image(Image.new("RGBA", (50, 50), (0, 0, 0, 0)))


# ---- reconstruction backends

def four_colour_image():
    """Tall figure: red on the image's left, green on its right, blue head on the right."""
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle((156, 200, 255, 460), fill="red")
    d.rectangle((256, 200, 355, 460), fill=(0, 255, 0))
    d.rectangle((280, 60, 355, 200), fill="blue")
    return img


def test_offline_matches_the_silhouette_and_orientation(dispatcher):
    r = vg.OfflineAdapter(dispatcher).reconstruct(four_colour_image())
    assert trimesh.Trimesh(r.vertices, r.faces, process=False).is_watertight
    lo, hi = r.vertices.min(axis=0), r.vertices.max(axis=0)
    assert np.allclose([lo[0], hi[0]], [156 / 256 - 1, 356 / 256 - 1], atol=0.05)
    assert np.allclose([lo[1], hi[1]], [1 - 461 / 256, 1 - 60 / 256], atol=0.05)
    assert np.allclose(lo[2], -hi[2])
    pts = np.array([[-0.2, -0.3, 0.2], [0.2, -0.3, 0.2], [0.25, 0.6, 0.1]])
    assert np.allclose(r.color_field(pts), [RED, GREEN, BLUE], atol=0.02)
    again = vg.OfflineAdapter(dispatcher).reconstruct(four_colour_image())
    assert np.array_equal(r.vertices, again.vertices)


def test_offline_makes_a_disc_into_a_flattened_ball(dispatcher):
    img = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse((56, 56, 456, 456), fill="red")
    r = vg.OfflineAdapter(dispatcher).reconstruct(img)
    radius = np.linalg.norm(r.vertices / [1, 1, 0.65], axis=1)
    assert np.allclose(radius, 400 / 512, atol=0.03)


def test_triplane_models_are_turned_to_face_plus_z(dispatcher):
    class Fake(vg._TriplaneAdapter):  # model frame: Z up, facing +X, picture right is +Y
        density_threshold = 10.0

        def load(self): ...

        def _encode(self, image, seed): ...

        def _query(self, state, p):
            body = ((p / torch.tensor([0.2, 0.4, 0.8])) ** 2).sum(1)
            nose = ((p - torch.tensor([0.3, 0.0, 0.5])) ** 2).sum(1) / 0.04
            return 20.0 - 10.0 * torch.minimum(body, nose), (p > 0).float()

    r = Fake(dispatcher).reconstruct(None)
    span = np.ptp(r.vertices, axis=0)
    assert span[1] > span[0] > 0.7 and r.vertices[:, 2].max() > 0.45 and r.vertices[:, 2].min() > -0.25
    assert r.vertices[r.vertices[:, 2] > 0.4][:, 1].min() > 0.3  # the nose is up front, near the top
    assert trimesh.Trimesh(r.vertices, r.faces, process=False).volume > 0
    # Model-frame red = front, green = picture right, blue = up
    assert np.allclose(r.color_field(np.array([[0.1, -0.1, -0.1], [-0.1, 0.1, 0.1]])), [GREEN, (1, 0, 1)])


def test_trellis_mesh_conversion():
    class Mesh:  # Z up, facing -Y, half-size box
        vertices = torch.tensor([[0.0, -0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.5]])
        faces = torch.tensor([[0, 1, 2]])
        vertex_attrs = torch.tensor([[1.0, 0, 0, 0, 0, 1], [0, 1.0, 0, 0, 0, 1], [0, 0, 1.0, 0, 0, 1]])

    r = vg.trellis_mesh_to_reconstruction(Mesh)
    assert np.allclose(r.vertices, [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    assert np.allclose(r.color_field(r.vertices), np.eye(3), atol=1e-4)


def test_view_sheet_order():
    sheet = Image.new("RGB", (640, 960))
    for i in range(6):
        sheet.paste((40 * i, 0, 0), (320 * (i % 2), 320 * (i // 2), 320 * (i % 2) + 320, 320 * (i // 2) + 320))
    views = split_view_sheet(sheet)
    assert views.shape == (6, 3, 320, 320)
    assert np.allclose(views[:, 0].mean(dim=(1, 2)) * 255, [0, 40, 80, 120, 160, 200], atol=0.1)


def test_fallback_is_reported_and_can_be_refused(dispatcher):
    pipe = vg.VoxelPipeline(dispatcher)

    def broken(image, seed=42):
        raise RuntimeError("no weights")

    pipe.adapters["triposr"].reconstruct = broken
    _, used, reason = pipe.reconstruct(four_colour_image(), "triposr")
    assert used == "offline" and "no weights" in reason
    with pytest.raises(RuntimeError, match="no weights"):
        pipe.reconstruct(four_colour_image(), "triposr", allow_fallback=False)


# ---- rigging

@pytest.mark.parametrize("rig_type", list(RIG_PRESETS))
def test_rigged_glb_is_valid_and_rests_in_bind_pose(tmp_path, rig_type):
    out = str(tmp_path / "r.glb")
    assert cli(["--image", SAMPLE, "--model", "offline", "--tier", "low", "--rig", "--rig-type", rig_type, "--out", out]) == 0
    g = pygltflib.GLTF2().load(out)
    node = next(n for n in g.nodes if n.mesh is not None)
    assert node.skin == 0, "the skin belongs on the node that has the mesh"
    assert [a.name for a in g.animations] == ["Walk", "Idle"]  # the engine picks clips by index too
    assert g.skins[0].joints[0] in g.scenes[0].nodes

    attr = g.meshes[0].primitives[0].attributes
    w, j = read(g, attr.WEIGHTS_0), read(g, attr.JOINTS_0)
    assert np.allclose(w.sum(axis=1), 1.0, atol=1e-5) and (w >= 0).all()
    assert j.max() < len(g.skins[0].joints) and (j[w == 0] == 0).all()

    parent = {c: i for i, n in enumerate(g.nodes) for c in n.children or []}
    ibm = read(g, g.skins[0].inverseBindMatrices).reshape(-1, 4, 4).transpose(0, 2, 1)
    for k, joint in enumerate(g.skins[0].joints):
        world, n = np.zeros(3), joint
        while n is not None:
            world += g.nodes[n].translation or [0, 0, 0]
            n = parent.get(n)
        assert np.allclose(ibm[k][:3, 3], -world, atol=1e-5)
    for anim in g.animations:  # every clip loops
        for ch in anim.channels:
            keys = read(g, anim.samplers[ch.sampler].output)
            assert np.allclose(np.abs(keys[0]), np.abs(keys[-1]), atol=1e-5)


def joints(points, rig_type):
    data = compute_skin_data(np.asarray(points, dtype=float), rig_type)
    names = [b[0] for b in data["bones"]]
    return {n: -m.reshape(4, 4).T[:3, 3] for n, m in zip(names, data["inv_bind_matrices"])}, data


def box(lo, hi, n=2000):
    return np.random.default_rng(1).uniform(lo, hi, (n, 3))


def test_left_is_the_subjects_left():
    j, _ = joints(box([-1, -1, -0.3], [1, 1, 0.3]), "humanoid")
    assert j["LeftArm"][0] > 0 > j["RightArm"][0] and j["LeftLeg"][0] > 0 > j["RightLeg"][0]


def test_side_on_quadruped_is_rigged_along_its_body():
    body = [box([-0.9, -0.1, -0.2], [0.9, 0.3, 0.2]), box([-0.9, 0.3, -0.1], [-0.6, 0.8, 0.1])]
    j, data = joints(np.concatenate(body), "quadruped")
    assert j["NeckHead"][0] < j["Chest"][0] < j["Pelvis"][0]
    assert np.allclose(np.abs(data["side"]), [0, 0, 1])


def test_quadruped_legs_swing_in_pairs_only_when_they_share_the_centre_plane():
    body = box([-0.9, 0.0, -0.3], [0.9, 0.5, 0.3])
    flat = [box([x, -0.9, -0.1], [x + 0.15, 0, 0.1]) for x in (-0.8, -0.5, 0.4, 0.7)]
    apart = [box([x, -0.9, z], [x + 0.15, 0, z + 0.1]) for x in (-0.8, 0.7) for z in (-0.3, 0.2)]
    assert joints(np.concatenate([body, *flat]), "quadruped")[1]["legs_in_pairs"]
    assert not joints(np.concatenate([body, *apart]), "quadruped")[1]["legs_in_pairs"]


def test_big_head_does_not_get_arm_bones():
    head, neck, body = box([-1, 0, -0.5], [1, 1, 0.5]), box([-0.05, -0.2, -0.1], [0.05, 0, 0.1]), box([-0.4, -1, -0.2], [0.4, -0.2, 0.2])
    j, data = joints(np.concatenate([head, neck, body]), "humanoid")
    assert j["LeftArm"][1] < -0.1 and j["LeftArm"][0] < 0.4 and j["Head"][1] > -0.2


# ---- configuration and command line

def test_overrides_are_not_saved_but_saved_settings_are_used(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "c.json")
    assert config.load_or_create_config({"platform": "cpu", "memory_tier": "high"}).voxel_resolution == 256
    assert not config.CONFIG_PATH.exists()
    cfg = config.make_config("cpu", "medium")
    cfg.texture_size = 777
    config.save_config(cfg)
    assert config.load_or_create_config({"memory_tier": None}).texture_size == 777
    assert config.load_or_create_config({"memory_tier": "low"}).texture_size == 512
    assert cfg.dtype == "float32"
    config.CONFIG_PATH.write_text("{broken")
    assert config.load_or_create_config().memory_tier in config.TIERS


def test_config_from_an_older_version_still_loads(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "c.json")
    config.CONFIG_PATH.write_text(
        '{"platform": "cpu", "memory_tier": "low", "dtype": "float16", "voxel_resolution": 64,'
        ' "texture_size": 512, "offload_submodels": true, "gone": 1}'
    )
    cfg = config.load_or_create_config()
    assert cfg.dtype == "float32" and cfg.max_faces == 20_000


def test_cli_errors_are_short(tmp_path, capsys):
    assert cli(["--image", str(tmp_path / "missing.png")]) == 1
    assert "Image not found" in capsys.readouterr().err
    assert cli(["--image", SAMPLE, "--model", "offline", "--out", str(tmp_path / "a.obj")]) == 1
    assert ".glb" in capsys.readouterr().err
