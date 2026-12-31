"""
Single-image 3D reconstruction backends.

Every backend answers in the same frame, the one glTF uses: +Y up, subject facing +Z,
image right along +X, inside [-1, 1]^3.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates

from bag.backends.dispatcher import BackendDispatcher
from bag.core.mesh_baker import ColorField, extract_surface

CACHE_DIR = Path.home() / ".cache" / "brians_asset_generator"
MODELS = ("triposr", "instantmesh", "trellis", "offline")

# Upstream code is executed, so it is pinned to reviewed commits rather than tracking a branch
TRIPOSR_SOURCE = ("VAST-AI-Research/TripoSR", "107cefdc244c39106fa830359024f6a2f1c78871")
INSTANTMESH_SOURCE = ("TencentARC/InstantMesh", "08822c52fdc399b93ea00e4fa9e596344ed52ccc")


@dataclass
class Reconstruction:
    vertices: np.ndarray
    faces: np.ndarray
    color_field: ColorField
    release: Callable[[], None] = lambda: None  # call once the texture has been baked


def fetch_source(repo: str, commit: str) -> Path:
    """Check out `repo` at `commit` into the cache, atomically, and put it on sys.path."""
    dest = CACHE_DIR / f"{repo.split('/')[-1]}-{commit[:12]}"
    if not dest.exists():
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="fetch-", dir=CACHE_DIR))
        try:
            for args in (
                ["init", "-q"],
                ["fetch", "-q", "--depth", "1", f"https://github.com/{repo}.git", commit],
                ["checkout", "-q", "FETCH_HEAD"],
            ):
                run = subprocess.run(["git", *args], cwd=tmp, capture_output=True, text=True)
                if run.returncode != 0:
                    raise RuntimeError(f"could not fetch {repo}: {run.stderr.strip()}")
            tmp.rename(dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if str(dest) not in sys.path:
        sys.path.insert(0, str(dest))
    return dest


def _stub_missing(*names: str) -> None:
    """
    Stand in for compiled extensions that upstream imports at module level but that this package
    never calls (it runs its own marching cubes and texture baking).
    """
    for name in names:
        try:
            __import__(name)
        except ImportError:
            module = types.ModuleType(name)
            module.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = module
            parent, _, child = name.rpartition(".")
            if parent:
                setattr(sys.modules[parent], child, module)


def zup_to_gltf(points: np.ndarray) -> np.ndarray:
    """TripoSR and InstantMesh: Z up, subject facing +X."""
    return points[:, [1, 2, 0]]


def gltf_to_zup(points: np.ndarray) -> np.ndarray:
    return points[:, [2, 0, 1]]


class _TriplaneAdapter:
    """Shared path for models that answer density and colour queries at arbitrary points."""

    density_threshold: float
    chunk = 1 << 17

    def __init__(self, dispatcher: BackendDispatcher):
        self.dispatcher = dispatcher
        self.model = None

    def load(self) -> None:
        raise NotImplementedError

    def _encode(self, image: Image.Image, seed: int):
        raise NotImplementedError

    def _query(self, state, points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Density (N,) and RGB (N, 3) at model-frame points in [-1, 1]^3."""
        raise NotImplementedError

    def _sample(self, state, points: np.ndarray, what: int) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(points), self.chunk):
                pts = torch.as_tensor(points[i:i + self.chunk], dtype=torch.float32, device=self.dispatcher.device)
                out.append(self._query(state, pts)[what].float().cpu().numpy())
        return np.concatenate(out)

    def reconstruct(self, image: Image.Image, seed: int = 42) -> Reconstruction:
        self.load()
        with torch.no_grad():
            state = self._encode(image, seed)

        res = self.dispatcher.config.voxel_resolution
        lin = np.linspace(-1.0, 1.0, res, dtype=np.float32)
        grid = np.stack(np.meshgrid(lin, lin, lin, indexing="ij"), axis=-1).reshape(-1, 3)
        density = self._sample(state, grid, 0).reshape(res, res, res)
        verts, faces = extract_surface(self.density_threshold - density)
        return Reconstruction(
            vertices=zup_to_gltf(verts),
            faces=faces,
            color_field=lambda p: self._sample(state, gltf_to_zup(np.asarray(p)), 1),
            release=lambda: self.dispatcher.offload(self.model),
        )


class TripoSRAdapter(_TriplaneAdapter):
    density_threshold = 25.0  # upstream TSR.extract_mesh default

    def __init__(self, dispatcher: BackendDispatcher, model_path: str = "stabilityai/TripoSR"):
        super().__init__(dispatcher)
        self.model_path = model_path

    def load(self) -> None:
        if self.model is None:
            fetch_source(*TRIPOSR_SOURCE)
            _stub_missing("torchmcubes")
            sys.modules["torchmcubes"].__dict__.setdefault("marching_cubes", None)
            from tsr.system import TSR

            model = TSR.from_pretrained(self.model_path, config_name="config.yaml", weight_name="model.ckpt")
            model.renderer.set_chunk_size(8192 if self.dispatcher.config.memory_tier == "low" else 65536)
            self.model = model.eval()
        self.model.to(self.dispatcher.device)  # stays float32: upstream feeds float32 images

    def _encode(self, image: Image.Image, seed: int):
        grey = Image.new("RGBA", image.size, (127, 127, 127, 255))
        rgb = Image.alpha_composite(grey, image).convert("RGB")
        return self.model([rgb], device=self.dispatcher.device)[0]

    def _query(self, state, points):
        radius = self.model.renderer.cfg.radius
        out = self.model.renderer.query_triplane(self.model.decoder, points * radius, state)
        return out["density_act"].squeeze(-1), out["color"]


class InstantMeshAdapter(_TriplaneAdapter):
    """
    InstantMesh's NeRF variant. The FlexiCubes variant needs nvdiffrast and CUDA; this one yields
    a density field that the shared path meshes, so it also runs on Apple Silicon and CPU.
    """

    density_threshold = 10.0  # infer_config.mesh_threshold

    def __init__(self, dispatcher: BackendDispatcher, variant: Optional[str] = None):
        super().__init__(dispatcher)
        self.variant = variant or ("base" if dispatcher.config.memory_tier == "low" else "large")
        self.views = None

    def _build(self, source: Path):
        _stub_missing("mcubes", "cv2", "nvdiffrast", "nvdiffrast.torch")
        from omegaconf import OmegaConf
        from src.models.lrm import InstantNeRF

        cfg = OmegaConf.load(source / "configs" / f"instant-nerf-{self.variant}.yaml")
        return InstantNeRF(**cfg.model_config.params)

    def load(self) -> None:
        if self.model is None:
            source = fetch_source(*INSTANTMESH_SOURCE)
            from huggingface_hub import hf_hub_download

            from bag.core.multiview_diffusion import Zero123PlusViews

            model = self._build(source)
            ckpt = hf_hub_download("TencentARC/InstantMesh", f"instant_nerf_{self.variant}.ckpt")
            weights = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
            prefix = "lrm_generator."
            model.load_state_dict({k[len(prefix):]: v for k, v in weights.items() if k.startswith(prefix)})
            views = Zero123PlusViews(self.dispatcher, source)
            views.load()
            self.model, self.views = model.eval(), views

    def _encode(self, image: Image.Image, seed: int):
        steps = 30 if self.dispatcher.config.memory_tier == "low" else 75
        return self._planes(self.views.synthesize(image, seed=seed, steps=steps))

    def _planes(self, views: torch.Tensor):
        from src.utils.camera_util import get_zero123plus_input_cameras

        dev = self.dispatcher.device
        self.model.to(dev)
        cameras = get_zero123plus_input_cameras(batch_size=1, radius=4.0).to(dev)
        return self.model.forward_planes(views.unsqueeze(0).to(dev), cameras)

    def _query(self, state, points):
        out = self.model.synthesizer.forward_points(state, points.unsqueeze(0))
        return out["sigma"][0].squeeze(-1), out["rgb"][0].clamp(0.0, 1.0)


class TrellisAdapter:
    """Microsoft TRELLIS. Needs its own CUDA install; see the README."""

    def __init__(self, dispatcher: BackendDispatcher, repo_id: str = "microsoft/TRELLIS-image-large"):
        self.dispatcher = dispatcher
        self.repo_id = repo_id
        self.pipe = None

    def reconstruct(self, image: Image.Image, seed: int = 42) -> Reconstruction:
        if self.pipe is None:
            if self.dispatcher.device.type != "cuda":
                raise RuntimeError("TRELLIS needs an NVIDIA GPU")
            import os

            os.environ.setdefault("ATTN_BACKEND", "sdpa")
            from trellis.pipelines import TrellisImageTo3DPipeline

            self.pipe = TrellisImageTo3DPipeline.from_pretrained(self.repo_id)
        self.pipe.to(self.dispatcher.device)
        try:
            mesh = self.pipe.run(image, seed=seed, formats=["mesh"])["mesh"][0]
            return trellis_mesh_to_reconstruction(mesh)
        finally:
            self.dispatcher.offload(self.pipe)


def trellis_mesh_to_reconstruction(mesh) -> Reconstruction:
    from scipy.spatial import cKDTree

    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("TRELLIS returned an empty mesh")
    # Z up, facing -Y, in [-0.5, 0.5]^3
    verts = mesh.vertices.detach().float().cpu().numpy() @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) * 2.0
    faces = mesh.faces.detach().cpu().numpy().astype(np.int64)
    if mesh.vertex_attrs is None:
        return Reconstruction(verts, faces, lambda p: np.full((len(p), 3), 0.75))
    rgb = np.clip(mesh.vertex_attrs[:, :3].detach().float().cpu().numpy(), 0.0, 1.0)
    tree = cKDTree(verts)

    def color(points: np.ndarray) -> np.ndarray:
        dist, idx = tree.query(points, k=3)
        w = 1.0 / np.maximum(dist, 1e-6)
        return (rgb[idx] * (w / w.sum(axis=1, keepdims=True))[..., None]).sum(axis=1)

    return Reconstruction(verts, faces, color)


class OfflineAdapter:
    """
    Model-free reconstruction: inflates the silhouette into the union of the largest balls that
    fit inside it, then projects the picture through the result. Rounded and symmetric front to
    back, but deterministic, always closed, and needs no downloads.
    """

    def __init__(self, dispatcher: BackendDispatcher, depth: float = 0.65):
        self.dispatcher = dispatcher
        self.depth = depth  # thickness front-to-back relative to width

    def reconstruct(self, image: Image.Image, seed: int = 42) -> Reconstruction:
        res = self.dispatcher.config.voxel_resolution
        n = 256
        alpha = np.asarray(image.getchannel("A").resize((n, n), Image.Resampling.BOX))
        mask = np.pad(alpha > 127, 1)
        if not mask.any():
            raise ValueError("The subject's silhouette is empty.")
        # Radius of the largest disc centred on each pixel, in [-1, 1] units; row 0 is the top
        radius = np.maximum(distance_transform_edt(mask)[1:-1, 1:-1] - 0.5, 0.0) * (2.0 / n)
        power = np.where(radius > 0, radius ** 2, -1e3).astype(np.float32)[::-1]  # now indexed [y, x]

        centre = ((np.arange(n) + 0.5) * 2.0 / n - 1.0).astype(np.float32)
        lin = np.linspace(-1.0, 1.0, res, dtype=np.float32)
        sq = (lin[:, None] - centre[None, :]) ** 2  # (res, n)
        # Squared half-thickness: max over discs of r^2 - |p - c|^2, one axis at a time
        rows = np.stack([(power - sq[i]).max(axis=1) for i in range(res)])  # (x, cy)
        height2 = np.stack([(rows - sq[j]).max(axis=1) for j in range(res)], axis=1)  # (x, y)

        sdf = (lin[None, None, :] / self.depth) ** 2 - height2[:, :, None]
        verts, faces = extract_surface(sdf)
        return Reconstruction(verts, faces, projected_color_field(image))


def projected_color_field(image: Image.Image) -> ColorField:
    """Look colours up straight from the picture, extending the subject's own colours past its edge."""
    rgba = np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0
    solid = rgba[..., 3] > 0.9
    core = binary_erosion(solid, iterations=2)
    keep = core if core.any() else solid if solid.any() else rgba[..., 3] > 0
    nearest = distance_transform_edt(~keep, return_distances=False, return_indices=True)
    rgb = rgba[..., :3][tuple(nearest)]
    h, w = rgb.shape[:2]

    def sample(points: np.ndarray) -> np.ndarray:
        coords = np.stack([(1.0 - points[:, 1]) * 0.5 * h - 0.5, (points[:, 0] + 1.0) * 0.5 * w - 0.5])
        return np.stack([map_coordinates(rgb[..., c], coords, order=1, mode="nearest") for c in range(3)], axis=1)

    return sample


class VoxelPipeline:
    """Runs the requested backend and, unless told not to, falls back to the offline one."""

    def __init__(self, dispatcher: BackendDispatcher):
        self.adapters = {
            "triposr": TripoSRAdapter(dispatcher),
            "instantmesh": InstantMeshAdapter(dispatcher),
            "trellis": TrellisAdapter(dispatcher),
            "offline": OfflineAdapter(dispatcher),
        }

    def reconstruct(
        self, image: Image.Image, model: str = "triposr", seed: int = 42, allow_fallback: bool = True
    ) -> tuple[Reconstruction, str, Optional[str]]:
        """Returns (reconstruction, backend that produced it, why the requested one didn't)."""
        if model not in self.adapters:
            raise ValueError(f"Unknown model '{model}'. Choose from {', '.join(MODELS)}.")
        print(f"[BriansAssetGenerator] Running '{model}' 3D reconstruction...")
        try:
            return self.adapters[model].reconstruct(image, seed=seed), model, None
        except Exception as exc:
            if model == "offline":
                raise
            reason = f"{type(exc).__name__}: {exc}"
            if not allow_fallback:
                raise RuntimeError(f"'{model}' failed ({reason})") from exc
        print(f"[BriansAssetGenerator] WARNING: '{model}' failed ({reason}). Using 'offline' instead.")
        return self.adapters["offline"].reconstruct(image, seed=seed), "offline", reason
