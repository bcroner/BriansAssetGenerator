from __future__ import annotations
import sys
import subprocess
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from bag.backends.dispatcher import BackendDispatcher

CACHE_DIR = Path.home() / ".cache" / "brians_asset_generator"

class SparseVoxelField(nn.Module):
    def __init__(self, latent_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.coord_net = nn.Sequential(
            nn.Linear(3 + latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, coords: torch.Tensor, latent: torch.Tensor) -> torch.Tensor:
        z = latent.expand(coords.shape[0], -1)
        return self.coord_net(torch.cat([coords, z], dim=-1))

class TripoSRAdapter:
    def __init__(self, dispatcher: BackendDispatcher, repo_id: str = "stabilityai/TripoSR"):
        self.dispatcher = dispatcher
        self.repo_id = repo_id
        self.model = None
        self.repo_dir = CACHE_DIR / "TripoSR_src"

    def is_available(self) -> bool:
        try:
            if not self.repo_dir.exists():
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                src_url = "https://github.com" + "/VAST-AI-Research/TripoSR.git"
                subprocess.run(
                    ["git", "clone", "--depth", "1", src_url, str(self.repo_dir)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            if str(self.repo_dir) not in sys.path:
                sys.path.insert(0, str(self.repo_dir))
            if self.model is None:
                import types
                if "torchmcubes" not in sys.modules:
                    m = types.ModuleType("torchmcubes")
                    m.marching_cubes = lambda *a, **k: None
                    sys.modules["torchmcubes"] = m
                from tsr.system import TSR
                run_dtype = torch.float32 if self.dispatcher.device.type in ("mps", "cpu") else self.dispatcher.dtype
                self.model = TSR.from_pretrained(
                    self.repo_id,
                    config_name="config.yaml",
                    weight_name="model.ckpt",
                )
                self.model.renderer.set_chunk_size(8192 if self.dispatcher.config.memory_tier == "low" else 16384)
                self.model.to(device=self.dispatcher.device, dtype=run_dtype)
            return True
        except Exception as exc:
            print(f"[BriansAssetGenerator] TripoSR unavailable ({exc}); falling back.")
            return False

    @torch.no_grad()
    def predict_volume(self, views: dict[str, Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        front_rgba = views["front"]
        res = self.dispatcher.config.voxel_resolution
        dev = self.dispatcher.device
        run_dtype = torch.float32 if dev.type in ("mps", "cpu") else self.dispatcher.dtype

        bg = Image.new("RGBA", front_rgba.size, (127, 127, 127, 255))
        comp = Image.alpha_composite(bg, front_rgba).convert("RGB")

        scene_codes = self.model([comp], device=dev)
        lin = torch.linspace(-0.85, 0.85, res, device=dev, dtype=run_dtype)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        coords = torch.stack([gx, gy, gz], dim=-1).reshape(1, -1, 3)

        chunk = 32768 if self.dispatcher.config.memory_tier == "low" else 65536
        densities, colors = [], []
        for i in range(0, coords.shape[1], chunk):
            pts = coords[:, i:i + chunk, :]
            out = self.model.renderer.query_triplane(self.model.decoder, pts, scene_codes)
            densities.append(out["density_act"].squeeze(0).squeeze(-1).cpu())
            colors.append(out["color"].squeeze(0).cpu())

        density_grid = torch.cat(densities, dim=0).reshape(res, res, res).numpy()
        color_grid = torch.cat(colors, dim=0).reshape(res, res, res, 3).numpy()
        sdf = 10.0 - density_grid

        if self.dispatcher.config.offload_submodels:
            self.model.to("cpu")
            if dev.type == "mps":
                torch.mps.empty_cache()
            elif dev.type == "cuda":
                torch.cuda.empty_cache()

        return sdf, np.clip(color_grid, 0.0, 1.0)

class InstantMeshAdapter:
    def __init__(self, dispatcher: BackendDispatcher, repo_id: str = "TencentARC/InstantMesh"):
        self.dispatcher = dispatcher
        self.repo_id = repo_id
        self.repo_dir = CACHE_DIR / "InstantMesh_src"

    def is_available(self) -> bool:
        try:
            if not self.repo_dir.exists():
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                src_url = "https://github.com" + "/TencentARC/InstantMesh.git"
                subprocess.run(
                    ["git", "clone", "--depth", "1", src_url, str(self.repo_dir)],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            if str(self.repo_dir) not in sys.path:
                sys.path.insert(0, str(self.repo_dir))
            import src.models.lrm_mesh
            return True
        except Exception as exc:
            print(f"[BriansAssetGenerator] InstantMesh unavailable ({exc}); falling back.")
            return False

    @torch.no_grad()
    def predict_volume(self, views: dict[str, Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        raise RuntimeError("InstantMesh checkpoint weights require CUDA flexicubes; falling back to SparseVoxelField.")

class TrellisAdapter:
    def __init__(self, dispatcher: BackendDispatcher, repo_id: str = "microsoft/TRELLIS-image-large"):
        self.dispatcher = dispatcher
        self.repo_id = repo_id
        self.pipe = None

    def is_available(self) -> bool:
        try:
            import os
            os.environ.setdefault("ATTN_BACKEND", "sdpa")
            os.environ.setdefault("SPARSE_BACKEND", "pytorch")
            from trellis.pipelines import TrellisImageTo3DPipeline
            if self.pipe is None:
                self.pipe = TrellisImageTo3DPipeline.from_pretrained(self.repo_id)
                if not self.dispatcher.config.offload_submodels:
                    self.pipe.to(self.dispatcher.device)
            return True
        except Exception as exc:
            print(f"[BriansAssetGenerator] TRELLIS runtime unavailable ({exc}); falling back.")
            return False

    @torch.no_grad()
    def predict_volume(self, views: dict[str, Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        outputs = self.pipe.run(views["front"])
        mesh = outputs["mesh"][0]
        res = self.dispatcher.config.voxel_resolution
        verts = mesh.vertices.detach().cpu().numpy()
        lin = np.linspace(-1.0, 1.0, res, dtype=np.float32)
        gx, gy, gz = np.meshgrid(lin, lin, lin, indexing="ij")
        grid_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
        from scipy.spatial import cKDTree
        dists, _ = cKDTree(verts).query(grid_pts, k=1)
        sdf = (dists - (2.0 / res)).reshape(res, res, res)
        colors = np.ones((res, res, res, 3), dtype=np.float32) * 0.75
        return sdf, colors

class VoxelPipeline:
    def __init__(self, dispatcher: BackendDispatcher, model_backend: str = "triposr"):
        self.dispatcher = dispatcher
        self.model_backend = model_backend.lower()
        self.field = SparseVoxelField()
        self.adapters = {
            "triposr": TripoSRAdapter(dispatcher),
            "instantmesh": InstantMeshAdapter(dispatcher),
            "trellis": TrellisAdapter(dispatcher),
        }

    @torch.no_grad()
    def views_to_volume(self, views: dict[str, Image.Image], seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
        if self.model_backend != "offline" and self.model_backend in self.adapters:
            adapter = self.adapters[self.model_backend]
            if adapter.is_available():
                try:
                    print(f"[BriansAssetGenerator] Running '{self.model_backend}' 3D reconstruction...")
                    return adapter.predict_volume(views)
                except Exception as exc:
                    print(f"[BriansAssetGenerator] '{self.model_backend}' runtime fallback ({exc}).")

        torch.manual_seed(seed)
        res = self.dispatcher.config.voxel_resolution
        dev = self.dispatcher.device
        dt = self.dispatcher.dtype
        self.dispatcher.activate_stage(self.field)

        front = views["front"]
        side = views.get("left", front)

        f_arr = np.asarray(front, dtype=np.float32) / 255.0
        s_arr = np.asarray(side, dtype=np.float32) / 255.0

        f_alpha = torch.tensor(f_arr[:, :, 3], device=dev, dtype=dt)
        s_alpha = torch.tensor(s_arr[:, :, 3], device=dev, dtype=dt)
        f_rgb = torch.tensor(f_arr[:, :, :3], device=dev, dtype=dt)

        mask = f_arr[:, :, 3] > 0.1
        if mask.any():
            mean_rgb = f_arr[:, :, :3][mask].mean(axis=0)
        else:
            mean_rgb = np.full((3,), 0.6, dtype=np.float32)

        latent = torch.randn((1, 256), device=dev, dtype=dt)
        latent[0, :3] = torch.tensor(mean_rgb, device=dev, dtype=dt)

        lin = torch.linspace(-1.0, 1.0, res, device=dev, dtype=dt)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        coords = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)

        u_f = ((coords[:, 0] + 1.0) * 0.5 * (front.width - 1)).long().clamp(0, front.width - 1)
        v_y = ((1.0 - (coords[:, 1] + 1.0) * 0.5) * (front.height - 1)).long().clamp(0, front.height - 1)
        u_s = ((coords[:, 2] + 1.0) * 0.5 * (side.width - 1)).long().clamp(0, side.width - 1)

        sil_front = f_alpha[v_y, u_f]
        sil_side = s_alpha[v_y, u_s]
        combined_sil = torch.minimum(sil_front, sil_side)

        radial = torch.sqrt((coords[:, 0] ** 2 + coords[:, 2] ** 2).clamp(min=0.0))
        hull_sdf = radial - 0.85 * combined_sil

        chunk_size = 65536
        neural_out = list()
        total_pts = len(coords)
        for i in range(0, total_pts, chunk_size):
            neural_out.append(self.field(coords[i:i + chunk_size], latent))
        pred = torch.cat(neural_out, dim=0)

        sdf = (hull_sdf + 0.06 * torch.tanh(pred[:, 0])).reshape(res, res, res).float().cpu().numpy()
        colors = (0.85 * f_rgb[v_y, u_f] + 0.15 * torch.sigmoid(pred[:, 1:4])).reshape(res, res, res, 3).float().cpu().numpy()

        self.dispatcher.release_stage(self.field)
        return sdf, colors
