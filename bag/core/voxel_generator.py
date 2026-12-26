from __future__ import annotations
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from bag.backends.dispatcher import BackendDispatcher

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

class VoxelPipeline:
    def __init__(self, dispatcher: BackendDispatcher):
        self.dispatcher = dispatcher
        self.field = SparseVoxelField()

    @torch.no_grad()
    def views_to_volume(self, views: dict[str, Image.Image], seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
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
        neural_out = []
        total_pts = coords.shape[0]
        for i in range(0, total_pts, chunk_size):
            neural_out.append(self.field(coords[i:i + chunk_size], latent))
        pred = torch.cat(neural_out, dim=0)

        sdf = (hull_sdf + 0.06 * torch.tanh(pred[:, 0])).reshape(res, res, res).float().cpu().numpy()
        colors = (0.85 * f_rgb[v_y, u_f] + 0.15 * torch.sigmoid(pred[:, 1:4])).reshape(res, res, res, 3).float().cpu().numpy()

        self.dispatcher.release_stage(self.field)
        return sdf, colors