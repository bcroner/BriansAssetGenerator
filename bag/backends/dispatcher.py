import os
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from bag.config import EngineConfig

class BackendDispatcher:
    def __init__(self, config: EngineConfig):
        self.config = config
        if self.config.platform == "macos_mps":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
        self.device = self._resolve_device()
        self.dtype = getattr(torch, config.dtype)

    def _resolve_device(self) -> torch.device:
        if self.config.platform == "macos_mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if self.config.platform in ("windows_cuda", "linux_cuda", "linux_rocm") and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")

    @staticmethod
    def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask=None) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)

    def activate_stage(self, module: nn.Module) -> nn.Module:
        module.to(device=self.device, dtype=self.dtype)
        return module

    def release_stage(self, module: nn.Module):
        if not self.config.offload_submodels:
            return
        module.to("cpu")
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()
