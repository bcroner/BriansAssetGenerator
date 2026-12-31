from __future__ import annotations

import gc
import os

import torch

from bag.config import EngineConfig


class BackendDispatcher:
    """Resolves the torch device and dtypes, and returns memory between stages."""

    def __init__(self, config: EngineConfig):
        self.config = config
        if config.platform == "macos_mps":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
        self.device = self._resolve_device()
        self.dtype = getattr(torch, config.dtype) if self.device.type != "cpu" else torch.float32

    def _resolve_device(self) -> torch.device:
        plat = self.config.platform
        if plat == "macos_mps" and torch.backends.mps.is_available():
            return torch.device("mps")
        if plat in ("windows_cuda", "linux_cuda", "linux_rocm") and torch.cuda.is_available():
            return torch.device("cuda")
        if plat != "cpu":
            print(f"[BriansAssetGenerator] '{plat}' is not available on this machine; using the CPU.")
        return torch.device("cpu")

    def free_memory(self) -> None:
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

    def offload(self, module) -> None:
        """Move a model (or diffusers pipeline) off the accelerator when the tier asks for it."""
        if self.config.offload_submodels and self.device.type != "cpu":
            module.to("cpu")
            self.free_memory()
