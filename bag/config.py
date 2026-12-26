from __future__ import annotations
import os
import json
import platform
from dataclasses import dataclass, asdict
from pathlib import Path
import torch

CONFIG_PATH = Path.home() / ".brians_asset_generator.json"

@dataclass
class EngineConfig:
    platform: str
    memory_tier: str
    dtype: str
    voxel_resolution: int
    texture_size: int
    offload_submodels: bool

def detect_hardware() -> EngineConfig:
    sys_os = platform.system().lower()
    if sys_os == "darwin" and torch.backends.mps.is_available():
        plat = "macos_mps"
    elif torch.cuda.is_available():
        plat = "windows_cuda" if sys_os == "windows" else "linux_cuda"
    else:
        plat = "cpu"

    mem_gb = 16.0
    if plat in ("windows_cuda", "linux_cuda"):
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    elif plat == "macos_mps":
        mem_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)

    if mem_gb <= 18.0:
        return EngineConfig(plat, "low", "float16", 64, 512, True)
    elif mem_gb <= 36.0:
        return EngineConfig(plat, "medium", "float16", 128, 1024, True)
    else:
        return EngineConfig(plat, "high", "bfloat16", 256, 2048, False)

def load_or_create_config(override: dict | None = None) -> EngineConfig:
    if CONFIG_PATH.exists() and not override:
        data = json.loads(CONFIG_PATH.read_text())
        return EngineConfig(**data)
    cfg = detect_hardware()
    if override:
        for k, v in override.items():
            if v is not None and hasattr(cfg, k):
                setattr(cfg, k, v)
    CONFIG_PATH.write_text(json.dumps(asdict(cfg), indent=2))
    return cfg