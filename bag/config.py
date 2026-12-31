from __future__ import annotations

import json
import os
import platform
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Optional

import torch

CONFIG_PATH = Path(os.environ.get("BAG_CONFIG", Path.home() / ".brians_asset_generator.json"))

PLATFORMS = ("macos_mps", "windows_cuda", "linux_cuda", "linux_rocm", "cpu")
TIERS = {
    "low": {"voxel_resolution": 64, "texture_size": 512, "max_faces": 20_000, "offload_submodels": True},
    "medium": {"voxel_resolution": 128, "texture_size": 1024, "max_faces": 50_000, "offload_submodels": True},
    "high": {"voxel_resolution": 256, "texture_size": 2048, "max_faces": 150_000, "offload_submodels": False},
}


@dataclass
class EngineConfig:
    platform: str
    memory_tier: str
    dtype: str
    voxel_resolution: int
    texture_size: int
    offload_submodels: bool
    max_faces: int = 50_000


def _dtype_for(plat: str, tier: str) -> str:
    if plat == "cpu":
        return "float32"  # half precision is slow or unimplemented for many CPU ops
    return "bfloat16" if tier == "high" else "float16"


def make_config(plat: str, tier: str) -> EngineConfig:
    return EngineConfig(platform=plat, memory_tier=tier, dtype=_dtype_for(plat, tier), **TIERS[tier])


def detect_hardware() -> EngineConfig:
    sys_os = platform.system().lower()
    mem_gb = 16.0
    if sys_os == "darwin" and torch.backends.mps.is_available():
        plat = "macos_mps"
        mem_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    elif torch.cuda.is_available():
        if sys_os == "windows":
            plat = "windows_cuda"
        else:
            plat = "linux_rocm" if getattr(torch.version, "hip", None) else "linux_cuda"
        mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    else:
        plat = "cpu"
    return make_config(plat, "low" if mem_gb <= 18.0 else "medium" if mem_gb <= 36.0 else "high")


def save_config(cfg: EngineConfig, path: Optional[Path] = None) -> Path:
    path = path or CONFIG_PATH
    path.write_text(json.dumps(asdict(cfg), indent=2))
    return path


def _read_saved() -> dict:
    try:
        data = json.loads(CONFIG_PATH.read_text())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(f"[BriansAssetGenerator] Ignoring unreadable config {CONFIG_PATH} ({exc}).")
        return {}
    if not isinstance(data, dict):
        return {}
    known = {f.name for f in fields(EngineConfig)}
    data = {k: v for k, v in data.items() if k in known}
    if data.get("memory_tier") not in TIERS or data.get("platform") not in PLATFORMS:
        return {}
    return data


def load_or_create_config(override: Optional[dict] = None) -> EngineConfig:
    """
    Saved settings (or detected hardware) with `override` applied for this run only.
    Overrides are never written back; call save_config() to keep them.
    """
    override = {k: v for k, v in (override or {}).items() if v is not None}
    detected = detect_hardware()
    saved = _read_saved()

    plat = override.get("platform") or saved.get("platform") or detected.platform
    tier = override.get("memory_tier") or saved.get("memory_tier") or detected.memory_tier
    if plat not in PLATFORMS:
        raise ValueError(f"Unknown platform '{plat}'. Choose from {', '.join(PLATFORMS)}.")
    if tier not in TIERS:
        raise ValueError(f"Unknown tier '{tier}'. Choose from {', '.join(TIERS)}.")

    cfg = make_config(plat, tier)
    # Hand-edited values in the file count unless this run picked a different tier
    layers = [override] if tier != saved.get("memory_tier") else [saved, override]
    for layer in layers:
        for key in ("voxel_resolution", "texture_size", "offload_submodels", "max_faces"):
            if key in layer:
                setattr(cfg, key, layer[key])
    if not 16 <= int(cfg.voxel_resolution) <= 512:
        raise ValueError("voxel_resolution must be between 16 and 512.")
    if not 64 <= int(cfg.texture_size) <= 8192:
        raise ValueError("texture_size must be between 64 and 8192.")
    return cfg
