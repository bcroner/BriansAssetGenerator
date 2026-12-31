"""Diffusion stages: text to concept image, and single image to six views (Zero123++)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from bag.backends.dispatcher import BackendDispatcher


class ConceptSynthesizer:
    """Text prompt to a concept image with SDXL-Turbo."""

    def __init__(self, dispatcher: BackendDispatcher, model_id: str = "stabilityai/sdxl-turbo"):
        self.dispatcher = dispatcher
        self.model_id = model_id
        self._pipe = None

    def _load(self) -> None:
        if self._pipe is None:
            from diffusers import AutoPipelineForText2Image

            self._pipe = AutoPipelineForText2Image.from_pretrained(
                self.model_id, torch_dtype=self.dispatcher.dtype, variant="fp16"
            )
        # Every call: a previous request may have parked the pipeline on the CPU
        self._pipe.to(self.dispatcher.device)

    def prompt_to_concept(self, prompt: str, seed: int = 42, steps: int = 4) -> Image.Image:
        self._load()
        try:
            return self._pipe(
                prompt=(
                    f"3D game asset render of {prompt}, centered, studio lighting, "
                    "solid white background, full object visible"
                ),
                num_inference_steps=steps,
                guidance_scale=0.0,
                generator=torch.Generator(device="cpu").manual_seed(seed),
            ).images[0]
        finally:
            self.dispatcher.offload(self._pipe)


class Zero123PlusViews:
    """Six fixed views of the subject, with InstantMesh's white-background UNet."""

    def __init__(self, dispatcher: BackendDispatcher, source_dir: Path, model_id: str = "sudo-ai/zero123plus-v1.2"):
        self.dispatcher = dispatcher
        self.source_dir = source_dir
        self.model_id = model_id
        self._pipe = None

    def load(self) -> None:
        if self._pipe is None:
            from diffusers import DiffusionPipeline, EulerAncestralDiscreteScheduler
            from huggingface_hub import hf_hub_download

            half = self.dispatcher.device.type == "cuda"
            pipe = DiffusionPipeline.from_pretrained(
                self.model_id,
                custom_pipeline=str(self.source_dir / "zero123plus"),
                torch_dtype=torch.float16 if half else torch.float32,
            )
            pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
                pipe.scheduler.config, timestep_spacing="trailing"
            )
            unet = hf_hub_download("TencentARC/InstantMesh", "diffusion_pytorch_model.bin")
            pipe.unet.load_state_dict(torch.load(unet, map_location="cpu", weights_only=True), strict=True)
            self._pipe = pipe

    def synthesize(self, image: Image.Image, seed: int = 42, steps: int = 75) -> torch.Tensor:
        """Returns (6, 3, 320, 320) in [0, 1]."""
        self.load()
        self._pipe.to(self.dispatcher.device)
        torch.manual_seed(seed)  # upstream also draws reference noise from the global generator
        try:
            sheet = self._pipe(
                image,
                num_inference_steps=steps,
                generator=torch.Generator(device="cpu").manual_seed(seed),
            ).images[0]
        finally:
            self.dispatcher.offload(self._pipe)
        return split_view_sheet(sheet)


def split_view_sheet(sheet: Image.Image) -> torch.Tensor:
    """Zero123++ returns a 640x960 sheet: three rows of two 320px views."""
    arr = np.asarray(sheet.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[0] // 3, arr.shape[1] // 2
    tiles = arr.reshape(3, h, 2, w, 3).transpose(0, 2, 1, 3, 4).reshape(6, h, w, 3)
    return torch.from_numpy(tiles.copy()).permute(0, 3, 1, 2)
