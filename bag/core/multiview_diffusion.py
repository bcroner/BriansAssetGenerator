from __future__ import annotations
import torch
from PIL import Image, ImageOps
from bag.backends.dispatcher import BackendDispatcher

class MultiViewSynthesizer:
    def __init__(self, dispatcher: BackendDispatcher, model_id: str = "stabilityai/sdxl-turbo"):
        self.dispatcher = dispatcher
        self.model_id = model_id
        self._pipe = None

    def _load_text2img(self):
        if self._pipe is None:
            from diffusers import AutoPipelineForText2Image
            self._pipe = AutoPipelineForText2Image.from_pretrained(
                self.model_id,
                torch_dtype=self.dispatcher.dtype,
                variant="fp16" if self.dispatcher.dtype == torch.float16 else None,
            )
            if self.dispatcher.config.offload_submodels and self.dispatcher.device.type == "cuda":
                self._pipe.enable_model_cpu_offload()
            else:
                self._pipe.to(self.dispatcher.device)

    def prompt_to_concept(self, prompt: str, seed: int = 42, steps: int = 4) -> Image.Image:
        self._load_text2img()
        gen = torch.Generator(device="cpu").manual_seed(seed)
        full_prompt = f"3D game asset render of {prompt}, centered, studio lighting, solid white background, full object visible"
        result = self._pipe(
            prompt=full_prompt,
            num_inference_steps=steps,
            guidance_scale=0.0,
            generator=gen,
        ).images[0]

        if self.dispatcher.config.offload_submodels:
            self._pipe.to("cpu")
            if self.dispatcher.device.type == "mps":
                torch.mps.empty_cache()
            elif self.dispatcher.device.type == "cuda":
                torch.cuda.empty_cache()
        return result

    def synthesize_orthographic_views(self, front_rgba: Image.Image) -> dict[str, Image.Image]:
        back = ImageOps.mirror(front_rgba)
        w, h = front_rgba.size
        left = front_rgba.resize((max(1, int(w * 0.65)), h), Image.Resampling.LANCZOS)
        left_canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        left_canvas.paste(left, ((w - left.width) // 2, 0))
        right_canvas = ImageOps.mirror(left_canvas)
        return {
            "front": front_rgba,
            "back": back,
            "left": left_canvas,
            "right": right_canvas,
        }