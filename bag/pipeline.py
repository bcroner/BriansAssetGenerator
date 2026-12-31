"""The image/prompt to asset pipeline shared by the CLI and the server."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from bag.backends.dispatcher import BackendDispatcher
from bag.config import EngineConfig
from bag.core.mesh_baker import bake_mesh_to_glb
from bag.core.multiview_diffusion import ConceptSynthesizer
from bag.core.preprocessor import prepare_reference_image
from bag.core.voxel_generator import MODELS, VoxelPipeline
from bag.rigging.auto_rigger import RIG_PRESETS


@dataclass
class GenerationResult:
    glb_path: str
    bdb_path: Optional[str]
    model_requested: str
    model_used: str
    fallback_reason: Optional[str]
    auto_rigged: bool


class AssetPipeline:
    def __init__(self, config: EngineConfig):
        self.config = config
        self.dispatcher = BackendDispatcher(config)
        self.concepts = ConceptSynthesizer(self.dispatcher)
        self.voxels = VoxelPipeline(self.dispatcher)
        self._lock = threading.Lock()  # one job at a time: the models share one accelerator

    def generate(
        self,
        image: Optional[str] = None,
        prompt: Optional[str] = None,
        output_path: str = "asset.glb",
        bdb_path: Optional[str] = None,
        model: str = "triposr",
        auto_rig: bool = False,
        rig_type: str = "humanoid",
        seed: int = 42,
        target_faces: Optional[int] = None,
        allow_fallback: bool = True,
        concept_path: Optional[str] = None,
    ) -> GenerationResult:
        if not image and not prompt:
            raise ValueError("Provide either an image or a prompt.")
        if model not in MODELS:
            raise ValueError(f"Unknown model '{model}'. Choose from {', '.join(MODELS)}.")
        if rig_type not in RIG_PRESETS:
            raise ValueError(f"Unknown rig type '{rig_type}'. Choose from {', '.join(RIG_PRESETS)}.")
        if Path(output_path).suffix.lower() != ".glb":
            raise ValueError("The output path must end in .glb.")
        if bdb_path and Path(bdb_path).suffix.lower() != ".bdb":
            raise ValueError("The BriansDB output path must end in .bdb.")
        if not prompt and not Path(image).is_file():  # a prompt wins when both are given
            raise FileNotFoundError(f"Image not found: {image}")

        with self._lock:
            source = image
            if prompt:
                print(f"[BriansAssetGenerator] Synthesizing concept from prompt: '{prompt}'")
                source = self.concepts.prompt_to_concept(prompt, seed=seed)
                if concept_path:
                    source.save(concept_path)
            subject = prepare_reference_image(source, prefer_offline=(model == "offline"))
            recon, used, reason = self.voxels.reconstruct(subject, model, seed, allow_fallback)
            try:
                bake_mesh_to_glb(
                    recon.vertices, recon.faces, recon.color_field, output_path,
                    texture_size=self.config.texture_size,
                    auto_rig=auto_rig, rig_type=rig_type, bdb_output_path=bdb_path,
                    target_faces=target_faces or self.config.max_faces,
                )
            finally:
                recon.release()
        return GenerationResult(output_path, bdb_path, model, used, reason, auto_rig)
