from __future__ import annotations
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from bag.config import load_or_create_config
from bag.backends.dispatcher import BackendDispatcher
from bag.core.preprocessor import prepare_reference_image
from bag.core.multiview_diffusion import MultiViewSynthesizer
from bag.core.voxel_generator import VoxelPipeline
from bag.core.mesh_baker import extract_and_bake_glb

app = FastAPI(title="BriansAssetGenerator API", version="0.3.0")
cfg = load_or_create_config()
dispatcher = BackendDispatcher(cfg)
mv_synth = MultiViewSynthesizer(dispatcher)

class GenerateRequest(BaseModel):
    image_path: Optional[str] = None
    prompt: Optional[str] = None
    output_path: str = "generated_asset.glb"
    export_bdb: bool = False
    bdb_output_path: Optional[str] = None
    model: str = "triposr"
    auto_rig: bool = False
    rig_type: str = "humanoid"
    seed: int = 42

@app.get("/health")
def health():
    return {"status": "ok", "platform": cfg.platform, "memory_tier": cfg.memory_tier}

@app.post("/generate")
def generate_asset(req: GenerateRequest):
    if not req.image_path and not req.prompt:
        raise HTTPException(status_code=400, detail="Provide either image_path or prompt.")

    bdb_path = None
    if req.bdb_output_path:
        bdb_path = req.bdb_output_path
    elif req.export_bdb:
        bdb_path = str(Path(req.output_path).with_suffix(".bdb"))

    if req.prompt:
        raw_img = mv_synth.prompt_to_concept(req.prompt, seed=req.seed)
        clean_img = prepare_reference_image(raw_img)
    else:
        clean_img = prepare_reference_image(req.image_path)

    views = mv_synth.synthesize_orthographic_views(clean_img)
    pipeline = VoxelPipeline(dispatcher, model_backend=req.model)
    sdf, colors = pipeline.views_to_volume(views, seed=req.seed)
    out = extract_and_bake_glb(
        sdf,
        colors,
        req.output_path,
        texture_size=cfg.texture_size,
        auto_rig=req.auto_rig,
        rig_type=req.rig_type,
        bdb_output_path=bdb_path,
    )
    return {
        "status": "completed",
        "glb_path": out,
        "bdb_path": bdb_path,
        "model": req.model,
        "auto_rigged": req.auto_rig,
    }

def start():
    uvicorn.run(app, host="127.0.0.1", port=8420)

if __name__ == "__main__":
    start()
