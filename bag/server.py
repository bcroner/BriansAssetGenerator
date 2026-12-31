"""
Local REST server. BriansGameEngine's AssetGeneratorBridge starts `bag-server` itself, waits ten
seconds for /health, and reads errors from a string `detail`, so startup must stay light and
every error must carry a plain-text detail.
"""
from __future__ import annotations

import argparse
import threading
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from bag import __version__
from bag.cli import add_config_args, config_from_args
from bag.config import load_or_create_config

LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

app = FastAPI(title="BriansAssetGenerator API", version=__version__)
app.state.config = None
app.state.pipeline = None
_init_lock = threading.Lock()


class GenerateRequest(BaseModel):
    image_path: Optional[str] = None
    prompt: Optional[str] = None
    output_path: str = "generated_asset.glb"
    export_bdb: bool = False
    bdb_output_path: Optional[str] = None
    model: str = "triposr"
    allow_fallback: bool = True
    auto_rig: bool = False
    rig_type: str = "humanoid"
    target_faces: Optional[int] = None
    seed: int = 42


def _config():
    with _init_lock:
        if app.state.config is None:
            app.state.config = load_or_create_config()
        return app.state.config


def _pipeline():
    cfg = _config()
    with _init_lock:
        if app.state.pipeline is None:
            from bag.pipeline import AssetPipeline

            app.state.pipeline = AssetPipeline(cfg)
        return app.state.pipeline


@app.middleware("http")
async def local_callers_only(request: Request, call_next):
    """Requests name files to read and write, so web pages must not be able to send them."""
    origin = request.headers.get("origin")
    hosts = [request.url.hostname] + ([urlsplit(origin).hostname] if origin else [])
    if any(h not in LOCAL_HOSTS for h in hosts):
        return JSONResponse({"detail": "Only local callers are allowed."}, status_code=403)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_as_text(request: Request, exc: RequestValidationError):
    parts = [f"{'.'.join(str(x) for x in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()]
    return JSONResponse({"detail": "; ".join(parts)}, status_code=422)


@app.get("/health")
def health():
    cfg = _config()
    return {"status": "ok", "version": __version__, "platform": cfg.platform, "memory_tier": cfg.memory_tier}


@app.post("/generate")
def generate_asset(req: GenerateRequest):
    bdb_path = req.bdb_output_path or (str(Path(req.output_path).with_suffix(".bdb")) if req.export_bdb else None)
    try:
        result = _pipeline().generate(
            image=req.image_path, prompt=req.prompt, output_path=req.output_path, bdb_path=bdb_path,
            model=req.model, auto_rig=req.auto_rig, rig_type=req.rig_type, seed=req.seed,
            target_faces=req.target_faces, allow_fallback=req.allow_fallback,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc
    return {
        "status": "completed",
        "glb_path": result.glb_path,
        "bdb_path": result.bdb_path,
        "model": result.model_requested,
        "model_used": result.model_used,
        "fallback_reason": result.fallback_reason,
        "auto_rigged": result.auto_rigged,
    }


def start(argv=None) -> None:
    import uvicorn

    parser = argparse.ArgumentParser(prog="bag-server", description="BriansAssetGenerator REST server (local only)")
    parser.add_argument("--port", type=int, default=8420)
    add_config_args(parser)
    args = parser.parse_args(argv)
    app.state.config = config_from_args(args)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    start()
