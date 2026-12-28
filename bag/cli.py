from __future__ import annotations
import argparse
from pathlib import Path
from bag.config import load_or_create_config
from bag.backends.dispatcher import BackendDispatcher
from bag.core.preprocessor import prepare_reference_image
from bag.core.multiview_diffusion import MultiViewSynthesizer
from bag.core.voxel_generator import VoxelPipeline
from bag.core.mesh_baker import extract_and_bake_glb

def main():
    parser = argparse.ArgumentParser(prog="bag", description="BriansAssetGenerator CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Input reference image path")
    group.add_argument("--prompt", help="Text prompt for Text-to-3D generation")

    parser.add_argument("--out", default="asset.glb", help="Output .glb file path")
    parser.add_argument("--bdb", action="store_true", help="Also export DEC manifold to BriansDB (.bdb / BDB1)")
    parser.add_argument("--bdb-out", default=None, help="Explicit output .bdb file path (implies --bdb)")
    parser.add_argument("--model", choices=["triposr", "instantmesh", "trellis", "offline"], default="triposr")
    parser.add_argument("--rig", action="store_true", help="Attach skeleton and Walk/Idle animations")
    parser.add_argument("--rig-type", choices=["humanoid", "quadruped", "prop"], default="humanoid")
    parser.add_argument("--platform", choices=["macos_mps", "windows_cuda", "linux_cuda", "cpu"], default=None)
    parser.add_argument("--tier", choices=["low", "medium", "high"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    bdb_path = None
    if args.bdb_out:
        bdb_path = args.bdb_out
    elif args.bdb:
        bdb_path = str(Path(args.out).with_suffix(".bdb"))

    overrides = {"platform": args.platform, "memory_tier": args.tier}
    if args.tier == "low":
        overrides.update({"voxel_resolution": 64, "texture_size": 512, "offload_submodels": True})
    elif args.tier == "medium":
        overrides.update({"voxel_resolution": 128, "texture_size": 1024, "offload_submodels": True})
    elif args.tier == "high":
        overrides.update({"voxel_resolution": 256, "texture_size": 2048, "offload_submodels": False})

    cfg = load_or_create_config(overrides)
    print(f"[BriansAssetGenerator] Platform: {cfg.platform} | Tier: {cfg.memory_tier} | Model: {args.model} | Grid: {cfg.voxel_resolution}^3")

    dispatcher = BackendDispatcher(cfg)
    mv = MultiViewSynthesizer(dispatcher)

    if args.prompt:
        print(f"[BriansAssetGenerator] Synthesizing concept from prompt: '{args.prompt}'")
        raw_img = mv.prompt_to_concept(args.prompt, seed=args.seed)
        clean_img = prepare_reference_image(raw_img)
    else:
        clean_img = prepare_reference_image(args.image)

    views = mv.synthesize_orthographic_views(clean_img)
    sdf, colors = VoxelPipeline(dispatcher, model_backend=args.model).views_to_volume(views, seed=args.seed)
    out = extract_and_bake_glb(
        sdf,
        colors,
        args.out,
        texture_size=cfg.texture_size,
        auto_rig=args.rig,
        rig_type=args.rig_type,
        bdb_output_path=bdb_path,
    )
    print(f"[BriansAssetGenerator] Exported PBR GLB (Rigged={args.rig}) -> {out}")
    if bdb_path:
        print(f"[BriansAssetGenerator] Exported DDG BriansDB (.bdb) -> {bdb_path}")

if __name__ == "__main__":
    main()
