from __future__ import annotations

import argparse
import sys
from pathlib import Path

from bag import __version__


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bag", description="BriansAssetGenerator: image or text to a 3D game asset")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Input reference image path")
    source.add_argument("--prompt", help="Text prompt for Text-to-3D generation")

    p.add_argument("--out", default="asset.glb", help="Output .glb file path")
    p.add_argument("--bdb", action="store_true", help="Also export DEC manifold to BriansDB (.bdb / BDB1)")
    p.add_argument("--bdb-out", default=None, help="Explicit output .bdb file path (implies --bdb)")
    p.add_argument("--save-concept", default=None, metavar="PNG", help="Keep the image generated from --prompt")
    p.add_argument("--model", choices=["triposr", "instantmesh", "trellis", "offline"], default="triposr")
    p.add_argument("--no-fallback", action="store_true", help="Fail instead of using 'offline' when the model can't run")
    p.add_argument("--rig", action="store_true", help="Attach skeleton and Walk/Idle animations")
    p.add_argument("--rig-type", choices=["humanoid", "quadruped", "prop"], default="humanoid")
    p.add_argument("--faces", type=int, default=None, help="Triangle budget (default depends on the tier)")
    p.add_argument("--seed", type=int, default=42)
    add_config_args(p)
    return p


def add_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--platform", choices=["macos_mps", "windows_cuda", "linux_cuda", "linux_rocm", "cpu"], default=None)
    p.add_argument("--tier", choices=["low", "medium", "high"], default=None)
    p.add_argument("--save-config", action="store_true", help="Keep --platform/--tier as the defaults from now on")


def config_from_args(args):
    from bag.config import load_or_create_config, save_config

    cfg = load_or_create_config({"platform": args.platform, "memory_tier": args.tier})
    if args.save_config:
        print(f"[BriansAssetGenerator] Saved defaults to {save_config(cfg)}")
    return cfg


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    from bag.pipeline import AssetPipeline  # after parsing: importing torch takes seconds

    bdb_path = args.bdb_out or (str(Path(args.out).with_suffix(".bdb")) if args.bdb else None)
    try:
        cfg = config_from_args(args)
        print(
            f"[BriansAssetGenerator] Platform: {cfg.platform} | Tier: {cfg.memory_tier} | "
            f"Model: {args.model} | Grid: {cfg.voxel_resolution}^3"
        )
        result = AssetPipeline(cfg).generate(
            image=args.image, prompt=args.prompt, output_path=args.out, bdb_path=bdb_path,
            model=args.model, auto_rig=args.rig, rig_type=args.rig_type, seed=args.seed,
            target_faces=args.faces, allow_fallback=not args.no_fallback, concept_path=args.save_concept,
        )
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f"[BriansAssetGenerator] ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"[BriansAssetGenerator] Exported PBR GLB (Model={result.model_used}, Rigged={args.rig}) -> {result.glb_path}")
    if bdb_path:
        print(f"[BriansAssetGenerator] Exported DDG BriansDB (.bdb) -> {bdb_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
