# BriansAssetGenerator (bcroner/BriansAssetGenerator)

Turns a picture or a text prompt into a textured `.glb`, optionally rigged with Walk and Idle clips,
and exports BriansDB (`.bdb`) manifolds for BriansGameEngine. Runs on Apple Silicon (MPS), Windows
and Linux (CUDA or ROCm), and on plain CPUs.

## Quick start

Python 3.9 to 3.14. (3.15 is too new: onnxruntime has no builds for it yet.)

```
pip install -e .
bag --image concept.png --out hero_prop.glb
bag --prompt "cyberpunk knight armor" --rig --out knight.glb
bag-server
```

To try it with no model downloads:

```
bag --image sample_concept.png --model offline --rig --bdb --out sample.glb
```

## Models

| `--model` | What it does | Needs |
|---|---|---|
| `triposr` (default) | Predicts the full shape, unseen sides included | TripoSR weights, downloaded on first use |
| `instantmesh` | Paints six views of the subject, then rebuilds it from them. Slower than TripoSR | Zero123++ and InstantMesh weights, downloaded on first use |
| `trellis` | Microsoft TRELLIS | NVIDIA GPU and [TRELLIS](https://github.com/microsoft/TRELLIS) installed in the same environment |
| `offline` | Inflates the picture's outline into a rounded solid. The back mirrors the front | Nothing |

If a model can't run, `bag` prints a warning saying why and uses `offline`. Add `--no-fallback` to
stop with an error instead. The server reports the same thing in `model_used` and `fallback_reason`.

`--prompt` uses SDXL-Turbo for the concept picture; `--save-concept concept.png` keeps it. SDXL-Turbo
and the reconstruction models are third-party downloads with their own licences, so check those before
shipping assets commercially.

**Pictures:** one whole subject, facing the camera, works best. Transparent PNGs are used as they
are. Otherwise the background is removed with rembg, or keyed out if it is plain and rembg can't run.

## Options

| Option | Meaning |
|---|---|
| `--tier low\|medium\|high` | Grid 64/128/256, texture 512/1024/2048, up to 20k/50k/150k triangles. Picked from your memory by default |
| `--faces N` | Triangle budget for this asset |
| `--platform` | Override the detected platform |
| `--save-config` | Keep `--tier` and `--platform` as defaults, in `~/.brians_asset_generator.json`. Without it they apply to one run |
| `--rig`, `--rig-type` | `humanoid`, `quadruped` or `prop` |
| `--bdb`, `--bdb-out` | Also write the BriansDB manifold |
| `--seed` | Same seed, same result on the same machine |

## Output conventions

- +Y up, facing +Z, inside a box from -1 to 1. Meshes from `triposr`, `instantmesh` and `offline` are closed.
- Normals, UVs and a base-colour texture are always included.
- Clip 0 is `Walk` and clip 1 is `Idle`. `Left…` bones are on the subject's own left, which is +X.
- A quadruped pictured side-on is rigged along its length, with its head at the end that reaches higher.
- Rigs are fitted from proportions, not detected joints. Limbs that touch or overlap in the picture move together,
  and a side-on animal made with `offline` swings its front and back legs as pairs.

## Server

`bag-server` listens on `127.0.0.1:8420`. BriansGameEngine starts it by itself.

```
curl http://127.0.0.1:8420/health
curl -X POST http://127.0.0.1:8420/generate -H "Content-Type: application/json" \
  -d '{"image_path": "concept.png", "output_path": "out/hero.glb", "auto_rig": true}'
```

Fields: `image_path` or `prompt`, `output_path`, `export_bdb`, `bdb_output_path`, `model`,
`allow_fallback`, `auto_rig`, `rig_type`, `target_faces`, `seed`. Paths are relative to the folder the
server was started in. Errors come back as `{"detail": "..."}`. Jobs run one at a time, and requests
from other machines or from web pages are refused.

## Crystals

```
bag-cif samples_cif/rutile_tio2.cif rutile.bdb 2 2 2
bag-crystals out_folder
```

`bag-cif` reads a CIF file, applies its symmetry operations and writes a supercell with an atomic number
on every vertex. BriansGameEngine runs `bag/cif_importer.py` with the system `python3`, so that file,
`crystal_unit_cells.py` and `ddg_exporter.py` use only the standard library.

## BDB1 layout

Little-endian: a 44-byte header, then vertices (3 × float32 deltas), faces (3 × uint32), cotangent edges
(2 × uint32, float32) and, when flag `0x0004` is set, one atomic-number byte per vertex. `0` marks a bond.
`bag.ddg_exporter.load_bdb` reads it back.

## Tests

```
pip install -e ".[test]"
python -m pytest
```

Licence: AGPL-3.0-or-later.
