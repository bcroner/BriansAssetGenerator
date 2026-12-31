from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import label

_ALPHA_FLOOR = 15


def _has_cutout(img: Image.Image) -> bool:
    """True when the image already carries a real transparent background."""
    alpha = np.asarray(img.getchannel("A"))
    return bool((alpha <= _ALPHA_FLOOR).mean() > 0.01)


def key_flat_background(img: Image.Image, tolerance: float = 18.0) -> Optional[Image.Image]:
    """
    Cut out a subject standing on a plain background, without a model.
    Only background connected to the image border is removed. Returns None if the border isn't plain.
    """
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    backdrop = np.median(border, axis=0)
    if (np.linalg.norm(border - backdrop, axis=1) <= tolerance).mean() < 0.95:
        return None
    similar = np.linalg.norm(rgb - backdrop, axis=2) <= tolerance
    regions, _ = label(similar)
    edge = np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]])
    background = np.isin(regions, np.unique(edge[edge > 0]))
    if background.all():
        return None
    out = img.convert("RGBA")
    out.putalpha(Image.fromarray(np.where(background, 0, 255).astype(np.uint8)))
    return out


def remove_background(img: Image.Image, prefer_offline: bool = False) -> Image.Image:
    if _has_cutout(img):
        return img
    if prefer_offline:
        keyed = key_flat_background(img)
        if keyed is not None:
            return keyed
    try:
        from rembg import remove  # slow import, and downloads its model on first use

        return remove(img).convert("RGBA")
    except (Exception, SystemExit) as exc:
        keyed = key_flat_background(img)
        if keyed is None:
            raise RuntimeError(
                f"Background removal failed ({exc}) and the image has no plain background to key out. "
                "Supply a PNG with a transparent background."
            ) from exc
        print(f"[BriansAssetGenerator] rembg unavailable ({exc}); keyed out the plain background instead.")
        return keyed


def prepare_reference_image(
    image_input: Union[str, Path, Image.Image], target_size: int = 512, prefer_offline: bool = False
) -> Image.Image:
    """Isolate the subject and centre it on a square transparent canvas."""
    raw = image_input if isinstance(image_input, Image.Image) else Image.open(image_input)
    cutout = remove_background(ImageOps.exif_transpose(raw).convert("RGBA"), prefer_offline)

    ys, xs = np.where(np.asarray(cutout)[:, :, 3] > _ALPHA_FLOOR)
    if len(xs) == 0:
        raise ValueError("No subject found in the image after removing its background.")
    cropped = cutout.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    side = max(1, int(round(max(cropped.size) * 1.15)))
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(cropped, ((side - cropped.width) // 2, (side - cropped.height) // 2))
    return canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)
