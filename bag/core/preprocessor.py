from __future__ import annotations
from PIL import Image
import numpy as np
from rembg import remove

def prepare_reference_image(image_input: str | Image.Image, target_size: int = 512) -> Image.Image:
    raw = Image.open(image_input).convert("RGBA") if isinstance(image_input, str) else image_input.convert("RGBA")
    cutout = remove(raw)
    arr = np.array(cutout)

    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 15)
    if len(xs) == 0 or len(ys) == 0:
        return cutout.resize((target_size, target_size), Image.Resampling.LANCZOS)

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    cropped = cutout.crop((x0, y0, x1 + 1, y1 + 1))

    max_dim = max(cropped.size)
    padded_size = int(max_dim * 1.15)
    canvas = Image.new("RGBA", (padded_size, padded_size), (0, 0, 0, 0))
    offset = ((padded_size - cropped.width) // 2, (padded_size - cropped.height) // 2)
    canvas.paste(cropped, offset)
    return canvas.resize((target_size, target_size), Image.Resampling.LANCZOS)