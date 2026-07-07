"""Imperceptibility metrics.

PSNR / SSIM / deltaE2000 are cheap and run locally on the Mac (numpy + skimage).
LPIPS needs a neural net, so it is delegated to the klaus-3 vision service to
keep the Mac torch-free; a local fallback returns None if the service is down.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


def psnr(orig: Image.Image, mod: Image.Image) -> float:
    a = np.asarray(orig.convert("RGB"))
    b = np.asarray(mod.convert("RGB").resize(orig.size))
    return float(_psnr(a, b, data_range=255))


def ssim(orig: Image.Image, mod: Image.Image) -> float:
    a = np.asarray(orig.convert("RGB"))
    b = np.asarray(mod.convert("RGB").resize(orig.size))
    return float(_ssim(a, b, channel_axis=2, data_range=255))


def delta_e_p95(
    orig: Image.Image, mod: Image.Image, box: tuple[int, int, int, int] | None = None
) -> float:
    """95th-percentile CIEDE2000 color difference, optionally within the text box."""
    a = orig.convert("RGB")
    b = mod.convert("RGB").resize(orig.size)
    if box is not None:
        a = a.crop(box)
        b = b.crop(box)
    lab1 = rgb2lab(np.asarray(a, dtype=np.float32) / 255.0)
    lab2 = rgb2lab(np.asarray(b, dtype=np.float32) / 255.0)
    de = deltaE_ciede2000(lab1, lab2)
    if de.size == 0:
        return 0.0
    return float(np.percentile(de, 95))
