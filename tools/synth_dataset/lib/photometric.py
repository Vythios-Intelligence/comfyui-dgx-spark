"""Label-safe photometric jitter (boxes do not move).

CCTV-ish brightness / contrast / gamma / color temperature / mild vignette.
Never flip, rotate, crop, or resize. If mean luma would collapse, blend back.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageEnhance, ImageStat

DEFAULT_STRENGTH = 0.28
LUMA_FLOOR = 14.0


def _mean_luma(im: Image.Image) -> float:
    return float(ImageStat.Stat(im.convert("L")).mean[0])


def _gamma(im: Image.Image, gamma: float) -> Image.Image:
    g = max(0.55, min(float(gamma), 1.8))
    inv = 1.0 / g
    lut = [min(255, int(round(((i / 255.0) ** inv) * 255))) for i in range(256)]
    return im.point(lut * 3)


def _temperature(im: Image.Image, warm: float) -> Image.Image:
    """``warm`` in [-1, 1]: cool blue vs sodium orange. Low alpha."""
    w = max(-1.0, min(float(warm), 1.0))
    if abs(w) < 0.02:
        return im
    overlay = Image.new(
        "RGB",
        im.size,
        (255, 170, 80) if w > 0 else (90, 130, 210),
    )
    return Image.blend(im, overlay, abs(w) * 0.12)


def _vignette(im: Image.Image, amount: float) -> Image.Image:
    a = max(0.0, min(float(amount), 0.45))
    if a <= 0:
        return im
    w, h = im.size
    mw, mh = 64, 64
    cx, cy = (mw - 1) / 2.0, (mh - 1) / 2.0
    max_d = (cx * cx + cy * cy) ** 0.5 or 1.0
    small = Image.new("L", (mw, mh))
    px = small.load()
    for y in range(mh):
        for x in range(mw):
            d = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 / max_d
            fall = min(1.0, max(0.0, (d - 0.35) / 0.65))
            px[x, y] = int(round(255 * (1.0 - a * fall * fall)))
    mask = small.resize((w, h), Image.Resampling.BILINEAR)
    black = Image.new("RGB", im.size, (0, 0, 0))
    return Image.composite(im, black, mask)


def apply_photometric(
    im: Image.Image,
    seed: int,
    *,
    strength: float = DEFAULT_STRENGTH,
) -> Image.Image:
    """Return a new RGB image; geometry unchanged."""
    src = im.convert("RGB")
    s = max(0.0, min(float(strength), 1.0))
    if s <= 0:
        return src
    rng = random.Random(int(seed) & 0xFFFFFFFF)
    out = src
    out = ImageEnhance.Brightness(out).enhance(1.0 + rng.uniform(-0.16, 0.16) * s)
    out = ImageEnhance.Contrast(out).enhance(1.0 + rng.uniform(-0.14, 0.14) * s)
    out = ImageEnhance.Color(out).enhance(1.0 + rng.uniform(-0.12, 0.10) * s)
    out = _gamma(out, 1.0 + rng.uniform(-0.20, 0.20) * s)
    out = _temperature(out, rng.uniform(-1.0, 1.0) * s)
    if rng.random() < 0.55 + 0.35 * s:
        out = _vignette(out, 0.08 + 0.16 * s * rng.random())
    if _mean_luma(out) < LUMA_FLOOR:
        out = Image.blend(out, src, 0.55)
    return out


def _save_rgb(im: Image.Image, path: Path) -> None:
    suf = path.suffix.lower()
    if suf in {".jpg", ".jpeg"}:
        im.save(path, quality=95)
    else:
        im.save(path)


def apply_photometric_file(
    path: Path,
    seed: int,
    *,
    extra: list[Path] | None = None,
    strength: float = DEFAULT_STRENGTH,
) -> None:
    """Jitter ``path`` in place; copy the same pixels to ``extra`` if those files exist."""
    p = Path(path)
    if not p.is_file():
        return
    src = Image.open(p).convert("RGB")
    out = apply_photometric(src, seed, strength=strength)
    _save_rgb(out, p)
    for other in extra or []:
        op = Path(other)
        if op.is_file() and op.resolve() != p.resolve():
            _save_rgb(out, op)
