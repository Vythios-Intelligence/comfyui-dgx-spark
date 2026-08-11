"""Draw COCO bbox overlays for a Roboflow-style staging folder."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

_PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
]


def _font(size: int = 16) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def visualize_coco_boxes(
    coco_dir: Path,
    *,
    out_subdir: str = "visualizations/boxes",
    json_name: str = "_annotations.coco.json",
) -> Path:
    """Write ``*_boxes.jpg`` overlays under ``coco_dir/visualizations/boxes/``."""
    coco_dir = Path(coco_dir)
    json_path = coco_dir / json_name
    if not json_path.is_file():
        raise FileNotFoundError(f"missing {json_path}")

    coco: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    id2cat = {c["id"]: c["name"] for c in coco.get("categories", [])}
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_img[ann["image_id"]].append(ann)

    out_dir = coco_dir / out_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    font = _font(18)
    n = 0

    for im in coco.get("images", []):
        src = coco_dir / im["file_name"]
        if not src.is_file():
            print(f"warning: missing image {src}")
            continue
        with Image.open(src) as pil:
            canvas = pil.convert("RGB").copy()
        draw = ImageDraw.Draw(canvas)
        for ann in anns_by_img.get(im["id"], []):
            x, y, w, h = ann["bbox"]
            cat_id = int(ann["category_id"])
            color = _PALETTE[cat_id % len(_PALETTE)]
            x0, y0, x1, y1 = x, y, x + w, y + h
            draw.rectangle([x0, y0, x1, y1], outline=color, width=3)
            label = id2cat.get(cat_id, str(cat_id))
            tw, th = draw.textbbox((0, 0), label, font=font)[2:]
            ty = max(0, y0 - th - 4)
            draw.rectangle([x0, ty, x0 + tw + 6, ty + th + 4], fill=color)
            draw.text((x0 + 3, ty + 2), label, fill=(0, 0, 0), font=font)

        out_path = out_dir / f"{Path(im['file_name']).stem}_boxes.jpg"
        canvas.save(out_path, quality=92)
        n += 1

    print(f"COCO box visualizations: {out_dir} ({n} images)")
    return out_dir
