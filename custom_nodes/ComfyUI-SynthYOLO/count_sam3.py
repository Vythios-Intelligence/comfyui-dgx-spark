"""Count SAM3Grounding detections and render the number onto the image.

SAM3Grounding returns ``boxes`` / ``scores`` as JSON strings (``"[]"`` when
nothing is found), so the count is derived from those, not from the MASK
tensor (which yields a single zero mask on the empty case).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .mask_filters import shape_ok


def _parse_json_list(raw: str | None) -> list:
    if not raw or not str(raw).strip():
        return []
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return []
    return data if isinstance(data, list) else []


def _load_font(size: int):
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


_OVERLAY_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (255, 128, 0), (128, 0, 255), (0, 255, 128), (255, 0, 128),
]


def _compose_masks_only(base: Image.Image, masks: torch.Tensor | None, alpha: float = 0.55) -> Image.Image:
    """Colored mask overlay on the base image, no boxes/scores."""
    if masks is None:
        return base.convert("RGB")
    arr = base.convert("RGB")
    out = np.asarray(arr).astype(np.float32)
    m = masks
    if m.dim() == 2:
        m = m.unsqueeze(0)
    m_np = m.cpu().numpy()
    for i in range(m_np.shape[0]):
        sel = m_np[i] > 0.5
        if not sel.any():
            continue
        c = _OVERLAY_COLORS[i % len(_OVERLAY_COLORS)]
        for ch in range(3):
            out[..., ch][sel] = out[..., ch][sel] * (1 - alpha) + c[ch] * alpha
    return Image.fromarray(out.astype(np.uint8))


def _annotate(image: torch.Tensor | None, text: str, masks: torch.Tensor | None = None) -> torch.Tensor:
    if image is None:
        pil = Image.new("RGB", (640, 120), (18, 18, 18))
    else:
        arr = image[0] if image.dim() == 4 else image
        pil = Image.fromarray((arr.cpu().numpy() * 255).astype(np.uint8)).convert("RGB")

    pil = _compose_masks_only(pil, masks)

    draw = ImageDraw.Draw(pil)
    size = max(18, pil.height // 18)
    font = _load_font(size)
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:  # noqa: BLE001
        tw, th = len(text) * size // 2, size
    pad = max(6, size // 3)
    draw.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill=(0, 0, 0))
    draw.text((pad, pad), text, fill=(0, 255, 0), font=font)

    out = torch.from_numpy(np.array(pil).astype(np.float32) / 255.0).unsqueeze(0)
    return out


def _filter_detections(
    scores: list,
    boxes: list,
    masks: torch.Tensor | None,
    *,
    min_score: float,
    shape_filter: bool,
    max_aspect: float,
    min_extent: float,
    min_area: int,
    max_area: int,
) -> tuple[list, list, torch.Tensor | None, int]:
    """Filter by score + optional shape; return kept scores/boxes/masks + n_rejected."""
    n_shape_rejected = 0
    keep_scores: list = []
    keep_boxes: list = []
    keep_mask_idxs: list[int] = []

    m = masks
    if m is not None:
        if m.dim() == 2:
            m = m.unsqueeze(0)
        m = m.detach().cpu().float()

    n = max(len(scores), len(boxes), 0 if m is None else int(m.shape[0]))
    # Empty SAM3 placeholder: single zero mask, empty boxes
    if m is not None and m.shape[0] == 1 and not boxes and float(m.max()) <= 0.5:
        m = m[:0]
        n = 0

    for i in range(n):
        sc = float(scores[i]) if i < len(scores) else 1.0
        if sc < float(min_score):
            continue
        if shape_filter and m is not None and i < m.shape[0]:
            sel = m[i].numpy() > 0.5
            if sel.any() and not shape_ok(
                sel,
                max_aspect=float(max_aspect),
                min_extent=float(min_extent),
                min_area=int(min_area),
                max_area=int(max_area),
            ):
                n_shape_rejected += 1
                continue
        keep_scores.append(sc)
        if i < len(boxes):
            keep_boxes.append(boxes[i])
        keep_mask_idxs.append(i)

    kept_masks = None
    if m is not None and keep_mask_idxs:
        kept_masks = m[keep_mask_idxs]
    elif m is not None:
        kept_masks = m[:0]

    return keep_scores, keep_boxes, kept_masks, n_shape_rejected


class CountSAM3Detections:
    """Count SAM3 detections (from scores/boxes JSON) → number + annotated image."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scores": ("STRING", {"forceInput": True}),
                "label": ("STRING", {"default": "objeto"}),
            },
            "optional": {
                "image": ("IMAGE",),
                "masks": ("MASK",),
                "boxes": ("STRING", {"forceInput": True}),
                "min_score": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "shape_filter": (
                    "BOOLEAN",
                    {"default": True, "tooltip": "Drop elongated masks (shafts)."},
                ),
                "max_aspect": (
                    "FLOAT",
                    {"default": 3.0, "min": 1.0, "max": 20.0, "step": 0.1},
                ),
                "min_extent": (
                    "FLOAT",
                    {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "min_area": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "max_area": ("INT", {"default": 0, "min": 0, "max": 10000000, "step": 1}),
            },
        }

    RETURN_TYPES = ("INT", "STRING", "IMAGE")
    RETURN_NAMES = ("count", "summary", "image")
    FUNCTION = "count"
    OUTPUT_NODE = True
    CATEGORY = "synth_dataset"

    def count(
        self,
        scores: str,
        label: str = "objeto",
        image=None,
        masks=None,
        boxes: str | None = None,
        min_score: float = 0.0,
        shape_filter: bool = True,
        max_aspect: float = 3.0,
        min_extent: float = 0.25,
        min_area: int = 0,
        max_area: int = 0,
    ):
        score_vals = _parse_json_list(scores)
        box_vals = _parse_json_list(boxes)
        kept_scores, kept_boxes, kept_masks, n_rej = _filter_detections(
            score_vals,
            box_vals,
            masks,
            min_score=min_score,
            shape_filter=bool(shape_filter),
            max_aspect=max_aspect,
            min_extent=min_extent,
            min_area=min_area,
            max_area=max_area,
        )
        n = len(kept_scores) if kept_scores else len(kept_boxes)
        if kept_masks is not None and kept_masks.numel() > 0:
            n = max(n, int(kept_masks.shape[0]))
        label = (label or "objeto").strip()
        summary = f"{label}: {n}"
        annotated = _annotate(image, summary, kept_masks if n > 0 else None)
        ui: dict[str, Any] = {
            "text": [f"{summary}  (shape_rejected={n_rej})"],
        }
        return {"ui": ui, "result": (int(n), summary, annotated)}


NODE_CLASS_MAPPINGS = {
    "CountSAM3Detections": CountSAM3Detections,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CountSAM3Detections": "Count SAM3 Detections",
}
