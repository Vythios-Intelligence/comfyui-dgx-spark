"""Per-object SAM3 tiled count: one object per line, synonyms with ``|``.

Delegates tiling/NMS to ``SAM3TiledCount.run()`` once per object so each
object keeps its own auto_grid probe. Combined overlay + JSON breakdown.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from .count_sam3 import _OVERLAY_COLORS, _load_font
from .count_sam3_tiled import SAM3TiledCount, _image_tensor_to_pil, _pil_to_image_tensor
from .mask_filters import nms_keep

log = logging.getLogger("ComfyUI-SynthYOLO")


def parse_objects(text: str) -> list[tuple[str, list[str]]]:
    """Split ``text_prompts`` into (display_name, synonyms).

    - One object per newline.
    - Synonyms of the same object: ``phrase1 | phrase2`` on one line.
    - Commas are NOT object separators (phrases may contain commas).
    """
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    objects: list[tuple[str, list[str]]] = []
    seen_names: set[str] = set()
    for line in raw.split("\n"):
        line = line.strip()
        if not line:
            continue
        syns: list[str] = []
        for chunk in line.split("|"):
            p = chunk.strip()
            if p and p not in syns:
                syns.append(p)
        if not syns:
            continue
        name = syns[0]
        # Deduplicate identical primary names (keep first).
        if name in seen_names:
            continue
        seen_names.add(name)
        objects.append((name, syns))
    return objects


def _unpack_tiled_result(raw: Any) -> tuple[int, str, torch.Tensor, torch.Tensor, str, str]:
    """Normalize SAM3TiledCount.run return (dict-with-result or plain tuple)."""
    if isinstance(raw, dict) and "result" in raw:
        tup = raw["result"]
    else:
        tup = raw
    count, summary, image, masks, boxes, scores = tup
    return int(count), str(summary), image, masks, str(boxes), str(scores)


def _parse_json_list(raw: str) -> list:
    try:
        data = json.loads(raw) if raw else []
    except (TypeError, ValueError):
        return []
    return data if isinstance(data, list) else []


def _compose_per_object_overlay(
    base_pil: Image.Image,
    object_masks: list[tuple[str, torch.Tensor, int]],
    summary: str,
) -> torch.Tensor:
    """Color all instances of object i with the same palette color + legend."""
    arr = np.asarray(base_pil.convert("RGB")).astype(np.float32)
    alpha = 0.55
    for oi, (_name, masks, _n) in enumerate(object_masks):
        if masks is None or not isinstance(masks, torch.Tensor) or masks.numel() == 0:
            continue
        m = masks.detach().cpu().float()
        if m.dim() == 2:
            m = m.unsqueeze(0)
        while m.dim() > 3:
            m = m.squeeze(1)
        c = _OVERLAY_COLORS[oi % len(_OVERLAY_COLORS)]
        m_np = m.numpy()
        for i in range(m_np.shape[0]):
            sel = m_np[i] > 0.5
            if not sel.any():
                continue
            # Skip empty placeholder masks
            if m_np.shape[0] == 1 and float(m_np[i].max()) <= 0.5:
                continue
            for ch in range(3):
                arr[..., ch][sel] = arr[..., ch][sel] * (1 - alpha) + c[ch] * alpha

    pil = Image.fromarray(arr.astype(np.uint8))
    draw = ImageDraw.Draw(pil)
    size = max(18, pil.height // 18)
    font = _load_font(size)
    try:
        bbox = draw.textbbox((0, 0), summary, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:  # noqa: BLE001
        tw, th = len(summary) * size // 2, size
    pad = max(6, size // 3)
    draw.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill=(0, 0, 0))
    draw.text((pad, pad), summary, fill=(0, 255, 0), font=font)
    return _pil_to_image_tensor(pil)


class SAM3TiledCountByObject:
    """One object per line → separate tiled counts; synonyms with ``|``."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sam3_model_config": ("SAM3_MODEL_CONFIG",),
                "image": ("IMAGE",),
                "text_prompts": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": (
                            "One object per line. Synonyms of the same object: "
                            "'circular metal end | rebar end'. Empty → error."
                        ),
                    },
                ),
                "confidence_threshold": (
                    "FLOAT",
                    {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            },
            "optional": {
                "auto_grid": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Per-object probe 1x1 then ROI-density tiling.",
                    },
                ),
                "grid_x": ("INT", {"default": 2, "min": 1, "max": 5, "step": 1}),
                "grid_y": ("INT", {"default": 2, "min": 1, "max": 5, "step": 1}),
                "tile_overlap": (
                    "FLOAT",
                    {"default": 0.25, "min": 0.0, "max": 0.45, "step": 0.01},
                ),
                "nms_iou": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 0.95,
                        "step": 0.01,
                        "tooltip": "0 = auto inside SAM3TiledCount",
                    },
                ),
                "nms_mode": (["hybrid", "box", "mask"], {"default": "hybrid"}),
                "shape_filter": ("BOOLEAN", {"default": True}),
                "max_aspect": (
                    "FLOAT",
                    {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.1},
                ),
                "min_extent": (
                    "FLOAT",
                    {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "min_area": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "max_area": ("INT", {"default": 0, "min": 0, "max": 10000000, "step": 1}),
                "min_score": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "max_side": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 4096,
                        "step": 32,
                        "tooltip": "0 = use image as-is (prefer Scale upstream).",
                    },
                ),
                "max_detections": (
                    "INT",
                    {"default": -1, "min": -1, "max": 500, "step": 1},
                ),
                "centroid_dedup_px": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 200.0,
                        "step": 1.0,
                    },
                ),
                "cross_object_dedup": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": (
                            "If two objects claim the same instance, keep the "
                            "higher-score assignment (default off)."
                        ),
                    },
                ),
            },
        }

    RETURN_TYPES = ("INT", "STRING", "STRING", "IMAGE", "MASK", "STRING", "STRING")
    RETURN_NAMES = (
        "total",
        "summary",
        "counts",
        "image",
        "masks",
        "boxes",
        "scores",
    )
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "synth_dataset"

    def run(
        self,
        sam3_model_config,
        image,
        text_prompts: str,
        confidence_threshold: float = 0.15,
        auto_grid: bool = True,
        grid_x: int = 2,
        grid_y: int = 2,
        tile_overlap: float = 0.25,
        nms_iou: float = 0.0,
        nms_mode: str = "hybrid",
        shape_filter: bool = True,
        max_aspect: float = 5.0,
        min_extent: float = 0.25,
        min_area: int = 0,
        max_area: int = 0,
        min_score: float = 0.0,
        max_side: int = 0,
        max_detections: int = -1,
        centroid_dedup_px: float = 0.0,
        cross_object_dedup: bool = False,
    ):
        objects = parse_objects(text_prompts)
        if not objects:
            raise ValueError(
                "text_prompts is empty — one object per line "
                "(synonyms: 'phrase a | phrase b')"
            )

        tiled = SAM3TiledCount()
        per_object: list[dict[str, Any]] = []
        object_masks: list[tuple[str, torch.Tensor, int]] = []
        all_boxes: list[list[float]] = []
        all_scores: list[float] = []
        all_mask_tensors: list[torch.Tensor] = []
        all_owner: list[int] = []  # object index per detection

        n_objects = len(objects)
        log.info(
            "SAM3TiledCountByObject: %d object(s) (N tiled passes) — %s",
            n_objects,
            [n for n, _ in objects],
        )

        for oi, (name, syns) in enumerate(objects):
            # One synonym per line so SAM3TiledCount merges them via NMS
            # (its parser also splits on comma — avoid commas in phrases).
            text_for_tiled = "\n".join(syns)
            raw = tiled.run(
                sam3_model_config=sam3_model_config,
                image=image,
                text_prompts=text_for_tiled,
                confidence_threshold=float(confidence_threshold),
                label=name,
                auto_grid=bool(auto_grid),
                grid_x=int(grid_x),
                grid_y=int(grid_y),
                tile_overlap=float(tile_overlap),
                nms_iou=float(nms_iou),
                nms_mode=str(nms_mode),
                shape_filter=bool(shape_filter),
                max_aspect=float(max_aspect),
                min_extent=float(min_extent),
                min_area=int(min_area),
                max_area=int(max_area),
                min_score=float(min_score),
                max_side=int(max_side),
                max_detections=int(max_detections),
                centroid_dedup_px=float(centroid_dedup_px),
            )
            count, _summary, _img, masks, boxes_s, scores_s = _unpack_tiled_result(raw)
            boxes = _parse_json_list(boxes_s)
            scores = _parse_json_list(scores_s)
            # Normalize scores to floats
            scores_f = [float(s) for s in scores]

            start = len(all_boxes)
            for bi, box in enumerate(boxes):
                if not isinstance(box, (list, tuple)) or len(box) < 4:
                    continue
                all_boxes.append([float(v) for v in box[:4]])
                all_scores.append(scores_f[bi] if bi < len(scores_f) else 1.0)
                all_owner.append(oi)
                if (
                    isinstance(masks, torch.Tensor)
                    and masks.numel() > 0
                    and bi < masks.shape[0]
                ):
                    all_mask_tensors.append(masks[bi : bi + 1].detach().cpu().float())
                else:
                    all_mask_tensors.append(torch.zeros((1, 1, 1), dtype=torch.float32))

            end = len(all_boxes)
            per_object.append(
                {
                    "object": name,
                    "synonyms": syns,
                    "count": int(count),
                    "box_range": [start, end],
                }
            )
            object_masks.append((name, masks, int(count)))
            log.info("  object %r → count=%d", name, count)

        # Optional cross-object dedup: keep highest-score when boxes overlap.
        if cross_object_dedup and len(all_boxes) > 1:
            keep_idx = nms_keep(
                all_boxes,
                all_scores,
                iou_thr=0.5,
                masks=None,
                mode="box",
            )
            keep_set = set(keep_idx)
            # Recount per object
            new_counts = [0] * n_objects
            new_boxes: list[list[float]] = []
            new_scores: list[float] = []
            new_masks: list[torch.Tensor] = []
            new_owner: list[int] = []
            for i in range(len(all_boxes)):
                if i not in keep_set:
                    continue
                oi = all_owner[i]
                new_counts[oi] += 1
                new_boxes.append(all_boxes[i])
                new_scores.append(all_scores[i])
                new_masks.append(all_mask_tensors[i])
                new_owner.append(oi)
            all_boxes, all_scores = new_boxes, new_scores
            all_mask_tensors, all_owner = new_masks, new_owner
            for oi, entry in enumerate(per_object):
                entry["count"] = int(new_counts[oi])
                entry["box_range"] = [
                    sum(new_counts[:oi]),
                    sum(new_counts[: oi + 1]),
                ]
            # Rebuild object_masks for overlay
            object_masks = []
            for oi, (name, _old_m, _old_n) in enumerate(
                [(e["object"], None, e["count"]) for e in per_object]
            ):
                idxs = [i for i, o in enumerate(all_owner) if o == oi]
                if not idxs:
                    object_masks.append(
                        (name, torch.zeros((1, 1, 1), dtype=torch.float32), 0)
                    )
                else:
                    stacked = torch.cat([all_mask_tensors[i] for i in idxs], dim=0)
                    object_masks.append((name, stacked, len(idxs)))

        total = int(sum(e["count"] for e in per_object))
        summary = " | ".join(f"{e['object']}: {e['count']}" for e in per_object)
        counts_payload = {
            "total": total,
            "objects": [
                {
                    "object": e["object"],
                    "synonyms": e["synonyms"],
                    "count": e["count"],
                }
                for e in per_object
            ],
        }
        counts_json = json.dumps(counts_payload, indent=2)

        base_pil = _image_tensor_to_pil(image)
        annotated = _compose_per_object_overlay(base_pil, object_masks, summary)

        if all_mask_tensors and any(t.numel() > 1 for t in all_mask_tensors):
            # Align spatial dims; skip 1x1 placeholders
            usable = [t for t in all_mask_tensors if t.shape[-1] > 1 and t.shape[-2] > 1]
            if usable:
                kept_masks = torch.cat(usable, dim=0)
            else:
                h, w = base_pil.size[1], base_pil.size[0]
                kept_masks = torch.zeros((1, h, w), dtype=torch.float32)
        else:
            h, w = base_pil.size[1], base_pil.size[0]
            kept_masks = torch.zeros((1, h, w), dtype=torch.float32)

        boxes_json = json.dumps(all_boxes)
        scores_json = json.dumps(all_scores)

        ui_text = (
            f"{summary}  (objects={n_objects} total={total} "
            f"cross_object_dedup={cross_object_dedup})"
        )
        return {
            "ui": {"text": [ui_text]},
            "result": (
                total,
                summary,
                counts_json,
                annotated,
                kept_masks,
                boxes_json,
                scores_json,
            ),
        }


NODE_CLASS_MAPPINGS = {
    "SAM3TiledCountByObject": SAM3TiledCountByObject,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM3TiledCountByObject": "SAM3 Tiled Count (by object)",
}
