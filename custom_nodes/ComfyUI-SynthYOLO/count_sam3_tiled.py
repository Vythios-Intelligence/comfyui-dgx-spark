"""Tiled + multi-prompt SAM3 count — one Queue in ComfyUI.

Calls sibling ``SAM3Grounding`` per tile×prompt, merges with hybrid NMS,
optional auto-grid (clamp max 5×5), returns count + masks-only overlay.
"""

from __future__ import annotations

import importlib
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .count_sam3 import _annotate
from .mask_filters import (
    MAX_GRID,
    centroid_dedup_keep,
    choose_roi_tiling,
    clamp_grid,
    default_nms_iou,
    make_tiles,
    median_short_side_px,
    nms_keep,
    shape_ok,
)

log = logging.getLogger("ComfyUI-SynthYOLO")


def _parse_prompts(text: str) -> list[str]:
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    parts: list[str] = []
    for line in raw.split("\n"):
        for chunk in line.split(","):
            p = chunk.strip()
            if p and p not in parts:
                parts.append(p)
    return parts


def _scale_to_max_side(pil: Image.Image, max_side: int) -> Image.Image:
    w, h = pil.size
    m = max(w, h)
    if m <= 0 or max_side <= 0 or m == max_side:
        return pil.convert("RGB")
    s = max_side / m
    return pil.convert("RGB").resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)


def _pil_to_image_tensor(pil: Image.Image) -> torch.Tensor:
    arr = np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _image_tensor_to_pil(image: torch.Tensor) -> Image.Image:
    arr = image[0] if image.dim() == 4 else image
    return Image.fromarray((arr.detach().cpu().numpy() * 255).astype(np.uint8)).convert("RGB")


def _unpack_node_output(out: Any) -> tuple:
    if out is None:
        raise RuntimeError("SAM3Grounding returned None")
    if hasattr(out, "args") and out.args is not None and len(out.args) > 0:
        return out.args
    if hasattr(out, "result") and out.result is not None:
        return out.result
    if isinstance(out, (tuple, list)):
        return tuple(out)
    raise RuntimeError(f"unexpected SAM3Grounding output type: {type(out)!r}")


def _get_sam3_grounding_cls():
    try:
        import nodes as comfy_nodes  # type: ignore

        cls = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get("SAM3Grounding")
        if cls is not None:
            return cls
    except Exception:  # noqa: BLE001
        pass

    custom_root = Path(__file__).resolve().parent.parent
    root_s = str(custom_root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    try:
        mod = importlib.import_module("ComfyUI-SAM3-DGX-Spark.nodes.segmentation")
        return mod.SAM3Grounding
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "SAM3Grounding not available — install/load ComfyUI-SAM3-DGX-Spark"
        ) from exc


def _run_grounding(sam3_cls, sam3_model_config, tile_image, confidence, text_prompt, max_detections):
    out = sam3_cls.execute(
        sam3_model_config,
        tile_image,
        confidence_threshold=float(confidence),
        text_prompt=text_prompt,
        positive_boxes=None,
        negative_boxes=None,
        max_detections=int(max_detections),
    )
    masks, _viz, boxes_json, scores_json = _unpack_node_output(out)
    try:
        boxes = json.loads(boxes_json) if boxes_json else []
    except (TypeError, ValueError):
        boxes = []
    try:
        scores = json.loads(scores_json) if scores_json else []
    except (TypeError, ValueError):
        scores = []
    if not isinstance(boxes, list):
        boxes = []
    if not isinstance(scores, list):
        scores = []
    return masks, boxes, scores


class SAM3TiledCount:
    """Tile image × multi-prompt SAM3 → NMS → count + overlay image."""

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
                            "Open-vocab prompt(s), one per line. Object-agnostic — "
                            "set from a count preset or short phrase "
                            "(e.g. rebar starter workflows use 'circular metal end')."
                        ),
                    },
                ),
                "confidence_threshold": (
                    "FLOAT",
                    {"default": 0.15, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
                "label": ("STRING", {"default": "objects"}),
            },
            "optional": {
                "auto_grid": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Probe 1x1 then ROI-density tiling (max 5x5).",
                    },
                ),
                "grid_x": ("INT", {"default": 2, "min": 1, "max": MAX_GRID, "step": 1}),
                "grid_y": ("INT", {"default": 2, "min": 1, "max": MAX_GRID, "step": 1}),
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
                        "tooltip": "0 = auto (0.45 if grid<3 else 0.50)",
                    },
                ),
                "nms_mode": (
                    ["hybrid", "box", "mask"],
                    {"default": "hybrid"},
                ),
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
                        "tooltip": "0 = use image as-is (prefer ImageScaleToMaxDimension upstream).",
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
                        "tooltip": "After NMS, drop lower-score dets within this centroid distance (0=off).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("INT", "STRING", "IMAGE", "MASK", "STRING", "STRING")
    RETURN_NAMES = ("count", "summary", "image", "masks", "boxes", "scores")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "synth_dataset"

    def run(
        self,
        sam3_model_config,
        image,
        text_prompts: str,
        confidence_threshold: float = 0.15,
        label: str = "objects",
        auto_grid: bool = False,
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
    ):
        prompts = _parse_prompts(text_prompts)
        if not prompts:
            raise ValueError("text_prompts is empty")

        sam3_cls = _get_sam3_grounding_cls()
        pil = _image_tensor_to_pil(image)
        if int(max_side) > 0:
            pil = _scale_to_max_side(pil, int(max_side))
        cw, ch = pil.size

        grid_reason = "manual"
        median_px = 0.0
        gx, gy = int(grid_x), int(grid_y)
        tiles: list[tuple[int, int, int, int]]
        reuse_probe = False
        probe_pack = None

        if auto_grid:
            def _filter_probe_boxes(boxes, scores):
                out: list[list[float]] = []
                for i, box in enumerate(boxes):
                    if not isinstance(box, (list, tuple)) or len(box) < 4:
                        continue
                    sc = float(scores[i]) if i < len(scores) else 1.0
                    if sc < float(min_score):
                        continue
                    out.append([float(v) for v in box[:4]])
                return out

            thr_probe = float(confidence_threshold)
            probe_masks, probe_boxes, probe_scores = _run_grounding(
                sam3_cls,
                sam3_model_config,
                _pil_to_image_tensor(pil),
                thr_probe,
                prompts[0],
                max_detections,
            )
            filt_boxes = _filter_probe_boxes(probe_boxes, probe_scores)
            median_px = median_short_side_px(filt_boxes)
            # Harden probe: empty / degenerate → retry at lower confidence once.
            if (not filt_boxes or median_px <= 0) and thr_probe > 0.08:
                retry_thr = max(0.08, thr_probe * 0.5)
                log.info(
                    "SAM3TiledCount probe weak (n=%d median=%.1f) → retry thr=%.3f",
                    len(filt_boxes),
                    median_px,
                    retry_thr,
                )
                del probe_masks
                probe_masks, probe_boxes, probe_scores = _run_grounding(
                    sam3_cls,
                    sam3_model_config,
                    _pil_to_image_tensor(pil),
                    retry_thr,
                    prompts[0],
                    max_detections,
                )
                filt_boxes = _filter_probe_boxes(probe_boxes, probe_scores)
                median_px = median_short_side_px(filt_boxes)
                grid_reason = f"probe_retry_thr={retry_thr}"
            else:
                grid_reason = "probe_ok"

            gx, gy, tiles, roi_reason = choose_roi_tiling(
                median_px,
                len(filt_boxes),
                filt_boxes,
                cw,
                ch,
                overlap=float(tile_overlap),
            )
            grid_reason = f"{grid_reason}; {roi_reason}"
            if gx <= 1 and gy <= 1 and len(prompts) == 1:
                reuse_probe = True
                probe_pack = (probe_masks, probe_boxes, probe_scores)
            else:
                del probe_masks
        else:
            gx, gy, clamp_note = clamp_grid(gx, gy, cw, ch, overlap=float(tile_overlap))
            if clamp_note != "ok":
                grid_reason = f"{grid_reason}; {clamp_note}"
            tiles = make_tiles(cw, ch, gx, gy, float(tile_overlap))

        nms_thr = default_nms_iou(gx, gy, None if float(nms_iou) <= 0 else float(nms_iou))
        n_jobs = 1 if reuse_probe else len(tiles) * len(prompts)

        all_boxes: list[list[float]] = []
        all_scores: list[float] = []
        all_masks: list[np.ndarray] = []
        n_shape_rejected = 0

        try:
            import comfy.utils  # type: ignore

            pbar = comfy.utils.ProgressBar(n_jobs)
        except Exception:  # noqa: BLE001
            pbar = None

        def _ingest_tile(masks, boxes, scores, x0, y0, x1, y1):
            nonlocal n_shape_rejected
            tw, th = x1 - x0, y1 - y0
            mask_np = None
            if isinstance(masks, torch.Tensor) and masks.numel() > 0:
                m = masks.detach().cpu().float()
                if m.dim() == 2:
                    m = m.unsqueeze(0)
                while m.dim() > 3:
                    m = m.squeeze(1)
                if m.shape[0] == 1 and (not boxes) and float(m.max()) <= 0.5:
                    m = m[:0]
                mask_np = m.numpy()

            n_det = max(len(boxes), 0 if mask_np is None else mask_np.shape[0])
            for i in range(n_det):
                sc = float(scores[i]) if i < len(scores) else 1.0
                if sc < float(min_score):
                    continue
                fx = fy = 1.0
                mask_full = np.zeros((ch, cw), dtype=np.uint8)
                if mask_np is not None and i < mask_np.shape[0]:
                    mi = mask_np[i]
                    if mi.shape != (th, tw):
                        mi_img = Image.fromarray((mi > 0.5).astype(np.uint8) * 255)
                        fx = tw / max(1, mi_img.width)
                        fy = th / max(1, mi_img.height)
                        mi_img = mi_img.resize((tw, th), Image.NEAREST)
                        mi = np.asarray(mi_img).astype(np.float32) / 255.0
                    mask_full[y0:y1, x0:x1] = (mi > 0.5).astype(np.uint8) * 255
                sel = mask_full > 127
                if shape_filter and sel.any():
                    if not shape_ok(
                        sel,
                        max_aspect=float(max_aspect),
                        min_extent=float(min_extent),
                        min_area=int(min_area),
                        max_area=int(max_area),
                    ):
                        n_shape_rejected += 1
                        continue
                if i < len(boxes) and isinstance(boxes[i], (list, tuple)) and len(boxes[i]) >= 4:
                    bx0, by0, bx1, by1 = [float(v) for v in boxes[i][:4]]
                    if max(bx0, by0, bx1, by1) <= 1.5:
                        bx0, bx1 = bx0 * tw, bx1 * tw
                        by0, by1 = by0 * th, by1 * th
                    box = [bx0 * fx + x0, by0 * fy + y0, bx1 * fx + x0, by1 * fy + y0]
                else:
                    ys, xs = np.where(sel)
                    if len(xs) == 0:
                        continue
                    box = [
                        float(xs.min()),
                        float(ys.min()),
                        float(xs.max()) + 1,
                        float(ys.max()) + 1,
                    ]
                all_boxes.append(box)
                all_scores.append(sc)
                all_masks.append(mask_full)

        if reuse_probe and probe_pack is not None:
            log.info("SAM3TiledCount reuse probe (1x1) reason=%s", grid_reason)
            pm, pb, ps = probe_pack
            _ingest_tile(pm, pb, ps, 0, 0, cw, ch)
            if pbar is not None:
                pbar.update(1)
        else:
            job = 0
            for ti, (x0, y0, x1, y1) in enumerate(tiles):
                tile_pil = pil.crop((x0, y0, x1, y1))
                tile_tensor = _pil_to_image_tensor(tile_pil)
                for phrase in prompts:
                    job += 1
                    log.info(
                        "SAM3TiledCount tile %d/%d prompt %r (%d/%d) grid=%dx%d",
                        ti + 1,
                        len(tiles),
                        phrase,
                        job,
                        n_jobs,
                        gx,
                        gy,
                    )
                    masks, boxes, scores = _run_grounding(
                        sam3_cls,
                        sam3_model_config,
                        tile_tensor,
                        confidence_threshold,
                        phrase,
                        max_detections,
                    )
                    if pbar is not None:
                        pbar.update(1)
                    _ingest_tile(masks, boxes, scores, x0, y0, x1, y1)

        n_raw = len(all_boxes)
        keep = nms_keep(
            all_boxes,
            all_scores,
            nms_thr,
            masks=all_masks,
            mode=str(nms_mode),
        )
        n_nms_merged = n_raw - len(keep)
        if float(centroid_dedup_px) > 0 and keep:
            kept_boxes = [all_boxes[i] for i in keep]
            kept_scores = [all_scores[i] for i in keep]
            sub = centroid_dedup_keep(
                kept_boxes, kept_scores, min_dist_px=float(centroid_dedup_px)
            )
            keep = [keep[i] for i in sub]
        n = len(keep)
        label = (label or prompts[0] or "objects").strip()
        summary = f"{label}: {n}"

        if keep:
            kept_masks = torch.from_numpy(
                np.stack([(all_masks[i] > 127).astype(np.float32) for i in keep], axis=0)
            )
        else:
            kept_masks = torch.zeros((1, ch, cw), dtype=torch.float32)

        base_t = _pil_to_image_tensor(pil)
        annotated = _annotate(base_t, summary, kept_masks if n > 0 else None)

        kept_boxes = [all_boxes[i] for i in keep]
        kept_scores = [all_scores[i] for i in keep]
        boxes_json = json.dumps(kept_boxes)
        scores_json = json.dumps(kept_scores)

        ui: dict[str, Any] = {
            "text": [
                f"{summary}  (raw={n_raw} shape_rejected={n_shape_rejected} "
                f"nms_merged={n_nms_merged} grid={gx}x{gy} nms={nms_thr} "
                f"median_px={median_px:.1f} reason={grid_reason})"
            ]
        }
        return {
            "ui": ui,
            "result": (int(n), summary, annotated, kept_masks, boxes_json, scores_json),
        }


NODE_CLASS_MAPPINGS = {
    "SAM3TiledCount": SAM3TiledCount,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM3TiledCount": "SAM3 Tiled Multi-Prompt Count",
}
