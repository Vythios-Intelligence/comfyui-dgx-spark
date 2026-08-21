"""Two-stage SAM3 count: localize ROI → crop → upscale → tiled count.

Path B (experimental): stage-1 grounds ``roi_prompt`` on a probe canvas
(1280, with 2×2 fallback), picks a mid-coverage ROI, then stage-2 runs
``SAM3TiledCount`` on the cropped/upscaled region. Object-agnostic — prompts
come from the workflow / CLI / count presets (rebar starter: ends phrase;
avoid bundle-style prompts that cover ~full frame and yield a useless crop).
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from .count_sam3_tiled import (
    SAM3TiledCount,
    _get_sam3_grounding_cls,
    _image_tensor_to_pil,
    _parse_prompts,
    _pil_to_image_tensor,
    _run_grounding,
    _scale_to_max_side,
)
from .mask_filters import boxes_union_roi, make_tiles

log = logging.getLogger("ComfyUI-SynthYOLO")


def _tight_roi_from_centers(
    boxes: list[list[float]],
    canvas_w: int,
    canvas_h: int,
    *,
    pad_frac: float = 0.12,
    keep_frac: float = 0.85,
) -> tuple[int, int, int, int, float]:
    """ROI from percentile window of box centers (ignores outlier / shaft FPs)."""
    if not boxes:
        return 0, 0, int(canvas_w), int(canvas_h), 1.0
    cxs: list[float] = []
    cys: list[float] = []
    shorts: list[float] = []
    for b in boxes:
        x0, y0, x1, y1 = [float(v) for v in b[:4]]
        if x1 <= x0 or y1 <= y0:
            continue
        cxs.append(0.5 * (x0 + x1))
        cys.append(0.5 * (y0 + y1))
        shorts.append(min(x1 - x0, y1 - y0))
    if not cxs:
        return 0, 0, int(canvas_w), int(canvas_h), 1.0
    arrx = np.asarray(cxs, dtype=np.float64)
    arry = np.asarray(cys, dtype=np.float64)
    lo = max(0.0, (1.0 - float(keep_frac)) * 50.0)
    hi = 100.0 - lo
    x_lo, x_hi = np.percentile(arrx, [lo, hi])
    y_lo, y_hi = np.percentile(arry, [lo, hi])
    med_s = float(np.median(shorts)) if shorts else 16.0
    # Cap median contribution so a single huge box cannot pad to full-frame.
    med_s = min(med_s, 0.08 * max(canvas_w, canvas_h))
    pad = float(pad_frac) * max(x_hi - x_lo, y_hi - y_lo, med_s * 4.0)
    pad = max(pad, 1.5 * med_s)
    pad = min(pad, 0.2 * max(canvas_w, canvas_h))
    rx0 = max(0, int(x_lo - pad))
    ry0 = max(0, int(y_lo - pad))
    rx1 = min(int(canvas_w), int(x_hi + pad + 0.5))
    ry1 = min(int(canvas_h), int(y_hi + pad + 0.5))
    if rx1 - rx0 < 32 or ry1 - ry0 < 32:
        ux0, uy0, ux1, uy1 = boxes_union_roi(
            boxes, canvas_w, canvas_h, pad_frac=pad_frac
        )
        cov_u = (ux1 - ux0) * (uy1 - uy0) / float(max(1, canvas_w * canvas_h))
        return ux0, uy0, ux1, uy1, cov_u
    cov = (rx1 - rx0) * (ry1 - ry0) / float(max(1, canvas_w * canvas_h))
    return rx0, ry0, rx1, ry1, cov


def _mask_union_bbox(masks: Any, canvas_w: int, canvas_h: int) -> list[list[float]]:
    """Build a single xyxy box from a MASK tensor (any instance > 0)."""
    if masks is None:
        return []
    if isinstance(masks, torch.Tensor):
        arr = masks.detach().cpu().numpy()
    else:
        return []
    if arr.ndim == 3:
        m = (arr > 0.5).any(axis=0)
    elif arr.ndim == 2:
        m = arr > 0.5
    else:
        return []
    ys, xs = np.where(m)
    if len(xs) == 0:
        return []
    return [[float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]]


def _draw_roi(pil: Image.Image, roi: tuple[int, int, int, int], label: str) -> Image.Image:
    out = pil.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    x0, y0, x1, y1 = roi
    draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=(0, 255, 0), width=max(2, out.width // 400))
    draw.rectangle([x0, y0, x0 + min(320, out.width - x0), y0 + 28], fill=(0, 0, 0))
    draw.text((x0 + 6, y0 + 6), label, fill=(0, 255, 0))
    return out


class SAM3TwoStageCount:
    """Stage-1 ROI localize → crop/upscale → SAM3TiledCount on the crop."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sam3_model_config": ("SAM3_MODEL_CONFIG",),
                "image": ("IMAGE",),
                "roi_prompt": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": (
                            "Stage-1 prompt to locate the object cluster ROI. "
                            "Empty → first stage-2 prompt. Prefer instance cues "
                            "over whole-bundle phrases."
                        ),
                    },
                ),
                "text_prompts": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": (
                            "Stage-2 count prompts (same as SAM3TiledCount). "
                            "Object-agnostic; set via preset/workflow."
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
                "roi_confidence": (
                    "FLOAT",
                    {
                        "default": 0.15,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "Stage-1 grounding threshold.",
                    },
                ),
                "roi_pad_frac": (
                    "FLOAT",
                    {"default": 0.12, "min": 0.0, "max": 0.5, "step": 0.01},
                ),
                "roi_fallback_full": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "If stage-1 finds nothing, run tiled count on the full image.",
                    },
                ),
                "auto_grid": ("BOOLEAN", {"default": False}),
                "grid_x": ("INT", {"default": 4, "min": 1, "max": 5, "step": 1}),
                "grid_y": ("INT", {"default": 4, "min": 1, "max": 5, "step": 1}),
                "tile_overlap": (
                    "FLOAT",
                    {"default": 0.3, "min": 0.0, "max": 0.45, "step": 0.01},
                ),
                "nms_iou": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.95, "step": 0.01}),
                "nms_mode": (["hybrid", "box", "mask"], {"default": "hybrid"}),
                "shape_filter": ("BOOLEAN", {"default": True}),
                "max_aspect": ("FLOAT", {"default": 5.0, "min": 1.0, "max": 20.0, "step": 0.1}),
                "min_extent": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "min_area": ("INT", {"default": 0, "min": 0, "max": 1000000, "step": 1}),
                "max_area": ("INT", {"default": 0, "min": 0, "max": 10000000, "step": 1}),
                "min_score": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "max_side": (
                    "INT",
                    {
                        "default": 2048,
                        "min": 0,
                        "max": 4096,
                        "step": 32,
                        "tooltip": "Upscale the CROPPED ROI to this max side before stage-2.",
                    },
                ),
                "max_detections": ("INT", {"default": -1, "min": -1, "max": 500, "step": 1}),
                "centroid_dedup_px": (
                    "FLOAT",
                    {"default": 8.0, "min": 0.0, "max": 200.0, "step": 1.0},
                ),
            },
        }

    RETURN_TYPES = ("INT", "STRING", "IMAGE", "MASK", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = (
        "count",
        "summary",
        "image",
        "masks",
        "boxes",
        "scores",
        "roi_preview",
    )
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "synth_dataset"

    def run(
        self,
        sam3_model_config,
        image,
        roi_prompt: str,
        text_prompts: str,
        confidence_threshold: float = 0.15,
        label: str = "objects",
        roi_confidence: float = 0.2,
        roi_pad_frac: float = 0.12,
        roi_fallback_full: bool = True,
        auto_grid: bool = False,
        grid_x: int = 4,
        grid_y: int = 4,
        tile_overlap: float = 0.3,
        nms_iou: float = 0.0,
        nms_mode: str = "hybrid",
        shape_filter: bool = True,
        max_aspect: float = 5.0,
        min_extent: float = 0.25,
        min_area: int = 0,
        max_area: int = 0,
        min_score: float = 0.0,
        max_side: int = 2048,
        max_detections: int = -1,
        centroid_dedup_px: float = 8.0,
    ):
        count_prompts = _parse_prompts(text_prompts)
        if not count_prompts:
            raise ValueError("text_prompts is empty")
        # Object-agnostic: empty roi_prompt → reuse first count prompt (no baked-in class).
        roi_prompt = (roi_prompt or "").strip() or count_prompts[0]

        sam3_cls = _get_sam3_grounding_cls()
        native_pil = _image_tensor_to_pil(image)
        # Stage-1 needs enough pixels — native photos are often small (~500px).
        # Probe at 1280 (not 2048): full-frame grounding at 2048 can return 0 dets
        # on dense piles while tiled 4x4@2048 still works.
        probe_side = 1280
        probe_pil = _scale_to_max_side(native_pil, probe_side)
        pw, ph = probe_pil.size
        nw, nh = native_pil.size
        sx = nw / float(pw)
        sy = nh / float(ph)

        def _map_roi_to_native(
            x0: int, y0: int, x1: int, y1: int
        ) -> tuple[int, int, int, int]:
            return (
                max(0, int(x0 * sx)),
                max(0, int(y0 * sy)),
                min(nw, int(x1 * sx + 0.5)),
                min(nh, int(y1 * sy + 0.5)),
            )

        # --- Stage 1: coarse ROI on upscaled probe canvas ---
        # Prefer a tight ROI around *ends*, not the whole bundle silhouette.
        # Bundle prompts often cover ~full frame (shafts included) → useless crop.
        def _collect_boxes(masks, boxes_in, scores_in) -> list[list[float]]:
            out: list[list[float]] = []
            for i, box in enumerate(boxes_in):
                if not isinstance(box, (list, tuple)) or len(box) < 4:
                    continue
                sc = float(scores_in[i]) if i < len(scores_in) else 1.0
                if sc < float(min_score):
                    continue
                out.append([float(v) for v in box[:4]])
            if not out:
                # Only use mask union when it is a partial region (not ~full frame).
                mboxes = _mask_union_bbox(masks, pw, ph)
                if mboxes:
                    x0, y0, x1, y1 = mboxes[0]
                    mcov = (x1 - x0) * (y1 - y0) / float(max(1, pw * ph))
                    if mcov < 0.85:
                        out = mboxes
            return out

        def _roi_from_boxes(boxes_in: list[list[float]]) -> tuple[int, int, int, int, float]:
            rx0, ry0, rx1, ry1 = boxes_union_roi(
                boxes_in, pw, ph, pad_frac=float(roi_pad_frac)
            )
            cov = (rx1 - rx0) * (ry1 - ry0) / float(max(1, pw * ph))
            return rx0, ry0, rx1, ry1, cov

        def _end_like(box_list: list[list[float]], max_asp: float = 2.5) -> list[list[float]]:
            """Drop elongated shaft-like boxes before ROI (keeps compact ends)."""
            kept: list[list[float]] = []
            for b in box_list:
                x0, y0, x1, y1 = [float(v) for v in b[:4]]
                w, h = abs(x1 - x0), abs(y1 - y0)
                if w <= 1 or h <= 1:
                    continue
                if max(w, h) / min(w, h) <= max_asp:
                    kept.append(b)
            return kept if kept else box_list

        def _pick_roi(
            box_list: list[list[float]], via: str
        ) -> tuple[int, int, int, int, float, str]:
            focused = _end_like(box_list)
            ux0, uy0, ux1, uy1, ucov = _roi_from_boxes(focused)
            tx0, ty0, tx1, ty1, tcov = _tight_roi_from_centers(
                focused,
                pw,
                ph,
                pad_frac=max(float(roi_pad_frac), 0.18),
                keep_frac=0.90,
            )
            # Density peak: 8x8 grid on centers, expand around densest cell.
            cxs = [0.5 * (b[0] + b[2]) for b in focused]
            cys = [0.5 * (b[1] + b[3]) for b in focused]
            dens_cov = 1.0
            dx0 = dy0 = 0
            dx1, dy1 = pw, ph
            if len(cxs) >= 8:
                gx = gy = 8
                hist = np.zeros((gy, gx), dtype=np.int32)
                for cx, cy in zip(cxs, cys):
                    ix = min(gx - 1, max(0, int(cx / pw * gx)))
                    iy = min(gy - 1, max(0, int(cy / ph * gy)))
                    hist[iy, ix] += 1
                peak = int(hist.argmax())
                py, px = divmod(peak, gx)
                best_r = 1
                for r in range(1, 4):
                    y0c, y1c = max(0, py - r), min(gy - 1, py + r)
                    x0c, x1c = max(0, px - r), min(gx - 1, px + r)
                    n_in = int(hist[y0c : y1c + 1, x0c : x1c + 1].sum())
                    best_r = r
                    if n_in >= max(8, int(0.6 * len(cxs))):
                        break
                y0c, y1c = max(0, py - best_r), min(gy - 1, py + best_r)
                x0c, x1c = max(0, px - best_r), min(gx - 1, px + best_r)
                dx0 = int(x0c / gx * pw)
                dy0 = int(y0c / gy * ph)
                dx1 = int(min(pw, (x1c + 1) / gx * pw))
                dy1 = int(min(ph, (y1c + 1) / gy * ph))
                pad = int(0.08 * max(dx1 - dx0, dy1 - dy0, 32))
                dx0, dy0 = max(0, dx0 - pad), max(0, dy0 - pad)
                dx1, dy1 = min(pw, dx1 + pad), min(ph, dy1 + pad)
                dens_cov = (dx1 - dx0) * (dy1 - dy0) / float(max(1, pw * ph))

            candidates = [
                (ucov, ux0, uy0, ux1, uy1, via),
                (tcov, tx0, ty0, tx1, ty1, f"{via}+tight"),
                (dens_cov, dx0, dy0, dx1, dy1, f"{via}+dense"),
            ]
            # Sweet spot: enough crop to gain resolution, not so tight we drop bundles.
            sweet = [c for c in candidates if 0.30 <= c[0] <= 0.75]
            if sweet:
                best = min(sweet, key=lambda c: abs(c[0] - 0.55))
            else:
                too_tight = [c for c in candidates if 0.02 <= c[0] < 0.30]
                too_loose = [c for c in candidates if 0.75 < c[0] < 0.95]
                if too_tight and not too_loose:
                    best = max(too_tight, key=lambda c: c[0])  # least tight
                elif too_loose and not too_tight:
                    best = min(too_loose, key=lambda c: c[0])  # least loose
                elif too_tight and too_loose:
                    # Prefer the looser side — missing ends hurts more than extra shaft.
                    best = min(too_loose, key=lambda c: c[0])
                else:
                    best = min(candidates, key=lambda c: abs(c[0] - 0.55))
            bx0, by0, bx1, by1 = int(best[1]), int(best[2]), int(best[3]), int(best[4])
            bcov = float(best[0])
            bvia = str(best[5])
            # If every candidate is too tight (union often ~full-frame and discarded),
            # grow the winner symmetrically toward ~0.45 coverage.
            target = 0.45
            if 0.02 <= bcov < 0.30:
                area = float(max(1, pw * ph))
                for _ in range(48):
                    if bcov >= target:
                        break
                    mx = max(1, int(0.04 * (bx1 - bx0)))
                    my = max(1, int(0.04 * (by1 - by0)))
                    nx0, ny0 = max(0, bx0 - mx), max(0, by0 - my)
                    nx1, ny1 = min(pw, bx1 + mx), min(ph, by1 + my)
                    if (nx0, ny0, nx1, ny1) == (bx0, by0, bx1, by1):
                        break
                    bx0, by0, bx1, by1 = nx0, ny0, nx1, ny1
                    bcov = (bx1 - bx0) * (by1 - by0) / area
                bvia = f"{bvia}+grow"
            return bx0, by0, bx1, by1, bcov, bvia

        stage1_prompt_used = roi_prompt
        roi_masks, roi_boxes, roi_scores = _run_grounding(
            sam3_cls,
            sam3_model_config,
            _pil_to_image_tensor(probe_pil),
            float(roi_confidence),
            roi_prompt,
            max_detections,
        )
        boxes = _collect_boxes(roi_masks, roi_boxes, roi_scores)
        del roi_masks

        used_full = False
        rx0 = ry0 = 0
        rx1, ry1 = pw, ph
        cov = 1.0
        if boxes:
            rx0, ry0, rx1, ry1, cov, stage1_prompt_used = _pick_roi(boxes, roi_prompt)

        # If still empty: 2x2 tile probe on the probe canvas (full-frame grounding
        # sometimes returns 0 on dense piles even when tiled count works).
        if not boxes:
            log.info("SAM3TwoStageCount stage1 empty → 2x2 tile probe %r", roi_prompt)
            tile_boxes: list[list[float]] = []
            for x0, y0, x1, y1 in make_tiles(pw, ph, 2, 2, 0.15):
                tile = probe_pil.crop((x0, y0, x1, y1))
                tm, tb, ts = _run_grounding(
                    sam3_cls,
                    sam3_model_config,
                    _pil_to_image_tensor(tile),
                    float(roi_confidence),
                    roi_prompt,
                    max_detections,
                )
                local = _collect_boxes(tm, tb, ts)
                del tm
                for b in local:
                    tile_boxes.append(
                        [b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0]
                    )
            if tile_boxes:
                boxes = tile_boxes
                rx0, ry0, rx1, ry1, cov, stage1_prompt_used = _pick_roi(
                    boxes, f"{roi_prompt}+2x2"
                )
                log.info(
                    "SAM3TwoStageCount 2x2 probe n=%d cov=%.2f via=%s",
                    len(boxes),
                    cov,
                    stage1_prompt_used,
                )

        # If ROI still near-full / empty, re-probe with the *count* prompt (ends).
        ends_prompt = count_prompts[0]
        if (not boxes or cov >= 0.85) and ends_prompt and ends_prompt != roi_prompt:
            log.info(
                "SAM3TwoStageCount stage1 cov=%.2f n=%d → retry ROI with ends prompt %r",
                cov,
                len(boxes),
                ends_prompt,
            )
            end_masks, end_boxes, end_scores = _run_grounding(
                sam3_cls,
                sam3_model_config,
                _pil_to_image_tensor(probe_pil),
                float(confidence_threshold),
                ends_prompt,
                max_detections,
            )
            end_box_list = _collect_boxes(end_masks, end_boxes, end_scores)
            del end_masks
            if end_box_list:
                rx0, ry0, rx1, ry1, cov, stage1_prompt_used = _pick_roi(
                    end_box_list, ends_prompt
                )
                boxes = end_box_list
                log.info(
                    "SAM3TwoStageCount ends ROI → %s cov=%.2f",
                    stage1_prompt_used,
                    cov,
                )

        if boxes and cov < 0.95:
            # Map probe-canvas ROI → native pixels for crop.
            nx0, ny0, nx1, ny1 = _map_roi_to_native(rx0, ry0, rx1, ry1)
            stage1 = (
                f"roi={nx0},{ny0},{nx1},{ny1} n_stage1={len(boxes)} "
                f"cov={cov:.2f} via={stage1_prompt_used!r} probe={pw}x{ph}"
            )
            rx0, ry0, rx1, ry1 = nx0, ny0, nx1, ny1
        elif roi_fallback_full:
            used_full = True
            rx0, ry0, rx1, ry1 = 0, 0, nw, nh
            stage1 = (
                f"roi_fallback_full cov={cov:.2f} via={stage1_prompt_used!r} "
                f"n={len(boxes)} probe={pw}x{ph}"
            )
        else:
            empty = _pil_to_image_tensor(native_pil)
            zero_mask = torch.zeros((1, nh, nw), dtype=torch.float32)
            summary = f"{label}: 0  (stage1 empty, no fallback)"
            return {
                "ui": {"text": [summary]},
                "result": (0, summary, empty, zero_mask, "[]", "[]", empty),
            }
        crop_pil = native_pil.crop((rx0, ry0, rx1, ry1))
        if int(max_side) > 0:
            crop_for_count = _scale_to_max_side(crop_pil, int(max_side))
        else:
            crop_for_count = crop_pil.convert("RGB")

        log.info(
            "SAM3TwoStageCount stage1=%s crop=%dx%d → count_canvas=%dx%d",
            stage1,
            crop_pil.width,
            crop_pil.height,
            crop_for_count.width,
            crop_for_count.height,
        )

        # --- Stage 2: tiled count on crop ---
        tiled = SAM3TiledCount()
        # max_side=0: already scaled the crop
        out = tiled.run(
            sam3_model_config,
            _pil_to_image_tensor(crop_for_count),
            text_prompts="\n".join(count_prompts),
            confidence_threshold=float(confidence_threshold),
            label=label,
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
            max_side=0,
            max_detections=int(max_detections),
            centroid_dedup_px=float(centroid_dedup_px),
        )
        # SAM3TiledCount returns ui/result dict or tuple depending on OUTPUT_NODE handling
        if isinstance(out, dict) and "result" in out:
            count, summary, crop_img, masks, boxes_json, scores_json = out["result"]
        else:
            count, summary, crop_img, masks, boxes_json, scores_json = out

        summary = f"{summary}  [{stage1}{' full' if used_full else ''}]"
        roi_preview = _pil_to_image_tensor(
            _draw_roi(native_pil, (rx0, ry0, rx1, ry1), f"ROI stage1 → count={count}")
        )

        return {
            "ui": {"text": [summary]},
            "result": (
                int(count),
                summary,
                crop_img,
                masks,
                boxes_json,
                scores_json,
                roi_preview,
            ),
        }


NODE_CLASS_MAPPINGS = {
    "SAM3TwoStageCount": SAM3TwoStageCount,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SAM3TwoStageCount": "SAM3 Two-Stage Count (ROI crop)",
}
