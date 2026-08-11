"""Persist SAM3Grounding boxes JSON as YOLO detect label files."""

from __future__ import annotations

import json
import os
from typing import Any

import folder_paths


def _parse_boxes(boxes: str) -> list[list[float]]:
    if not boxes or not str(boxes).strip():
        return []
    data = json.loads(boxes)
    if not isinstance(data, list):
        raise ValueError("boxes JSON must be a list")
    out: list[list[float]] = []
    for item in data:
        if isinstance(item, (list, tuple)) and len(item) >= 4:
            out.append([float(item[0]), float(item[1]), float(item[2]), float(item[3])])
    return out


def _parse_scores(scores: str | None, n: int) -> list[float]:
    if not scores or not str(scores).strip():
        return [1.0] * n
    data = json.loads(scores)
    if not isinstance(data, list):
        return [1.0] * n
    vals = [float(x) for x in data]
    if len(vals) < n:
        vals.extend([1.0] * (n - len(vals)))
    return vals[:n]


def _xyxy_to_yolo(x0: float, y0: float, x1: float, y1: float, w: int, h: int) -> tuple[float, float, float, float]:
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    cx = (x0 + x1) / 2.0 / w
    cy = (y0 + y1) / 2.0 / h
    return (
        max(0.0, min(1.0, cx)),
        max(0.0, min(1.0, cy)),
        max(1e-6, min(1.0, bw / w)),
        max(1e-6, min(1.0, bh / h)),
    )


class SaveYOLOLabels:
    """Write SAM3Grounding pixel-xyxy boxes JSON → YOLO detect .txt under output/."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "boxes": ("STRING", {"forceInput": True}),
                "image": ("IMAGE",),
                "class_id": ("INT", {"default": 0, "min": 0, "max": 9999, "step": 1}),
                "filename_prefix": (
                    "STRING",
                    {"default": "synth_runs/yolo/labels/train/sample"},
                ),
                "append": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "scores": ("STRING", {"forceInput": True}),
                "min_score": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01},
                ),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("path",)
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "synth_dataset"

    def save(
        self,
        boxes: str,
        image,
        class_id: int,
        filename_prefix: str,
        append: bool = True,
        scores: str | None = None,
        min_score: float = 0.0,
    ):
        # IMAGE is [B,H,W,C]
        h = int(image.shape[1])
        w = int(image.shape[2])
        parsed = _parse_boxes(boxes)
        score_vals = _parse_scores(scores, len(parsed))

        lines: list[str] = []
        for box, score in zip(parsed, score_vals):
            if score < float(min_score):
                continue
            x0, y0, x1, y1 = box
            cx, cy, bw, bh = _xyxy_to_yolo(x0, y0, x1, y1, w, h)
            lines.append(f"{int(class_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

        prefix = filename_prefix.strip().lstrip("/")
        if prefix.endswith(".txt"):
            rel = prefix
        else:
            rel = f"{prefix}.txt"

        out_root = folder_paths.get_output_directory()
        path = os.path.join(out_root, rel)
        os.makedirs(os.path.dirname(path) or out_root, exist_ok=True)

        existing: list[str] = []
        if append and os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as f:
                existing = [ln.strip() for ln in f if ln.strip()]

        all_lines = existing + lines
        with open(path, "w", encoding="utf-8") as f:
            if all_lines:
                f.write("\n".join(all_lines) + "\n")
            else:
                f.write("")

        subfolder = os.path.dirname(rel)
        filename = os.path.basename(rel)
        ui: dict[str, Any] = {
            "text": [f"wrote {len(lines)} boxes (total {len(all_lines)}) → {rel}"],
            "labels": [
                {
                    "filename": filename,
                    "subfolder": subfolder,
                    "type": "output",
                    "class_id": int(class_id),
                    "n_written": len(lines),
                    "n_total": len(all_lines),
                }
            ],
        }
        return {"ui": ui, "result": (path,)}


NODE_CLASS_MAPPINGS = {
    "SaveYOLOLabels": SaveYOLOLabels,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SaveYOLOLabels": "Save YOLO Labels",
}
