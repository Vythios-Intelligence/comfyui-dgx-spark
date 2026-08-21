"""Count BOUNDING_BOX lists from native SAM3_Detect (for A/B harness)."""

from __future__ import annotations

from typing import Any


def _flatten_boxes(bboxes: Any) -> list[dict]:
    if bboxes is None:
        return []
    if isinstance(bboxes, dict) and {"x", "y", "width", "height"} <= set(bboxes):
        return [bboxes]
    if isinstance(bboxes, list):
        out: list[dict] = []
        for item in bboxes:
            out.extend(_flatten_boxes(item))
        return out
    return []


class CountBoundingBoxes:
    """Return len(bboxes) + a short summary string (OUTPUT_NODE → history)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "bboxes": ("BOUNDING_BOX", {"forceInput": True}),
                "label": ("STRING", {"default": "objects"}),
            },
        }

    RETURN_TYPES = ("INT", "STRING")
    RETURN_NAMES = ("count", "summary")
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "synth_dataset"

    def run(self, bboxes, label: str = "objects"):
        boxes = _flatten_boxes(bboxes)
        n = len(boxes)
        summary = f"{label}: {n}"
        return {
            "ui": {"text": [summary]},
            "result": (n, summary),
        }


NODE_CLASS_MAPPINGS = {
    "CountBoundingBoxes": CountBoundingBoxes,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CountBoundingBoxes": "Count Bounding Boxes",
}
