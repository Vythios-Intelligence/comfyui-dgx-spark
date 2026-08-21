"""Persist SAM3 count results as structured JSON next to Comfy output."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


class SaveCountJSON:
    """Write count + boxes + scores (+ optional summary meta) to a JSON file."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "count": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 100000,
                        "step": 1,
                        "forceInput": True,
                    },
                ),
                "summary": ("STRING", {"default": "", "forceInput": True}),
                "boxes": (
                    "STRING",
                    {"default": "[]", "multiline": True, "forceInput": True},
                ),
                "scores": (
                    "STRING",
                    {"default": "[]", "multiline": True, "forceInput": True},
                ),
                "filename_prefix": (
                    "STRING",
                    {"default": "synth_runs/sam3_count_tiled/count"},
                ),
            },
            "optional": {
                "meta": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "tooltip": "Optional extra JSON object merged into output.",
                    },
                ),
                "counts_json": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "forceInput": True,
                        "tooltip": (
                            "Per-object breakdown from SAM3TiledCountByObject "
                            "(merged into output as 'objects' / 'total')."
                        ),
                    },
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
        count: int,
        summary: str,
        boxes: str,
        scores: str,
        filename_prefix: str,
        meta: str = "",
        counts_json: str = "",
    ):
        try:
            import folder_paths  # type: ignore

            out_root = Path(folder_paths.get_output_directory())
        except Exception:  # noqa: BLE001
            out_root = Path("/srv/vythios/shared/comfy/output")

        prefix = (filename_prefix or "count").strip().lstrip("/")
        path = out_root / f"{prefix}.json"
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            boxes_obj = json.loads(boxes) if boxes else []
        except (TypeError, ValueError):
            boxes_obj = []
        try:
            scores_obj = json.loads(scores) if scores else []
        except (TypeError, ValueError):
            scores_obj = []
        extra = {}
        if meta and meta.strip():
            try:
                parsed = json.loads(meta)
                if isinstance(parsed, dict):
                    extra = parsed
            except (TypeError, ValueError):
                extra = {"meta_raw": meta}

        if counts_json and str(counts_json).strip():
            try:
                parsed_counts = json.loads(counts_json)
                if isinstance(parsed_counts, dict):
                    # Prefer breakdown fields from ByObject; keep total/count consistent.
                    if "objects" in parsed_counts:
                        extra["objects"] = parsed_counts["objects"]
                    if "total" in parsed_counts:
                        extra["total"] = parsed_counts["total"]
                    for k, v in parsed_counts.items():
                        if k not in ("objects", "total"):
                            extra.setdefault(k, v)
                elif isinstance(parsed_counts, list):
                    extra["objects"] = parsed_counts
            except (TypeError, ValueError):
                extra["counts_json_raw"] = counts_json

        payload = {
            "count": int(count),
            "summary": summary or "",
            "boxes": boxes_obj,
            "scores": scores_obj,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            **extra,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return {"ui": {"text": [str(path)]}, "result": (str(path),)}


NODE_CLASS_MAPPINGS = {"SaveCountJSON": SaveCountJSON}
NODE_DISPLAY_NAME_MAPPINGS = {"SaveCountJSON": "Save Count JSON"}
