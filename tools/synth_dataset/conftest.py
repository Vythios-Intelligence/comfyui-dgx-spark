"""pytest config for tools/synth_dataset (sandbox paths + fake Comfy seams)."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from PIL import Image

HERE = Path(__file__).resolve().parent
SA_SRC = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")

for p in (HERE, SA_SRC):
    s = str(p)
    if p.is_dir() and s not in sys.path:
        sys.path.insert(0, s)


FAKE_YOLO_LINE = "0 0.5 0.5 0.25 0.25"
FAKE_COCO_BBOX = [24.0, 24.0, 16.0, 16.0]
FAKE_IMG_SIZE = (64, 64)
FAKE_PIXEL = (40, 90, 140)


def _make_seed_png(path: Path, *, color: tuple[int, int, int] = FAKE_PIXEL) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", FAKE_IMG_SIZE, color).save(path)
    return path


def _pixel_hash(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def fake_comfy(tmp_path, monkeypatch):
    """Monkeypatch Comfy seams so ``_run_coco_one`` runs without a live server."""
    import run_multiangle_coco as rmc
    import lib.view_judge as view_judge

    out_root = tmp_path / "synth_runs"
    comfy_input = tmp_path / "comfy_input"
    comfy_output = tmp_path / "comfy_output"
    out_root.mkdir()
    comfy_input.mkdir()
    comfy_output.mkdir()

    seed_png = _make_seed_png(tmp_path / "seed.png")
    workflow = tmp_path / "wf.json"
    workflow.write_text("{}", encoding="utf-8")
    sam3_wf = tmp_path / "sam3.json"
    sam3_wf.write_text("{}", encoding="utf-8")
    source_coco_path = tmp_path / "ontology.json"
    source_coco = {
        "info": {"description": "fake"},
        "licenses": [],
        "categories": [{"id": 1, "name": "person", "supercategory": "none"}],
        "images": [],
        "annotations": [],
    }
    source_coco_path.write_text(json.dumps(source_coco), encoding="utf-8")

    state: dict = {
        "prompts": [],
        "annotate_hashes": [],
        "annotate_calls": 0,
        "comfy_png_bytes": None,
        "out_root": out_root,
        "comfy_output": comfy_output,
        "seed_png": seed_png,
        "source_coco": source_coco,
        "source_coco_path": source_coco_path,
    }
    gen = {"n": 0}

    def _require_sam3_nodes(*, need_yolo: bool = True) -> dict:
        return {"LoadSAM3Model": {}, "SAM3Grounding": {}}

    def _ensure_input_image(src, input_dir, *, comfy_output=None, stage_subdir="seeds"):
        return "seed.png"

    def _build_multiangle_prompt(workflow_path, input_image):
        prompt = {
            "1": {"class_type": "KSampler", "inputs": {"seed": 0}},
            "2": {
                "class_type": "QwenMultiangleCameraNode",
                "inputs": {
                    "horizontal_angle": 0.0,
                    "zoom": 5.0,
                    "vertical_angle": 0.0,
                },
            },
            "3": {"class_type": "LoadImage", "inputs": {"image": input_image}},
            "4": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "x"},
            },
            "5": {
                "class_type": "TextEncodeQwenImageEditPlus",
                "inputs": {"prompt": "keep the scene"},
            },
        }
        return prompt, "1", "2", "4"

    def _run_prompt(prompt, timeout: int = 600) -> dict:
        state["prompts"].append(deepcopy(prompt))
        gen["n"] += 1
        name = f"fake_gen_{gen['n']:03d}.png"
        path = Path(state["comfy_output"]) / name
        _make_seed_png(path)
        if state["comfy_png_bytes"] is None:
            state["comfy_png_bytes"] = path.read_bytes()
        return {
            "total_s": 0.01,
            "prompt_id": f"fake-{gen['n']}",
            "history": {
                "outputs": {
                    "4": {"images": [{"filename": name, "subfolder": ""}]}
                }
            },
        }

    def _annotate_images_comfy(image_paths, **kwargs):
        yolo_root = Path(kwargs["yolo_root"])
        images_dir = yolo_root / "images" / "train"
        labels_dir = yolo_root / "labels" / "train"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        source = kwargs.get("source_coco") or state["source_coco"]
        ontology = [c["name"] for c in source["categories"]]
        (yolo_root / "classes.txt").write_text(
            "\n".join(ontology) + "\n", encoding="utf-8"
        )
        stats_map: dict = {}
        state["annotate_calls"] += 1
        for img_path in image_paths:
            img_path = Path(img_path)
            state["annotate_hashes"].append(_pixel_hash(img_path))
            dest = images_dir / img_path.name
            if dest.resolve() != img_path.resolve():
                shutil.copy2(img_path, dest)
            (labels_dir / f"{img_path.stem}.txt").write_text(
                FAKE_YOLO_LINE + "\n", encoding="utf-8"
            )
            stats_map[img_path.stem] = {
                "n_dropped": 0,
                "n_invented": 0,
                "n_hosts_pruned": 0,
                "flagged": False,
            }
        return yolo_root, stats_map

    def _judge_view(**kwargs):
        return {"pass": True, "reasons": []}

    monkeypatch.setattr(rmc, "require_sam3_nodes", _require_sam3_nodes)
    monkeypatch.setattr(rmc, "ensure_input_image", _ensure_input_image)
    monkeypatch.setattr(rmc, "build_multiangle_prompt", _build_multiangle_prompt)
    monkeypatch.setattr(rmc, "run_prompt", _run_prompt)
    monkeypatch.setattr(rmc, "annotate_images_comfy", _annotate_images_comfy)
    monkeypatch.setattr(view_judge, "judge_view", _judge_view)

    def make_args(**overrides):
        import argparse

        defaults = dict(
            out_root=str(out_root),
            comfy_input=str(comfy_input),
            comfy_output=str(comfy_output),
            workflow=str(workflow),
            sam3_workflow=str(sam3_wf),
            source_coco=str(source_coco_path),
            seed=42,
            angles="random",
            n_views=3,
            zooms=None,
            vertical_angles=None,
            looks=None,
            photometric=True,
            no_judge=False,
            max_retries=0,
            sam3_confidence=0.2,
            sam3_max_detections=-1,
            name=None,
            train=None,
            _bridge_pack=None,
            _allow_identity=True,
            _complete_absence=False,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def run_one(*, run_id: str = "t1", **arg_overrides):
        args = make_args(**arg_overrides)
        state["prompts"].clear()
        state["annotate_hashes"].clear()
        state["annotate_calls"] = 0
        state["comfy_png_bytes"] = None
        gen["n"] = 0
        rc = rmc._run_coco_one(args, seed_png, run_id, source_coco, info={})
        return rc, out_root / run_id, args

    state["make_args"] = make_args
    state["run_one"] = run_one
    state["pixel_hash"] = _pixel_hash
    return state
