#!/usr/bin/env python3
"""Label images via ComfyUI-SAM3-DGX-Spark (SAM3Grounding + SaveYOLOLabels)."""

from __future__ import annotations

import json
import shutil
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
_SYNTH_NODE = REPO / "custom_nodes" / "ComfyUI-SynthYOLO"
if _SYNTH_NODE.is_dir() and str(_SYNTH_NODE) not in sys.path:
    sys.path.insert(0, str(_SYNTH_NODE))

from lib.complete_labels import complete_absence_labels  # noqa: E402
from lib.synonyms import ROOT_IGNORE, sam3_classes_for  # noqa: E402
from mask_filters import (  # noqa: E402
    choose_roi_tiling,
    clamp_grid,
    default_nms_iou,
    make_tiles as _make_tiles,
    median_short_side_px,
    nms_keep as _nms_keep_shared,
    shape_ok as _shape_ok,
)

DEFAULT_SAM3_WORKFLOW = Path(
    "/srv/vythios/shared/comfy/user/default/workflows/sam3_label.json"
)

_OVERLAY_COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 128, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 128, 0),
    (128, 0, 255),
    (0, 255, 128),
    (255, 0, 128),
]


def ontology_class_list(source_coco: dict) -> list[str]:
    names = []
    for c in sorted(source_coco["categories"], key=lambda x: x["id"]):
        n = c["name"]
        if n in ROOT_IGNORE:
            continue
        names.append(n)
    return names


def _find_nodes(prompt: dict) -> dict[str, str]:
    found: dict[str, str] = {}
    for nid, node in prompt.items():
        ct = node.get("class_type")
        if ct in (
            "LoadImage",
            "LoadSAM3Model",
            "SAM3Grounding",
            "SaveYOLOLabels",
            "SaveImage",
        ):
            # first match wins for each type
            found.setdefault(ct, nid)
    need = ("LoadImage", "SAM3Grounding", "SaveYOLOLabels")
    missing = [k for k in need if k not in found]
    if missing:
        raise RuntimeError(f"SAM3 workflow missing nodes: {missing}; have={list(found)}")
    return found


def build_sam3_prompt(workflow_path: Path, ui_to_api, object_info: dict) -> tuple[dict, dict[str, str]]:
    wf = json.loads(workflow_path.read_text(encoding="utf-8"))
    prompt = ui_to_api(wf, object_info)
    return prompt, _find_nodes(prompt)


def annotate_images_comfy(
    image_paths: list[Path],
    *,
    source_coco: dict,
    yolo_root: Path,
    run_prompt,
    ui_to_api,
    object_info: dict,
    comfy_input: Path,
    comfy_output: Path,
    workflow: Path = DEFAULT_SAM3_WORKFLOW,
    confidence: float = 0.2,
    label_rel_prefix: str | None = None,
    allow_identity: bool = False,
    complete_absence: bool = True,
) -> Path:
    """Queue SAM3Grounding per image × class phrase; write YOLO under yolo_root."""
    from lib.synonyms import to_sam3

    ontology = ontology_class_list(source_coco)
    phrases, bridged = sam3_classes_for(ontology, allow_identity=allow_identity)
    if not phrases:
        raise SystemExit("no SAM3-bridged classes in source ontology")

    name_to_id = {n: i for i, n in enumerate(ontology)}
    # phrase → ontology name (first bridge)
    phrase_to_ont = {}
    for name in ontology:
        ph = to_sam3(name, allow_identity=allow_identity)
        if ph is not None and ph not in phrase_to_ont:
            phrase_to_ont[ph] = name

    yolo_root = Path(yolo_root)
    images_dir = yolo_root / "images" / "train"
    labels_dir = yolo_root / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    (yolo_root / "classes.txt").write_text("\n".join(ontology) + "\n", encoding="utf-8")

    prompt, nodes = build_sam3_prompt(workflow, ui_to_api, object_info)
    load_id = nodes["LoadImage"]
    gnd_id = nodes["SAM3Grounding"]
    save_id = nodes["SaveYOLOLabels"]
    vis_id = nodes.get("SaveImage")

    # Relative path under Comfy output/ that SaveYOLOLabels writes into.
    # CLI later copies into yolo_root if needed; prefer writing directly under
    # the run's yolo labels via filename_prefix when label_rel_prefix is set.
    if label_rel_prefix is None:
        # default: write beside run under output, then copy — caller should pass prefix
        label_rel_prefix = "synth_runs/_tmp_yolo/labels/train"

    comfy_input = Path(comfy_input)
    comfy_input.mkdir(parents=True, exist_ok=True)

    for img_path in image_paths:
        img_path = Path(img_path)
        stem = img_path.stem
        dest_img = images_dir / img_path.name
        if dest_img.resolve() != img_path.resolve():
            shutil.copy2(img_path, dest_img)

        # Ensure LoadImage can see the file (Comfy input/)
        in_name = img_path.name
        in_dest = comfy_input / in_name
        if not in_dest.is_file() or in_dest.stat().st_size != img_path.stat().st_size:
            shutil.copy2(img_path, in_dest)

        label_prefix = f"{label_rel_prefix.rstrip('/')}/{stem}"
        label_host = Path(comfy_output) / f"{label_prefix}.txt"
        if label_host.is_file():
            label_host.unlink()

        print(f"SAM3Grounding annotate: {img_path.name}", flush=True)
        for i, phrase in enumerate(phrases):
            ont = phrase_to_ont.get(phrase)
            if ont is None or ont not in name_to_id:
                continue
            cid = name_to_id[ont]
            prompt[load_id]["inputs"]["image"] = in_name
            prompt[gnd_id]["inputs"]["text_prompt"] = phrase
            prompt[gnd_id]["inputs"]["confidence_threshold"] = float(confidence)
            prompt[save_id]["inputs"]["class_id"] = int(cid)
            prompt[save_id]["inputs"]["filename_prefix"] = label_prefix
            prompt[save_id]["inputs"]["append"] = True
            prompt[save_id]["inputs"]["min_score"] = 0.0
            if vis_id is not None:
                prompt[vis_id]["inputs"]["filename_prefix"] = (
                    f"{label_rel_prefix.rsplit('/labels', 1)[0]}/sam3_vis/{stem}_{ont}"
                )
            t0 = time.time()
            res = run_prompt(prompt, timeout=600)
            print(
                f"  [{i+1}/{len(phrases)}] {ont!r} via {phrase!r} "
                f"in {res['total_s']}s",
                flush=True,
            )

        # Post-process: complete absence labels into yolo_root labels
        yolo_label = labels_dir / f"{stem}.txt"
        lines: list[str] = []
        if label_host.is_file():
            lines = [ln.strip() for ln in label_host.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if complete_absence:
            lines = complete_absence_labels(lines, ontology)
        yolo_label.write_text(
            ("\n".join(lines) + ("\n" if lines else "")),
            encoding="utf-8",
        )
        print(f"  wrote {len(lines)} boxes → {yolo_label}", flush=True)

    meta = {
        "ontology": ontology,
        "sam3_phrases": phrases,
        "bridged": bridged,
        "confidence": confidence,
        "n_images": len(image_paths),
        "labeler": "comfyui_sam3_dgx_spark",
        "workflow": str(workflow),
        "allow_identity": allow_identity,
        "complete_absence": complete_absence,
    }
    (yolo_root / "annotate_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return yolo_root


def _build_masks_prompt(
    *,
    image_name: str,
    text_prompt: str,
    confidence: float,
    filename_prefix: str,
) -> dict:
    """Minimal API graph: LoadImage → SAM3Grounding → MaskToImage → SaveImage."""
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "2": {
            "class_type": "LoadSAM3Model",
            "inputs": {"precision": "auto", "compile": False},
        },
        "3": {
            "class_type": "SAM3Grounding",
            "inputs": {
                "sam3_model_config": ["2", 0],
                "image": ["1", 0],
                "confidence_threshold": float(confidence),
                "text_prompt": text_prompt,
                "max_detections": -1,
            },
        },
        "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["4", 0],
                "filename_prefix": filename_prefix,
            },
        },
    }


def _compose_masks_overlay(src: Image.Image, mask_paths: list[Path]) -> Image.Image:
    base = np.asarray(src.convert("RGB")).astype(np.float32)
    out = base.copy()
    for i, p in enumerate(mask_paths):
        m = np.asarray(Image.open(p).convert("L").resize(src.size, Image.NEAREST))
        sel = m > 127
        if not sel.any():
            continue
        c = _OVERLAY_COLORS[i % len(_OVERLAY_COLORS)]
        for ch in range(3):
            out[..., ch][sel] = out[..., ch][sel] * 0.45 + c[ch] * 0.55
    return Image.fromarray(out.astype(np.uint8))


def run_masks_overlay(
    image_path: Path,
    *,
    text_prompt: str,
    confidence: float,
    out_path: Path,
    comfy_input: Path,
    comfy_output: Path,
    run_prompt,
    timeout: int = 180,
) -> dict:
    """SAM3 text grounding → colored mask overlay. Only ``out_path`` is kept.

    Temporary per-instance mask PNGs are written under Comfy output and deleted.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    comfy_input.mkdir(parents=True, exist_ok=True)

    in_name = image_path.name
    in_dest = comfy_input / in_name
    if not in_dest.is_file() or in_dest.stat().st_size != image_path.stat().st_size:
        shutil.copy2(image_path, in_dest)

    tmp_rel = f"synth_runs/_masks_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = comfy_output / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)

    prompt = _build_masks_prompt(
        image_name=in_name,
        text_prompt=text_prompt,
        confidence=confidence,
        filename_prefix=f"{tmp_rel}/masks",
    )
    try:
        res = run_prompt(prompt, timeout=timeout)
        mask_paths = sorted(tmp_dir.glob("masks_*.png"))
        # Prefer history filenames if glob empty (Comfy naming variants)
        if not mask_paths:
            for node_out in (res.get("history") or {}).get("outputs", {}).values():
                for img in node_out.get("images") or []:
                    sub = img.get("subfolder") or ""
                    p = comfy_output / sub / img["filename"] if sub else comfy_output / img["filename"]
                    if p.is_file():
                        mask_paths.append(p)
            mask_paths = sorted(mask_paths)

        src = Image.open(image_path)
        overlay = _compose_masks_overlay(src, mask_paths)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        overlay.save(out_path)
        return {
            "n_masks": len(mask_paths),
            "overlay": str(out_path),
            "prompt": text_prompt,
            "confidence": confidence,
            "total_s": res.get("total_s"),
        }
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def run_count_via_comfy(
    image_path: Path,
    *,
    text_prompt: str,
    confidence: float,
    out_path: Path,
    comfy_input: Path,
    comfy_output: Path,
    run_prompt,
    label: str | None = None,
    min_score: float = 0.0,
    max_side: int = 1280,
    checkpoint: str = "sam3.safetensors",
    timeout: int = 240,
    shape_filter: bool = True,
    max_aspect: float = 3.0,
    min_extent: float = 0.25,
    min_area: int = 0,
    max_area: int = 0,
) -> dict:
    """Same contract as UI ``sam3_count``: upscale → SAM3 → masks+count PNG only.

    Writes a single image at ``out_path``. Uses a temp Comfy SaveImage prefix
    under ``synth_runs/_count_tmp_*`` and deletes that temp dir afterward.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    comfy_input.mkdir(parents=True, exist_ok=True)

    in_name = image_path.name
    in_dest = comfy_input / in_name
    if not in_dest.is_file() or in_dest.stat().st_size != image_path.stat().st_size:
        shutil.copy2(image_path, in_dest)

    label = (label or text_prompt or "objects").strip()
    tmp_rel = f"synth_runs/_count_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = comfy_output / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Mirrors sam3_count.json (no viz SaveImage).
    prompt = {
        "1": {"class_type": "LoadImage", "inputs": {"image": in_name}},
        "7": {
            "class_type": "ImageScaleToMaxDimension",
            "inputs": {
                "image": ["1", 0],
                "upscale_method": "lanczos",
                "largest_size": int(max_side),
            },
        },
        "2": {
            "class_type": "LoadSAM3Model",
            "inputs": {
                "checkpoint": checkpoint,
                "precision": "auto",
                "compile": False,
            },
        },
        "3": {
            "class_type": "SAM3Grounding",
            "inputs": {
                "sam3_model_config": ["2", 0],
                "image": ["7", 0],
                "confidence_threshold": float(confidence),
                "text_prompt": text_prompt,
                "max_detections": -1,
            },
        },
        "4": {
            "class_type": "CountSAM3Detections",
            "inputs": {
                "scores": ["3", 3],
                "boxes": ["3", 2],
                "image": ["7", 0],
                "masks": ["3", 0],
                "label": label,
                "min_score": float(min_score),
                "shape_filter": bool(shape_filter),
                "max_aspect": float(max_aspect),
                "min_extent": float(min_extent),
                "min_area": int(min_area),
                "max_area": int(max_area),
            },
        },
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["4", 2],
                "filename_prefix": f"{tmp_rel}/count",
            },
        },
    }

    try:
        res = run_prompt(prompt, timeout=timeout)
        outs = (res.get("history") or {}).get("outputs") or {}
        summary = None
        count_n = None
        node4 = outs.get("4") or {}
        texts = node4.get("text") or []
        if texts:
            summary = texts[0]
            # "label: N"
            try:
                count_n = int(str(summary).rsplit(":", 1)[-1].strip())
            except ValueError:
                count_n = None

        saved: list[Path] = []
        for node_out in outs.values():
            for img in node_out.get("images") or []:
                sub = img.get("subfolder") or ""
                p = comfy_output / sub / img["filename"] if sub else comfy_output / img["filename"]
                if p.is_file():
                    saved.append(p)
        if not saved:
            saved = sorted(tmp_dir.glob("count_*.png"))
        if not saved:
            raise RuntimeError("CountSAM3Detections produced no SaveImage output")

        src_png = max(saved, key=lambda p: p.stat().st_mtime)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_png, out_path)

        return {
            "n_masks": count_n,
            "summary": summary,
            "overlay": str(out_path),
            "prompt": text_prompt,
            "label": label,
            "confidence": confidence,
            "max_side": max_side,
            "checkpoint": checkpoint,
            "shape_filter": shape_filter,
            "tile_grid": "1x1",
            "total_s": res.get("total_s"),
        }
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _scale_to_max_side(im: Image.Image, max_side: int) -> Image.Image:
    w, h = im.size
    m = max(w, h)
    if m <= 0 or m == max_side:
        return im.convert("RGB")
    s = max_side / m
    return im.convert("RGB").resize((max(1, int(w * s)), max(1, int(h * s))), Image.LANCZOS)


def _draw_count_label(pil: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(18, pil.height // 18))
    except Exception:  # noqa: BLE001
        font = ImageFont.load_default()
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:  # noqa: BLE001
        tw, th = len(text) * 10, 24
    pad = max(6, th // 3)
    draw.rectangle([0, 0, tw + 2 * pad, th + 2 * pad], fill=(0, 0, 0))
    draw.text((pad, pad), text, fill=(0, 255, 0), font=font)
    return pil


def _sam3_detect_raw(
    image_name: str,
    *,
    text_prompt: str,
    confidence: float,
    comfy_output: Path,
    run_prompt,
    checkpoint: str,
    max_side: int,
    timeout: int,
) -> tuple[list[list[float]], list[float], list[Path], float, Path]:
    """SAM3 on a Comfy input image; return boxes, scores, mask paths, seconds, tmp_dir."""
    tmp_rel = f"synth_runs/_tile_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = Path(comfy_output) / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)
    prompt = {
        "1": {"class_type": "LoadImage", "inputs": {"image": image_name}},
        "7": {
            "class_type": "ImageScaleToMaxDimension",
            "inputs": {
                "image": ["1", 0],
                "upscale_method": "lanczos",
                "largest_size": int(max_side),
            },
        },
        "2": {
            "class_type": "LoadSAM3Model",
            "inputs": {
                "checkpoint": checkpoint,
                "precision": "auto",
                "compile": False,
            },
        },
        "3": {
            "class_type": "SAM3Grounding",
            "inputs": {
                "sam3_model_config": ["2", 0],
                "image": ["7", 0],
                "confidence_threshold": float(confidence),
                "text_prompt": text_prompt,
                "max_detections": -1,
            },
        },
        "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
        "5": {
            "class_type": "SaveImage",
            "inputs": {
                "images": ["4", 0],
                "filename_prefix": f"{tmp_rel}/masks",
            },
        },
    }
    try:
        res = run_prompt(prompt, timeout=timeout)
        outs = (res.get("history") or {}).get("outputs") or {}
        node3 = outs.get("3") or {}
        boxes_raw = node3.get("boxes") or ["[]"]
        scores_raw = node3.get("scores") or ["[]"]
        boxes = json.loads(boxes_raw[0] if isinstance(boxes_raw, list) else boxes_raw)
        scores = json.loads(scores_raw[0] if isinstance(scores_raw, list) else scores_raw)
        masks = sorted(tmp_dir.glob("masks_*.png"))
        if not masks:
            for node_out in outs.values():
                for img in node_out.get("images") or []:
                    sub = img.get("subfolder") or ""
                    p = (
                        Path(comfy_output) / sub / img["filename"]
                        if sub
                        else Path(comfy_output) / img["filename"]
                    )
                    if p.is_file() and "mask" in p.name.lower():
                        masks.append(p)
            masks = sorted(masks)
        boxes = [list(map(float, b[:4])) for b in boxes if isinstance(b, (list, tuple)) and len(b) >= 4]
        scores = [float(s) for s in scores]
        # align lengths
        n = min(len(boxes), len(masks)) if boxes and masks else max(len(boxes), len(masks))
        if masks and not boxes:
            # derive boxes from masks
            derived = []
            for mp in masks:
                m = np.asarray(Image.open(mp).convert("L"))
                ys, xs = np.where(m > 127)
                if len(xs) == 0:
                    derived.append([0.0, 0.0, 0.0, 0.0])
                else:
                    derived.append(
                        [float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1]
                    )
            boxes = derived
            scores = scores[: len(boxes)] + [1.0] * max(0, len(boxes) - len(scores))
        elif boxes and not masks:
            masks = []
        else:
            boxes, scores, masks = boxes[:n], scores[:n], masks[:n]
            if len(scores) < len(boxes):
                scores = scores + [1.0] * (len(boxes) - len(scores))
        return boxes, scores, masks, float(res.get("total_s") or 0.0), tmp_dir
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def run_count_tiled_multiprompt(
    image_path: Path,
    *,
    prompts: list[str],
    confidence: float,
    out_path: Path,
    comfy_input: Path,
    comfy_output: Path,
    run_prompt,
    label: str | None = None,
    min_score: float = 0.0,
    max_side: int = 1280,
    checkpoint: str = "sam3.safetensors",
    tile_grid: str = "2x2",
    tile_overlap: float = 0.25,
    nms_iou: float | None = None,
    nms_mode: str = "hybrid",
    timeout: int = 240,
    shape_filter: bool = True,
    max_aspect: float = 3.0,
    min_extent: float = 0.25,
    min_area: int = 0,
    max_area: int = 0,
    auto_grid: bool = False,
) -> dict:
    """Tiling + multi-prompt SAM3 count → one masks+number PNG.

    Generic: any prompts. Tiles are merged with NMS in full-image coordinates.
    """
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    prompts = [p.strip() for p in prompts if p and p.strip()]
    if not prompts:
        raise ValueError("prompts must be non-empty")

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    comfy_input.mkdir(parents=True, exist_ok=True)

    label = (label or prompts[0] or "objects").strip()
    try:
        gx_s, gy_s = tile_grid.lower().split("x", 1)
        grid_x, grid_y = max(1, int(gx_s)), max(1, int(gy_s))
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"invalid --tile-grid {tile_grid!r}, expected e.g. 2x2") from exc

    canvas = _scale_to_max_side(Image.open(image_path), max_side)
    cw, ch = canvas.size
    grid_reason = "manual"
    median_px = 0.0
    total_probe_s = 0.0

    if auto_grid:
        probe_name = f"_probe_{uuid.uuid4().hex[:8]}.png"
        probe_path = comfy_input / probe_name
        canvas.save(probe_path)
        try:
            boxes, scores, _mp, secs, tmp_dir = _sam3_detect_raw(
                probe_name,
                text_prompt=prompts[0],
                confidence=confidence,
                comfy_output=comfy_output,
                run_prompt=run_prompt,
                checkpoint=checkpoint,
                max_side=max(cw, ch, 64),
                timeout=timeout,
            )
            total_probe_s = secs
            shutil.rmtree(tmp_dir, ignore_errors=True)
            filt = [
                list(map(float, b[:4]))
                for i, b in enumerate(boxes)
                if isinstance(b, (list, tuple))
                and len(b) >= 4
                and (scores[i] if i < len(scores) else 1.0) >= float(min_score)
            ]
            median_px = median_short_side_px(filt)
            grid_x, grid_y, tiles, grid_reason = choose_roi_tiling(
                median_px,
                len(filt),
                filt,
                cw,
                ch,
                overlap=float(tile_overlap),
            )
            print(
                f"  auto-grid ROI: median_end_px={median_px:.1f} → {grid_x}x{grid_y} "
                f"tiles={len(tiles)} ({grid_reason})",
                flush=True,
            )
        finally:
            try:
                probe_path.unlink()
            except OSError:
                pass
    else:
        total_probe_s = 0.0
        grid_x, grid_y, clamp_note = clamp_grid(
            grid_x, grid_y, cw, ch, overlap=float(tile_overlap)
        )
        if clamp_note != "ok":
            grid_reason = f"{grid_reason}; {clamp_note}"
            print(f"  grid clamp: {grid_x}x{grid_y} ({clamp_note})", flush=True)
        tiles = _make_tiles(cw, ch, grid_x, grid_y, tile_overlap)

    nms_thr = default_nms_iou(grid_x, grid_y, nms_iou)

    # Detections in full-canvas coords; mask arrays stored in memory
    all_boxes: list[list[float]] = []
    all_scores: list[float] = []
    all_masks: list[np.ndarray] = []  # HxW uint8 on full canvas
    total_s = float(total_probe_s)
    n_calls = 1 if auto_grid else 0
    n_shape_rejected = 0

    for ti, (x0, y0, x1, y1) in enumerate(tiles):
        tile_im = canvas.crop((x0, y0, x1, y1))
        tile_name = f"_tile_{uuid.uuid4().hex[:8]}_{ti}.png"
        tile_path = comfy_input / tile_name
        tile_im.save(tile_path)
        tw, th = tile_im.size
        tile_max = max(tw, th)

        for phrase in prompts:
            n_calls += 1
            print(
                f"  tile[{ti+1}/{len(tiles)}] {phrase!r} …",
                flush=True,
            )
            boxes, scores, mask_paths, secs, tmp_dir = _sam3_detect_raw(
                tile_name,
                text_prompt=phrase,
                confidence=confidence,
                comfy_output=comfy_output,
                run_prompt=run_prompt,
                checkpoint=checkpoint,
                max_side=max(tile_max, 64),
                timeout=timeout,
            )
            total_s += secs
            try:
                for i, box in enumerate(boxes):
                    sc = scores[i] if i < len(scores) else 1.0
                    if sc < float(min_score):
                        continue
                    fx = fy = 1.0
                    mask_full = np.zeros((ch, cw), dtype=np.uint8)
                    if i < len(mask_paths):
                        m_img = Image.open(mask_paths[i]).convert("L")
                        if m_img.size != (tw, th):
                            fx = tw / m_img.width
                            fy = th / m_img.height
                            m_img = m_img.resize((tw, th), Image.NEAREST)
                        mask_full[y0:y1, x0:x1] = np.asarray(m_img)
                    sel = mask_full > 127
                    if shape_filter and sel.any():
                        if not _shape_ok(
                            sel,
                            max_aspect=max_aspect,
                            min_extent=min_extent,
                            min_area=min_area,
                            max_area=max_area,
                        ):
                            n_shape_rejected += 1
                            continue
                    all_boxes.append(
                        [
                            box[0] * fx + x0,
                            box[1] * fy + y0,
                            box[2] * fx + x0,
                            box[3] * fy + y0,
                        ]
                    )
                    all_scores.append(float(sc))
                    all_masks.append(mask_full)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        try:
            tile_path.unlink()
        except OSError:
            pass

    n_raw = len(all_boxes)
    keep = _nms_keep_shared(
        all_boxes,
        all_scores,
        float(nms_thr),
        masks=all_masks,
        mode=str(nms_mode),
    )
    n_nms_merged = n_raw - len(keep)
    n = len(keep)

    out = np.asarray(canvas).astype(np.float32)
    for ki, idx in enumerate(keep):
        sel = all_masks[idx] > 127
        if not sel.any():
            bx0, by0, bx1, by1 = [int(v) for v in all_boxes[idx]]
            bx0, by0 = max(0, bx0), max(0, by0)
            bx1, by1 = min(cw, bx1), min(ch, by1)
            if bx1 > bx0 and by1 > by0:
                sel = np.zeros((ch, cw), dtype=bool)
                sel[by0:by1, bx0:bx1] = True
            else:
                continue
        c = _OVERLAY_COLORS[ki % len(_OVERLAY_COLORS)]
        for ch_i in range(3):
            out[..., ch_i][sel] = out[..., ch_i][sel] * 0.45 + c[ch_i] * 0.55

    summary = f"{label}: {n}"
    pil = _draw_count_label(Image.fromarray(out.astype(np.uint8)), summary)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil.save(out_path)

    # leftover sweep
    sr = Path(comfy_output) / "synth_runs"
    if sr.is_dir():
        for d in sr.glob("_tile_tmp_*"):
            shutil.rmtree(d, ignore_errors=True)

    return {
        "n_masks": n,
        "summary": summary,
        "overlay": str(out_path),
        "prompt": prompts[0],
        "prompts": prompts,
        "label": label,
        "confidence": confidence,
        "max_side": max_side,
        "checkpoint": checkpoint,
        "tile_grid": f"{grid_x}x{grid_y}",
        "tile_overlap": tile_overlap,
        "n_tiles": len(tiles),
        "n_calls": n_calls,
        "n_raw_dets": n_raw,
        "n_shape_rejected": n_shape_rejected,
        "n_nms_merged": n_nms_merged,
        "shape_filter": shape_filter,
        "max_aspect": max_aspect,
        "min_extent": min_extent,
        "min_area": min_area,
        "max_area": max_area,
        "nms_iou": nms_thr,
        "nms_mode": nms_mode,
        "auto_grid": auto_grid,
        "grid_reason": grid_reason,
        "median_end_px": round(median_px, 2),
        "total_s": round(total_s, 2),
    }
