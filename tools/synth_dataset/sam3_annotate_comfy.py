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
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
_SYNTH_NODE = REPO / "custom_nodes" / "ComfyUI-SynthYOLO"
if _SYNTH_NODE.is_dir() and str(_SYNTH_NODE) not in sys.path:
    sys.path.insert(0, str(_SYNTH_NODE))

from lib.comfy_load import resolve_load_image_name  # noqa: E402
from lib.complete_labels import (  # noqa: E402
    _containment_xyxy,
    _cxcywh_to_xyxy,
    _parse_detect_line,
    complete_absence_labels,
)
from lib.host_crop import (  # noqa: E402
    host_boxes_largest_first,
    map_yolo_crop_to_full,
    pad_clamp_xyxy,
    yolo_to_xyxy_px,
)
from lib.synonyms import (  # noqa: E402
    BridgePack,
    ontology_aliases,
    sam3_classes_for,
)

# Runtime source of truth: Comfy shared userdata (not the git working tree).
COMFY_WORKFLOWS = Path("/srv/vythios/shared/comfy/user/default/workflows")
DEFAULT_SAM3_WORKFLOW = COMFY_WORKFLOWS / "sam3_label.json"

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


def ontology_class_list(
    source_coco: dict, pack: BridgePack | None = None
) -> list[str]:
    ignore = (pack.root_ignore if pack else set()) | set()
    names = []
    for c in sorted(source_coco["categories"], key=lambda x: x["id"]):
        n = c["name"]
        if n in ignore:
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
    max_detections: int = -1,
    label_rel_prefix: str | None = None,
    allow_identity: bool = True,
    complete_absence: bool = False,
    bridge_pack: BridgePack | None = None,
) -> tuple[Path, dict[str, dict]]:
    """Queue SAM3Grounding per image × class phrase; write YOLO under yolo_root.

    Returns ``(yolo_root, per_image_stats)`` where stats come from
    ``complete_absence_labels`` (n_dropped / n_invented / flagged).
    """
    pack = bridge_pack or BridgePack()
    aliases = ontology_aliases(source_coco)
    ontology = ontology_class_list(source_coco, pack)
    phrases, bridged, phrase_to_ont = sam3_classes_for(
        ontology,
        pack,
        allow_identity=allow_identity,
        aliases=aliases,
    )
    if not phrases:
        raise SystemExit(
            "no SAM3 classes in source ontology "
            "(check --bridges / skip_sam3 / root_ignore, or use identity names)"
        )

    name_to_id = {n: i for i, n in enumerate(ontology)}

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
    sam3_load_id = nodes.get("LoadSAM3Model")
    if sam3_load_id is not None:
        # Node widgets are checkpoint, precision, compile (older graphs
        # stored precision/compile only and map to the wrong slots).
        prompt[sam3_load_id]["inputs"]["checkpoint"] = "sam3.safetensors"
        prompt[sam3_load_id]["inputs"]["precision"] = "auto"
        prompt[sam3_load_id]["inputs"]["compile"] = False

    # Relative path under Comfy output/ that SaveYOLOLabels writes into.
    # CLI later copies into yolo_root if needed; prefer writing directly under
    # the run's yolo labels via filename_prefix when label_rel_prefix is set.
    if label_rel_prefix is None:
        # default: write beside run under output, then copy — caller should pass prefix
        label_rel_prefix = "synth_runs/_tmp_yolo/labels/train"

    comfy_input = Path(comfy_input)
    comfy_output = Path(comfy_output)
    per_image_stats: dict[str, dict] = {}

    for img_path in image_paths:
        img_path = Path(img_path)
        stem = img_path.stem
        dest_img = images_dir / img_path.name
        if dest_img.resolve() != img_path.resolve():
            shutil.copy2(img_path, dest_img)

        # Prefer output/synth_runs/... [output]; else input/seeds/ — never flat input/
        in_name = resolve_load_image_name(
            dest_img, comfy_input=comfy_input, comfy_output=comfy_output
        )

        label_prefix = f"{label_rel_prefix.rstrip('/')}/{stem}"
        label_host = comfy_output / f"{label_prefix}.txt"
        if label_host.is_file():
            label_host.unlink()

        print(f"SAM3Grounding annotate: {img_path.name} ← {in_name}", flush=True)

        def _max_det_for(ont: str) -> int:
            det = int(max_detections)
            if (
                pack.absence.host_class
                and ont == pack.absence.host_class
                and pack.absence.host_max_detections is not None
            ):
                det = int(pack.absence.host_max_detections)
            return det

        def _queue_phrase(
            phrase: str,
            *,
            load_name: str,
            prefix: str,
            vis_stem: str,
        ) -> None:
            ont = phrase_to_ont.get(phrase)
            if ont is None or ont not in name_to_id:
                return
            cid = name_to_id[ont]
            prompt[load_id]["inputs"]["image"] = load_name
            prompt[gnd_id]["inputs"]["text_prompt"] = phrase
            prompt[gnd_id]["inputs"]["confidence_threshold"] = float(confidence)
            prompt[gnd_id]["inputs"]["max_detections"] = _max_det_for(ont)
            prompt[save_id]["inputs"]["class_id"] = int(cid)
            prompt[save_id]["inputs"]["filename_prefix"] = prefix
            prompt[save_id]["inputs"]["append"] = True
            prompt[save_id]["inputs"]["min_score"] = 0.0
            if vis_id is not None:
                prompt[vis_id]["inputs"]["filename_prefix"] = (
                    f"{label_rel_prefix.rsplit('/labels', 1)[0]}/sam3_vis/{vis_stem}_{ont}"
                )
            res = run_prompt(prompt, timeout=600)
            print(
                f"  {ont!r} via {phrase!r} in {res['total_s']}s",
                flush=True,
            )

        host_name = pack.absence.host_class or ""
        att_onts = set(pack.absence.require_host_containment) | set(
            pack.absence.ensure_host_for
        )
        att_onts.discard(host_name)
        att_onts -= set(pack.skip_sam3)
        do_crop = bool(
            pack.absence.host_crop_attachments and host_name and host_name in name_to_id
        )
        host_phrases = [ph for ph in phrases if phrase_to_ont.get(ph) == host_name]
        att_phrases = [ph for ph in phrases if phrase_to_ont.get(ph) in att_onts]
        other_phrases = [
            ph for ph in phrases if ph not in host_phrases and ph not in att_phrases
        ]

        if do_crop:
            for ph in host_phrases + other_phrases:
                _queue_phrase(ph, load_name=in_name, prefix=label_prefix, vis_stem=stem)
            raw_lines: list[str] = []
            if label_host.is_file():
                raw_lines = [
                    ln.strip()
                    for ln in label_host.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
            host_id = name_to_id[host_name]
            hosts = [
                p[1:]
                for ln in raw_lines
                if (p := _parse_detect_line(ln)) is not None and p[0] == host_id
            ]
            max_hosts = int(pack.absence.host_max_detections or 8)
            hosts = host_boxes_largest_first(hosts, max_n=max_hosts)
            mapped: list[str] = list(raw_lines)
            if hosts and att_phrases:
                crop_root = yolo_root / "_host_crops"
                crop_root.mkdir(parents=True, exist_ok=True)
                with Image.open(dest_img) as im:
                    full_w, full_h = im.size
                    rgb = im.convert("RGB")
                    for hi, hb in enumerate(hosts):
                        x0, y0, x1, y1 = pad_clamp_xyxy(
                            *yolo_to_xyxy_px(*hb, full_w, full_h),
                            full_w,
                            full_h,
                        )
                        crop_path = crop_root / f"{stem}__h{hi}.png"
                        rgb.crop((x0, y0, x1, y1)).save(crop_path)
                        crop_in = resolve_load_image_name(
                            crop_path,
                            comfy_input=comfy_input,
                            comfy_output=comfy_output,
                        )
                        crop_prefix = f"{label_rel_prefix.rstrip('/')}/{stem}__h{hi}"
                        crop_txt = comfy_output / f"{crop_prefix}.txt"
                        if crop_txt.is_file():
                            crop_txt.unlink()
                        print(
                            f"  host-crop {hi+1}/{len(hosts)} "
                            f"{x1-x0}x{y1-y0}px ← {crop_path.name}",
                            flush=True,
                        )
                        for ph in att_phrases:
                            _queue_phrase(
                                ph,
                                load_name=crop_in,
                                prefix=crop_prefix,
                                vis_stem=f"{stem}__h{hi}",
                            )
                        if crop_txt.is_file():
                            for ln in crop_txt.read_text(encoding="utf-8").splitlines():
                                p = _parse_detect_line(ln.strip())
                                if p is None:
                                    continue
                                ncx, ncy, nw, nh = map_yolo_crop_to_full(
                                    p[1], p[2], p[3], p[4],
                                    (x0, y0, x1, y1),
                                    full_w,
                                    full_h,
                                )
                                hxy = _cxcywh_to_xyxy(*hb)
                                axy = _cxcywh_to_xyxy(ncx, ncy, nw, nh)
                                if _containment_xyxy(axy, hxy) < 0.4:
                                    continue
                                mapped.append(
                                    f"{p[0]} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}"
                                )
                shutil.rmtree(crop_root, ignore_errors=True)
            elif att_phrases:
                print("  host-crop: no hosts; attachments on full frame", flush=True)
                for ph in att_phrases:
                    _queue_phrase(ph, load_name=in_name, prefix=label_prefix, vis_stem=stem)
                mapped = []
                if label_host.is_file():
                    mapped = [
                        ln.strip()
                        for ln in label_host.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
            if mapped:
                label_host.parent.mkdir(parents=True, exist_ok=True)
                label_host.write_text("\n".join(mapped) + "\n", encoding="utf-8")
        else:
            for ph in phrases:
                _queue_phrase(ph, load_name=in_name, prefix=label_prefix, vis_stem=stem)

        # Post-process: complete absence labels into yolo_root labels
        yolo_label = labels_dir / f"{stem}.txt"
        lines: list[str] = []
        if label_host.is_file():
            lines = [ln.strip() for ln in label_host.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if complete_absence:
            lines, abs_stats = complete_absence_labels(lines, ontology, pack)
        else:
            abs_stats = {"n_dropped": 0, "n_invented": 0, "n_hosts_pruned": 0, "flagged": False}
        per_image_stats[stem] = abs_stats
        yolo_label.write_text(
            ("\n".join(lines) + ("\n" if lines else "")),
            encoding="utf-8",
        )
        print(
            f"  wrote {len(lines)} boxes → {yolo_label} "
            f"(dropped={abs_stats['n_dropped']} invented={abs_stats['n_invented']} "
            f"pruned={abs_stats.get('n_hosts_pruned', 0)} "
            f"flagged={abs_stats['flagged']})",
            flush=True,
        )

    meta = {
        "ontology": ontology,
        "sam3_phrases": phrases,
        "bridged": bridged,
        "phrase_to_ontology": phrase_to_ont,
        "confidence": confidence,
        "max_detections": int(max_detections),
        "n_images": len(image_paths),
        "labeler": "comfyui_sam3_dgx_spark",
        "workflow": str(workflow),
        "allow_identity": allow_identity,
        "complete_absence": complete_absence,
        "bridge_sources": list(pack.sources),
        "skip_sam3": sorted(pack.skip_sam3),
        "host_crop_attachments": bool(pack.absence.host_crop_attachments),
        "per_image_stats": per_image_stats,
    }
    (yolo_root / "annotate_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return yolo_root, per_image_stats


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
            "inputs": {
                "checkpoint": "sam3.safetensors",
                "precision": "auto",
                "compile": False,
            },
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
    in_name = resolve_load_image_name(
        image_path, comfy_input=comfy_input, comfy_output=comfy_output
    )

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
