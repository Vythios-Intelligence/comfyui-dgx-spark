#!/usr/bin/env python3
"""Label images via ComfyUI-SAM3-DGX-Spark (SAM3Grounding + SaveYOLOLabels)."""

from __future__ import annotations

import json
import shutil
import sys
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
from lib.complete_labels import _containment_xyxy, _cxcywh_to_xyxy  # noqa: E402
from lib.label_filters import (  # noqa: E402
    Detection,
    append_raw_record,
    commit_frame,
    filter_detections,
    is_saturated,
    query_cap,
    solidity_summary,
    write_mask_overlay,
)
from lib.label_policy import (  # noqa: E402
    ResolvedLabeling,
    negative_boxes_in_image,
    resolve_labeling,
)
from lib.synonyms import (  # noqa: E402
    BridgePack,
    ontology_aliases,
    sam3_phrases_for_class,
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


def _preview_payload(history: dict, node_id: str):
    node = (history.get("outputs") or {}).get(str(node_id)) or {}
    texts = node.get("text") or []
    if not texts:
        return None
    payload = texts[0]
    if isinstance(payload, list):
        payload = payload[0] if payload else None
    if isinstance(payload, str):
        if not payload.strip():
            return None
        return json.loads(payload)
    return payload


def _grounding_boxes_scores(history: dict) -> tuple[list, list]:
    """SAM3Grounding boxes (slot 2) and scores (slot 3) via PreviewAny."""
    boxes = _preview_payload(history, "9001") or []
    scores = _preview_payload(history, "9002") or []
    if not isinstance(boxes, list):
        boxes = []
    if not isinstance(scores, list):
        scores = []
    return boxes, [float(item) for item in scores]


def phrases_for_resolved(
    ontology: list[str],
    pack: BridgePack,
    aliases: dict,
    allow_identity: bool,
    resolved: ResolvedLabeling,
) -> tuple[list[str], list[str], dict[str, str]]:
    """Ontology phrases, with a class ``prompts`` list replacing aliases."""
    phrases: list[str] = []
    bridged: list[str] = []
    phrase_to_ont: dict[str, str] = {}
    for name in ontology:
        rule = resolved.classes.get(name)
        if rule is not None and rule.prompts is not None:
            chosen = list(rule.prompts)
        else:
            chosen = sam3_phrases_for_class(
                name,
                pack,
                allow_identity=allow_identity,
                aliases=aliases,
            )
        if not chosen:
            continue
        bridged.append(name)
        for phrase in chosen:
            if phrase in phrase_to_ont:
                continue
            phrases.append(phrase)
            phrase_to_ont[phrase] = name
    return phrases, bridged, phrase_to_ont


def _ensure_resolved(
    resolved: ResolvedLabeling | None,
    ontology: list[str],
    *,
    detector: str,
    use_sahi: bool,
    confidence: float,
    max_detections: int,
    slice_size: int,
    overlap: float,
    match_threshold: float,
    include_full: bool,
) -> ResolvedLabeling:
    if resolved is not None:
        return resolved
    return resolve_labeling(
        None,
        class_names=ontology,
        detector=detector,
        use_sahi=use_sahi,
        confidence=confidence,
        max_detections=max_detections,
        slice_size=slice_size,
        overlap=overlap,
        match_threshold=match_threshold,
        include_full=include_full,
    )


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
    resolved: ResolvedLabeling | None = None,
    capture: list | None = None,
    match_threshold: float = 0.5,
    include_full: bool = False,
    use_sahi: bool = False,
    skip_host_crop: bool = False,
    windows: dict[str, tuple[int, int, int, int]] | None = None,
    save_masks: bool = False,
    mask_prefix: str = "",
) -> tuple[Path, dict[str, dict]]:
    """Queue SAM3Grounding per image × class phrase; write YOLO under yolo_root.

    Returns ``(yolo_root, per_image_stats)`` where stats come from
    ``complete_absence_labels`` (n_dropped / n_invented / flagged).
    """
    pack = bridge_pack or BridgePack()
    aliases = ontology_aliases(source_coco)
    ontology = ontology_class_list(source_coco, pack)
    resolved = _ensure_resolved(
        resolved,
        ontology,
        detector="sam3",
        use_sahi=use_sahi,
        confidence=confidence,
        max_detections=max_detections,
        slice_size=512,
        overlap=0.2,
        match_threshold=match_threshold,
        include_full=include_full,
    )
    phrases, bridged, phrase_to_ont = phrases_for_resolved(
        ontology,
        pack,
        aliases,
        allow_identity,
        resolved,
    )
    if not phrases:
        raise SystemExit(
            "no SAM3 classes in source ontology "
            "(check --bridges / skip_sam3 / root_ignore, or use identity names)"
        )
    if save_masks:
        if not mask_prefix:
            raise ValueError("save_masks needs a filename prefix")
        missing_mask_nodes = [
            name for name in ("MaskToImage", "SaveImage") if name not in object_info
        ]
        if missing_mask_nodes:
            raise SystemExit(
                f"SAM3 masks need ComfyUI nodes: {', '.join(missing_mask_nodes)}"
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
        with Image.open(dest_img) as im:
            full_w, full_h = im.size
        frame_dets: list[Detection] = []
        saturated: list[dict] = []
        mask_fallback = 0
        next_id = 0
        mask_seq = 0

        def _take_id() -> int:
            nonlocal next_id
            next_id += 1
            return next_id

        def _queue_phrase(
            phrase: str,
            *,
            load_name: str,
            prefix: str,
            vis_stem: str,
            image_w: int,
            image_h: int,
            source: str,
            tile_xyxy: tuple[int, int, int, int] | None,
            host_id: int | None,
            file_name: str,
            window: tuple[int, int, int, int] | None,
        ) -> list[Detection]:
            nonlocal mask_seq, mask_fallback
            ont = phrase_to_ont.get(phrase)
            if ont is None or ont not in name_to_id:
                return []
            rule = resolved.rule(ont)
            cid = name_to_id[ont]
            prompt[load_id]["inputs"]["image"] = load_name
            prompt[gnd_id]["inputs"]["text_prompt"] = phrase
            prompt[gnd_id]["inputs"]["confidence_threshold"] = float(
                rule.detect_confidence
            )
            prompt[gnd_id]["inputs"]["max_detections"] = int(rule.max_detections)
            prompt[save_id]["inputs"]["class_id"] = int(cid)
            prompt[save_id]["inputs"]["filename_prefix"] = prefix
            prompt[save_id]["inputs"]["append"] = True
            prompt[save_id]["inputs"]["min_score"] = 0.0
            prompt["9001"] = {
                "class_type": "PreviewAny",
                "inputs": {"source": [gnd_id, 2]},
            }
            prompt["9002"] = {
                "class_type": "PreviewAny",
                "inputs": {"source": [gnd_id, 3]},
            }
            if save_masks:
                mask_seq += 1
                prompt["9003"] = {
                    "class_type": "MaskToImage",
                    "inputs": {"mask": [gnd_id, 0]},
                }
                prompt["9004"] = {
                    "class_type": "SaveImage",
                    "inputs": {
                        "images": ["9003", 0],
                        "filename_prefix": f"{mask_prefix}/{vis_stem}_{mask_seq}",
                    },
                }
            else:
                prompt.pop("9003", None)
                prompt.pop("9004", None)
            for extra in ("9101", "9102", "9103", "9104"):
                prompt.pop(extra, None)
            prompt[gnd_id]["inputs"].pop("negative_boxes", None)
            neg = negative_boxes_in_image(
                resolved.negative_boxes,
                filename=file_name,
                class_name=ont,
                window=None if window is None else tuple(float(v) for v in window),
            )
            if neg:
                if "SAM3BBoxCollector" not in object_info:
                    raise SystemExit(
                        "label policy sets negative_boxes but ComfyUI has no SAM3BBoxCollector"
                    )
                prompt["9104"] = {
                    "class_type": "SAM3BBoxCollector",
                    "inputs": {
                        "image": [load_id, 0],
                        "bboxes": "[]",
                        "neg_bboxes": json.dumps(neg),
                    },
                }
                prompt[gnd_id]["inputs"]["negative_boxes"] = ["9104", 1]
            if vis_id is not None:
                prompt[vis_id]["inputs"]["filename_prefix"] = (
                    f"{label_rel_prefix.rsplit('/labels', 1)[0]}/sam3_vis/{vis_stem}_{ont}"
                )
            res = run_prompt(prompt, timeout=600)
            boxes, scores = _grounding_boxes_scores(res.get("history") or {})
            if len(scores) < len(boxes):
                scores = scores + [1.0] * (len(boxes) - len(scores))
            mask_images: list[Image.Image] | None = None
            if save_masks:
                paths = saved_mask_paths(res.get("history") or {}, "9004", comfy_output)
                aligned = sam3_masks_for_boxes(paths, len(boxes))
                if aligned is None:
                    mask_fallback += 1
                else:
                    mask_images = []
                    for path in aligned:
                        with Image.open(path) as im:
                            mask_images.append(im.convert("L").copy())
            if is_saturated(len(boxes), rule.max_detections):
                saturated.append(
                    {
                        "class": ont,
                        "phrase": phrase,
                        "source": source,
                        "tile_xyxy": None if tile_xyxy is None else list(tile_xyxy),
                        "count": len(boxes),
                        "cap": query_cap(rule.max_detections),
                    }
                )
            found: list[Detection] = []
            for index, (box, score) in enumerate(zip(boxes, scores)):
                if not isinstance(box, (list, tuple)) or len(box) < 4:
                    continue
                found.append(
                    Detection(
                        class_name=ont,
                        class_id=cid,
                        phrase=phrase,
                        source=source,
                        tile_xyxy=tile_xyxy,
                        box_xyxy=tuple(float(v) for v in box[:4]),
                        score=float(score),
                        det_id=_take_id(),
                        host_id=host_id,
                        phrase_index=phrases.index(phrase) if phrase in phrases else 0,
                        width=int(image_w),
                        height=int(image_h),
                        mask=None if mask_images is None else mask_images[index],
                    )
                )
            print(
                f"  {ont!r} via {phrase!r} in {res['total_s']}s "
                f"boxes={len(found)}",
                flush=True,
            )
            return found

        host_name = pack.absence.host_class or ""
        att_onts = set(pack.absence.require_host_containment) | set(
            pack.absence.ensure_host_for
        )
        att_onts.discard(host_name)
        att_onts -= set(pack.skip_sam3)
        do_crop = bool(
            pack.absence.host_crop_attachments
            and host_name
            and host_name in name_to_id
            and not skip_host_crop
        )
        host_phrases = [ph for ph in phrases if phrase_to_ont.get(ph) == host_name]
        att_phrases = [ph for ph in phrases if phrase_to_ont.get(ph) in att_onts]
        other_phrases = [
            ph for ph in phrases if ph not in host_phrases and ph not in att_phrases
        ]

        def _on_frame(phrase: str) -> None:
            frame_dets.extend(
                _queue_phrase(
                    phrase,
                    load_name=in_name,
                    prefix=label_prefix,
                    vis_stem=stem,
                    image_w=full_w,
                    image_h=full_h,
                    source="full",
                    tile_xyxy=None,
                    host_id=None,
                    file_name=img_path.name,
                    window=None if not windows else windows.get(stem),
                )
            )

        if do_crop:
            crop_thr = pack.absence.crop_contain_thr
            if crop_thr is None:
                raise SystemExit(
                    "host_crop_attachments requires crop_contain_thr on the bridge"
                )
            for ph in host_phrases + other_phrases:
                _on_frame(ph)
            hosts = [
                det
                for det in frame_dets
                if det.class_name == host_name and det.source == "full"
            ]
            if hosts and att_phrases:
                from lib.host_crop import (  # noqa: WPS433
                    map_yolo_crop_to_full,
                    pad_clamp_xyxy,
                    yolo_to_xyxy_px,
                )

                crop_root = yolo_root / "_host_crops"
                crop_root.mkdir(parents=True, exist_ok=True)
                with Image.open(dest_img) as im:
                    rgb = im.convert("RGB")
                    for host in hosts:
                        hb = (
                            (host.box_xyxy[0] + host.box_xyxy[2]) / 2.0 / full_w,
                            (host.box_xyxy[1] + host.box_xyxy[3]) / 2.0 / full_h,
                            (host.box_xyxy[2] - host.box_xyxy[0]) / full_w,
                            (host.box_xyxy[3] - host.box_xyxy[1]) / full_h,
                        )
                        x0, y0, x1, y1 = pad_clamp_xyxy(
                            *yolo_to_xyxy_px(*hb, full_w, full_h),
                            full_w,
                            full_h,
                        )
                        crop_path = crop_root / f"{stem}__h{host.det_id}.png"
                        rgb.crop((x0, y0, x1, y1)).save(crop_path)
                        crop_in = resolve_load_image_name(
                            crop_path,
                            comfy_input=comfy_input,
                            comfy_output=comfy_output,
                        )
                        crop_prefix = (
                            f"{label_rel_prefix.rstrip('/')}/{stem}__h{host.det_id}"
                        )
                        crop_txt = comfy_output / f"{crop_prefix}.txt"
                        if crop_txt.is_file():
                            crop_txt.unlink()
                        cw, ch = max(1, x1 - x0), max(1, y1 - y0)
                        print(
                            f"  host-crop {host.det_id} {cw}x{ch}px ← {crop_path.name}",
                            flush=True,
                        )
                        for ph in att_phrases:
                            for det in _queue_phrase(
                                ph,
                                load_name=crop_in,
                                prefix=crop_prefix,
                                vis_stem=f"{stem}__h{host.det_id}",
                                image_w=cw,
                                image_h=ch,
                                source="crop",
                                tile_xyxy=(x0, y0, x1, y1),
                                host_id=host.det_id,
                                file_name=img_path.name,
                                window=(x0, y0, x1, y1),
                            ):
                                ncx, ncy, nw, nh = map_yolo_crop_to_full(
                                    ((det.box_xyxy[0] + det.box_xyxy[2]) / 2.0) / cw,
                                    ((det.box_xyxy[1] + det.box_xyxy[3]) / 2.0) / ch,
                                    (det.box_xyxy[2] - det.box_xyxy[0]) / cw,
                                    (det.box_xyxy[3] - det.box_xyxy[1]) / ch,
                                    (x0, y0, x1, y1),
                                    full_w,
                                    full_h,
                                )
                                axy = _cxcywh_to_xyxy(ncx, ncy, nw, nh)
                                hxy = _cxcywh_to_xyxy(*hb)
                                if _containment_xyxy(axy, hxy) < float(crop_thr):
                                    continue
                                frame_dets.append(
                                    Detection(
                                        class_name=det.class_name,
                                        class_id=det.class_id,
                                        phrase=det.phrase,
                                        source="crop",
                                        tile_xyxy=(x0, y0, x1, y1),
                                        box_xyxy=(
                                            axy[0] * full_w,
                                            axy[1] * full_h,
                                            axy[2] * full_w,
                                            axy[3] * full_h,
                                        ),
                                        score=det.score,
                                        det_id=det.det_id,
                                        host_id=host.det_id,
                                        phrase_index=det.phrase_index,
                                        width=full_w,
                                        height=full_h,
                                    )
                                )
                shutil.rmtree(crop_root, ignore_errors=True)
            elif att_phrases:
                print("  host-crop: no hosts; attachments on full frame", flush=True)
                for ph in att_phrases:
                    _on_frame(ph)
        else:
            for ph in phrases:
                _on_frame(ph)

        if capture is not None:
            capture.append(
                {
                    "stem": stem,
                    "width": full_w,
                    "height": full_h,
                    "detections": frame_dets,
                    "saturated": list(saturated),
                    "mask_fallback": mask_fallback,
                }
            )
            per_image_stats[stem] = {
                "n_dropped": 0,
                "n_invented": 0,
                "n_hosts_pruned": 0,
                "flagged": False,
                "n_raw": len(frame_dets),
                "saturated": list(saturated),
            }
            print(f"  captured {len(frame_dets)} raw boxes", flush=True)
            continue

        yolo_label = labels_dir / f"{stem}.txt"
        lines, abs_stats = commit_frame(
            frame_dets,
            stem=stem,
            width=full_w,
            height=full_h,
            class_names=ontology,
            resolved=resolved,
            pack=pack,
            complete_absence=complete_absence,
            style="save",
            raw_path=yolo_root / "raw_detections.jsonl",
            saturated=saturated,
        )
        abs_stats = dict(abs_stats)
        abs_stats["saturated"] = list(saturated)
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


SAM31_CHECKPOINT = "sam3.1_multiplex_fp16.safetensors"
_SAM31_NODES = (
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "LoadImage",
    "SAM3_Detect",
    "PreviewAny",
)


def _combo_choices(spec) -> list[str]:
    if not isinstance(spec, list) or not spec:
        return []
    first = spec[0]
    if isinstance(first, list):
        return [str(item) for item in first]
    if all(isinstance(item, str) for item in spec):
        return [str(item) for item in spec]
    return []


def assert_sam31_ready(object_info: dict) -> None:
    """Fail before GPU if SAM 3.1 nodes or the checkpoint are absent."""
    missing = [name for name in _SAM31_NODES if name not in (object_info or {})]
    if missing:
        raise SystemExit(
            f"ComfyUI missing node(s) {missing} for SAM 3.1 labeling"
        )
    node = object_info["CheckpointLoaderSimple"]
    spec = ((node.get("input") or {}).get("required") or {}).get("ckpt_name")
    choices = _combo_choices(spec)
    if SAM31_CHECKPOINT not in choices:
        raise SystemExit(
            f"ComfyUI checkpoints missing {SAM31_CHECKPOINT}"
        )


def saved_mask_paths(history: dict, save_id: str, comfy_output: Path) -> list[Path]:
    """PNG paths from a SaveImage node, in batch order."""
    node = (history.get("outputs") or {}).get(str(save_id)) or {}
    paths: list[Path] = []
    for img in node.get("images") or []:
        name = img.get("filename")
        if not name:
            continue
        sub = img.get("subfolder") or ""
        paths.append(Path(comfy_output) / sub / name if sub else Path(comfy_output) / name)
    return paths


def sam3_masks_for_boxes(paths: list[Path], box_count: int) -> list[Path] | None:
    """Align SAM3Grounding masks with its boxes.

    An empty detection still emits one black mask. A positive count has to
    match the saved images one to one. None means this window has no masks.
    """
    if box_count == 0:
        return []
    if len(paths) != box_count or any(not path.is_file() for path in paths):
        return None
    return list(paths)


def masks_for_boxes(paths: list[Path], box_count: int) -> list[Path] | None:
    """Drop the trailing sentinel image. None when the rest does not match the boxes."""
    if box_count == 0 and not paths:
        return []
    if not paths:
        return None
    body = paths[:-1]
    if len(body) != box_count:
        return None
    if any(not path.is_file() for path in body):
        return None
    return body


def build_sam31_frame_prompt(
    tiles: list[tuple[str, str]],
    phrases: list[tuple[int, str]],
    *,
    threshold: float,
    checkpoint: str = SAM31_CHECKPOINT,
    masks: bool = False,
    mask_prefix: str = "",
) -> tuple[dict, dict[str, tuple[str, int, str]], dict[str, str]]:
    """One API prompt: loader, one CLIP per class, SAM3_Detect + PreviewAny per tile.

    ``tiles`` is ``(load_image_name, tile_key)``. ``phrases`` is
    ``(class_id, prompt_text)`` with the text already ``{phrase}:{N}``.
    Returns the prompt, ``preview_node_id -> (tile_key, class_id, phrase)``,
    and ``preview_node_id -> SaveImage node id`` when ``masks`` is set.
    A third phrase element is the class threshold; a fourth is the bare text.

    With ``masks``, each detect keeps per-object masks. A black sentinel mask
    is appended so SaveImage still runs when a tile has no objects. The last
    saved image is that sentinel.
    """
    if masks and not mask_prefix:
        raise ValueError("masks need a filename prefix")
    if not tiles:
        raise ValueError("no tiles")
    if not phrases:
        raise ValueError("no phrases")
    prompt: dict = {}
    nid = 1

    def add(class_type: str, inputs: dict) -> str:
        nonlocal nid
        node_id = str(nid)
        prompt[node_id] = {"class_type": class_type, "inputs": inputs}
        nid += 1
        return node_id

    ckpt = add("CheckpointLoaderSimple", {"ckpt_name": checkpoint})
    clip_ids: list[tuple[str, int, float, str]] = []
    for item in phrases:
        class_id = int(item[0])
        text = str(item[1])
        class_threshold = float(threshold if len(item) < 3 else item[2])
        bare = str(item[3]) if len(item) > 3 else text.split(":", 1)[0]
        clip_ids.append(
            (
                add(
                    "CLIPTextEncode",
                    {"clip": [ckpt, 1], "text": text},
                ),
                class_id,
                class_threshold,
                bare,
            )
        )
    mapping: dict[str, tuple[str, int, str]] = {}
    mask_saves: dict[str, str] = {}
    loads: list[tuple[str, str]] = []
    solid = None
    if masks:
        solid = add("SolidMask", {"value": 0.0, "width": 8, "height": 8})
    for image_name, tile_key in tiles:
        load = add("LoadImage", {"image": image_name})
        loads.append((load, tile_key))
        for clip_id, class_id, class_threshold, bare in clip_ids:
            det = add(
                "SAM3_Detect",
                {
                    "model": [ckpt, 0],
                    "image": [load, 0],
                    "conditioning": [clip_id, 0],
                    "threshold": float(class_threshold),
                    "refine_iterations": 0,
                    "individual_masks": bool(masks),
                },
            )
            preview = add("PreviewAny", {"source": [det, 1]})
            mapping[preview] = (tile_key, class_id, bare)
            if masks and solid is not None:
                batched = add(
                    "BatchMasksNode",
                    {
                        "masks.mask0": [det, 0],
                        "masks.mask1": [solid, 0],
                    },
                )
                as_image = add("MaskToImage", {"mask": [batched, 0]})
                save = add(
                    "SaveImage",
                    {
                        "images": [as_image, 0],
                        "filename_prefix": f"{mask_prefix}/{tile_key}__c{class_id}",
                    },
                )
                mask_saves[preview] = save
    return prompt, mapping, mask_saves


def _history_boxes(history: dict, preview_id: str) -> list[dict]:
    from lib.sahi_slices import parse_preview_bboxes

    node = (history.get("outputs") or {}).get(preview_id) or {}
    texts = node.get("text") or []
    if not texts:
        return []
    payload = texts[0]
    if isinstance(payload, list):
        payload = payload[0] if payload else []
    return parse_preview_bboxes(payload)


def _write_sahi_tiles(
    image_paths: list[Path],
    tile_dir: Path,
    *,
    slice_size: int,
    overlap: float,
    include_full: bool,
) -> list[dict]:
    from lib.sahi_slices import load_frame_rgb, slice_windows

    records: list[dict] = []
    for img_path in image_paths:
        img_path = Path(img_path)
        stem = img_path.stem
        rgb, full_w, full_h = load_frame_rgb(img_path)
        try:
            windows = slice_windows(full_w, full_h, slice_size, overlap)
            whole = len(windows) == 1 and windows[0] == (0, 0, full_w, full_h)
            for index, xyxy in enumerate(windows):
                tile_path = tile_dir / f"{stem}__s{index:03d}.png"
                rgb.crop(xyxy).save(tile_path)
                records.append(
                    {
                        "parent": stem,
                        "tile_key": tile_path.stem,
                        "path": tile_path,
                        "xyxy": xyxy,
                        "full_w": full_w,
                        "full_h": full_h,
                    }
                )
            if include_full and not whole:
                full_path = tile_dir / f"{stem}__full.png"
                rgb.save(full_path)
                records.append(
                    {
                        "parent": stem,
                        "tile_key": full_path.stem,
                        "path": full_path,
                        "xyxy": (0, 0, full_w, full_h),
                        "full_w": full_w,
                        "full_h": full_h,
                    }
                )
        finally:
            rgb.close()
        print(
            f"SAHI {img_path.name}: {full_w}x{full_h} → "
            f"{sum(1 for rec in records if rec['parent'] == stem)} window(s)",
            flush=True,
        )
    return records


def _write_full_frames(image_paths: list[Path], tile_dir: Path) -> list[dict]:
    """One ``__full`` record per photo. No tiles."""
    from lib.sahi_slices import load_frame_rgb

    records: list[dict] = []
    for img_path in image_paths:
        img_path = Path(img_path)
        stem = img_path.stem
        rgb, full_w, full_h = load_frame_rgb(img_path)
        try:
            full_path = tile_dir / f"{stem}__full.png"
            rgb.save(full_path)
            records.append(
                {
                    "parent": stem,
                    "tile_key": full_path.stem,
                    "path": full_path,
                    "xyxy": (0, 0, full_w, full_h),
                    "full_w": full_w,
                    "full_h": full_h,
                }
            )
        finally:
            rgb.close()
        print(f"full frame {img_path.name}: {full_w}x{full_h}", flush=True)
    return records



def annotate_images_sahi(
    image_paths: list[Path],
    *,
    source_coco: dict,
    yolo_root: Path,
    run_prompt,
    comfy_input: Path,
    comfy_output: Path,
    object_info: dict,
    ui_to_api=None,
    workflow: Path = DEFAULT_SAM3_WORKFLOW,
    confidence: float = 0.5,
    max_detections: int = -1,
    allow_identity: bool = True,
    complete_absence: bool = False,
    bridge_pack: BridgePack | None = None,
    detector: str = "sam31",
    slice_size: int = 512,
    overlap: float = 0.2,
    match_threshold: float = 0.5,
    include_full: bool = False,
    resolved: ResolvedLabeling | None = None,
    masks: bool = False,
    mask_dir: Path | None = None,
    sahi_mode: str = "always",
    full_frame: bool = False,
    mask_labels: bool = True,
    on_image=None,
) -> tuple[Path, dict[str, dict]]:
    """SAHI tiles, or one full frame, → SAM 3.1 or SAM3 → NMS → YOLO.

    Absence completion runs once on the merged frame, not on each tile.
    Tiles live under Comfy ``output/synth_runs/_sahi_tmp_*`` and are removed
    when the call returns. ``full_frame`` is one ``SAM3_Detect`` on the photo.
    """
    from lib.sahi_slices import sam31_prompt_text

    if detector not in ("sam31", "sam3"):
        raise SystemExit(f"unknown SAHI detector {detector!r}")
    if detector == "sam31":
        assert_sam31_ready(object_info)
    if masks and detector != "sam31":
        raise SystemExit("--masks needs --detector sam31")
    if full_frame and detector != "sam31":
        raise SystemExit("full-frame SAM 3.1 needs --detector sam31")
    if not full_frame and sahi_mode != "always":
        raise SystemExit(f"SAHI annotate mode must be always, got {sahi_mode!r}")
    if full_frame and sahi_mode not in ("off", "always"):
        raise SystemExit(f"SAHI annotate mode must be off or always, got {sahi_mode!r}")
    if masks:
        missing = [
            name
            for name in ("MaskToImage", "SaveImage", "BatchMasksNode", "SolidMask")
            if name not in object_info
        ]
        if missing:
            raise SystemExit(f"mask label needs ComfyUI nodes: {', '.join(missing)}")

    pack = bridge_pack or BridgePack()
    aliases = ontology_aliases(source_coco)
    ontology = ontology_class_list(source_coco, pack)
    resolved = _ensure_resolved(
        resolved,
        ontology,
        detector=detector,
        use_sahi=not full_frame,
        confidence=confidence,
        max_detections=max_detections,
        slice_size=slice_size,
        overlap=overlap,
        match_threshold=match_threshold,
        include_full=include_full,
    )
    slice_size = int(resolved.slice_size)
    overlap = float(resolved.overlap)
    phrases, _bridged, phrase_to_ont = phrases_for_resolved(
        ontology,
        pack,
        aliases,
        allow_identity,
        resolved,
    )
    if not phrases:
        raise SystemExit(
            "no SAM3 classes in source ontology "
            "(check --bridges / skip_sam3 / root_ignore, or use identity names)"
        )
    name_to_id = {name: index for index, name in enumerate(ontology)}
    phrase_rows: list[tuple] = []
    for phrase in phrases:
        ont = phrase_to_ont[phrase]
        rule = resolved.rule(ont)
        try:
            text = (
                sam31_prompt_text(phrase, rule.max_detections)
                if detector == "sam31"
                else phrase
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        phrase_rows.append(
            (
                name_to_id[ont],
                ont,
                phrase,
                text,
                rule.detect_confidence,
                query_cap(rule.max_detections),
            )
        )

    yolo_root = Path(yolo_root)
    images_dir = yolo_root / "images" / "train"
    labels_dir = yolo_root / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    (yolo_root / "classes.txt").write_text("\n".join(ontology) + "\n", encoding="utf-8")

    comfy_output = Path(comfy_output)
    comfy_input = Path(comfy_input)
    tmp_rel = f"synth_runs/_sahi_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir = comfy_output / tmp_rel
    tmp_dir.mkdir(parents=True, exist_ok=True)
    per_image_stats: dict[str, dict] = {}
    try:
        if full_frame:
            records = _write_full_frames(list(image_paths), tmp_dir)
        else:
            records = _write_sahi_tiles(
                list(image_paths),
                tmp_dir,
                slice_size=slice_size,
                overlap=overlap,
                include_full=bool(resolved.include_full),
            )
        by_parent: dict[str, list[dict]] = {}
        for rec in records:
            by_parent.setdefault(rec["parent"], []).append(rec)

        raw_by_parent: dict[str, list[Detection]] = {stem: [] for stem in by_parent}
        saturated_by_parent: dict[str, list[dict]] = {stem: [] for stem in by_parent}
        mask_fallback_tiles = {stem: 0 for stem in by_parent}
        src_by_stem = {Path(path).stem: Path(path) for path in image_paths}
        next_id = 0

        def _take_id() -> int:
            nonlocal next_id
            next_id += 1
            return next_id

        def _load_mask(path: Path) -> Image.Image:
            with Image.open(path) as im:
                return im.convert("L").copy()

        def _finish_stem(stem: str, group: list[dict]) -> None:
            full_w = group[0]["full_w"]
            full_h = group[0]["full_h"]
            src = src_by_stem.get(stem)
            if src is not None:
                dest_img = images_dir / src.name
                if dest_img.resolve() != src.resolve():
                    shutil.copy2(src, dest_img)
            lines, abs_stats = commit_frame(
                raw_by_parent[stem],
                stem=stem,
                width=full_w,
                height=full_h,
                class_names=ontology,
                resolved=resolved,
                pack=pack,
                complete_absence=complete_absence,
                style="sahi",
                raw_path=yolo_root / "raw_detections.jsonl",
                saturated=saturated_by_parent[stem],
            )
            abs_stats = dict(abs_stats)
            abs_stats["saturated"] = list(saturated_by_parent[stem])
            summary = solidity_summary(raw_by_parent[stem])
            if summary is not None:
                abs_stats["solidity"] = summary
            if masks and mask_dir is not None and src is not None:
                host = (pack.absence.host_class or "") if pack is not None else ""
                kept = filter_detections(
                    raw_by_parent[stem],
                    resolved,
                    host_class=host or None,
                )
                ordered = sorted(
                    kept,
                    key=lambda det: (det.class_id, det.box_xyxy[1], det.box_xyxy[0]),
                )
                rects = write_mask_overlay(
                    src,
                    ordered,
                    Path(mask_dir) / f"{stem}_masks.jpg",
                    labels=mask_labels,
                )
                abs_stats["mask_rectangles"] = rects
                abs_stats["mask_fallback_tiles"] = mask_fallback_tiles[stem]
            if detector == "sam3":
                abs_stats["mask_fallback_tiles"] = int(mask_fallback_tiles[stem])
            for det in raw_by_parent[stem]:
                det.mask = None
            per_image_stats[stem] = abs_stats
            label_path = labels_dir / f"{stem}.txt"
            label_path.write_text(
                ("\n".join(lines) + ("\n" if lines else "")),
                encoding="utf-8",
            )
            print(
                f"  {'frame' if full_frame else 'SAHI'} merged {len(lines)} boxes → {label_path.name}",
                flush=True,
            )

        if detector == "sam31":
            caps = {
                (class_id, phrase): cap
                for class_id, _ont, phrase, _text, _thr, cap in phrase_rows
            }
            for stem, slices in by_parent.items():
                tiles = []
                keyed = {}
                for rec in slices:
                    load_name = resolve_load_image_name(
                        rec["path"],
                        comfy_input=comfy_input,
                        comfy_output=comfy_output,
                    )
                    tiles.append((load_name, rec["tile_key"]))
                    keyed[rec["tile_key"]] = rec
                prompt, mapping, mask_saves = build_sam31_frame_prompt(
                    tiles,
                    [
                        (class_id, text, thr, phrase)
                        for class_id, _ont, phrase, text, thr, _cap in phrase_rows
                    ],
                    threshold=confidence,
                    masks=masks,
                    mask_prefix=f"{tmp_rel}/masks" if masks else "",
                )
                n_det = sum(
                    1 for node in prompt.values() if node["class_type"] == "SAM3_Detect"
                )
                print(
                    f"SAM3_Detect {stem}: {n_det} window×class call(s)",
                    flush=True,
                )
                result = run_prompt(prompt, timeout=max(600, 20 * n_det))
                history = result.get("history") or {}
                for preview_id, (tile_key, class_id, phrase) in mapping.items():
                    rec = keyed[tile_key]
                    boxes = _history_boxes(history, preview_id)
                    cap = caps.get((class_id, phrase), query_cap(-1))
                    if is_saturated(len(boxes), cap if cap != query_cap(-1) else -1):
                        saturated_by_parent[stem].append(
                            {
                                "class": ontology[class_id],
                                "phrase": phrase,
                                "source": (
                                    "full" if tile_key.endswith("__full") else "tile"
                                ),
                                "tile_xyxy": list(rec["xyxy"]),
                                "count": len(boxes),
                                "cap": cap,
                            }
                        )
                    x0, y0, _, _ = rec["xyxy"]
                    source = "full" if str(tile_key).endswith("__full") else "tile"
                    tile_masks: list[Image.Image] | None = None
                    if masks:
                        save_id = mask_saves.get(preview_id)
                        paths = (
                            saved_mask_paths(history, save_id, comfy_output)
                            if save_id is not None
                            else []
                        )
                        aligned = masks_for_boxes(paths, len(boxes))
                        if aligned is None:
                            mask_fallback_tiles[stem] += 1
                        else:
                            tile_masks = [_load_mask(path) for path in aligned]
                    for box_i, box in enumerate(boxes):
                        width = float(box["width"])
                        height = float(box["height"])
                        if width < 1.0 or height < 1.0:
                            continue
                        left = float(box["x"])
                        top = float(box["y"])
                        mask_img = None
                        if tile_masks is not None:
                            mask_img = tile_masks[box_i]
                        raw_by_parent[stem].append(
                            Detection(
                                class_name=ontology[class_id],
                                class_id=class_id,
                                phrase=phrase,
                                source=source,
                                tile_xyxy=tuple(int(v) for v in rec["xyxy"]),
                                box_xyxy=(
                                    x0 + left,
                                    y0 + top,
                                    x0 + left + width,
                                    y0 + top + height,
                                ),
                                score=float(box["score"]),
                                det_id=_take_id(),
                                phrase_index=0,
                                width=int(rec["full_w"]),
                                height=int(rec["full_h"]),
                                mask=mask_img,
                            )
                        )
                _finish_stem(stem, slices)
                if on_image is not None:
                    on_image(stem)
        else:
            raw_root = tmp_dir / "yolo"
            captured: list[dict] = []
            annotate_images_comfy(
                [rec["path"] for rec in records],
                source_coco=source_coco,
                yolo_root=raw_root,
                run_prompt=run_prompt,
                ui_to_api=ui_to_api,
                object_info=object_info,
                comfy_input=comfy_input,
                comfy_output=comfy_output,
                workflow=workflow,
                confidence=confidence,
                max_detections=max_detections,
                label_rel_prefix=f"{tmp_rel}/yolo/labels/train",
                allow_identity=allow_identity,
                complete_absence=False,
                bridge_pack=pack,
                resolved=resolved,
                capture=captured,
                match_threshold=match_threshold,
                include_full=include_full,
                use_sahi=True,
                skip_host_crop=True,
                windows={
                    Path(rec["path"]).stem: tuple(rec["xyxy"]) for rec in records
                },
                save_masks=True,
                mask_prefix=f"{tmp_rel}/masks",
            )
            by_stem = {item["stem"]: item for item in captured}
            for rec in records:
                item = by_stem.get(rec["tile_key"])
                if item is None:
                    continue
                x0, y0, _, _ = rec["xyxy"]
                source = "full" if str(rec["tile_key"]).endswith("__full") else "tile"
                mask_fallback_tiles[rec["parent"]] += int(item.get("mask_fallback") or 0)
                for det in item["detections"]:
                    raw_by_parent[rec["parent"]].append(
                        Detection(
                            class_name=det.class_name,
                            class_id=det.class_id,
                            phrase=det.phrase,
                            source=source,
                            tile_xyxy=tuple(int(v) for v in rec["xyxy"]),
                            box_xyxy=(
                                det.box_xyxy[0] + x0,
                                det.box_xyxy[1] + y0,
                                det.box_xyxy[2] + x0,
                                det.box_xyxy[3] + y0,
                            ),
                            score=det.score,
                            det_id=_take_id(),
                            phrase_index=det.phrase_index,
                            width=int(rec["full_w"]),
                            height=int(rec["full_h"]),
                            mask=det.mask,
                        )
                    )
                for note in item.get("saturated") or []:
                    note = dict(note)
                    note["source"] = source
                    note["tile_xyxy"] = list(rec["xyxy"])
                    saturated_by_parent[rec["parent"]].append(note)

        for stem, group in by_parent.items():
            if stem in per_image_stats:
                continue
            _finish_stem(stem, group)
    finally:
        if tmp_dir.is_dir():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    meta = {
        "ontology": ontology,
        "confidence": confidence,
        "max_detections": int(max_detections),
        "n_images": len(image_paths),
        "labeler": (
            "comfyui_sam31"
            if full_frame
            else "comfyui_sam31_sahi"
            if detector == "sam31"
            else "comfyui_sam3_dgx_spark_sahi"
        ),
        "detector": detector,
        "sahi": {
            "slice_size": int(slice_size),
            "overlap": float(overlap),
            "match_threshold": float(match_threshold),
            "include_full": bool(resolved.include_full),
            "checkpoint": SAM31_CHECKPOINT if detector == "sam31" else "sam3.safetensors",
            "masks": bool(masks),
            "mode": "off" if full_frame else sahi_mode,
            "full_frame": bool(full_frame),
            "mask_labels": bool(mask_labels),
        },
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
