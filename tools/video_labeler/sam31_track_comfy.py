"""SAM 3.1 video tracks on the Comfy prompt API.

SAHI labels each keyframe. Between keyframes, ``SAM3_VideoTrack`` propagates
the person mask of each kept box. A later keyframe that matches keeps the
tracker box when the track was still following, and takes the new detection
when the box was dropped after a jump. The prompt uses only nodes the
running Comfy already loaded: no custom node, no container restart.

Text redetection stays off unless asked. With it on, a track the full-frame
detector misses loses keep-alive and can vanish before the next keyframe.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from PIL import Image

from lib.comfy_load import resolve_load_image_name
from lib.track_stitch import (
    TrackBox,
    boxes_for_frame,
    clamp_series,
    confirmed_keyframe_boxes,
    seed_order,
    split_groups,
    stitch_ids,
    track_group_size,
    without_border_slivers,
)
from lib.video_coco import (
    FrameRef,
    TiedHit,
    _with_keep,
    assign_track_tiers,
    box_from_mask,
    kept_detections,
    load_raw_by_stem,
    load_raw_records,
    mask_image_for_box,
    read_yolo_boxes,
    review_extra_boxes,
    write_track_sidecar,
)
from lib.video_frames import (
    DecodedVideo,
    chunk_spans,
    crop_seed_mask,
    decode_video,
    keyframe_positions,
    paint_seed_mask,
)

CHECKPOINT = "sam3.1_multiplex_fp16.safetensors"
MAX_BATCH = 50
MAX_OBJECTS = 64
ALLOWED_CLASS_TYPES = frozenset(
    {
        "CheckpointLoaderSimple",
        "LoadImage",
        "BatchImagesNode",
        "ImageToMask",
        "BatchMasksNode",
        "SAM3_VideoTrack",
        "SAM3_TrackToMask",
        "MaskToImage",
        "SaveImage",
        "CLIPTextEncode",
    }
)
TRACK_NODES = (
    "CheckpointLoaderSimple",
    "LoadImage",
    "BatchImagesNode",
    "ImageToMask",
    "BatchMasksNode",
    "SAM3_VideoTrack",
    "SAM3_TrackToMask",
    "MaskToImage",
    "SaveImage",
    "CLIPTextEncode",
    "SolidMask",
)


def assert_track_ready(object_info: dict) -> None:
    """Fail before GPU if this Comfy process cannot run the track graph."""
    from sam3_annotate_comfy import assert_sam31_ready

    missing = [name for name in TRACK_NODES if name not in (object_info or {})]
    if missing:
        raise SystemExit(
            "ComfyUI missing node(s) "
            f"{missing} for SAM 3.1 video tracking. "
            "SAM3_VideoTrack is part of this checkout; the process on 8188 "
            "does not have it, so that container has to be recreated once. "
            "This command does not add nodes."
        )
    assert_sam31_ready(object_info)


def _add(prompt: dict, class_type: str, inputs: dict) -> str:
    if class_type not in ALLOWED_CLASS_TYPES:
        raise RuntimeError(f"refusing node {class_type}")
    node_id = str(len(prompt) + 1)
    prompt[node_id] = {"class_type": class_type, "inputs": inputs}
    return node_id


def chain_batch(
    prompt: dict,
    sources: list[tuple[str, int]],
    class_type: str,
    group_key: str,
    item_prefix: str,
) -> str:
    """Batch ``sources`` in API order. Chains past the 50-input cap."""
    if not sources:
        raise ValueError("empty batch")
    if len(sources) <= MAX_BATCH:
        inputs = {
            f"{group_key}.{item_prefix}{i}": [node_id, slot]
            for i, (node_id, slot) in enumerate(sources)
        }
        return _add(prompt, class_type, inputs)
    mids = [
        chain_batch(prompt, sources[start : start + MAX_BATCH], class_type, group_key, item_prefix)
        for start in range(0, len(sources), MAX_BATCH)
    ]
    return chain_batch(
        prompt,
        [(mid, 0) for mid in mids],
        class_type,
        group_key,
        item_prefix,
    )


def build_track_chunk_prompt(
    frame_names: list[str],
    mask_names: list[str],
    *,
    filename_prefix: str,
    text: str | None = None,
    detect_interval: int = 0,
    group_size: int = MAX_OBJECTS,
) -> tuple[dict, dict[str, tuple[int, int]]]:
    """One prompt: frames in, one mask PNG per SAHI box, masks out per object.

    ``detect_interval`` of 0 leaves the text encoder unplugged. A positive
    value connects ``CLIPTextEncode`` and sets the tracker's interval.
    Save-node ids map to ``(group, object_in_group)``.
    """
    if not frame_names:
        raise ValueError("no frames")
    if not mask_names:
        raise ValueError("no masks")
    if detect_interval < 0:
        raise ValueError("detect interval must be >= 0")
    if detect_interval > 0 and not (text and text.strip()):
        raise ValueError("text redetect needs a phrase")
    prompt: dict = {}
    ckpt = _add(prompt, "CheckpointLoaderSimple", {"ckpt_name": CHECKPOINT})
    frame_loads = [_add(prompt, "LoadImage", {"image": name}) for name in frame_names]
    images = chain_batch(
        prompt,
        [(node_id, 0) for node_id in frame_loads],
        "BatchImagesNode",
        "images",
        "image",
    )
    clip = None
    if detect_interval > 0:
        clip = _add(
            prompt,
            "CLIPTextEncode",
            {"clip": [ckpt, 1], "text": text.strip()},
        )
    saves: dict[str, tuple[int, int]] = {}
    for group_index, group in enumerate(split_groups(mask_names, group_size)):
        mask_nodes = []
        for name in group:
            loaded = _add(prompt, "LoadImage", {"image": name})
            mask_nodes.append(
                _add(
                    prompt,
                    "ImageToMask",
                    {"image": [loaded, 0], "channel": "red"},
                )
            )
        masks = chain_batch(
            prompt,
            [(node_id, 0) for node_id in mask_nodes],
            "BatchMasksNode",
            "masks",
            "mask",
        )
        track_inputs = {
            "images": [images, 0],
            "model": [ckpt, 0],
            "initial_mask": [masks, 0],
            "detection_threshold": 0.5,
            "max_objects": len(group),
            "detect_interval": detect_interval if detect_interval > 0 else 1,
        }
        if clip is not None:
            track_inputs["conditioning"] = [clip, 0]
        track = _add(prompt, "SAM3_VideoTrack", track_inputs)
        for obj, _name in enumerate(group):
            picked = _add(
                prompt,
                "SAM3_TrackToMask",
                {"track_data": [track, 0], "object_indices": str(obj)},
            )
            as_image = _add(prompt, "MaskToImage", {"mask": [picked, 0]})
            save = _add(
                prompt,
                "SaveImage",
                {
                    "images": [as_image, 0],
                    "filename_prefix": f"{filename_prefix}_g{group_index}_o{obj}",
                },
            )
            saves[save] = (group_index, obj)
    return prompt, saves


def _stage(src: Path, stage_dir: Path, comfy_input: Path, comfy_output: Path) -> str:
    stage_dir.mkdir(parents=True, exist_ok=True)
    dest = stage_dir / src.name
    if dest.resolve() != src.resolve():
        shutil.copy2(src, dest)
    return resolve_load_image_name(
        dest,
        comfy_input=comfy_input,
        comfy_output=comfy_output,
    )


def _history(result: dict) -> dict:
    if "outputs" in result:
        return result
    inner = result.get("history")
    if isinstance(inner, dict) and "outputs" in inner:
        return inner
    raise RuntimeError("track prompt returned no outputs")


def _append_hits(
    hits: list[TiedHit],
    *,
    video: str,
    frame_index: int,
    gids: list[int],
    boxes: list[TrackBox | None],
    source: str,
    chunk: int,
    class_names: list[str],
    name_to_cat: dict[str, int],
) -> None:
    for gid, box in zip(gids, boxes):
        if box is None:
            continue
        name = class_names[box.class_id] if box.class_id < len(class_names) else str(box.class_id)
        hits.append(
            TiedHit(
                video=video,
                frame_index=frame_index,
                track_id=gid,
                box=box,
                source=source,
                chunk=chunk,
                class_name=name,
                category_id=int(name_to_cat.get(name, box.class_id + 1)),
            )
        )


def _mask_series(
    pngs: list[Path],
    seed: TrackBox,
    png_read: list[float],
) -> list[TrackBox | None]:
    series: list[TrackBox | None] = []
    for png in pngs:
        started = time.perf_counter()
        with Image.open(png) as image:
            got = box_from_mask(image)
        png_read[0] += time.perf_counter() - started
        if got is None:
            series.append(None)
            continue
        x, y, w, h = got
        series.append(
            TrackBox(
                seed.class_id,
                float(x),
                float(y),
                float(w),
                float(h),
                seed.score,
                seed.tier,
            )
        )
    return series


def _policy_wants_masks(resolved) -> bool:
    if resolved.default_merge is not None and resolved.default_merge.mask_ios is not None:
        return True
    return any(
        rule.merge is not None and rule.merge.mask_ios is not None
        for rule in resolved.classes.values()
    )


def _border(prev: list[tuple[int, TrackBox]] | None, gids: list[int]) -> dict:
    prev_ids = [gid for gid, _box in (prev or [])]
    prev_set = set(prev_ids)
    gid_set = set(gids)
    return {
        "kept": [gid for gid in gids if gid in prev_set],
        "new": [gid for gid in gids if gid not in prev_set],
        "lost": [gid for gid in prev_ids if gid not in gid_set],
    }


def discard_decoded_frames(run_dir: Path) -> None:
    """Remove the full-frame jpegs once the preview mp4 and the labels exist.

    Comfy reads those files during the run. The keyframe images stay, and
    ``frames.json`` still names each decoded frame.
    """
    images = run_dir / "images"
    if images.is_dir():
        shutil.rmtree(images)


def run_video_job(
    videos: list[DecodedVideo],
    *,
    run_dir: Path,
    source_coco: dict,
    resolved,
    pack,
    allow_identity: bool,
    complete_absence: bool,
    keyframe_every: dict[str, int],
    stitch_iou: float,
    track_detect_interval: int,
    redetect_text: str | None,
    comfy_input: Path,
    comfy_output: Path,
    object_info: dict,
    run_prompt,
    confidence: float,
    max_detections: int,
    run_id: str,
    review_floor: float | None = None,
    track_mode: str = "grouped:9",
    coco_keep: float | None = None,
    on_progress=None,
) -> dict:
    """Label ``videos`` into ``run_dir``. Frames are already on disk.

    ``keyframe_every`` maps a clip name to its frame gap. SAHI writes under
    ``keyframes/``. ``review_floor`` None leaves that tier off.
    """
    from sam3_annotate_comfy import annotate_images_sahi, saved_mask_paths

    if stitch_iou <= 0:
        raise SystemExit("stitch IoU must be positive")
    try:
        group_size = track_group_size(track_mode, limit=MAX_OBJECTS)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not keyframe_every or any(int(gap) < 1 for gap in keyframe_every.values()):
        raise SystemExit("keyframe interval must be >= 1")
    missing = [video.name for video in videos if video.name not in keyframe_every]
    if missing:
        raise SystemExit(f"keyframe interval missing for {missing}")
    use_masks = _policy_wants_masks(resolved)
    yolo_root = run_dir / "keyframes"
    schedules = []
    keyframe_paths: list[Path] = []
    for video in videos:
        positions = keyframe_positions(len(video.frames), int(keyframe_every[video.name]))
        spans = chunk_spans(positions)
        schedules.append((positions, spans))
        for pos in positions:
            keyframe_paths.append(video.frames[pos].path)
    t0 = time.perf_counter()
    detected = {"n": 0}

    def _detected(_stem: str) -> None:
        detected["n"] += 1
        if on_progress is not None:
            on_progress("detect", detected["n"], len(keyframe_paths))

    if on_progress is not None:
        on_progress("detect", 0, len(keyframe_paths))
    annotate_images_sahi(
        keyframe_paths,
        source_coco=source_coco,
        yolo_root=yolo_root,
        run_prompt=run_prompt,
        comfy_input=comfy_input,
        comfy_output=comfy_output,
        object_info=object_info,
        confidence=confidence,
        max_detections=max_detections,
        allow_identity=allow_identity,
        complete_absence=complete_absence,
        bridge_pack=pack,
        detector="sam31",
        slice_size=int(resolved.slice_size),
        overlap=float(resolved.overlap),
        match_threshold=float(resolved.default_merge.threshold),
        include_full=bool(resolved.include_full),
        resolved=resolved,
        masks=use_masks,
        mask_dir=(yolo_root / "masks") if use_masks else None,
        sahi_mode="always",
        on_image=_detected,
    )
    sahi_s = round(time.perf_counter() - t0, 3)
    class_names = [
        line
        for line in (yolo_root / "classes.txt").read_text(encoding="utf-8").splitlines()
        if line
    ]
    name_to_cat = {c["name"]: int(c["id"]) for c in source_coco.get("categories") or []}
    raw_path = yolo_root / "raw_detections.jsonl"
    raw = load_raw_by_stem(raw_path)
    records = load_raw_records(raw_path)
    host = (pack.absence.host_class or "") if pack is not None else ""
    host_class = host or None
    stage_dir = Path(comfy_output) / "synth_runs" / f"{run_id}_load"
    track_dir = Path(comfy_output) / "synth_runs" / f"{run_id}_track"
    frame_refs: list[FrameRef] = []
    hits: list[TiedHit] = []
    groups_meta = []
    chunk_times = []
    borders: list[dict] = []
    png_read = [0.0]
    seeds = {"mask": 0, "rectangle": 0, "tracker": 0}
    n_clamped = 0
    n_slivers = 0
    fps_by_video = {video.name: video.fps for video in videos}

    def _boxes_at(frame) -> list[TrackBox]:
        policy = read_yolo_boxes(
            yolo_root / "labels" / "train" / f"{frame.path.stem}.txt",
            frame.width,
            frame.height,
            raw.get(frame.path.stem, []),
        )
        if review_floor is None:
            return policy
        record = records.get(frame.path.stem)
        if not record:
            return policy
        extras = review_extra_boxes(
            record,
            policy,
            resolved,
            float(review_floor),
            host_class=host_class,
        )
        return policy + extras

    def _note_border(video_name: str, frame_index: int, prev, gids: list[int]) -> None:
        if prev is None:
            return
        report = _border(prev, gids)
        n_prev = len(prev)
        kept_n = len(report["kept"])
        report["video"] = video_name
        report["frame"] = frame_index
        report["kept_n"] = kept_n
        report["prev_n"] = n_prev
        borders.append(report)
        ratio = (kept_n / n_prev) if n_prev else 1.0
        print(
            f"border {video_name} f{frame_index}: kept {kept_n}/{n_prev} ({ratio:.0%}) "
            f"new={report['new']} lost={report['lost']}",
            flush=True,
        )
    n_chunks = len(videos)
    tracked_chunks = 0
    if on_progress is not None:
        on_progress("track", 0, n_chunks)
    try:
        for video_id, video in enumerate(videos, start=1):
            positions, spans = schedules[video_id - 1]
            for frame in video.frames:
                frame_refs.append(
                    FrameRef(
                        video=video.name,
                        video_id=video_id,
                        frame_index=frame.index,
                        file_name=frame.path.name,
                        width=frame.width,
                        height=frame.height,
                        path=frame.path,
                    )
                )
            load_names = [
                _stage(frame.path, stage_dir, comfy_input, comfy_output)
                for frame in video.frames
            ]
            next_id = 1
            prev_border: list[tuple[int, TrackBox]] | None = None
            prev_masks: dict[int, Path] = {}
            lost_gids: set[int] = set()
            for chunk_index, (start, end) in enumerate(spans):
                frame = video.frames[start]
                sahi_boxes = _boxes_at(frame)
                sahi_boxes, dropped = without_border_slivers(
                    sahi_boxes, frame.width, frame.height
                )
                n_slivers += dropped
                gids, next_id = stitch_ids(prev_border, sahi_boxes, stitch_iou, next_id)
                _note_border(video.name, start, prev_border, gids)
                chosen_start = confirmed_keyframe_boxes(
                    sahi_boxes, gids, prev_border, fresh=lost_gids
                )
                ordered = seed_order(sahi_boxes)
                groups = split_groups([sahi_boxes[i] for i in ordered], group_size)
                groups_meta.append(
                    {
                        "video": video.name,
                        "chunk": chunk_index,
                        "span": [start, end],
                        "groups": [len(group) for group in groups],
                    }
                )
                n_chunk = end - start + 1
                tracked: list[list[TrackBox | None]] = []
                # A one-frame span is the whole clip. There is nothing to propagate.
                if sahi_boxes and start < end:
                    record = records.get(frame.path.stem) if use_masks else None
                    policy_kept = (
                        kept_detections(record, resolved, host_class=host_class)
                        if record
                        else []
                    )
                    review_kept = []
                    if record and review_floor is not None:
                        review_kept = kept_detections(
                            record,
                            _with_keep(resolved, float(review_floor)),
                            host_class=host_class,
                        )
                    matched = {
                        gid for gid, _box in (prev_border or []) if gid not in lost_gids
                    }
                    mask_paths = []
                    for obj, box in enumerate(sahi_boxes):
                        mask_path = stage_dir / f"{frame.path.stem}_m{obj:03d}.png"
                        gid = gids[obj]
                        carried = prev_masks.get(gid) if gid in matched else None
                        if carried is not None and carried.is_file():
                            shutil.copy2(carried, mask_path)
                            seeds["tracker"] += 1
                        else:
                            pool = review_kept if box.tier == "review" else policy_kept
                            person = mask_image_for_box(box, pool) if pool else None
                            x0 = int(round(box.x))
                            y0 = int(round(box.y))
                            x1 = int(round(box.x + box.w))
                            y1 = int(round(box.y + box.h))
                            kind = paint_seed_mask(
                                mask_path,
                                frame.width,
                                frame.height,
                                (x0, y0, x1, y1),
                                person,
                            )
                            seeds[kind] += 1
                        mask_paths.append(mask_path)
                    mask_names = [
                        _stage(path, stage_dir, comfy_input, comfy_output) for path in mask_paths
                    ]
                    # Stronger seeds share the first multiplex buckets. The
                    # saved masks are scattered back to sahi_boxes order.
                    ordered_names = [mask_names[i] for i in ordered]
                    prompt, saves = build_track_chunk_prompt(
                        load_names[start : end + 1],
                        ordered_names,
                        filename_prefix=f"synth_runs/{run_id}_track/{video.name}_c{chunk_index}",
                        text=redetect_text,
                        detect_interval=track_detect_interval,
                        group_size=group_size,
                    )
                    t1 = time.perf_counter()
                    result = run_prompt(
                        prompt,
                        timeout=max(600, 20 * n_chunk * max(1, len(sahi_boxes))),
                    )
                    chunk_times.append(
                        {
                            "video": video.name,
                            "chunk": chunk_index,
                            "seconds": round(
                                float(result.get("total_s", time.perf_counter() - t1)),
                                3,
                            ),
                        }
                    )
                    history = _history(result)
                    flat_ordered: list[list[TrackBox | None] | None] = [None] * len(sahi_boxes)
                    last_ordered: dict[int, Path] = {}
                    for save_id, (group_index, obj) in saves.items():
                        index = group_index * group_size + obj
                        pngs = saved_mask_paths(history, save_id, Path(comfy_output))
                        if len(pngs) != n_chunk:
                            raise RuntimeError(
                                f"tracker masks for object {index}: "
                                f"{len(pngs)} frames, chunk has {n_chunk}"
                            )
                        flat_ordered[index] = _mask_series(
                            pngs, sahi_boxes[ordered[index]], png_read
                        )
                        last_ordered[index] = pngs[-1]
                    if any(series is None for series in flat_ordered):
                        raise RuntimeError("tracker prompt did not save every object")
                    flat = [None] * len(sahi_boxes)
                    last_png: dict[int, Path] = {}
                    for index, original in enumerate(ordered):
                        flat[original] = flat_ordered[index]
                        saved_png = last_ordered.get(index)
                        if saved_png is not None:
                            last_png[original] = saved_png
                    tracked = [series for series in flat if series is not None]
                    limited: list[list[TrackBox | None]] = []
                    stitch_boxes: list[tuple[TrackBox, bool]] = []
                    for series, seed in zip(tracked, chosen_start):
                        series, cut, accepted, lost = clamp_series(
                            series,
                            seed,
                            frame_w=video.width,
                            frame_h=video.height,
                            fps=video.fps,
                        )
                        n_clamped += cut
                        limited.append(series)
                        stitch_boxes.append((accepted, lost))
                    tracked = limited
                    prev_border = []
                    prev_masks = {}
                    lost_gids = set()
                    for index, (gid, (accepted, lost)) in enumerate(zip(gids, stitch_boxes)):
                        # The id match uses the last box that still fit the person.
                        # A jump drops the box, and the next keyframe takes the
                        # new detection instead of seeding the mask that jumped.
                        prev_border.append((gid, accepted))
                        if lost:
                            lost_gids.add(gid)
                            continue
                        src = last_png.get(index)
                        if src is None or not src.is_file():
                            continue
                        dest = stage_dir / f"{video.name}_c{chunk_index}_border_{gid}.png"
                        x0 = int(round(accepted.x))
                        y0 = int(round(accepted.y))
                        x1 = int(round(accepted.x + accepted.w))
                        y1 = int(round(accepted.y + accepted.h))
                        crop_seed_mask(
                            src,
                            dest,
                            video.width,
                            video.height,
                            (x0, y0, x1, y1),
                        )
                        prev_masks[gid] = dest
                else:
                    prev_border = []
                    prev_masks = {}
                    lost_gids = set()
                # The border frame is the next keyframe. A match that was still
                # following keeps the tracker box. A match that was dropped
                # takes the new detection.
                stop = end if start < end else end + 1
                for pos in range(start, stop):
                    local = pos - start
                    if pos == start:
                        chosen = list(chosen_start)
                        source = "keyframe"
                    else:
                        column = [series[local] for series in tracked]
                        chosen = boxes_for_frame(False, [], column)
                        source = "track"
                    _append_hits(
                        hits,
                        video=video.name,
                        frame_index=pos,
                        gids=gids,
                        boxes=chosen,
                        source=source,
                        chunk=chunk_index,
                        class_names=class_names,
                        name_to_cat=name_to_cat,
                    )
            if spans and spans[-1][0] != spans[-1][1]:
                end_pos = spans[-1][1]
                frame = video.frames[end_pos]
                sahi_boxes = _boxes_at(frame)
                sahi_boxes, dropped = without_border_slivers(
                    sahi_boxes, frame.width, frame.height
                )
                n_slivers += dropped
                gids, next_id = stitch_ids(prev_border, sahi_boxes, stitch_iou, next_id)
                _note_border(video.name, end_pos, prev_border, gids)
                _append_hits(
                    hits,
                    video=video.name,
                    frame_index=end_pos,
                    gids=gids,
                    boxes=confirmed_keyframe_boxes(
                        sahi_boxes, gids, prev_border, fresh=lost_gids
                    ),
                    source="keyframe",
                    chunk=len(spans) - 1,
                    class_names=class_names,
                    name_to_cat=name_to_cat,
                )
            tracked_chunks += 1
            if on_progress is not None:
                on_progress("track", tracked_chunks, n_chunks)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)
        shutil.rmtree(track_dir, ignore_errors=True)

    (run_dir / "frames.json").write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "name": video.name,
                        "source_fps": video.source_fps,
                        "fps": video.fps,
                        "width": video.width,
                        "height": video.height,
                        "frames": [
                            {
                                "index": frame.index,
                                "source_index": frame.source_index,
                                "time_s": frame.time_s,
                                "pts_ms": frame.pts_ms,
                                "file_name": frame.path.name,
                            }
                            for frame in video.frames
                        ],
                    }
                    for video in videos
                ]
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    hits = assign_track_tiers(hits)
    write_track_sidecar(run_dir=run_dir, hits=hits, class_names=class_names)
    del coco_keep, source_coco, fps_by_video
    policy_hits = [hit for hit in hits if hit.admit and hit.tier != "review"]
    review_hits = [hit for hit in hits if hit.admit and hit.tier == "review"]
    held_tracks = {(hit.video, hit.track_id) for hit in hits if not hit.admit}
    policy_tracks = {(hit.video, hit.track_id) for hit in policy_hits}
    review_tracks = {(hit.video, hit.track_id) for hit in review_hits}
    return {
        "n_frames": len(frame_refs),
        "n_tracks": len(policy_tracks | review_tracks),
        "n_tracks_policy": len(policy_tracks),
        "n_tracks_review": len(review_tracks),
        "n_tracks_held": len(held_tracks),
        "n_boxes": len(policy_hits),
        "n_boxes_review": len(review_hits),
        "masks": use_masks,
        "track_mode": track_mode,
        "track_group_size": group_size,
        "seeds": seeds,
        "n_clamped": n_clamped,
        "n_slivers": n_slivers,
        "groups": groups_meta,
        "borders": borders,
        "schedule": [
            {
                "video": video.name,
                "fps": video.fps,
                "fps_source": video.source_fps,
                "keyframe_every": int(keyframe_every[video.name]),
                "keyframes": list(positions),
                "chunks": [list(span) for span in spans],
            }
            for video, (positions, spans) in zip(videos, schedules)
        ],
        "timings": {
            "sahi_s": sahi_s,
            "png_read_s": round(png_read[0], 3),
            "chunks": chunk_times,
        },
        "class_names": class_names,
    }
