"""Keyframe schedule, stitch, prompt graph, and COCO-VID. No GPU."""

from __future__ import annotations

import json
from pathlib import Path

import av
import pytest
from PIL import Image

from lib.label_filters import Detection, frame_mask
from lib.label_policy import (
    ClassRule,
    MergeSpec,
    ResolvedLabeling,
    load_label_policy,
    resolve_labeling,
)
from lib.track_stitch import (
    TrackBox,
    clamp_series,
    clamp_track_box,
    confirmed_keyframe_boxes,
    is_border_sliver,
    stitch_ids,
    track_margin,
    without_border_slivers,
)
from lib.video_coco import (
    FrameRef,
    TiedHit,
    assign_track_tiers,
    box_from_mask,
    load_raw_records,
    mask_image_for_box,
    review_extra_boxes,
    write_track_sidecar,
)
from lib.video_frames import (
    DecodedVideo,
    SampledFrame,
    assert_clip_duration,
    chunk_spans,
    crop_seed_mask,
    decode_video,
    keyframe_every_for,
    keyframe_positions,
    paint_box_mask,
    paint_seed_mask,
    sample_source_indices,
)
from sam31_track_comfy import (
    ALLOWED_CLASS_TYPES,
    CHECKPOINT,
    TRACK_NODES,
    build_track_chunk_prompt,
    discard_decoded_frames,
    run_video_job,
)
from sam3_annotate_comfy import SAM31_CHECKPOINT

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
POLICY = HERE.parent / "policies" / "video_person_sam31_sahi.json"


def _box(class_id: int, x: float, y: float, w: float, h: float, score: float = 1.0) -> TrackBox:
    return TrackBox(class_id, x, y, w, h, score)


def test_sample_indexes_and_chunk_overlap():
    assert sample_source_indices(30, 30, 5) == [0, 6, 12, 18, 24]
    assert sample_source_indices(8, 10, 30) == list(range(8))
    positions = keyframe_positions(15, 10)
    assert positions == [0, 10, 14]
    assert chunk_spans(positions) == [(0, 10), (10, 14)]
    assert chunk_spans([0]) == [(0, 0)]


def test_box_from_mask_rectangle_and_empty(tmp_path: Path):
    mask = tmp_path / "box.png"
    paint_box_mask(mask, 40, 30, (4, 6, 15, 18))
    with Image.open(mask) as image:
        assert box_from_mask(image) == (4, 6, 11, 12)
    empty = Image.new("L", (20, 10), 0)
    assert box_from_mask(empty) is None


def test_stitch_continue_new_and_two_candidates():
    same, nxt = stitch_ids([(3, _box(0, 0, 0, 10, 10))], [_box(0, 0, 0, 10, 10)], 0.5, 4)
    assert same == [3]
    assert nxt == 4

    fresh, nxt = stitch_ids([(3, _box(0, 0, 0, 10, 10))], [_box(0, 100, 100, 10, 10)], 0.5, 4)
    assert fresh == [4]
    assert nxt == 5

    other_class, nxt = stitch_ids(
        [(1, _box(0, 0, 0, 10, 10))],
        [_box(1, 0, 0, 10, 10)],
        0.5,
        2,
    )
    assert other_class == [2]
    assert nxt == 3

    # IoU of the shifted box is 80/120. The perfect overlap keeps id 7.
    gids, nxt = stitch_ids(
        [(7, _box(0, 0, 0, 10, 10))],
        [_box(0, 2, 0, 10, 10), _box(0, 0, 0, 10, 10)],
        0.5,
        8,
    )
    assert gids == [8, 7]
    assert nxt == 9


def test_a_weak_box_does_not_take_a_claimed_track():
    strong = _box(0, 2, 0, 10, 10, score=0.9)
    weak = _box(0, 0, 0, 10, 10, score=0.4)
    gids, nxt = stitch_ids([(7, _box(0, 0, 0, 10, 10))], [strong, weak], 0.5, 8)
    assert gids == [7, 8]
    assert nxt == 9

    far = _box(0, 100, 100, 10, 10, score=0.9)
    gids, nxt = stitch_ids([(7, _box(0, 0, 0, 10, 10))], [far, weak], 0.5, 8)
    assert gids == [8, 7]
    assert nxt == 9


def _nodes(prompt: dict, class_type: str) -> list[dict]:
    return [node for node in prompt.values() if node["class_type"] == class_type]


def _flatten_images(prompt: dict, node_id: str) -> list[str]:
    node = prompt[node_id]
    if node["class_type"] == "LoadImage":
        return [node["inputs"]["image"]]
    keys = sorted(
        node["inputs"],
        key=lambda name: int(name.rsplit("image", 1)[-1]),
    )
    names: list[str] = []
    for key in keys:
        src, _slot = node["inputs"][key]
        names.extend(_flatten_images(prompt, src))
    return names


def test_prompt_groups_chain_and_no_text_by_default():
    frames = [f"f{i}.jpg [output]" for i in range(51)]
    prompt, saves = build_track_chunk_prompt(frames, ["m0.png [output]"], filename_prefix="p")
    assert CHECKPOINT == SAM31_CHECKPOINT
    assert {node["class_type"] for node in prompt.values()} <= ALLOWED_CLASS_TYPES
    assert "CLIPTextEncode" not in {node["class_type"] for node in prompt.values()}
    batches = _nodes(prompt, "BatchImagesNode")
    assert len(batches) == 3
    assert sorted(len(node["inputs"]) for node in batches) == [1, 2, 50]
    track = _nodes(prompt, "SAM3_VideoTrack")
    assert len(track) == 1
    assert "conditioning" not in track[0]["inputs"]
    assert track[0]["inputs"]["detect_interval"] == 1
    assert track[0]["inputs"]["model"][1] == 0
    assert _nodes(prompt, "CheckpointLoaderSimple")[0]["inputs"]["ckpt_name"] == CHECKPOINT
    assert _flatten_images(prompt, track[0]["inputs"]["images"][0]) == frames
    assert len(_nodes(prompt, "SAM3_TrackToMask")) == 1
    assert len(saves) == 1

    masks = [f"m{i}.png [output]" for i in range(65)]
    prompt, saves = build_track_chunk_prompt(["f0.jpg [output]"], masks, filename_prefix="p")
    tracks = _nodes(prompt, "SAM3_VideoTrack")
    assert len(tracks) == 2
    assert sorted(node["inputs"]["max_objects"] for node in tracks) == [1, 64]
    assert len(_nodes(prompt, "SAM3_TrackToMask")) == 65
    assert len(saves) == 65
    mask_batches = _nodes(prompt, "BatchMasksNode")
    assert max(len(node["inputs"]) for node in mask_batches) == 50
    assert any(len(node["inputs"]) == 2 for node in mask_batches)
    for node in prompt.values():
        assert node["class_type"] in ALLOWED_CLASS_TYPES

    prompt, _saves = build_track_chunk_prompt(
        ["a.jpg [output]"],
        ["m.png [output]"],
        filename_prefix="p",
        text="person",
        detect_interval=3,
    )
    clips = _nodes(prompt, "CLIPTextEncode")
    assert len(clips) == 1
    assert clips[0]["inputs"]["text"] == "person"
    track = _nodes(prompt, "SAM3_VideoTrack")[0]
    assert track["inputs"]["detect_interval"] == 3
    assert "conditioning" in track["inputs"]

    masks = [f"m{i}.png [output]" for i in range(3)]
    prompt, saves = build_track_chunk_prompt(
        ["f0.jpg [output]"],
        masks,
        filename_prefix="p",
        group_size=1,
    )
    tracks = _nodes(prompt, "SAM3_VideoTrack")
    assert len(tracks) == 3
    assert {node["inputs"]["max_objects"] for node in tracks} == {1}
    assert len(saves) == 3


def test_decoded_frames_are_removed_and_keyframes_stay(tmp_path: Path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "clip_f000000.jpg").write_bytes(b"frame")
    keyframe = tmp_path / "keyframes" / "images" / "train"
    keyframe.mkdir(parents=True)
    (keyframe / "clip_f000000.jpg").write_bytes(b"key")
    discard_decoded_frames(tmp_path)
    assert not images.exists()
    assert (keyframe / "clip_f000000.jpg").read_bytes() == b"key"


def test_video_person_policy():
    policy = load_label_policy(POLICY)
    resolved = resolve_labeling(
        policy,
        class_names=["person"],
        detector="sam31",
        use_sahi=True,
        confidence=0.15,
        max_detections=-1,
        slice_size=256,
        overlap=0.1,
        match_threshold=0.5,
        include_full=False,
        explicit=set(),
    )
    rule = resolved.classes["person"]
    assert resolved.sahi_mode == "always"
    assert resolved.include_full is True
    assert resolved.slice_size == 512
    assert resolved.overlap == 0.2
    assert rule.detect_confidence == 0.3
    assert rule.keep_confidence == 0.5
    assert rule.votes == 2
    assert rule.vote_metric == "IOU"
    assert rule.sources == "both"
    assert rule.merge is not None
    assert rule.merge.type == "GREEDYNMM"
    assert rule.merge.metric == "IOS"
    assert rule.merge.threshold == 0.7
    assert rule.merge.mask_ios == 0.6
    assert rule.merge.mask_box == "union"
    assert rule.merge.side_veto is not None
    assert rule.prompts == ("person",)


def test_decode_downsamples(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    container = av.open(str(clip), mode="w")
    stream = container.add_stream("libx264", rate=10)
    stream.width = 32
    stream.height = 32
    stream.pix_fmt = "yuv420p"
    try:
        for index in range(10):
            frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (index, 0, 0)))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"libx264 encode unavailable: {exc}")
    finally:
        container.close()
    if not clip.is_file() or clip.stat().st_size == 0:
        pytest.skip("encoder wrote no video")
    video = decode_video(clip, tmp_path / "frames", fps=5)
    assert [frame.source_index for frame in video.frames] == [0, 2, 4, 6, 8]
    assert [frame.index for frame in video.frames] == [0, 1, 2, 3, 4]
    assert video.frames[0].path.name == "clip_f000000.jpg"


def _clip(path: Path, n_frames: int, rate: int) -> None:
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=rate)
    stream.width = 32
    stream.height = 32
    stream.pix_fmt = "yuv420p"
    try:
        for index in range(n_frames):
            frame = av.VideoFrame.from_image(Image.new("RGB", (32, 32), (index, 0, 0)))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"libx264 encode unavailable: {exc}")
    finally:
        container.close()
    if not path.is_file() or path.stat().st_size == 0:
        pytest.skip("encoder wrote no video")


def test_decode_keeps_native_frames(tmp_path: Path):
    clip = tmp_path / "clip.mp4"
    _clip(clip, 10, 10)
    video = decode_video(clip, tmp_path / "frames", fps=None)
    assert len(video.frames) == 10
    assert [frame.index for frame in video.frames] == list(range(10))
    assert [frame.source_index for frame in video.frames] == list(range(10))
    pts = [frame.pts_ms for frame in video.frames]
    assert pts == sorted(pts)
    assert pts[-1] > pts[0]


def test_keyframes_follow_seconds():
    assert keyframe_every_for(30, 2) == 60
    assert keyframe_every_for(7, 2) == 14
    assert keyframe_positions(15, keyframe_every_for(10, 2)) == [0, 14]


def test_duration_guard_rejects_short_and_long():
    assert_clip_duration(12, minimum=2, maximum=30)
    with pytest.raises(SystemExit):
        assert_clip_duration(1.5, minimum=2, maximum=30)
    with pytest.raises(SystemExit):
        assert_clip_duration(31, minimum=2, maximum=30)


def _loose_resolved() -> ResolvedLabeling:
    return ResolvedLabeling(
        detector="sam31",
        use_sahi=False,
        slice_size=512,
        overlap=0.2,
        classes={
            "person": ClassRule(
                detect_confidence=0.3,
                keep_confidence=0.5,
                max_detections=-1,
                prompts=("person",),
                votes=1,
            )
        },
        default_merge=MergeSpec("NMS", "IOU", 0.5),
        full_frame_merge=False,
        include_full=False,
        sahi_mode="always",
        warnings=[],
        policy_path=None,
        policy_sha256=None,
    )


def _det(box, score) -> dict:
    return Detection(
        class_name="person",
        class_id=0,
        phrase="person",
        source="full",
        tile_xyxy=None,
        box_xyxy=box,
        score=score,
        width=200,
        height=200,
    ).to_json()


def test_review_tier_adds_only_unmatched_boxes(tmp_path: Path):
    record = {
        "file": "frame",
        "width": 200,
        "height": 200,
        "detections": [
            _det((10, 10, 30, 40), 0.8),
            _det((12, 12, 32, 42), 0.4),
            _det((80, 80, 100, 110), 0.4),
        ],
    }
    path = tmp_path / "raw_detections.jsonl"
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    loaded = load_raw_records(path)["frame"]
    policy = [TrackBox(0, 10, 10, 20, 30, 0.8)]
    extras = review_extra_boxes(loaded, policy, _loose_resolved(), 0.3)
    assert len(extras) == 1
    assert extras[0].tier == "review"
    assert extras[0].score == 0.4
    assert extras[0].x == 80


def test_track_tier_and_policy_coco(tmp_path: Path):
    image = tmp_path / "images" / "clip_f000000.jpg"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (40, 40), (0, 0, 0)).save(image)
    frame = FrameRef("clip", 1, 0, image.name, 40, 40, image)
    policy = TiedHit(
        video="clip",
        frame_index=0,
        track_id=1,
        box=TrackBox(0, 2, 2, 8, 8, 0.9, "policy"),
        source="keyframe",
        chunk=0,
        class_name="person",
        category_id=1,
    )
    followed = TiedHit(
        video="clip",
        frame_index=0,
        track_id=1,
        box=TrackBox(0, 4, 4, 8, 8, 0.4, "policy"),
        source="track",
        chunk=0,
        class_name="person",
        category_id=1,
    )
    review = TiedHit(
        video="clip",
        frame_index=0,
        track_id=2,
        box=TrackBox(0, 20, 20, 8, 8, 0.4, "review"),
        source="keyframe",
        chunk=0,
        class_name="person",
        category_id=1,
    )
    later = TiedHit(
        video="clip",
        frame_index=1,
        track_id=1,
        box=TrackBox(0, 6, 6, 8, 8, 0.5, "policy"),
        source="keyframe",
        chunk=1,
        class_name="person",
        category_id=1,
    )
    image_b = tmp_path / "images" / "clip_f000001.jpg"
    Image.new("RGB", (40, 40), (0, 0, 0)).save(image_b)
    frame_b = FrameRef("clip", 1, 1, image_b.name, 40, 40, image_b)
    # Two keyframes: the track score is their median, and the track is admitted.
    hits = assign_track_tiers([policy, later, review])
    assert [(hit.track_id, hit.tier, hit.track_score, hit.admit) for hit in hits] == [
        (1, "policy", 0.7, True),
        (1, "policy", 0.7, True),
        (2, "review", 0.4, False),
    ]
    carried = assign_track_tiers([policy, followed])
    assert carried[0].track_score == 0.9
    assert carried[0].admit is False
    assert carried[1].tier == "policy"
    write_track_sidecar(run_dir=tmp_path, hits=hits, class_names=["person"])
    rows = [
        json.loads(line)
        for line in (tmp_path / "yolo" / "tracks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["admit"] for row in rows] == [True, True, False]


def test_keyframe_sahi_uses_masks_and_keyframes_dir(tmp_path: Path, monkeypatch):
    assert "SolidMask" in TRACK_NODES
    policy = load_label_policy(POLICY)
    resolved = resolve_labeling(
        policy,
        class_names=["person"],
        detector="sam31",
        use_sahi=True,
        confidence=0.15,
        max_detections=-1,
        slice_size=256,
        overlap=0.1,
        match_threshold=0.5,
        include_full=False,
        explicit=set(),
    )
    seen = {}

    def fake_annotate(paths, **kwargs):
        seen["masks"] = kwargs["masks"]
        seen["yolo_root"] = Path(kwargs["yolo_root"])
        seen["mask_dir"] = Path(kwargs["mask_dir"])
        root = seen["yolo_root"]
        root.mkdir(parents=True, exist_ok=True)
        (root / "classes.txt").write_text("person\n", encoding="utf-8")
        (root / "labels" / "train").mkdir(parents=True, exist_ok=True)
        return root, {}

    monkeypatch.setattr("sam3_annotate_comfy.annotate_images_sahi", fake_annotate)
    image = tmp_path / "images" / "clip_f000000.jpg"
    image.parent.mkdir(parents=True)
    Image.new("RGB", (32, 24), (1, 2, 3)).save(image)
    video = DecodedVideo(
        "clip",
        10.0,
        10.0,
        32,
        24,
        (SampledFrame(0, 0, 0.0, image, 32, 24, pts_ms=0),),
    )
    from lib.synonyms import BridgePack

    run_video_job(
        [video],
        run_dir=tmp_path / "run",
        source_coco={"categories": [{"id": 1, "name": "person"}]},
        resolved=resolved,
        pack=BridgePack(),
        allow_identity=True,
        complete_absence=False,
        keyframe_every={"clip": 10},
        stitch_iou=0.5,
        track_detect_interval=0,
        redetect_text=None,
        comfy_input=tmp_path / "input",
        comfy_output=tmp_path / "output",
        object_info={},
        run_prompt=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("tracker")),
        confidence=0.15,
        max_detections=-1,
        run_id="unit",
        review_floor=None,
    )
    assert seen["masks"] is True
    assert seen["yolo_root"] == tmp_path / "run" / "keyframes"
    assert seen["mask_dir"].is_relative_to(tmp_path / "run" / "keyframes")


def test_matched_keyframe_keeps_the_tracker_box():
    sahi = [
        TrackBox(0, 0, 0, 10, 10, 0.8, "policy"),
        TrackBox(0, 50, 50, 10, 10, 0.4, "policy"),
    ]
    prev = [(3, TrackBox(0, 1, 1, 12, 14, 0.7))]
    chosen = confirmed_keyframe_boxes(sahi, [3, 9], prev)
    assert (chosen[0].x, chosen[0].y, chosen[0].w, chosen[0].h) == (1, 1, 12, 14)
    assert chosen[0].score == 0.8
    assert (chosen[1].x, chosen[1].score) == (50, 0.4)
    opened = confirmed_keyframe_boxes(sahi, [1, 2], None)
    assert (opened[0].x, opened[0].w) == (0, 10)


def test_seed_mask_leaves_the_background_inside_the_box_black(tmp_path: Path):
    mask = Image.new("L", (4, 4), 0)
    mask.putpixel((1, 1), 255)
    det = Detection(
        class_name="person",
        class_id=0,
        phrase="person",
        source="tile",
        tile_xyxy=(0, 0, 4, 4),
        box_xyxy=(0, 0, 4, 4),
        score=0.9,
        width=8,
        height=8,
        mask=mask,
    )
    person = frame_mask(det)
    assert person is not None
    assert person.size == (8, 8)
    assert person.getpixel((1, 1)) == 255
    assert person.getpixel((3, 3)) == 0
    box = TrackBox(0, 0, 0, 4, 4, 0.9)
    assert mask_image_for_box(box, [det]) is not None
    path = tmp_path / "seed.png"
    assert paint_seed_mask(path, 8, 8, (0, 0, 4, 4), person) == "mask"
    with Image.open(path) as image:
        assert image.getpixel((1, 1))[0] == 255
        assert image.getpixel((3, 3))[0] == 0
    assert paint_seed_mask(path, 8, 8, (0, 0, 4, 4), None) == "rectangle"
    with Image.open(path) as image:
        assert image.getpixel((1, 1))[0] == 255
        assert image.getpixel((3, 3))[0] == 255


def _leak(ref: TrackBox, x: float, w: float) -> TrackBox:
    return TrackBox(ref.class_id, x, ref.y, w, ref.h, ref.score, ref.tier)


def test_clamp_cuts_a_sideways_leak_and_does_not_walk():
    ref = TrackBox(0, 1290, 87, 47, 143, 0.9)
    leak = _leak(ref, 10, 1327)
    series, cut, stitch_box, lost = clamp_series(
        [ref, leak, leak], ref, frame_w=1920, frame_h=1080, fps=30
    )
    assert cut == 2
    assert lost is False
    # The widened frame is published as the person, and the id uses that box.
    assert stitch_box.x == ref.x and stitch_box.w == ref.w
    assert series[1].x == ref.x and series[1].w == ref.w
    assert series[2].x == ref.x and series[2].w == ref.w


def test_clamp_follows_real_motion_at_low_fps_and_rejects_a_frame_wide_jump():
    ref = TrackBox(0, 400, 200, 34, 90, 0.8)
    moved = TrackBox(0, 409, 200, 34, 90, 0.8)
    step, accepted = clamp_track_box(
        ref, moved, frame_w=1920, frame_h=1080, fps=7, gap=1
    )
    assert accepted
    assert step.x == 409
    jumped = _leak(ref, 10, 1800)
    held, accepted = clamp_track_box(
        ref, jumped, frame_w=1920, frame_h=1080, fps=7, gap=1
    )
    assert accepted
    assert held is not None
    assert held.x == ref.x and held.w == ref.w


def test_margin_scales_with_frame_size_and_fps():
    box = TrackBox(0, 0, 0, 40, 80, 0.5)
    hd = track_margin(box, frame_w=1920, frame_h=1080, fps=30, gap=1)
    uhd = track_margin(
        TrackBox(0, 0, 0, 80, 160, 0.5),
        frame_w=3840,
        frame_h=2160,
        fps=30,
        gap=1,
    )
    assert uhd == pytest.approx(hd * 2, rel=0.01)
    tiny = TrackBox(0, 0, 0, 10, 10, 0.5)
    at_30 = track_margin(tiny, frame_w=1920, frame_h=1080, fps=30, gap=1)
    at_15 = track_margin(tiny, frame_w=1920, frame_h=1080, fps=15, gap=1)
    at_60 = track_margin(tiny, frame_w=1920, frame_h=1080, fps=60, gap=1)
    assert at_15 == pytest.approx(at_30 * 2)
    assert at_60 == pytest.approx(at_30 / 2)
    small = TrackBox(0, 100, 100, 20, 40, 0.5)
    leaked, accepted = clamp_track_box(
        small, _leak(small, 0, 600), frame_w=640, frame_h=480, fps=10, gap=1
    )
    assert accepted
    assert leaked is not None
    assert leaked.x == small.x and leaked.w == small.w
    shift = TrackBox(0, 112, 100, 20, 40, 0.5)
    kept, accepted = clamp_track_box(
        small, shift, frame_w=640, frame_h=480, fps=10, gap=1
    )
    assert accepted
    assert kept.x == 112


def test_a_width_jump_onto_the_neighbor_does_not_stick():
    ref = TrackBox(0, 100, 50, 40, 120, 0.9)
    # Same height, width more than doubles toward the person beside them.
    wide = TrackBox(0, 100, 50, 96, 122, 0.9)
    held, accepted = clamp_track_box(
        ref, wide, frame_w=1920, frame_h=1080, fps=15, gap=1
    )
    assert accepted
    assert held is not None
    assert held.x == ref.x and held.w == ref.w and held.h == ref.h
    series, ncut, stitch, lost = clamp_series(
        [ref, wide, wide], ref, frame_w=1920, frame_h=1080, fps=15
    )
    assert ncut == 2
    assert lost is False
    assert series[2].w == ref.w
    assert stitch.w == ref.w
    # A person walking closer grows both sides a little and is kept.
    closer = TrackBox(0, 96, 44, 48, 136, 0.9)
    step, accepted = clamp_track_box(
        ref, closer, frame_w=1920, frame_h=1080, fps=7, gap=1
    )
    assert accepted
    assert step.w == 48
    # The same width cap on a small frame. 20% of 40 is 8 px, not a fixed pad.
    small = TrackBox(0, 30, 40, 40, 80, 0.8)
    doubled = TrackBox(0, 30, 40, 90, 82, 0.8)
    held, accepted = clamp_track_box(
        small, doubled, frame_w=640, frame_h=480, fps=10, gap=1
    )
    assert accepted
    assert held is not None
    assert held.w == small.w


def test_stitch_uses_the_accepted_box_not_the_leak():
    ref = TrackBox(0, 1290, 87, 47, 143, 0.9)
    leak = _leak(ref, 10, 1327)
    _series, _cut, stitch_box, _lost = clamp_series(
        [ref, leak], ref, frame_w=1920, frame_h=1080, fps=30
    )
    person = TrackBox(0, 1292, 90, 45, 140, 0.91)
    kept, _next = stitch_ids([(7, stitch_box)], [person], 0.5, 8)
    assert kept == [7]
    broken, _next = stitch_ids([(7, leak)], [person], 0.5, 8)
    assert broken == [8]


def test_a_walk_keeps_moving_when_the_mask_widens():
    ref = TrackBox(0, 100, 50, 40, 120, 0.9)
    # 15 px of walk, and the mask stretches onto the neighbor.
    first = TrackBox(0, 115, 50, 96, 120, 0.88)
    second = TrackBox(0, 130, 50, 96, 120, 0.88)
    step, accepted = clamp_track_box(
        ref, first, frame_w=1920, frame_h=1080, fps=30, gap=1
    )
    assert accepted
    assert step is not None
    assert step.x == pytest.approx(115)
    assert step.w == ref.w and step.h == ref.h
    series, cut, stitch, lost = clamp_series(
        [ref, first, second], ref, frame_w=1920, frame_h=1080, fps=30
    )
    assert cut == 2
    assert lost is False
    assert series[1].x == pytest.approx(115) and series[1].w == ref.w
    assert series[2].x == pytest.approx(130) and series[2].w == ref.w
    assert stitch.x == pytest.approx(130) and stitch.w == ref.w


def test_a_jump_drops_the_box_and_the_next_keyframe_uses_the_detection():
    ref = TrackBox(0, 100, 50, 40, 120, 0.9)
    jumped = TrackBox(0, 400, 50, 40, 120, 0.9)
    series, cut, stitch, lost = clamp_series(
        [ref, jumped, jumped], ref, frame_w=1920, frame_h=1080, fps=30
    )
    assert series[1] is None and series[2] is None
    assert cut == 2
    assert lost is True
    assert stitch.x == ref.x and stitch.w == ref.w
    # One bad frame, then the tracker is back on the person: the box returns.
    back = TrackBox(0, 110, 50, 40, 120, 0.9)
    resumed, _cut, followed, still_lost = clamp_series(
        [ref, jumped, back], ref, frame_w=1920, frame_h=1080, fps=30
    )
    assert resumed[1] is None
    assert resumed[2] is not None and resumed[2].x == 110
    assert still_lost is False
    assert followed.x == 110
    sahi = [TrackBox(0, 410, 48, 44, 126, 0.92)]
    caught = confirmed_keyframe_boxes(sahi, [4], [(4, stitch)], fresh={4})
    assert (caught[0].x, caught[0].w, caught[0].score) == (410, 44, 0.92)
    held = confirmed_keyframe_boxes(sahi, [4], [(4, stitch)])
    assert held[0].x == ref.x and held[0].w == ref.w and held[0].score == 0.92


def test_border_sliver_is_relative_to_the_frame():
    corner = TrackBox(0, 0, 0, 23, 48, 0.53)
    assert is_border_sliver(corner, 1920, 1080)
    lobby = TrackBox(0, 0, 800, 200, 280, 0.94)
    assert is_border_sliver(lobby, 1920, 1080) is False
    interior = TrackBox(0, 400, 400, 20, 30, 0.6)
    assert is_border_sliver(interior, 1920, 1080) is False
    # Same relative sliver on a smaller frame. A box past 5% of the short side stays.
    small_frame = TrackBox(0, 0, 0, 10, 20, 0.52)
    assert is_border_sliver(small_frame, 640, 480)
    kept_person = TrackBox(0, 0, 400, 40, 80, 0.8)
    assert is_border_sliver(kept_person, 640, 480) is False
    boxes, dropped = without_border_slivers(
        [corner, lobby, interior], 1920, 1080
    )
    assert dropped == 1
    assert boxes == [lobby, interior]


def test_crop_seed_mask_drops_the_streak_outside_the_box(tmp_path: Path):
    src = tmp_path / "raw.png"
    arr = Image.new("RGB", (40, 20), (0, 0, 0))
    pixels = arr.load()
    pixels[4, 6] = (255, 255, 255)
    pixels[30, 6] = (255, 255, 255)
    arr.save(src)
    dest = tmp_path / "seed.png"
    crop_seed_mask(src, dest, 40, 20, (0, 0, 12, 20))
    with Image.open(dest) as image:
        assert image.getpixel((4, 6))[0] == 255
        assert image.getpixel((30, 6))[0] == 0
