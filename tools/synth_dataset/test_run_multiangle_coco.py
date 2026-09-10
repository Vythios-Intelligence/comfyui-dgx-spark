"""Fake-Comfy coverage for ``_run_coco_one`` (camera meta, jitter delivery, label order)."""

from __future__ import annotations

import json

from conftest import FAKE_COCO_BBOX
from lib.camera_zoom import ZOOM_SAFE_MAX, ZOOM_SAFE_MIN


def _mc_inputs(prompt: dict) -> dict:
    for node in prompt.values():
        if node.get("class_type") == "QwenMultiangleCameraNode":
            return node["inputs"]
    raise AssertionError("no QwenMultiangleCameraNode in prompt")


def test_run_meta_reflects_sampler(fake_comfy):
    rc, run_dir, _ = fake_comfy["run_one"](run_id="meta", n_views=3, seed=42)
    assert rc == 0
    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta["angle_mode"] == "stratified_random"
    assert meta["n_views"] == 3
    assert len(meta["yaws"]) == 3
    assert len(set(meta["yaws"])) == 3
    assert meta["zoom_mode"] == "far_prior[2,8]"
    assert meta["pitch_mode"] == "sample_cctv[-22,8]"
    assert meta["looks"] is None
    assert meta["photometric"] is True

    zooms = [_mc_inputs(p)["zoom"] for p in fake_comfy["prompts"]]
    assert zooms
    assert all(ZOOM_SAFE_MIN <= z <= ZOOM_SAFE_MAX for z in zooms)
    assert all(z >= 2.0 for z in zooms)

    yaws_a = list(meta["yaws"])
    prompts_a = [
        (
            _mc_inputs(p)["horizontal_angle"],
            _mc_inputs(p)["zoom"],
            _mc_inputs(p)["vertical_angle"],
        )
        for p in fake_comfy["prompts"]
    ]

    rc2, run_dir2, _ = fake_comfy["run_one"](run_id="meta2", n_views=3, seed=42)
    assert rc2 == 0
    meta2 = json.loads((run_dir2 / "run_meta.json").read_text(encoding="utf-8"))
    assert meta2["yaws"] == yaws_a
    prompts_b = [
        (
            _mc_inputs(p)["horizontal_angle"],
            _mc_inputs(p)["zoom"],
            _mc_inputs(p)["vertical_angle"],
        )
        for p in fake_comfy["prompts"]
    ]
    assert prompts_b == prompts_a


def test_jitter_reaches_exported_coco(fake_comfy):
    rc, run_dir, _ = fake_comfy["run_one"](
        run_id="jit", n_views=1, seed=7, photometric=True
    )
    assert rc == 0
    coco_dir = run_dir / "coco"
    coco_imgs = sorted(
        p
        for p in coco_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.is_file()
    )
    assert coco_imgs, f"no coco images under {coco_dir}: {list(coco_dir.iterdir())}"
    run_imgs = sorted((run_dir / "images").glob("*.png"))
    assert run_imgs

    original = fake_comfy["comfy_png_bytes"]
    assert original is not None
    coco_bytes = coco_imgs[0].read_bytes()
    run_bytes = run_imgs[0].read_bytes()
    assert coco_bytes != original
    assert coco_bytes == run_bytes

    yolo_imgs = list((run_dir / "yolo" / "images" / "train").glob("*.png"))
    assert yolo_imgs
    assert yolo_imgs[0].read_bytes() == coco_bytes

    rc2, run_dir2, _ = fake_comfy["run_one"](
        run_id="noj", n_views=1, seed=7, photometric=False
    )
    assert rc2 == 0
    coco2 = sorted(
        p
        for p in (run_dir2 / "coco").iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.is_file()
    )
    assert coco2
    assert coco2[0].read_bytes() == fake_comfy["comfy_png_bytes"]


def test_labels_before_jitter_bboxes_stable(fake_comfy):
    rc, run_dir, _ = fake_comfy["run_one"](
        run_id="ord", n_views=1, seed=11, photometric=True
    )
    assert rc == 0
    assert fake_comfy["annotate_hashes"]
    pristine = fake_comfy["out_root"].parent / "_pristine.png"
    pristine.write_bytes(fake_comfy["comfy_png_bytes"])
    assert fake_comfy["annotate_hashes"][0] == fake_comfy["pixel_hash"](pristine)

    coco_imgs = sorted(
        p
        for p in (run_dir / "coco").iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"} and p.is_file()
    )
    assert coco_imgs
    assert fake_comfy["pixel_hash"](coco_imgs[0]) != fake_comfy["annotate_hashes"][0]

    coco_json = json.loads(
        (run_dir / "coco" / "_annotations.coco.json").read_text(encoding="utf-8")
    )
    assert coco_json["annotations"]
    for ann in coco_json["annotations"]:
        assert ann["bbox"] == FAKE_COCO_BBOX


def _prompt_text_blobs(prompt: dict) -> list[str]:
    out: list[str] = []
    for node in prompt.values():
        for v in (node.get("inputs") or {}).values():
            if isinstance(v, str):
                out.append(v)
    return out


def test_looks_dropped_on_judge_retry(fake_comfy, monkeypatch):
    """Look phrase is patched on attempt 0 and cleared on retry (look=off)."""
    import lib.view_judge as view_judge
    from lib.look_prompt import look_phrase

    calls = {"n": 0}

    def _judge(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"pass": False, "reasons": ["count_explode"]}
        return {"pass": True, "reasons": []}

    monkeypatch.setattr(view_judge, "judge_view", _judge)
    phrase = look_phrase("sodium")
    marker = "sodium-vapor"

    rc, run_dir, _ = fake_comfy["run_one"](
        run_id="look_retry",
        n_views=1,
        seed=3,
        looks="sodium",
        max_retries=1,
        photometric=False,
    )
    assert rc == 0
    assert calls["n"] == 2
    assert len(fake_comfy["prompts"]) == 2

    first = " ".join(_prompt_text_blobs(fake_comfy["prompts"][0]))
    second = " ".join(_prompt_text_blobs(fake_comfy["prompts"][1]))
    assert marker in first
    assert "Only adjust lighting" in first
    assert marker not in second
    assert second.strip().startswith("keep the scene") or "keep the scene" in second
    assert phrase not in second

    meta = json.loads((run_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert meta.get("looks") == ["sodium"]
