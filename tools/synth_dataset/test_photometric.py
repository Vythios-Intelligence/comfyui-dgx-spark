"""Photometric jitter and optional Qwen look phrases (no Comfy)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from lib.look_prompt import (
    LOOK_PRESETS,
    look_phrase,
    parse_looks_arg,
    patch_look,
    restore_text,
    sample_look,
    snapshot_text,
)
from lib.photometric import apply_photometric, apply_photometric_file


def test_photometric_keeps_size_and_changes_pixels():
    im = Image.new("RGB", (48, 48))
    px = im.load()
    for y in range(48):
        for x in range(48):
            px[x, y] = (x * 5, y * 4, 90)
    out = apply_photometric(im, 42)
    assert out.size == (48, 48)
    assert out.mode == "RGB"
    assert list(out.getdata()) != list(im.getdata())


def test_photometric_deterministic():
    im = Image.new("RGB", (16, 16), (80, 90, 100))
    a = apply_photometric(im, 7)
    b = apply_photometric(im, 7)
    assert list(a.getdata()) == list(b.getdata())


def test_photometric_dark_image_stays_above_floor():
    im = Image.new("RGB", (24, 24), (8, 8, 8))
    out = apply_photometric(im, 99, strength=1.0)
    from PIL import ImageStat

    assert ImageStat.Stat(out.convert("L")).mean[0] >= 8


def test_parse_looks_arg():
    assert parse_looks_arg(None) is None
    assert parse_looks_arg("none") is None
    assert parse_looks_arg("random") == list(LOOK_PRESETS)
    assert parse_looks_arg("overcast,sodium") == ["overcast", "sodium"]
    try:
        parse_looks_arg("disco")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_look_phrase_locks_identity():
    p = look_phrase("overcast")
    assert "Do not add or remove people" in p
    assert "overcast" in p


def test_sample_look_stable():
    names = ["overcast", "dusk"]
    assert sample_look(1, 0, names) == sample_look(1, 0, names)
    assert sample_look(1, 0, names) in names


def test_patch_look_prefers_qwen_encoder_and_restores():
    prompt = {
        "a": {
            "class_type": "TextEncodeQwenImageEditPlus",
            "inputs": {"prompt": "keep the scene"},
        },
        "b": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "other"},
        },
    }
    snap = snapshot_text(prompt)
    patched = patch_look(prompt, look_phrase("sodium"))
    assert "a" in patched
    assert "sodium" in prompt["a"]["inputs"]["prompt"]
    restore_text(prompt, snap)
    assert prompt["a"]["inputs"]["prompt"] == "keep the scene"


def test_apply_photometric_file_inplace_and_extra(tmp_path: Path):
    src = tmp_path / "a.png"
    extra = tmp_path / "b.png"
    Image.new("RGB", (32, 32), (50, 60, 70)).save(src)
    Image.new("RGB", (32, 32), (1, 2, 3)).save(extra)
    before = src.read_bytes()
    apply_photometric_file(src, 123, extra=[extra])
    after = src.read_bytes()
    assert after != before
    assert extra.read_bytes() == after


def test_apply_photometric_file_missing_path_noop(tmp_path: Path):
    missing = tmp_path / "nope.png"
    apply_photometric_file(missing, 1)  # must not raise


def test_apply_photometric_file_missing_extra_skipped(tmp_path: Path):
    src = tmp_path / "a.png"
    Image.new("RGB", (16, 16), (80, 80, 80)).save(src)
    before = src.read_bytes()
    apply_photometric_file(src, 9, extra=[tmp_path / "missing.png"])
    assert src.read_bytes() != before
    assert not (tmp_path / "missing.png").exists()


def test_apply_photometric_file_jpg_and_png(tmp_path: Path):
    png = tmp_path / "x.png"
    jpg = tmp_path / "y.jpg"
    Image.new("RGB", (20, 20), (100, 110, 120)).save(png)
    Image.new("RGB", (20, 20), (100, 110, 120)).save(jpg, quality=95)
    apply_photometric_file(png, 3)
    apply_photometric_file(jpg, 3)
    assert Image.open(png).size == (20, 20)
    assert Image.open(jpg).size == (20, 20)
    assert Image.open(jpg).format == "JPEG"


def test_apply_photometric_file_same_resolve_not_double(tmp_path: Path):
    src = tmp_path / "same.png"
    Image.new("RGB", (24, 24), (30, 40, 50)).save(src)
    apply_photometric_file(src, 55, extra=[src])
    # One jitter pass; file still valid RGB.
    im = Image.open(src)
    assert im.mode == "RGB"
    assert im.size == (24, 24)
