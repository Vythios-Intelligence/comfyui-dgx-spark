"""CI: copy_paste + fake coco never write valid/ or test/ under out-root."""

from __future__ import annotations

from pathlib import Path

import pytest

from copy_paste import main as copy_paste_main
from test_copy_paste import _tiny_dump
from workspace_paths import (
    FORBIDDEN_OUTPUT_SPLITS,
    assert_no_forbidden_output_splits,
    has_forbidden_output_split,
)


def test_has_forbidden_output_split_helper() -> None:
    assert has_forbidden_output_split("run/yolo/labels/train/a.txt") is False
    assert has_forbidden_output_split("run/valid/labels/a.txt") is True
    assert has_forbidden_output_split("run/test/images/a.png") is True
    assert has_forbidden_output_split(Path("coco/images/train.jpg")) is False


def test_copy_paste_and_fake_coco_are_train_only(tmp_path: Path, fake_comfy, monkeypatch) -> None:
    """Neither copy_paste nor ``_run_coco_one`` emit valid/ or test/ splits."""
    real_mkdir = Path.mkdir

    def guarded_mkdir(self: Path, *args, **kwargs):
        if has_forbidden_output_split(self):
            raise AssertionError(f"mkdir forbidden split path: {self}")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", guarded_mkdir)

    _, images_dir = _tiny_dump(tmp_path)
    out_root = tmp_path / "synth_out"
    rc = copy_paste_main(
        [
            str(images_dir),
            "--label-mode",
            "pasted-only",
            "--out-root",
            str(out_root),
            "--run-id",
            "cp_train_only",
            "--target",
            "widget:S",
            "--grow-target",
            "2",
            "--no-photometric",
        ]
    )
    assert rc == 0
    assert_no_forbidden_output_splits(out_root)

    rc2, run_dir, _ = fake_comfy["run_one"](
        run_id="coco_train_only", n_views=1, seed=3, photometric=False
    )
    assert rc2 == 0
    assert_no_forbidden_output_splits(run_dir)
    assert (run_dir / "yolo" / "labels" / "train").is_dir()
    assert not (run_dir / "yolo" / "labels" / "valid").exists()
    assert not (run_dir / "yolo" / "labels" / "test").exists()
    for p in run_dir.rglob("*"):
        rel = p.relative_to(run_dir)
        assert not any(seg in FORBIDDEN_OUTPUT_SPLITS for seg in rel.parts), rel


def test_assert_no_forbidden_output_splits_raises(tmp_path: Path) -> None:
    bad = tmp_path / "run" / "valid" / "x.txt"
    bad.parent.mkdir(parents=True)
    bad.write_text("x", encoding="utf-8")
    with pytest.raises(AssertionError, match="valid"):
        assert_no_forbidden_output_splits(tmp_path / "run")
