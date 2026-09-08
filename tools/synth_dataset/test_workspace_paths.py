"""workspace_paths: sandbox vs forbidden shared/datasets."""

from __future__ import annotations

from pathlib import Path

import pytest

from workspace_paths import (
    DATASETS_DIR,
    SHARED_DATASETS_ROOT,
    assert_not_shared_datasets,
    is_shared_datasets,
    require_train_coco,
)


def test_sandbox_is_not_shared() -> None:
    assert is_shared_datasets(DATASETS_DIR / "demo") is False
    assert is_shared_datasets(SHARED_DATASETS_ROOT / "raw" / "construction_safety") is True


def test_assert_rejects_raw() -> None:
    with pytest.raises(ValueError, match="must not be under"):
        assert_not_shared_datasets(SHARED_DATASETS_ROOT / "raw" / "x", what="dest")


def test_missing_dump_does_not_point_at_shared() -> None:
    with pytest.raises(FileNotFoundError, match="Do not look under") as exc:
        require_train_coco("definitely_missing_sandbox_name_xyz")
    assert "shared/datasets" in str(exc.value)
    assert str(Path("data/datasets") / "definitely_missing_sandbox_name_xyz") in str(
        exc.value
    ) or "data/datasets" in str(exc.value)
