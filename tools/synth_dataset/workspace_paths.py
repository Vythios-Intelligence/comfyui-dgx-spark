"""Workspace sandbox paths for the dataset-augmentation loop.

The bot writes under ``<repo>/data/``. ``/srv/vythios/shared/datasets`` is
out of scope (including ``raw/``). Promote to raw is a human decision.
"""

from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
DATA_ROOT = REPO_ROOT / "data"
DATASETS_DIR = DATA_ROOT / "datasets"
EXPORTS_DIR = DATA_ROOT / "exports"
SYNTH_RUNS_DIR = DATA_ROOT / "synth_runs"
ANNOTATIONS_FILENAME = "_annotations.coco.json"

# Training SoT lives here. The loop never lists, reads, or writes it.
SHARED_DATASETS_ROOT = Path("/srv/vythios/shared/datasets")


def is_under(path: Path, root: Path) -> bool:
    try:
        path.expanduser().resolve().relative_to(root.expanduser().resolve())
        return True
    except (ValueError, OSError):
        return False


def is_shared_datasets(path: Path | str) -> bool:
    """True if ``path`` is under ``/srv/vythios/shared/datasets``."""
    return is_under(Path(path), SHARED_DATASETS_ROOT)


def assert_not_shared_datasets(path: Path | str, *, what: str = "path") -> Path:
    resolved = Path(path).expanduser().resolve()
    if is_shared_datasets(resolved):
        raise ValueError(
            f"{what} must not be under {SHARED_DATASETS_ROOT}: {resolved}. "
            "Use data/datasets/<name> in this repo. Promote to raw/ is human-only."
        )
    return resolved


def dataset_dir(name: str) -> Path:
    return DATASETS_DIR / name


def train_annotations(name: str) -> Path:
    return dataset_dir(name) / "train" / ANNOTATIONS_FILENAME


def require_train_coco(name: str) -> Path:
    """Return the sandbox train JSON or raise FileNotFoundError.

    Does not search shared/datasets.
    """
    path = train_annotations(name)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing {path}. Drop a Roboflow COCO dump in "
            f"{dataset_dir(name)}/ and retry. Do not look under {SHARED_DATASETS_ROOT}."
        )
    return path


# Synth / staging runs must never emit valid/ or test/ splits (train-only).
FORBIDDEN_OUTPUT_SPLITS = frozenset({"valid", "test"})


def has_forbidden_output_split(path: Path | str) -> bool:
    """True if any path segment is a forbidden split name (``valid`` / ``test``)."""
    return any(part in FORBIDDEN_OUTPUT_SPLITS for part in Path(path).parts)


def assert_no_forbidden_output_splits(root: Path | str) -> None:
    """Walk ``root`` and raise if any path uses a ``valid/`` or ``test/`` split."""
    root_p = Path(root)
    if not root_p.exists():
        return
    bad = sorted(
        p for p in root_p.rglob("*") if has_forbidden_output_split(p.relative_to(root_p))
    )
    if bad:
        sample = ", ".join(str(p.relative_to(root_p)) for p in bad[:8])
        raise AssertionError(
            f"forbidden valid/ or test/ under {root_p}: {sample}"
            + (" …" if len(bad) > 8 else "")
        )
