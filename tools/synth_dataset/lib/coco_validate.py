"""Re-export COCO validate from shared synth_annotations (SoT)."""

from __future__ import annotations

import sys
from pathlib import Path

_SHARED_SRC = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
if _SHARED_SRC.is_dir() and str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from synth_annotations.validate import validate_coco, validate_coco_file  # noqa: E402

__all__ = ["validate_coco", "validate_coco_file"]
