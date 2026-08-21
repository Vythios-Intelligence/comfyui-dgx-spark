"""Re-export YOLO→Roboflow COCO from shared synth_annotations (SoT)."""

from __future__ import annotations

import sys
from pathlib import Path

_SHARED_SRC = Path("/srv/vythios/shared/projects/gomez/synth_annotations/src")
if _SHARED_SRC.is_dir() and str(_SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(_SHARED_SRC))

from synth_annotations.from_yolo import (  # noqa: E402
    collect_yolo_pairs,
    export_staging_coco,
    pairs_to_coco,
)

__all__ = ["collect_yolo_pairs", "export_staging_coco", "pairs_to_coco"]
