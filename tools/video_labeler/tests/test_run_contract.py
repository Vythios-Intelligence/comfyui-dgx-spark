"""Run id formula and the check that runs before a run is published."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lib.workbench_run import check_annotate_run, workbench_run_id

FIXTURE = Path(__file__).parent / "fixtures" / "run_ids.json"


def test_package_imports_without_synth_dataset():
    assert not any("synth_dataset" in item for item in sys.path)
    import lib.workbench_run as workbench_run
    import video_label  # noqa: F401

    assert "synth_dataset" not in Path(workbench_run.__file__).read_text(encoding="utf-8")
    assert not any(name.startswith("tools.synth_dataset") for name in sys.modules)


def test_run_id_matches_the_shared_fixture():
    for row in json.loads(FIXTURE.read_text(encoding="utf-8")):
        assert workbench_run_id(row["video_id"], row["classes"], row["floor"]) == row["run_id"]


def _run(frames, classes=("person",), floor=0.3):
    return {
        "width": 100,
        "height": 80,
        "model": {"classes": list(classes)},
        "frames": frames,
    }


def _row(track_id=1, class_id=0, score=0.5, box=(1, 1, 10, 10)):
    x1, y1, x2, y2 = box
    return [class_id, score, x1, y1, x2, y2, track_id]


def test_a_good_run_passes():
    record = _run([
        {"f": 0, "d": [_row(1), _row(2, box=(20, 20, 40, 40))]},
        {"f": 1, "d": []},
    ])
    assert check_annotate_run(record, floor=0.3) == []


def test_run_check_rejects_the_listed_failures():
    good = {"f": 0, "d": [_row()]}
    cases = [
        _run([{"f": 0, "d": []}, {"f": 2, "d": []}]),
        _run([{"f": 0, "d": [_row(box=(0, 0, 120, 10))]}]),
        _run([{"f": 0, "d": [_row(track_id=0)]}]),
        _run([{"f": 0, "d": [_row(track_id=-3)]}]),
        _run([{"f": 0, "d": [_row(1), _row(1, box=(20, 20, 30, 30))]}]),
        _run([{"f": 0, "d": [_row(class_id=4)]}]),
    ]
    for record in cases:
        assert check_annotate_run(record, floor=0.3), record
    assert check_annotate_run(_run([good]), floor=0.3) == []
