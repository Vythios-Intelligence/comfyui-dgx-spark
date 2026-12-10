"""Campaign label policy: load, validate, and resolve against CLI flags.

The engine does not name classes. A missing policy reproduces today's
detector defaults. CLI flags that were actually passed beat the file.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SAM3_MAX = 100
SAM31_MAX = 200
_MERGE_TYPES = {"NMS", "NMM", "GREEDYNMM"}
_MERGE_METRICS = {"IOU", "IOS"}
_SOURCES = {"tiles", "full", "both"}

_TOP_KEYS = {"sam3", "sam31", "sahi", "merge", "classes", "negative_boxes"}
_NEGATIVE_KEYS = {"file_pattern", "class", "boxes"}
_DETECTOR_KEYS = {"detect_confidence", "keep_confidence", "max_detections"}
_SAHI_KEYS = {"slice_size", "overlap", "include_full", "mode"}
_SAHI_MODES = {"off", "always"}
_MERGE_KEYS = {"type", "metric", "threshold", "full_frame", "side_veto", "mask_ios", "mask_box"}
_MASK_BOXES = {"union", "winner", "sahi"}
_SIDE_VETO_KEYS = {"out", "max_iou", "min_length"}
_CLASS_KEYS = {
    "prompts",
    "sam3",
    "sam31",
    "merge",
    "geometry",
    "edge_confirm",
    "sources",
    "cut_guard",
    "votes",
    "vote_metric",
    "small_side",
    "small_score",
    "strip_iou",
    "tile_cover",
}
_VOTE_METRICS = {"IOU", "IOS"}
_GEOM_KEYS = {"aspect", "elongation", "area_frac", "solidity"}


@dataclass
class DetectorBlock:
    detect_confidence: float
    keep_confidence: float
    max_detections: int


@dataclass
class SideVeto:
    """Keep two boxes apart when the smaller one sticks out sideways.

    ``out`` is how far it may cross the larger box, as a fraction of its own
    extent on the larger box's short axis. ``max_iou`` is the pair IoU below
    which that crossing counts. ``min_length`` is the smaller box's extent on
    the larger box's long axis, as a fraction of the larger one.
    """

    out: float
    max_iou: float
    min_length: float


@dataclass
class MergeSpec:
    type: str
    metric: str
    threshold: float
    full_frame: bool = False
    side_veto: SideVeto | None = None
    mask_ios: float | None = None
    mask_box: str = "union"


@dataclass
class GeometrySpec:
    aspect: tuple[float, float] | None = None
    elongation: tuple[float, float] | None = None
    area_frac: tuple[float, float] | None = None
    solidity: tuple[float, float] | None = None


@dataclass
class ClassRule:
    detect_confidence: float
    keep_confidence: float
    max_detections: int
    prompts: tuple[str, ...] | None = None
    merge: MergeSpec | None = None
    geometry: GeometrySpec | None = None
    edge_confirm: bool = False
    sources: str = "tiles"
    cut_guard: bool = False
    votes: int = 1
    vote_metric: str = "IOU"
    small_side: float | None = None
    small_score: float | None = None
    strip_iou: float | None = None
    tile_cover: float | None = None


@dataclass
class NegativeBoxSet:
    """Full-frame pixel boxes for one class on files whose name contains ``file_pattern``."""

    file_pattern: str
    class_name: str
    boxes: tuple[tuple[float, float, float, float], ...]


@dataclass
class LabelPolicy:
    sam3: DetectorBlock
    sam31: DetectorBlock
    sahi_slice_size: int | None = None
    sahi_overlap: float | None = None
    sahi_include_full: bool | None = None
    sahi_mode: str | None = None
    merge: MergeSpec | None = None
    classes: dict[str, dict[str, Any]] = field(default_factory=dict)
    negative_boxes: tuple[NegativeBoxSet, ...] = ()
    path: str | None = None
    sha256: str | None = None


@dataclass
class ResolvedLabeling:
    detector: str
    use_sahi: bool
    slice_size: int
    overlap: float
    classes: dict[str, ClassRule]
    default_merge: MergeSpec
    full_frame_merge: bool
    include_full: bool
    sahi_mode: str
    warnings: list[str]
    policy_path: str | None
    policy_sha256: str | None
    negative_boxes: tuple[NegativeBoxSet, ...] = ()

    def rule(self, name: str) -> ClassRule:
        try:
            return self.classes[name]
        except KeyError as exc:
            raise KeyError(f"no resolved rule for class {name!r}") from exc

    def merge_for(self, name: str) -> MergeSpec | None:
        rule = self.rule(name)
        if rule.merge is not None:
            return rule.merge
        if self.use_sahi or self.full_frame_merge:
            return self.default_merge
        return None


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reject_unknown(raw: dict, allowed: set[str], where: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"unknown {where} key(s): {', '.join(unknown)}")


def _unit_float(value: Any, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where} must be a number") from exc
    if not 0.0 <= number <= 1.0:
        raise ValueError(f"{where} must be in [0, 1]")
    return number


def _max_detections(value: Any, *, limit: int, where: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{where} must be an integer") from exc
    if number == -1 or 1 <= number <= limit:
        return number
    raise ValueError(f"{where} must be -1 or 1..{limit}")


def _range_pair(value: Any, where: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{where} must be [lo, hi]")
    lo = float(value[0])
    hi = float(value[1])
    if lo > hi:
        raise ValueError(f"{where} lo {lo} > hi {hi}")
    return lo, hi


def _parse_side_veto(raw: Any, where: str) -> SideVeto:
    if not isinstance(raw, dict):
        raise ValueError(f"{where} must be an object")
    _reject_unknown(raw, _SIDE_VETO_KEYS, where)
    missing = [key for key in ("out", "max_iou", "min_length") if key not in raw]
    if missing:
        raise ValueError(f"{where} needs {', '.join(missing)}")
    return SideVeto(
        out=_unit_float(raw["out"], f"{where}.out"),
        max_iou=_unit_float(raw["max_iou"], f"{where}.max_iou"),
        min_length=_unit_float(raw["min_length"], f"{where}.min_length"),
    )


def _parse_merge(raw: dict, *, where: str, allow_full_frame: bool) -> MergeSpec:
    _reject_unknown(raw, _MERGE_KEYS if allow_full_frame else _MERGE_KEYS - {"full_frame"}, where)
    kind = str(raw.get("type", "NMS")).upper()
    metric = str(raw.get("metric", "IOU")).upper()
    if kind not in _MERGE_TYPES:
        raise ValueError(f"{where}.type must be one of {sorted(_MERGE_TYPES)}")
    if metric not in _MERGE_METRICS:
        raise ValueError(f"{where}.metric must be IOU or IOS")
    threshold = _unit_float(raw.get("threshold", 0.5), f"{where}.threshold")
    full_frame = bool(raw.get("full_frame", False)) if allow_full_frame else False
    side_veto = None
    if "side_veto" in raw:
        if allow_full_frame:
            raise ValueError(f"{where}.side_veto belongs on a class merge")
        if kind != "GREEDYNMM":
            raise ValueError(f"{where}.side_veto requires type GREEDYNMM")
        side_veto = _parse_side_veto(raw["side_veto"], f"{where}.side_veto")
    mask_ios = None
    if "mask_ios" in raw:
        if allow_full_frame:
            raise ValueError(f"{where}.mask_ios belongs on a class merge")
        if kind != "GREEDYNMM":
            raise ValueError(f"{where}.mask_ios requires type GREEDYNMM")
        mask_ios = _unit_float(raw["mask_ios"], f"{where}.mask_ios")
        if not 0.0 < mask_ios <= 1.0:
            raise ValueError(f"{where}.mask_ios must be in (0, 1]")
    mask_box = "union"
    if "mask_box" in raw:
        if mask_ios is None:
            raise ValueError(f"{where}.mask_box requires mask_ios")
        mask_box = str(raw["mask_box"])
        if mask_box not in _MASK_BOXES:
            raise ValueError(f"{where}.mask_box must be union, winner, or sahi")
    return MergeSpec(kind, metric, threshold, full_frame, side_veto, mask_ios, mask_box)


def _parse_geometry(raw: dict, where: str) -> GeometrySpec:
    _reject_unknown(raw, _GEOM_KEYS, where)
    spec = GeometrySpec()
    if "aspect" in raw:
        spec.aspect = _range_pair(raw["aspect"], f"{where}.aspect")
    if "elongation" in raw:
        spec.elongation = _range_pair(raw["elongation"], f"{where}.elongation")
    if "area_frac" in raw:
        spec.area_frac = _range_pair(raw["area_frac"], f"{where}.area_frac")
        if spec.area_frac[0] < 0.0 or spec.area_frac[1] > 1.0:
            raise ValueError(f"{where}.area_frac must stay in [0, 1]")
    if "solidity" in raw:
        spec.solidity = _range_pair(raw["solidity"], f"{where}.solidity")
        if spec.solidity[0] < 0.0 or spec.solidity[1] > 1.0:
            raise ValueError(f"{where}.solidity must stay in [0, 1]")
    return spec


def _parse_detector(raw: dict, *, limit: int, where: str) -> DetectorBlock:
    _reject_unknown(raw, _DETECTOR_KEYS, where)
    detect = _unit_float(raw.get("detect_confidence", 0.15 if limit == SAM3_MAX else 0.5), f"{where}.detect_confidence")
    keep = _unit_float(raw.get("keep_confidence", detect), f"{where}.keep_confidence")
    if keep < detect:
        raise ValueError(
            f"{where}: keep_confidence {keep} < detect_confidence {detect}"
        )
    cap = _max_detections(raw.get("max_detections", -1), limit=limit, where=f"{where}.max_detections")
    return DetectorBlock(detect, keep, cap)


def _default_policy() -> LabelPolicy:
    return LabelPolicy(
        sam3=DetectorBlock(0.15, 0.15, -1),
        sam31=DetectorBlock(0.5, 0.5, -1),
    )


def load_label_policy(path: Path | str, *, class_names: list[str] | None = None) -> LabelPolicy:
    """Load and validate a campaign file. ``class_names`` only affects warnings later."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"label policy not found: {path}")
    data = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("label policy must be a JSON object")
    _reject_unknown(data, _TOP_KEYS, "policy")
    policy = _default_policy()
    if "sam3" in data:
        if not isinstance(data["sam3"], dict):
            raise ValueError("policy.sam3 must be an object")
        policy.sam3 = _parse_detector(data["sam3"], limit=SAM3_MAX, where="sam3")
    if "sam31" in data:
        if not isinstance(data["sam31"], dict):
            raise ValueError("policy.sam31 must be an object")
        policy.sam31 = _parse_detector(data["sam31"], limit=SAM31_MAX, where="sam31")
    if "sahi" in data:
        sahi = data["sahi"]
        if not isinstance(sahi, dict):
            raise ValueError("policy.sahi must be an object")
        _reject_unknown(sahi, _SAHI_KEYS, "sahi")
        if "slice_size" in sahi:
            size = int(sahi["slice_size"])
            if size < 1:
                raise ValueError("sahi.slice_size must be >= 1")
            policy.sahi_slice_size = size
        if "overlap" in sahi:
            policy.sahi_overlap = _unit_float(sahi["overlap"], "sahi.overlap")
            if policy.sahi_overlap >= 1.0:
                raise ValueError("sahi.overlap must be in [0, 1)")
        if "include_full" in sahi:
            if not isinstance(sahi["include_full"], bool):
                raise ValueError("sahi.include_full must be true or false")
            policy.sahi_include_full = sahi["include_full"]
        if "mode" in sahi:
            mode = str(sahi["mode"])
            if mode not in _SAHI_MODES:
                raise ValueError("sahi.mode must be off or always")
            policy.sahi_mode = mode
    if "merge" in data:
        if not isinstance(data["merge"], dict):
            raise ValueError("policy.merge must be an object")
        policy.merge = _parse_merge(data["merge"], where="merge", allow_full_frame=True)
    classes = data.get("classes") or {}
    if not isinstance(classes, dict):
        raise ValueError("policy.classes must be an object")
    parsed_classes: dict[str, dict[str, Any]] = {}
    known = set(class_names or [])
    for name, raw in classes.items():
        if not isinstance(raw, dict):
            raise ValueError(f"classes.{name} must be an object")
        _reject_unknown(raw, _CLASS_KEYS, f"classes.{name}")
        entry: dict[str, Any] = {}
        if "prompts" in raw:
            prompts = raw["prompts"]
            if not isinstance(prompts, list) or not prompts:
                raise ValueError(f"classes.{name}.prompts must be a non-empty list")
            entry["prompts"] = tuple(str(item).strip() for item in prompts)
            if any(not item for item in entry["prompts"]):
                raise ValueError(f"classes.{name}.prompts has an empty phrase")
        for block_name, limit in (("sam3", SAM3_MAX), ("sam31", SAM31_MAX)):
            if block_name in raw:
                if not isinstance(raw[block_name], dict):
                    raise ValueError(f"classes.{name}.{block_name} must be an object")
                entry[block_name] = _parse_detector(
                    raw[block_name], limit=limit, where=f"classes.{name}.{block_name}"
                )
        if "merge" in raw:
            if not isinstance(raw["merge"], dict):
                raise ValueError(f"classes.{name}.merge must be an object")
            entry["merge"] = _parse_merge(
                raw["merge"], where=f"classes.{name}.merge", allow_full_frame=False
            )
        if "geometry" in raw:
            if not isinstance(raw["geometry"], dict):
                raise ValueError(f"classes.{name}.geometry must be an object")
            entry["geometry"] = _parse_geometry(raw["geometry"], f"classes.{name}.geometry")
        if "edge_confirm" in raw:
            entry["edge_confirm"] = bool(raw["edge_confirm"])
        if "sources" in raw:
            sources = str(raw["sources"])
            if sources not in _SOURCES:
                raise ValueError(
                    f"classes.{name}.sources must be tiles, full, or both"
                )
            entry["sources"] = sources
        if "cut_guard" in raw:
            if not isinstance(raw["cut_guard"], bool):
                raise ValueError(f"classes.{name}.cut_guard must be true or false")
            entry["cut_guard"] = raw["cut_guard"]
        merge = entry.get("merge")
        if (
            entry.get("cut_guard")
            and isinstance(merge, MergeSpec)
            and merge.side_veto is not None
        ):
            raise ValueError(
                f"classes.{name}: side_veto and cut_guard are set together"
            )
        if (
            entry.get("cut_guard")
            and isinstance(merge, MergeSpec)
            and merge.mask_ios is not None
        ):
            raise ValueError(
                f"classes.{name}: mask_ios and cut_guard are set together"
            )
        if "votes" in raw:
            try:
                votes = int(raw["votes"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"classes.{name}.votes must be an integer") from exc
            if votes < 1:
                raise ValueError(f"classes.{name}.votes must be >= 1")
            entry["votes"] = votes
        if "vote_metric" in raw:
            metric = str(raw["vote_metric"]).upper()
            if metric not in _VOTE_METRICS:
                raise ValueError(f"classes.{name}.vote_metric must be IOU or IOS")
            entry["vote_metric"] = metric
        if ("small_side" in raw) != ("small_score" in raw):
            raise ValueError(
                f"classes.{name}: small_side and small_score are set together"
            )
        if "small_side" in raw:
            side = float(raw["small_side"])
            score = _unit_float(raw["small_score"], f"classes.{name}.small_score")
            if side <= 0:
                raise ValueError(f"classes.{name}.small_side must be > 0")
            entry["small_side"] = side
            entry["small_score"] = score
        if "strip_iou" in raw:
            entry["strip_iou"] = _unit_float(
                raw["strip_iou"], f"classes.{name}.strip_iou"
            )
        if "tile_cover" in raw:
            entry["tile_cover"] = _unit_float(
                raw["tile_cover"], f"classes.{name}.tile_cover"
            )
        parsed_classes[str(name)] = entry
        if known and str(name) not in known:
            entry["_unknown_class"] = True
    policy.classes = parsed_classes
    policy.negative_boxes = _parse_negative_boxes(data.get("negative_boxes"))
    policy.path = str(src)
    policy.sha256 = file_sha256(src)
    return policy


def _parse_negative_boxes(raw: Any) -> tuple[NegativeBoxSet, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("negative_boxes must be a list")
    parsed: list[NegativeBoxSet] = []
    for index, item in enumerate(raw):
        where = f"negative_boxes[{index}]"
        if not isinstance(item, dict):
            raise ValueError(f"{where} must be an object")
        _reject_unknown(item, _NEGATIVE_KEYS, where)
        pattern = str(item.get("file_pattern") or "").strip()
        class_name = str(item.get("class") or "").strip()
        if not pattern or not class_name:
            raise ValueError(f"{where} needs file_pattern and class")
        boxes_raw = item.get("boxes")
        if not isinstance(boxes_raw, list) or not boxes_raw:
            raise ValueError(f"{where}.boxes must be a non-empty list")
        boxes: list[tuple[float, float, float, float]] = []
        for box_index, box in enumerate(boxes_raw):
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise ValueError(f"{where}.boxes[{box_index}] must be x1,y1,x2,y2")
            x1, y1, x2, y2 = (float(v) for v in box)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"{where}.boxes[{box_index}] is empty")
            boxes.append((x1, y1, x2, y2))
        parsed.append(
            NegativeBoxSet(pattern, class_name, tuple(boxes))
        )
    return tuple(parsed)


def negative_boxes_in_image(
    regions: tuple[NegativeBoxSet, ...],
    *,
    filename: str,
    class_name: str,
    window: tuple[float, float, float, float] | None = None,
) -> list[dict[str, float]]:
    """Pixel boxes for ``SAM3BBoxCollector`` in this image.

    ``window`` is this image's rectangle inside the full frame. Tiles that
    miss the box get nothing. Coordinates are full-frame pixels when
    ``window`` is omitted.
    """
    found: list[dict[str, float]] = []
    for region in regions:
        if region.class_name != class_name or region.file_pattern not in filename:
            continue
        for box in region.boxes:
            clipped = box if window is None else _clip_to_window(box, window)
            if clipped is None:
                continue
            x1, y1, x2, y2 = clipped
            found.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
    return found


def _clip_to_window(
    box: tuple[float, float, float, float],
    window: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    ax1, ay1, ax2, ay2 = box
    x0, y0, x1, y1 = window
    ix1, iy1 = max(ax1, x0), max(ay1, y0)
    ix2, iy2 = min(ax2, x1), min(ay2, y1)
    if ix2 - ix1 < 1.0 or iy2 - iy1 < 1.0:
        return None
    return (ix1 - x0, iy1 - y0, ix2 - x0, iy2 - y0)


def _overlay_detector(
    base: DetectorBlock,
    override: DetectorBlock | None,
) -> DetectorBlock:
    if override is None:
        return DetectorBlock(base.detect_confidence, base.keep_confidence, base.max_detections)
    return DetectorBlock(
        override.detect_confidence,
        override.keep_confidence,
        override.max_detections,
    )


def resolve_labeling(
    policy: LabelPolicy | None,
    *,
    class_names: list[str],
    detector: str,
    use_sahi: bool,
    confidence: float,
    max_detections: int,
    slice_size: int,
    overlap: float,
    match_threshold: float,
    include_full: bool,
    explicit: set[str] | None = None,
    sahi_mode: str | None = None,
) -> ResolvedLabeling:
    """CLI flags in ``explicit`` beat the file, which beats today's defaults.

    ``confidence`` / ``max_detections`` / slice args are the CLI values.
    They apply only when the matching name is in ``explicit``, unless there
    is no policy file: then they are the run.
    """
    if detector not in ("sam3", "sam31"):
        raise ValueError(f"unknown detector {detector!r}")
    flags = set(explicit or [])
    warnings: list[str] = []
    base = _default_policy()
    full_frame = False
    default_merge = MergeSpec("NMS", "IOU", float(match_threshold), False)
    resolved_slice = int(slice_size)
    resolved_overlap = float(overlap)

    if policy is not None:
        block = policy.sam31 if detector == "sam31" else policy.sam3
        base_detect = block.detect_confidence
        base_keep = block.keep_confidence
        base_max = block.max_detections
        if policy.merge is not None:
            default_merge = MergeSpec(
                policy.merge.type,
                policy.merge.metric,
                policy.merge.threshold,
                policy.merge.full_frame,
            )
            full_frame = bool(policy.merge.full_frame)
            if "match_threshold" not in flags:
                default_merge = MergeSpec(
                    default_merge.type,
                    default_merge.metric,
                    default_merge.threshold,
                    full_frame,
                )
        if policy.sahi_slice_size is not None and "slice_size" not in flags:
            resolved_slice = int(policy.sahi_slice_size)
        if policy.sahi_overlap is not None and "overlap" not in flags:
            resolved_overlap = float(policy.sahi_overlap)
        for name, entry in policy.classes.items():
            if entry.get("_unknown_class") or (
                class_names and name not in class_names
            ):
                warnings.append(
                    f"policy class {name!r} is not in this ontology"
                )
    else:
        base_detect = float(confidence)
        base_keep = float(confidence)
        base_max = int(max_detections)

    if "confidence" in flags or policy is None:
        if "confidence" in flags:
            base_detect = float(confidence)
    if "max_detections" in flags or policy is None:
        if "max_detections" in flags:
            limit = SAM31_MAX if detector == "sam31" else SAM3_MAX
            base_max = _max_detections(
                max_detections, limit=limit, where="--sam3-max-detections"
            )
    if "slice_size" in flags or policy is None:
        if "slice_size" in flags:
            resolved_slice = int(slice_size)
    if "overlap" in flags or policy is None:
        if "overlap" in flags:
            resolved_overlap = float(overlap)
    if "match_threshold" in flags or policy is None:
        if "match_threshold" in flags or policy is None or policy.merge is None:
            default_merge = MergeSpec(
                default_merge.type,
                default_merge.metric,
                float(match_threshold) if ("match_threshold" in flags or policy is None) else default_merge.threshold,
                full_frame,
            )

    resolved_include = bool(include_full)
    if (
        policy is not None
        and policy.sahi_include_full is not None
        and "include_full" not in flags
    ):
        resolved_include = bool(policy.sahi_include_full)

    if "sahi_mode" in flags and sahi_mode:
        resolved_mode = str(sahi_mode)
    elif use_sahi:
        resolved_mode = "always"
    elif policy is not None and policy.sahi_mode:
        resolved_mode = policy.sahi_mode
    else:
        resolved_mode = "off"
    if resolved_mode not in _SAHI_MODES:
        raise ValueError("sahi.mode must be off or always")

    classes: dict[str, ClassRule] = {}
    for name in class_names:
        detect = base_detect
        keep = base_keep
        cap = base_max
        prompts = None
        merge = None
        geometry = None
        edge = False
        sources = "both" if resolved_include else "tiles"
        cut_guard = False
        votes = 1
        vote_metric = "IOU"
        small_side = None
        small_score = None
        strip_iou = None
        tile_cover = None
        entry = (policy.classes.get(name) if policy is not None else None) or {}
        block = entry.get(detector)
        if isinstance(block, DetectorBlock):
            detect = block.detect_confidence
            keep = block.keep_confidence
            cap = block.max_detections
        if "prompts" in entry:
            prompts = tuple(entry["prompts"])
            if detector == "sam31" and any("," in phrase for phrase in prompts):
                raise ValueError(
                    f"classes.{name}.prompts contains a comma; "
                    "SAM 3.1 splits prompts on commas"
                )
        if "merge" in entry:
            merge = entry["merge"]
        if "geometry" in entry:
            geometry = entry["geometry"]
        if "edge_confirm" in entry:
            edge = bool(entry["edge_confirm"])
        if "sources" in entry:
            sources = str(entry["sources"])
        if "cut_guard" in entry:
            cut_guard = bool(entry["cut_guard"])
        if "votes" in entry:
            votes = int(entry["votes"])
        if "vote_metric" in entry:
            vote_metric = str(entry["vote_metric"])
        if "small_side" in entry:
            small_side = float(entry["small_side"])
            small_score = float(entry["small_score"])
        if "strip_iou" in entry:
            strip_iou = float(entry["strip_iou"])
        if "tile_cover" in entry:
            tile_cover = float(entry["tile_cover"])
        if "confidence" in flags:
            detect = float(confidence)
            if detect > keep:
                warnings.append(
                    f"{name}: --sam3-confidence {detect} is above keep {keep}; "
                    "keep raised to match"
                )
                keep = detect
        if "max_detections" in flags:
            cap = base_max
        if keep < detect:
            raise ValueError(
                f"classes.{name}: keep_confidence {keep} < detect_confidence {detect}"
            )
        classes[name] = ClassRule(
            detect_confidence=detect,
            keep_confidence=keep,
            max_detections=cap,
            prompts=prompts,
            merge=merge,
            geometry=geometry,
            edge_confirm=edge,
            sources=sources,
            cut_guard=cut_guard,
            votes=votes,
            vote_metric=vote_metric,
            small_side=small_side,
            small_score=small_score,
            strip_iou=strip_iou,
            tile_cover=tile_cover,
        )

    negatives = () if policy is None else policy.negative_boxes
    if negatives and detector != "sam3":
        warnings.append(
            "negative_boxes apply only on the SAM3 path; this run ignores them"
        )
        negatives = ()

    return ResolvedLabeling(
        detector=detector,
        use_sahi=bool(use_sahi),
        slice_size=resolved_slice,
        overlap=resolved_overlap,
        classes=classes,
        default_merge=default_merge,
        full_frame_merge=full_frame,
        include_full=resolved_include,
        sahi_mode=resolved_mode,
        warnings=warnings,
        policy_path=None if policy is None else policy.path,
        policy_sha256=None if policy is None else policy.sha256,
        negative_boxes=negatives,
    )


def resolved_to_dict(resolved: ResolvedLabeling) -> dict[str, Any]:
    """JSON snapshot stored on ``run_meta`` so apply can refuse a looser file."""

    def merge_dict(spec: MergeSpec | None) -> dict | None:
        if spec is None:
            return None
        payload = {
            "type": spec.type,
            "metric": spec.metric,
            "threshold": spec.threshold,
            "full_frame": spec.full_frame,
        }
        if spec.side_veto is not None:
            payload["side_veto"] = {
                "out": spec.side_veto.out,
                "max_iou": spec.side_veto.max_iou,
                "min_length": spec.side_veto.min_length,
            }
        if spec.mask_ios is not None:
            payload["mask_ios"] = spec.mask_ios
            payload["mask_box"] = spec.mask_box
        return payload

    def geom_dict(spec: GeometrySpec | None) -> dict | None:
        if spec is None:
            return None
        out: dict[str, Any] = {}
        if spec.aspect is not None:
            out["aspect"] = list(spec.aspect)
        if spec.elongation is not None:
            out["elongation"] = list(spec.elongation)
        if spec.area_frac is not None:
            out["area_frac"] = list(spec.area_frac)
        if spec.solidity is not None:
            out["solidity"] = list(spec.solidity)
        return out

    classes = {}
    for name, rule in resolved.classes.items():
        classes[name] = {
            "detect_confidence": rule.detect_confidence,
            "keep_confidence": rule.keep_confidence,
            "max_detections": rule.max_detections,
            "prompts": None if rule.prompts is None else list(rule.prompts),
            "merge": merge_dict(rule.merge),
            "geometry": geom_dict(rule.geometry),
            "edge_confirm": rule.edge_confirm,
            "sources": rule.sources,
            "cut_guard": rule.cut_guard,
            "votes": rule.votes,
            "vote_metric": rule.vote_metric,
            "small_side": rule.small_side,
            "small_score": rule.small_score,
            "strip_iou": rule.strip_iou,
            "tile_cover": rule.tile_cover,
        }
    return {
        "detector": resolved.detector,
        "use_sahi": resolved.use_sahi,
        "sahi_mode": resolved.sahi_mode,
        "slice_size": resolved.slice_size,
        "overlap": resolved.overlap,
        "include_full": resolved.include_full,
        "full_frame_merge": resolved.full_frame_merge,
        "default_merge": merge_dict(resolved.default_merge),
        "classes": classes,
        "policy_path": resolved.policy_path,
        "policy_sha256": resolved.policy_sha256,
        "negative_boxes": [
            {
                "file_pattern": region.file_pattern,
                "class": region.class_name,
                "boxes": [list(box) for box in region.boxes],
            }
            for region in resolved.negative_boxes
        ],
    }


def assert_not_looser(
    parent: dict[str, Any],
    resolved: ResolvedLabeling,
    *,
    raw_sources: set[str],
) -> None:
    """Fail when the new policy asks for boxes the parent run never detected."""
    snap = parent.get("resolved") or {}
    parent_classes = snap.get("classes") or {}
    reasons: list[str] = []
    if bool(snap.get("use_sahi")) != bool(resolved.use_sahi):
        reasons.append("sahi on/off differs from the parent run")
    if resolved.use_sahi:
        if int(resolved.slice_size) != int(snap.get("slice_size", resolved.slice_size)):
            reasons.append("slice_size changed")
        if abs(float(resolved.overlap) - float(snap.get("overlap", resolved.overlap))) > 1e-9:
            reasons.append("overlap changed")
    for name, rule in resolved.classes.items():
        old = parent_classes.get(name)
        if old is None:
            continue
        old_detect = float(old["detect_confidence"])
        if rule.detect_confidence < old_detect - 1e-9:
            reasons.append(
                f"{name}: detect_confidence {rule.detect_confidence} "
                f"< parent {old_detect}"
            )
        if rule.keep_confidence < old_detect - 1e-9:
            reasons.append(
                f"{name}: keep_confidence {rule.keep_confidence} "
                f"< parent detect {old_detect}"
            )
        old_max = int(old["max_detections"])
        if old_max > 0 and (rule.max_detections < 0 or rule.max_detections > old_max):
            reasons.append(
                f"{name}: max_detections {rule.max_detections} exceeds parent {old_max}"
            )
        old_prompts = old.get("prompts")
        new_prompts = None if rule.prompts is None else list(rule.prompts)
        if old_prompts != new_prompts:
            reasons.append(f"{name}: prompts differ from the parent run")
        if rule.sources in ("full", "both") and "full" not in raw_sources and rule.sources != old.get("sources"):
            if old.get("sources") == "tiles" and "full" not in raw_sources:
                reasons.append(f"{name}: sources asks for full frames the run did not detect")
    if reasons:
        raise ValueError("policy is looser than the parent run: " + "; ".join(reasons))
