"""Qwen multiangle camera patch helpers (no Comfy dependency).

The LoRA only understands three distance tokens (slider is quantized):
  zoom < 2  → wide shot
  2 ≤ zoom < 6 → medium shot  (node default is 5)
  zoom ≥ 6  → close-up

Generation samples yaw/pitch as CCTV poses and zoom in the safe band with a
far prior (smaller subject). ``0,5,8`` is only the measure-zoom token probe,
not a distance grid.
"""

from __future__ import annotations

import hashlib
from typing import Any

# Canonical LoRA distance tokens used by the measure / saturate loops.
ZOOM_WIDE = 0.0
ZOOM_MEDIUM = 5.0
ZOOM_CLOSE = 8.0
DEFAULT_MEASURE_ZOOMS = (ZOOM_WIDE, ZOOM_MEDIUM, ZOOM_CLOSE)

# coco default: sample [min, max], never the wide token. u**POWER piles mass
# toward far/medium (smaller subject) with a close-up tail — not COCO-S fill.
ZOOM_SAFE_MIN = 2.0
ZOOM_SAFE_MAX = 8.0
ZOOM_STABLE = ZOOM_MEDIUM
ZOOM_FAR_POWER = 2.0

DEFAULT_N_VIEWS = 5

# CCTV-ish pitch (degrees). Mostly downward, a little look-up variance.
PITCH_CCTV_LO = -22.0
PITCH_CCTV_HI = 8.0
PITCH_STABLE = 0.0

# Legacy judge-retry pitches when someone still wants the widget-then-list path.
RETRY_VERTICALS = (-15.0, 15.0, -8.0, 8.0)

CameraCell = tuple[float, float | None, float | None]


def zoom_token(zoom: float) -> str:
    """Map slider value to the LoRA distance phrase."""
    z = float(zoom)
    if z < 2.0:
        return "wide"
    if z < 6.0:
        return "medium"
    return "close"


def parse_float_list(raw: str | None) -> list[float]:
    """Parse a comma-separated float list; empty / None → []."""
    if raw is None:
        return []
    out: list[float] = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


def parse_angles_arg(raw: str | None) -> list[float] | None:
    """None / empty / ``random`` → sample yaws. Else a closed yaw list."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() == "random":
        return None
    out = parse_float_list(s)
    return out or None


def _unit(seed0: int, cell_i: int, tag: str) -> float:
    blob = f"{int(seed0)}:{int(cell_i)}:{tag}".encode()
    n = int.from_bytes(hashlib.sha256(blob).digest()[:8], "big")
    return n / float((1 << 64) - 1)


def fmt_cam_num(v: float) -> str:
    """Filename token: 5, 5.5, m15 (−15)."""
    x = float(v)
    if x == int(x):
        n = int(x)
        return f"m{abs(n)}" if n < 0 else str(n)
    return f"{x:g}".replace("-", "m")


def parse_cam_num(raw: str) -> float:
    s = str(raw).strip()
    if s.startswith("m") and len(s) > 1 and (s[1].isdigit() or s[1] == "."):
        return -float(s[1:])
    return float(s)


def camera_grid(
    angles: list[float],
    zooms: list[float] | None = None,
    verticals: list[float] | None = None,
) -> list[CameraCell]:
    """Cartesian product yaw × zoom × pitch.

    ``zooms=None`` / empty → ``zoom`` is None in the cell (caller samples).
    Same for ``verticals``.
    """
    if not angles:
        return []
    zlist: list[float | None] = (
        [None] if zooms is None or len(zooms) == 0 else [float(z) for z in zooms]
    )
    vlist: list[float | None] = (
        [None]
        if verticals is None or len(verticals) == 0
        else [float(v) for v in verticals]
    )
    return [
        (float(a), z, v) for a in angles for z in zlist for v in vlist
    ]


def view_filename(
    angle: float,
    seed: int,
    suffix: str,
    *,
    zoom: float | None = None,
    vertical: float | None = None,
) -> str:
    """Stable SaveImage basename for a camera view."""
    bits = [f"angle_{int(angle):03d}"]
    if zoom is not None:
        bits.append(f"zoom_{fmt_cam_num(float(zoom))}")
    if vertical is not None:
        bits.append(f"pitch_{fmt_cam_num(float(vertical))}")
    bits.append(f"seed_{int(seed)}")
    return "_".join(bits) + suffix


def cell_seed(seed0: int, cell_i: int, attempt: int = 0) -> int:
    """Reproducible per-cell sampler seed (``--seed`` is the RNG seed)."""
    blob = f"{int(seed0)}:{int(cell_i)}:{int(attempt)}:qwen-cell".encode()
    n = int.from_bytes(hashlib.sha256(blob).digest()[:4], "big") % (2**31 - 2)
    return n + 1


def retry_vertical(
    attempt: int, grid_vertical: float | None
) -> float | None:
    """Keep cartesian pitch; otherwise leave widget on attempt 0, then RETRY_VERTICALS."""
    if grid_vertical is not None:
        return float(grid_vertical)
    if attempt <= 0:
        return None
    return float(RETRY_VERTICALS[(attempt - 1) % len(RETRY_VERTICALS)])


def _clamp_safe_zoom(z: float) -> float:
    return round(min(ZOOM_SAFE_MAX, max(float(z), ZOOM_SAFE_MIN)), 2)


def sample_yaw(seed0: int, cell_i: int, n_views: int) -> float:
    """Stratified jitter over 360° so n views cover the circle without a closed lattice."""
    n = max(int(n_views), 1)
    u = _unit(seed0, int(cell_i), "qwen-yaw")
    return round(((float(cell_i) + u) / n) * 360.0 % 360.0, 1)


def sample_yaws(seed0: int, n_views: int) -> list[float]:
    n = max(int(n_views), 1)
    return [sample_yaw(seed0, i, n) for i in range(n)]


def resolve_yaws(
    angles: list[float] | None,
    seed0: int,
    n_views: int = DEFAULT_N_VIEWS,
) -> list[float]:
    if angles:
        return [float(a) for a in angles]
    return sample_yaws(seed0, n_views)


def sample_zoom(
    seed0: int,
    cell_i: int,
    *,
    lo: float = ZOOM_SAFE_MIN,
    hi: float = ZOOM_SAFE_MAX,
    power: float = ZOOM_FAR_POWER,
) -> float:
    """Far-biased sample in [lo, hi]; floor at 2 so the LoRA never sees wide.

    ``u ** power`` (power>1) puts more mass near ``lo`` (medium-far, smaller
    subject) with a close-up tail. Still only two LoRA tokens in this band.
    """
    lo = max(float(lo), ZOOM_SAFE_MIN)
    hi = max(float(hi), lo)
    u = _unit(seed0, int(cell_i), "qwen-zoom")
    t = u ** float(power)
    return _clamp_safe_zoom(lo + t * (hi - lo))


def retry_zoom(attempt: int, z0: float) -> float:
    """Pull a sampled zoom toward the stable medium token on judge retries.

    attempt 0 keeps z0; each retry halves the gap to 5 (attempt ≥ 2 lands on 5).
    Never returns a wide token.
    """
    z0 = _clamp_safe_zoom(z0)
    if int(attempt) <= 0:
        return z0
    t = min(1.0, float(attempt) * 0.5)
    return _clamp_safe_zoom(z0 + (ZOOM_STABLE - z0) * t)


def resolve_cell_zoom(
    grid_zoom: float | None,
    seed0: int,
    cell_i: int,
    attempt: int = 0,
) -> float:
    """Sticky cartesian ``--zooms``; else far-prior sample and lerp toward 5 on retry."""
    if grid_zoom is not None:
        return float(grid_zoom)
    return retry_zoom(attempt, sample_zoom(seed0, cell_i))


def _clamp_pitch(p: float) -> float:
    return round(min(PITCH_CCTV_HI, max(float(p), PITCH_CCTV_LO)), 1)


def sample_pitch(seed0: int, yaw: float) -> float:
    """Deterministic CCTV pitch for a yaw so cartesian zooms share the same pitch."""
    key = int(round(float(yaw) * 10.0))
    u = _unit(seed0, key, "qwen-pitch")
    return _clamp_pitch(PITCH_CCTV_LO + u * (PITCH_CCTV_HI - PITCH_CCTV_LO))


def retry_pitch(attempt: int, p0: float) -> float:
    """Pull sampled pitch toward 0 on judge retries (attempt ≥ 2 lands on 0)."""
    p0 = float(p0)
    if int(attempt) <= 0:
        return round(p0, 1)
    t = min(1.0, float(attempt) * 0.5)
    return round(p0 + (PITCH_STABLE - p0) * t, 1)


def resolve_cell_pitch(
    grid_pitch: float | None,
    seed0: int,
    yaw: float,
    attempt: int = 0,
) -> float:
    """Sticky cartesian ``--vertical-angles``; else sample CCTV pitch, lerp to 0."""
    if grid_pitch is not None:
        return float(grid_pitch)
    return retry_pitch(attempt, sample_pitch(seed0, yaw))


def patch_camera(
    prompt: dict[str, Any],
    mc_id: str,
    *,
    horizontal_angle: float,
    zoom: float | None = None,
    vertical_angle: float | None = None,
) -> dict[str, Any]:
    """Patch QwenMultiangleCameraNode inputs in-place; return the inputs dict.

    ``zoom=None`` / ``vertical_angle=None`` leave those workflow widgets untouched.
    """
    node = prompt[mc_id]
    inputs = node.setdefault("inputs", {})
    inputs["horizontal_angle"] = float(horizontal_angle)
    if zoom is not None:
        if "zoom" not in inputs:
            raise KeyError(
                f"QwenMultiangleCameraNode {mc_id!r} has no 'zoom' input; "
                f"have={sorted(inputs)}"
            )
        inputs["zoom"] = float(zoom)
    if vertical_angle is not None:
        if "vertical_angle" not in inputs:
            raise KeyError(
                f"QwenMultiangleCameraNode {mc_id!r} has no 'vertical_angle' input; "
                f"have={sorted(inputs)}"
            )
        inputs["vertical_angle"] = float(vertical_angle)
    return inputs
