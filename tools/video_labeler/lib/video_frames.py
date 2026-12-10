"""Sample video frames and paint the box masks the tracker starts from.

No Comfy import. Decoding uses PyAV. A sampled index is the frame the
tracker sees; ``source_index`` is the frame in the original file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SampledFrame:
    index: int
    source_index: int
    time_s: float
    path: Path
    width: int
    height: int
    pts_ms: int = 0


@dataclass(frozen=True)
class DecodedVideo:
    name: str
    source_fps: float
    fps: float
    width: int
    height: int
    frames: tuple[SampledFrame, ...]


def sample_source_indices(n_frames: int, source_fps: float, target_fps: float) -> list[int]:
    """Source-frame indexes kept when resampling ``source_fps`` down to ``target_fps``.

    The cursor starts at 0 and steps by ``source_fps / target_fps``. Indexes
    are unique and increasing. A target at or above the source rate keeps
    every frame.
    """
    if n_frames <= 0:
        return []
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("fps must be positive")
    if target_fps >= source_fps:
        return list(range(n_frames))
    step = float(source_fps) / float(target_fps)
    out: list[int] = []
    cursor = 0.0
    last = -1
    while cursor < n_frames:
        idx = int(cursor)
        if idx != last and idx < n_frames:
            out.append(idx)
            last = idx
        cursor += step
    if not out:
        return [0]
    return out


def keyframe_every_for(fps: float, seconds: float) -> int:
    """Decoded-frame gap for a keyframe every ``seconds`` of the clip clock."""
    if fps <= 0 or seconds <= 0:
        raise ValueError("fps and seconds must be positive")
    return max(1, int(round(float(seconds) * float(fps))))


def clip_duration_s(n_frames: int, fps: float) -> float:
    """Length of a constant-rate clip from its decoded frame count."""
    if n_frames < 1 or fps <= 0:
        raise ValueError("duration needs frames and a positive fps")
    return float(n_frames) / float(fps)


def assert_clip_duration(seconds: float, *, minimum: float, maximum: float) -> None:
    """Refuse a clip outside the standard range. Online is where it gets trimmed."""
    if minimum < 0 or maximum < minimum:
        raise ValueError("duration bounds are inverted")
    if seconds < minimum or seconds > maximum:
        raise SystemExit(
            f"clip is {seconds:.2f}s; the standard accepts {minimum:g}–{maximum:g}s. "
            "Trim it in Online."
        )


def keyframe_positions(n_frames: int, every: int) -> list[int]:
    """Sampled-frame indexes that SAHI labels. Always includes the last frame."""
    if n_frames <= 0:
        return []
    if every < 1:
        raise ValueError("keyframe interval must be >= 1")
    positions = list(range(0, n_frames, every))
    if positions[-1] != n_frames - 1:
        positions.append(n_frames - 1)
    return positions


def chunk_spans(keyframes: list[int]) -> list[tuple[int, int]]:
    """Inclusive spans. Neighbors share the border frame."""
    if not keyframes:
        return []
    if len(keyframes) == 1:
        return [(keyframes[0], keyframes[0])]
    return [(keyframes[i], keyframes[i + 1]) for i in range(len(keyframes) - 1)]


def paint_box_mask(path: Path, width: int, height: int, xyxy: tuple[int, int, int, int]) -> None:
    """White rectangle on black. ``xyxy`` is exclusive on the right and bottom."""
    if width < 1 or height < 1:
        raise ValueError("mask needs a positive frame size")
    x0, y0, x1, y1 = (int(v) for v in xyxy)
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    if x1 > x0 and y1 > y0:
        arr[y0:y1, x0:x1] = 255
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, "RGB").save(path)


def paint_seed_mask(
    path: Path,
    width: int,
    height: int,
    xyxy: tuple[int, int, int, int],
    mask: Image.Image | None,
) -> str:
    """Person mask when ``mask`` covers this frame. Otherwise the box rectangle.

    The red channel is what ``ImageToMask`` reads. Background inside the box
    stays black, so the tracker does not treat it as the object.
    """
    if mask is not None and mask.size == (width, height):
        gray = mask.convert("L")
        if gray.getextrema()[1] > 127:
            rgb = Image.merge("RGB", (gray, gray, gray))
            path.parent.mkdir(parents=True, exist_ok=True)
            rgb.save(path)
            return "mask"
    paint_box_mask(path, width, height, xyxy)
    return "rectangle"


def crop_seed_mask(
    src: Path,
    dest: Path,
    width: int,
    height: int,
    xyxy: tuple[int, int, int, int],
) -> None:
    """Keep the mask pixels inside the box. The streak outside goes black.

    The next chunk starts from this image. An empty crop falls back to the
    rectangle of the box so the tracker still has a seed.
    """
    with Image.open(src) as image:
        rgb = image.convert("RGB")
    x0, y0, x1, y1 = (int(v) for v in xyxy)
    x0 = max(0, min(width, x0))
    x1 = max(0, min(width, x1))
    y0 = max(0, min(height, y0))
    y1 = max(0, min(height, y1))
    if rgb.size != (width, height) or x1 <= x0 or y1 <= y0:
        paint_box_mask(dest, width, height, (x0, y0, x1, y1))
        return
    arr = np.asarray(rgb)
    kept = np.zeros_like(arr)
    kept[y0:y1, x0:x1] = arr[y0:y1, x0:x1]
    if int(kept.max()) <= 127:
        paint_box_mask(dest, width, height, (x0, y0, x1, y1))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(kept, "RGB").save(dest)


def _stream_fps(stream) -> float:
    rate = stream.average_rate or stream.base_rate
    if rate is None or float(rate) <= 0:
        return 30.0
    return float(rate)


def _frame_count(path: Path, stream, fps: float) -> int:
    if stream.frames:
        return int(stream.frames)
    if stream.duration is not None and stream.time_base is not None:
        seconds = float(stream.duration * stream.time_base)
        if seconds > 0:
            return max(1, int(round(seconds * fps)))
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        return sum(1 for _ in container.decode(video))


def _pts_ms(frame, source_index: int, source_fps: float) -> tuple[float, int]:
    if frame.pts is not None and frame.time_base is not None:
        when = float(frame.pts * frame.time_base)
    elif frame.time is not None:
        when = float(frame.time)
    else:
        when = source_index / source_fps
    return when, int(round(when * 1000.0))


def _save_frame(frame, dest: Path) -> tuple[int, int]:
    image = frame.to_image().convert("RGB")
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest, quality=95)
    return image.size


def decode_video(path: Path, dest_dir: Path, *, fps: float | None) -> DecodedVideo:
    """Write JPEGs ``<stem>_f000000.jpg``.

    ``fps=None`` keeps every frame the container yields. A positive ``fps``
    downsamples from the source rate. Each frame carries ``pts_ms``.
    """
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(src)
    if fps is not None and fps <= 0:
        raise ValueError("fps must be positive")
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem
    with av.open(str(src)) as container:
        stream = container.streams.video[0]
        source_fps = _stream_fps(stream)
        if fps is None:
            saved_native: list[SampledFrame] = []
            for source_index, frame in enumerate(container.decode(stream)):
                out = dest_dir / f"{stem}_f{source_index:06d}.jpg"
                width, height = _save_frame(frame, out)
                when, pts_ms = _pts_ms(frame, source_index, source_fps)
                saved_native.append(
                    SampledFrame(
                        index=source_index,
                        source_index=source_index,
                        time_s=when,
                        path=out,
                        width=width,
                        height=height,
                        pts_ms=pts_ms,
                    )
                )
            frames = tuple(saved_native)
            output_fps = source_fps
        else:
            n_frames = _frame_count(src, stream, source_fps)
            wanted = set(sample_source_indices(n_frames, source_fps, fps))
            order = sample_source_indices(n_frames, source_fps, fps)
            saved: dict[int, SampledFrame] = {}
            sampled_at = 0
            for source_index, frame in enumerate(container.decode(stream)):
                if source_index not in wanted or source_index in saved:
                    if source_index > max(wanted, default=-1):
                        break
                    continue
                out = dest_dir / f"{stem}_f{sampled_at:06d}.jpg"
                width, height = _save_frame(frame, out)
                when, pts_ms = _pts_ms(frame, source_index, source_fps)
                saved[source_index] = SampledFrame(
                    index=sampled_at,
                    source_index=source_index,
                    time_s=when,
                    path=out,
                    width=width,
                    height=height,
                    pts_ms=pts_ms,
                )
                sampled_at += 1
                if sampled_at == len(order):
                    break
            frames = tuple(saved[i] for i in order if i in saved)
            output_fps = float(fps) if fps < source_fps else source_fps
    if not frames:
        raise RuntimeError(f"no frames decoded from {src}")
    frames = tuple(
        SampledFrame(
            index=i,
            source_index=frame.source_index,
            time_s=frame.time_s,
            path=frame.path,
            width=frame.width,
            height=frame.height,
            pts_ms=frame.pts_ms,
        )
        for i, frame in enumerate(frames)
    )
    return DecodedVideo(
        name=stem,
        source_fps=source_fps,
        fps=output_fps,
        width=frames[0].width,
        height=frames[0].height,
        frames=frames,
    )
