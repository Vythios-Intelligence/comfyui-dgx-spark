"""Carry track ids across SAHI keyframes.

A chunk tracks from one keyframe up to the next. On the shared border
frame a SAHI box that matches the tracker keeps that tracker's box and
takes the new SAHI score. A SAHI box with no match opens a track.
Ids stay inside one class.

Matching is greedy by score. A stronger box claims a track first, so a
weaker box can only extend a track that no stronger box claimed.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackBox:
    class_id: int
    x: float
    y: float
    w: float
    h: float
    score: float
    tier: str = "policy"

    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.w, self.y + self.h)


def iou_xyxy(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def stitch_ids(
    prev: list[tuple[int, TrackBox]] | None,
    boxes: list[TrackBox],
    iou_thr: float,
    next_id: int,
) -> tuple[list[int], int]:
    """Global id for each box in ``boxes``. Unmatched boxes take a fresh id.

    ``prev`` is ``(global_id, box)`` from the tracker on the border frame.
    Boxes are claimed strongest first. Each one takes the free same-class
    track with the highest IoU at or above ``iou_thr``. A weaker box never
    takes a track a stronger box already claimed, and it does extend a
    track that every stronger box missed.
    """
    if iou_thr <= 0:
        raise ValueError("stitch IoU must be positive")
    n_next = len(boxes)
    gids: list[int | None] = [None] * n_next
    if prev and n_next:
        best_iou = []
        for new in boxes:
            top = 0.0
            for _gid, old in prev:
                if old.class_id != new.class_id:
                    continue
                top = max(top, iou_xyxy(old.xyxy(), new.xyxy()))
            best_iou.append(top)
        # Same score: the box that fits a track better goes first, so a
        # perfect overlap beats a partial one instead of list order.
        order = sorted(
            range(n_next),
            key=lambda j: (-float(boxes[j].score), -best_iou[j], j),
        )
        taken: set[int] = set()
        for j in order:
            new = boxes[j]
            choice = None
            choice_iou = 0.0
            for i, (_gid, old) in enumerate(prev):
                if i in taken or old.class_id != new.class_id:
                    continue
                overlap = iou_xyxy(old.xyxy(), new.xyxy())
                if overlap < iou_thr:
                    continue
                if choice is None or overlap > choice_iou:
                    choice = i
                    choice_iou = overlap
            if choice is not None:
                taken.add(choice)
                gids[j] = int(prev[choice][0])
    for j in range(n_next):
        if gids[j] is None:
            gids[j] = next_id
            next_id += 1
    return [int(g) for g in gids], next_id


def seed_order(boxes: list[TrackBox]) -> list[int]:
    """Indexes of ``boxes`` with the stronger score first. Ties keep list order."""
    return sorted(range(len(boxes)), key=lambda i: (-float(boxes[i].score), i))


def track_group_size(mode: str, *, limit: int = 64) -> int:
    """How many seeds share one ``SAM3_VideoTrack`` call.

    ``joint`` is one call (up to ``limit``). ``isolated`` is one seed per
    call. ``grouped:K`` is K seeds per call, strongest first.
    """
    text = str(mode).strip().lower()
    if text == "joint":
        return limit
    if text == "isolated":
        return 1
    if text.startswith("grouped:"):
        raw = text.split(":", 1)[1]
        try:
            size = int(raw)
        except ValueError as exc:
            raise ValueError(f"track mode {mode!r} needs an integer group size") from exc
        if size < 1 or size > limit:
            raise ValueError(f"grouped size must be 1..{limit}")
        return size
    raise ValueError(f"track mode {mode!r} is not joint, isolated, or grouped:K")


def confirmed_keyframe_boxes(
    sahi_boxes: list[TrackBox],
    gids: list[int],
    prev: list[tuple[int, TrackBox]] | None,
    fresh: set[int] | None = None,
) -> list[TrackBox]:
    """Tracker geometry when the id was still following. SAHI geometry otherwise.

    The score and the tier stay with the SAHI box. That is the confirmation
    at this keyframe. The first keyframe has no tracker box. ``fresh`` holds
    ids whose box was dropped after a jump, so the keyframe puts that id back
    on the new detection instead of the box the tracker left behind.
    """
    if len(gids) != len(sahi_boxes):
        raise ValueError("keyframe ids and boxes differ")
    resumed = fresh or set()
    prev_by_gid = {gid: box for gid, box in (prev or [])}
    chosen: list[TrackBox] = []
    for gid, box in zip(gids, sahi_boxes):
        old = prev_by_gid.get(int(gid))
        if old is None or int(gid) in resumed:
            chosen.append(box)
            continue
        chosen.append(
            TrackBox(box.class_id, old.x, old.y, old.w, old.h, box.score, box.tier)
        )
    return chosen


def boxes_for_frame(
    is_keyframe: bool,
    keyframe_boxes: list[TrackBox],
    tracked_boxes: list[TrackBox | None],
) -> list[TrackBox | None]:
    """Non-keyframe frames keep the tracker. Keyframe calls use ``confirmed_keyframe_boxes``."""
    if is_keyframe:
        return list(keyframe_boxes)
    return list(tracked_boxes)


# Each edge may move outward by this fraction of its own side in one step.
# Width uses the width, height uses the height, so a tall person cannot
# swallow the neighbor in a single frame.
_EDGE = 0.20
# A hole cannot buy more than this fraction of growth on one edge.
_EDGE_CAP = 0.50
# Translation budget: this fraction of the short frame side, per second.
_MOTION_PER_SECOND = 0.5
# A gap cannot buy more travel than this fraction of the short frame side.
_MOTION_CAP = 0.5


def track_margin(
    ref: TrackBox,
    *,
    frame_w: int,
    frame_h: int,
    fps: float,
    gap: int,
) -> float:
    """Pixels the box may translate since it was last accepted.

    This is the walk budget, not the size budget. It is a fraction of the
    short frame side per second, so a 7 fps clip and a 60 fps clip get the
    same physical travel. ``gap`` is the number of frames since the previous
    sample. A run of bad frames stays at one step: only a hole widens it.
    ``ref`` is unused; the size limit lives on each edge of the box.
    """
    del ref
    rate = float(fps) if fps and float(fps) > 1e-3 else 30.0
    short = float(min(int(frame_w), int(frame_h)))
    if short < 1:
        short = 1.0
    steps = max(1, int(gap))
    return min(_MOTION_PER_SECOND * short / rate * steps, _MOTION_CAP * short)


def _shift_and_grow(d_near: float, d_far: float) -> tuple[float, float, float]:
    """Split edge motion into a shift and outward growth on each edge.

    ``d_near`` and ``d_far`` are how far those edges moved outward. A walk
    moves both edges the same direction. Growth on one edge is what covers
    the neighbor or the pole.
    """
    if d_near < 0.0 and d_far > 0.0:
        shift = min(-d_near, d_far)
    elif d_near > 0.0 and d_far < 0.0:
        shift = -min(d_near, -d_far)
    else:
        shift = 0.0
    return shift, d_near + shift, d_far - shift


def _translated(ref: TrackBox, new: TrackBox, shift_x: float, shift_y: float) -> TrackBox:
    """Previous size, moved by the walk both edges share."""
    return TrackBox(
        new.class_id,
        ref.x + shift_x,
        ref.y + shift_y,
        ref.w,
        ref.h,
        new.score,
        new.tier,
    )


def clamp_track_box(
    ref: TrackBox,
    new: TrackBox,
    *,
    frame_w: int,
    frame_h: int,
    fps: float,
    gap: int,
) -> tuple[TrackBox | None, bool]:
    """Follow a walk. Keep the previous size when an edge stretches. Drop a jump.

    The left and right edges may each grow by 20% of the width, and the top
    and bottom by 20% of the height. The walk is the motion both edges share,
    not the center of a box that grew onto the neighbor. Within the walk
    budget the new box is kept, including a real change of size. If an edge
    grows past 20%, the box moves by that walk and keeps the previous width
    and height, and it becomes the reference so the next frame can take
    another step. A frame that only widens stays on the previous box. A walk
    past the budget is not drawn: the reference stays, and the caller drops
    the box until the next keyframe.
    """
    travel = track_margin(ref, frame_w=frame_w, frame_h=frame_h, fps=fps, gap=gap)
    steps = max(1, int(gap))
    edge = min(_EDGE * steps, _EDGE_CAP)
    grow_x = edge * max(float(ref.w), 1.0)
    grow_y = edge * max(float(ref.h), 1.0)
    nx0, ny0, nx1, ny1 = new.xyxy()
    nx0 = max(0.0, min(float(nx0), float(frame_w)))
    nx1 = max(0.0, min(float(nx1), float(frame_w)))
    ny0 = max(0.0, min(float(ny0), float(frame_h)))
    ny1 = max(0.0, min(float(ny1), float(frame_h)))
    if nx1 - nx0 < 1.0 or ny1 - ny0 < 1.0:
        return None, False
    shift_x, grow_l, grow_r = _shift_and_grow(ref.x - nx0, nx1 - (ref.x + ref.w))
    shift_y, grow_t, grow_b = _shift_and_grow(ref.y - ny0, ny1 - (ref.y + ref.h))
    if abs(shift_x) > travel + 0.5 or abs(shift_y) > travel + 0.5:
        return None, False
    grows = (
        grow_l <= grow_x + 0.5
        and grow_r <= grow_x + 0.5
        and grow_t <= grow_y + 0.5
        and grow_b <= grow_y + 0.5
    )
    if grows:
        return new, True
    return _translated(ref, new, shift_x, shift_y), True


def _same_place(a: TrackBox, b: TrackBox) -> bool:
    return a.x == b.x and a.y == b.y and a.w == b.w and a.h == b.h


def clamp_series(
    series: list[TrackBox | None],
    reference: TrackBox,
    *,
    frame_w: int,
    frame_h: int,
    fps: float,
) -> tuple[list[TrackBox | None], int, TrackBox, bool]:
    """Clamp tracker frames after the keyframe.

    Returns the published series, how many frames were changed, the last
    accepted box, and whether the track was still dropped at the end. The id
    stitch uses that box. A walk within the budget moves the reference, so
    the next frame is judged from where the person went. A frame that only
    widens is published as the previous box. A jump past the budget publishes
    nothing and leaves the reference where it was. Index 0 stays as the
    tracker saw it. The budget widens only across a hole. ``lost`` is true
    when the series ends on a jump, so the next keyframe can take the new
    detection for that id.
    """
    ref = reference
    last_seen = 0
    out: list[TrackBox | None] = []
    cut = 0
    following = True
    for local, box in enumerate(series):
        if local == 0 or box is None:
            out.append(box)
            continue
        published, accepted = clamp_track_box(
            ref,
            box,
            frame_w=frame_w,
            frame_h=frame_h,
            fps=fps,
            gap=local - last_seen,
        )
        last_seen = local
        if published is None or not accepted or not _same_place(published, box):
            cut += 1
        if published is None:
            following = False
        elif accepted:
            ref = published
            following = True
        out.append(published)
    return out, cut, ref, not following


# A box this small, relative to the short side of the frame, is not a person
# when it also sits on the frame border. At 1080p the limit is 54 px. A person
# cut by the frame in a lobby is several times that.
_SLIVER = 0.05


def is_border_sliver(box: TrackBox, frame_w: int, frame_h: int) -> bool:
    """True for a tiny box glued to the frame edge.

    The long side is compared with the short side of the frame, so a 480p
    clip and a 4K clip use the same rule. A small person away from the edge
    is kept.
    """
    short = float(min(int(frame_w), int(frame_h)))
    if short < 1:
        return False
    if max(float(box.w), float(box.h)) >= _SLIVER * short:
        return False
    edge = 2.0
    x1 = float(box.x) + float(box.w)
    y1 = float(box.y) + float(box.h)
    return (
        float(box.x) <= edge
        or float(box.y) <= edge
        or x1 >= float(frame_w) - edge
        or y1 >= float(frame_h) - edge
    )


def without_border_slivers(
    boxes: list[TrackBox],
    frame_w: int,
    frame_h: int,
) -> tuple[list[TrackBox], int]:
    """Drop edge slivers before they can open a track."""
    kept = [box for box in boxes if not is_border_sliver(box, frame_w, frame_h)]
    return kept, len(boxes) - len(kept)


def split_groups(items: list, size: int) -> list[list]:
    if size < 1:
        raise ValueError("group size must be >= 1")
    return [items[i : i + size] for i in range(0, len(items), size)]
