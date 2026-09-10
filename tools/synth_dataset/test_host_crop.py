"""Tests for host-crop box mapping (no Comfy)."""

from lib.host_crop import (
    host_boxes_largest_first,
    map_yolo_crop_to_full,
    pad_clamp_xyxy,
    yolo_to_xyxy_px,
)


def test_roundtrip_center_box_on_crop():
    # Full 100×100; host is the left half. Crop is exactly that half.
    crop = (0, 0, 50, 100)
    # A box in the centre of the crop (crop-normalized)
    ncx, ncy, nw, nh = map_yolo_crop_to_full(0.5, 0.5, 0.4, 0.2, crop, 100, 100)
    # Centre of left half → full cx=0.25
    assert abs(ncx - 0.25) < 1e-6
    assert abs(ncy - 0.5) < 1e-6
    assert abs(nw - 0.2) < 1e-6  # 0.4 * 50 / 100
    assert abs(nh - 0.2) < 1e-6


def test_pad_clamp_stays_inside():
    x0, y0, x1, y1 = pad_clamp_xyxy(0, 0, 10, 10, 100, 100, pad_frac=0.15, min_px=4)
    assert x0 == 0 and y0 == 0
    assert x1 <= 100 and y1 <= 100
    assert x1 > 10 and y1 > 10


def test_yolo_to_xyxy_px():
    x0, y0, x1, y1 = yolo_to_xyxy_px(0.5, 0.5, 0.5, 1.0, 200, 100)
    assert abs(x0 - 50) < 1e-6
    assert abs(x1 - 150) < 1e-6
    assert abs(y0 - 0) < 1e-6
    assert abs(y1 - 100) < 1e-6


def test_largest_first_cap():
    boxes = [(0.2, 0.2, 0.1, 0.1), (0.5, 0.5, 0.4, 0.4), (0.8, 0.8, 0.2, 0.2)]
    out = host_boxes_largest_first(boxes, max_n=2)
    assert len(out) == 2
    assert out[0][2] * out[0][3] >= out[1][2] * out[1][3]
