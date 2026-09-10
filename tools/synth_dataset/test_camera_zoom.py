"""Tests for camera zoom patch helpers (no Comfy)."""

from __future__ import annotations

from lib.camera_zoom import (
    DEFAULT_MEASURE_ZOOMS,
    PITCH_CCTV_HI,
    PITCH_CCTV_LO,
    PITCH_STABLE,
    RETRY_VERTICALS,
    ZOOM_SAFE_MAX,
    ZOOM_SAFE_MIN,
    ZOOM_STABLE,
    camera_grid,
    cell_seed,
    fmt_cam_num,
    parse_angles_arg,
    parse_float_list,
    patch_camera,
    resolve_cell_pitch,
    resolve_cell_zoom,
    resolve_yaws,
    retry_pitch,
    retry_vertical,
    retry_zoom,
    sample_pitch,
    sample_yaws,
    sample_zoom,
    view_filename,
    zoom_token,
)


def test_zoom_token_quantizes_to_three():
    assert zoom_token(0) == "wide"
    assert zoom_token(1.9) == "wide"
    assert zoom_token(2) == "medium"
    assert zoom_token(5) == "medium"
    assert zoom_token(5.9) == "medium"
    assert zoom_token(6) == "close"
    assert zoom_token(8) == "close"


def test_default_measure_zooms_are_lora_tokens():
    assert tuple(zoom_token(z) for z in DEFAULT_MEASURE_ZOOMS) == (
        "wide",
        "medium",
        "close",
    )


def test_parse_float_list():
    assert parse_float_list("0,5,8") == [0.0, 5.0, 8.0]
    assert parse_float_list(None) == []
    assert parse_float_list("") == []
    assert parse_float_list(" 72 , 144 ") == [72.0, 144.0]


def test_parse_angles_arg_random_vs_list():
    assert parse_angles_arg(None) is None
    assert parse_angles_arg("") is None
    assert parse_angles_arg("random") is None
    assert parse_angles_arg("Random") is None
    assert parse_angles_arg("0,72,144") == [0.0, 72.0, 144.0]


def test_camera_grid_omit_zooms_leaves_none():
    assert camera_grid([0.0, 72.0], None) == [
        (0.0, None, None),
        (72.0, None, None),
    ]
    assert camera_grid([0.0], []) == [(0.0, None, None)]


def test_camera_grid_cartesian():
    g = camera_grid([0.0, 90.0], [0.0, 5.0])
    assert g == [
        (0.0, 0.0, None),
        (0.0, 5.0, None),
        (90.0, 0.0, None),
        (90.0, 5.0, None),
    ]


def test_camera_grid_with_verticals():
    g = camera_grid([0.0], [5.0], [-15.0, 0.0])
    assert g == [(0.0, 5.0, -15.0), (0.0, 5.0, 0.0)]


def test_view_filename_with_and_without_zoom():
    assert view_filename(0, 1000, ".jpg") == "angle_000_seed_1000.jpg"
    assert view_filename(72, 1001, ".png", zoom=5) == "angle_072_zoom_5_seed_1001.png"
    assert view_filename(0, 1, ".jpg", zoom=5.5) == "angle_000_zoom_5.5_seed_1.jpg"
    assert (
        view_filename(0, 9, ".png", zoom=0, vertical=-15)
        == "angle_000_zoom_0_pitch_m15_seed_9.png"
    )


def test_fmt_cam_num_signed():
    assert fmt_cam_num(-15) == "m15"
    assert fmt_cam_num(0) == "0"


def test_cell_seed_stable_and_varies():
    a = cell_seed(1000, 0, 0)
    b = cell_seed(1000, 0, 0)
    c = cell_seed(1000, 0, 1)
    d = cell_seed(1000, 1, 0)
    assert a == b
    assert a != c
    assert a != d


def test_retry_vertical_widget_then_list():
    assert retry_vertical(0, None) is None
    assert retry_vertical(1, None) == RETRY_VERTICALS[0]
    assert retry_vertical(2, None) == RETRY_VERTICALS[1]
    assert retry_vertical(9, -12.0) == -12.0


def test_sample_zoom_in_safe_band_never_wide():
    seen = [sample_zoom(1000, i) for i in range(64)]
    assert min(seen) >= ZOOM_SAFE_MIN
    assert max(seen) <= ZOOM_SAFE_MAX
    assert all(zoom_token(z) != "wide" for z in seen)
    assert len(set(seen)) > 1


def test_sample_zoom_far_prior_prefers_medium():
    xs = [sample_zoom(7, i) for i in range(200)]
    xs.sort()
    median = xs[len(xs) // 2]
    close_rate = sum(1 for z in xs if z >= 6.0) / len(xs)
    assert median < ZOOM_STABLE
    assert close_rate < 0.35


def test_sample_zoom_deterministic_and_varies_by_cell():
    assert sample_zoom(1000, 0) == sample_zoom(1000, 0)
    assert sample_zoom(1000, 0) != sample_zoom(1000, 1)
    assert sample_zoom(1000, 0) != sample_zoom(1001, 0)


def test_sample_yaws_cover_circle_not_lattice():
    yaws = sample_yaws(1000, 5)
    assert len(yaws) == 5
    assert all(0.0 <= y < 360.0 for y in yaws)
    assert yaws == sample_yaws(1000, 5)
    assert yaws != [0.0, 72.0, 144.0, 216.0, 288.0]
    assert yaws == sorted(yaws)
    assert resolve_yaws([90.0, 180.0], 1000, 5) == [90.0, 180.0]


def test_sample_pitch_cctv_band():
    ps = [sample_pitch(1000, yaw) for yaw in (0.0, 40.0, 91.2, 300.0)]
    assert all(PITCH_CCTV_LO <= p <= PITCH_CCTV_HI for p in ps)
    assert sample_pitch(1000, 40.0) == sample_pitch(1000, 40.0)
    assert sample_pitch(1000, 40.0) != sample_pitch(1000, 41.0)


def test_retry_pitch_lerps_toward_zero():
    assert retry_pitch(0, -22.0) == -22.0
    assert retry_pitch(1, -22.0) == -11.0
    assert retry_pitch(2, -22.0) == PITCH_STABLE


def test_resolve_cell_pitch_cartesian_sticky():
    assert resolve_cell_pitch(-15.0, 1000, 0.0, 2) == -15.0
    p0 = resolve_cell_pitch(None, 1000, 33.3, 0)
    p2 = resolve_cell_pitch(None, 1000, 33.3, 2)
    assert PITCH_CCTV_LO <= p0 <= PITCH_CCTV_HI
    assert p2 == PITCH_STABLE


def test_retry_zoom_lerps_toward_medium_never_wide():
    assert retry_zoom(0, 8.0) == 8.0
    assert retry_zoom(1, 8.0) == 6.5
    assert retry_zoom(2, 8.0) == ZOOM_STABLE
    assert retry_zoom(9, 2.0) == ZOOM_STABLE
    assert retry_zoom(0, 0.0) >= ZOOM_SAFE_MIN
    assert zoom_token(retry_zoom(0, 0.0)) != "wide"


def test_resolve_cell_zoom_cartesian_sticky():
    assert resolve_cell_zoom(0.0, 1000, 0, 0) == 0.0
    assert resolve_cell_zoom(0.0, 1000, 0, 2) == 0.0
    z0 = resolve_cell_zoom(None, 1000, 3, 0)
    z2 = resolve_cell_zoom(None, 1000, 3, 2)
    assert ZOOM_SAFE_MIN <= z0 <= ZOOM_SAFE_MAX
    assert z2 == ZOOM_STABLE
    assert zoom_token(z0) != "wide"


def test_patch_camera_yaw_only_leaves_zoom():
    prompt = {
        "9": {
            "class_type": "QwenMultiangleCameraNode",
            "inputs": {
                "horizontal_angle": 10,
                "vertical_angle": 0,
                "zoom": 5.0,
            },
        }
    }
    patch_camera(prompt, "9", horizontal_angle=72)
    assert prompt["9"]["inputs"]["horizontal_angle"] == 72.0
    assert prompt["9"]["inputs"]["zoom"] == 5.0


def test_patch_camera_sets_zoom():
    prompt = {
        "9": {
            "class_type": "QwenMultiangleCameraNode",
            "inputs": {
                "horizontal_angle": 0,
                "vertical_angle": 0,
                "zoom": 5.0,
            },
        }
    }
    patch_camera(prompt, "9", horizontal_angle=0, zoom=0)
    assert prompt["9"]["inputs"]["zoom"] == 0.0


def test_patch_camera_missing_zoom_raises():
    prompt = {
        "9": {
            "class_type": "QwenMultiangleCameraNode",
            "inputs": {"horizontal_angle": 0},
        }
    }
    try:
        patch_camera(prompt, "9", horizontal_angle=0, zoom=8)
    except KeyError as exc:
        assert "zoom" in str(exc)
    else:
        raise AssertionError("expected KeyError for missing zoom input")
