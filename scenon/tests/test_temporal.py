"""Motion paths, synthetic temporal faults and a real Forward+ archive."""
from copy import deepcopy
from hashlib import sha256
import json
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from scenon.create import temporal
from scenon.create.temporal import (
    build_motion_tracks, compute_micro_pan_metrics, compute_walk_glide_metrics, evaluate_temporal,
)
from scenon.creation.construct import World
from scenon.delivery import build
from scenon.tests.test_genshin_delivery import _require_godot, forward_plus_device, godot, settings


@pytest.mark.parametrize("configured", ["", "nonexistent-godot-binary"])
def test_unavailable_godot_skips(monkeypatch, configured):
    monkeypatch.setenv("GODOT", configured)
    with pytest.raises(pytest.skip.Exception, match="Godot"):
        _require_godot()


@pytest.fixture(scope="module")
def forward_plus(godot, forward_plus_device, tmp_path_factory):
    root = tmp_path_factory.mktemp("temporal")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", str(root))
        w = World("genshin")
        with w.group("Floor"):
            w.box([0, -.1, 0], [7, .2, 7], "e2c398", "wood")
        with w.group("Walls"):
            w.box([0, 1.6, -3], [7, 3.2, .2], "fff2d8")
            for x in (-3.4, 3.4):
                w.box([x, 1.6, 0], [.2, 3.2, 6], "fff2d8")
        for uid, x in [("Seat", -1.2), ("Twin", 1.2)]:
            with w.group(uid, at=(x, 0, -1.7)):
                w.box([0, .23, 0], [.9, .46, .8], "d5a674", "wood")
                w.box([0, .54, 0], [.9, .16, .8], "89c9bd", "fabric", r=.2)
                w.box([0, .94, -.33], [.9, .64, .14], "89c9bd", "fabric", r=.2)
        w.save(root/"source", **dict(settings(), ambient=.75, size=[640, 360]))
        build.deliver(root/"source", root/"delivered", "genshin", godot)
        yield root/"delivered"


def test_forward_plus_archive_gpu(godot, forward_plus, tmp_path, monkeypatch):
    capture = temporal._capture

    def check_motion(*args):
        frames = capture(*args)
        # A stale readback would repeat the warmed-up first pose at index 1.
        assert all(not np.array_equal(a, b) for a, b in zip(frames, frames[1:]))
        return frames

    monkeypatch.setattr(temporal, "_capture", check_motion)
    archive = forward_plus / "Game.zip"
    before = sha256(archive.read_bytes()).digest()
    report = evaluate_temporal(forward_plus, tmp_path, godot, size=(320, 180))
    assert sha256(archive.read_bytes()).digest() == before
    assert report["passed"] is True and report["failures"] == [], report["failures"]
    assert report["godot_version"] and report["rendering_device"]
    assert report["capture_cadence"] == "consecutive_frames"
    assert report["warmup_frames"] == 14 and report["settle_frames_per_pose"] == 0
    assert [t["frame_count"] for t in report["tracks"].values()] == [12, 8]
    assert json.loads((tmp_path/"temporal_report.json").read_text()) == report
    assert (tmp_path/"temporal_strip.png").stat().st_size > 0


@pytest.mark.parametrize("fallback,walk_m", [(False, 2.7), (True, .57), (True, None)])
def test_tracks_are_centered_and_preserve_pitch(fallback, walk_m):
    config = settings()
    player = config["player"]
    player.update(feet=[-1., .05, 2.], at=[2., 1.7, -2.])
    if walk_m is None:
        del player["walk_m"]
    else:
        player["walk_m"] = walk_m
    view = dict(eye=[.1, 2., .3], at=[-1., .5, .1], up=[.1, .9, 0], fov=47)
    config["views"] = [] if fallback else [view]
    original = deepcopy(config)
    tracks = build_motion_tracks(config)
    assert tracks == build_motion_tracks(config) and config == original
    assert set(tracks) == {"walk_glide", "micro_pan"}
    spawn = np.array([-1., .05 + player["height"] - .11, 2.])
    heading = np.array([.6, 0., -.8])
    end = spawn + min(walk_m or .72, .72)*heading
    for name, count, step in [("walk_glide", 12, .5), ("micro_pan", 8, .6)]:
        cameras = tracks[name]
        assert len(cameras) == count
        eye, at = (np.array([c[k] for c in cameras]) for k in ("eye", "at"))
        assert np.isfinite([eye, at]).all()
        if name == "walk_glide":
            np.testing.assert_allclose(eye, np.linspace(spawn, end, count))
            base, up, fov = 2.5*heading, [0, 1, 0], 65.
        else:
            origin = spawn if fallback else view["eye"]
            np.testing.assert_allclose(eye, [origin]*count)
            base = np.subtract(player["at"] if fallback else view["at"], origin)
            up, fov = ([0, 1, 0], 65.) if fallback else (view["up"], view["fov"])
        assert all(c["up"] == up and c["fov"] == fov for c in cameras)
        ray = at - eye
        np.testing.assert_allclose(np.linalg.norm(ray, axis=1), np.linalg.norm(base))
        np.testing.assert_allclose(ray[:, 1], base[1])
        yaw = np.arctan2(ray[:, 0], ray[:, 2]) - np.arctan2(base[0], base[2])
        np.testing.assert_allclose(np.degrees(yaw), step*(np.arange(count)-(count-1)/2))


def test_micro_pan_skips_vertical_views_and_rejects_vertical_only():
    config = settings()
    expected = build_motion_tracks(config)["micro_pan"]
    down = dict(eye=[0, 2, 0], at=[0, 0, 0], up=[1, 0, 0])
    config["views"].insert(0, down)
    assert build_motion_tracks(config)["micro_pan"] == expected
    config["views"] = [down]
    with pytest.raises(ValueError, match="micro_pan"):
        build_motion_tracks(config)


def test_missing_player_or_zero_horizontal_heading():
    with pytest.raises(ValueError, match="player"):
        build_motion_tracks({})
    with pytest.raises(ValueError, match="heading"):
        build_motion_tracks(dict(player=dict(feet=[1, 0, 3], at=[1, 2, 3], height=1.6)))


def _glide(count):
    y, x = np.mgrid[:64, :128]
    return [np.repeat((115 + 20*np.sin((x+i)/21) + y*.45).astype("u1")[:, :, None], 3, axis=2)
            for i in range(count)]


@pytest.mark.parametrize("key,value", [("height", 0), ("height", None), ("walk_m", -1),
                                       ("feet", [0, 1]), ("at", [0, np.nan, 2])])
def test_invalid_player(key, value):
    config = settings()
    config["player"][key] = value
    with pytest.raises(ValueError, match="player"):
        build_motion_tracks(config)


@pytest.fixture(scope="module")
def wall_pan():
    """Intersect 2x supersampled camera rays with a framed wall at world Z = -4."""
    h, w = 360, 640
    view = dict(eye=[0, 0, 0], at=[0, 0, -1], up=[0, 1, 0], fov=40)
    cameras = build_motion_tracks(dict(settings(), views=[view]))["micro_pan"]
    # Independent yaw-only projection. Each output pixel covers four subpixel centers.
    scale = np.tan(np.radians(view["fov"]/2)) / h
    x = (np.arange(2*w) + .5 - w) * scale
    y = (h - np.arange(2*h)[:, None] - .5) * scale
    frames = []
    for camera in cameras:
        forward_x, _, forward_z = camera["at"]
        depth = 4 / (-forward_z - x*forward_x)
        u, v = depth*(forward_x - x*forward_z), depth*y
        texture = 145 + 12*np.sin(23*u)*np.cos(18*v) + 8*np.cos(9*v)
        # Dark mullions, horizontal rails and fine one-pixel inset lines.
        edge = np.minimum(abs((u + .48) % .96 - .48), abs((v + .40) % .80 - .40))
        trim = np.where(abs(edge - .05) < .004, 90, texture)
        # A narrow bevel shades the dark frame over roughly one output pixel.
        wall = 28 + (trim-28)*np.clip((edge - .014)/.008 + .5, 0, 1)
        gray = wall.reshape(h, 2, w, 2).mean(axis=(1, 3)).round().astype("u1")
        frames.append(np.repeat(gray[..., None], 3, axis=2))
    return frames, cameras


def test_clean_projective_pan(wall_pan):
    frames, cameras = wall_pan
    metrics = compute_micro_pan_metrics(frames, cameras)
    assert metrics["passed"] is True and metrics["failures"] == [], metrics
    assert all(metrics[k] <= limit for k, limit in temporal.MICRO_PAN_THRESHOLDS.items())
    # The same pixels in screen space exhibit large errors at moving edges.
    raw = np.stack([frame[..., 0] for frame in frames]).astype(float)
    assert np.percentile(abs(raw[1:-1] - .5*(raw[2:] + raw[:-2])), 99) > 50


@pytest.mark.parametrize("fault,expected", [
    ("strobe", ["dark_edge_churn_p95"]),
    ("sparkle", ["highlight_sparkle_ratio"]),
    ("exposure", ["max_luma_jump", "second_order_mean"]),
])
def test_projective_pan_faults(wall_pan, fault, expected):
    original, cameras = wall_pan
    frames = original.copy()
    middle = len(frames)//2
    frame = frames[middle] = frames[middle].copy()
    if fault == "strobe":
        frame[:, 10::30] = frame[:, 11::30] = 10
    elif fault == "sparkle":
        frame[5::10, 5::10] += 60
    else:
        frame += 25
    metrics = compute_micro_pan_metrics(frames, cameras)
    assert metrics["passed"] is False
    assert metrics["worst_frame"] == middle + 1
    if fault == "strobe":
        assert temporal.MICRO_PAN_THRESHOLDS["dark_edge_churn_p95"] == .05
        assert metrics["dark_edge_churn_p95"] == pytest.approx(.457, abs=.005)
        assert metrics["dark_edge_on_max"] > 0
    for key in expected:
        assert any(reason.startswith(key + " ") for reason in metrics["failures"]), metrics


def test_pan_requires_matching_fixed_eye_cameras(wall_pan):
    frames, cameras = wall_pan
    with pytest.raises(ValueError, match="camera"):
        compute_micro_pan_metrics(frames, cameras[:-1])
    moved = deepcopy(cameras)
    moved[3]["eye"][0] += 2e-6
    with pytest.raises(ValueError, match="eye"):
        compute_micro_pan_metrics(frames, moved)


def test_stationary_near_threshold_stripe_under_subpixel_rotation():
    # A fixed stripe still lands on column 50 at all three yaw angles.
    # Sampling it ~0.086 pixels off-center mixes Y=49.299 with 58 or 68.
    frame = np.full((101, 101, 3), 58, dtype="u1")
    frame[:, 50] = [50, 49, 49]
    frame[:, 51:] = 68
    cameras = [dict(eye=[0, 0, 0], at=[x, 0, -1], up=[0, 1, 0], fov=90)
               for x in (-.0017, 0, .0017)]
    metrics = compute_micro_pan_metrics([frame]*3, cameras)
    assert metrics["passed"] and metrics["dark_edge_churn_p95"] == 0.
    assert metrics["dark_edge_churn_raw_p95"] == 1.
    assert metrics["dark_edge_union_min"] > 0
    assert metrics["dark_edge_on_max"] == metrics["dark_edge_off_max"] == 0

    lighter = frame.copy()
    lighter[:, 50] = 50
    # Warped Y in [50, 51) alone contributes neither union nor pop-off.
    absent = compute_micro_pan_metrics([frame, lighter, frame], cameras)
    assert absent["dark_edge_union_min"] == absent["dark_edge_off_max"] == 0
    # With identical views, Y=50 confirms a strict edge in either direction.
    for frames in ([lighter, frame, lighter], [frame, lighter, frame]):
        metrics = _static(frames)
        assert metrics["passed"] and metrics["dark_edge_churn_p95"] == 0.
        assert metrics["dark_edge_churn_raw_p95"] == 1.
        assert metrics["dark_edge_union_min"] == 97
    lighter[:, 50] = 51
    for frames, direction in (([lighter, frame, lighter], "on"), ([frame, lighter, frame], "off")):
        metrics = _static(frames)
        assert metrics["dark_edge_churn_p95"] == metrics["dark_edge_churn_raw_p95"] == 1.
        assert metrics[f"dark_edge_{direction}_max"] == metrics["dark_edge_union_min"] == 97


def test_stationary_faint_gradient_under_subpixel_rotation():
    # Y=44.701, 48, 51.299 gives Sobel 26.392 at column 50. A quarter-pixel
    # shift in either direction reduces it to ~23 while keeping Y below 50.
    frame = np.full((101, 101, 3), [44, 45, 45], dtype="u1")
    frame[:, 50] = 48
    frame[:, 51:] = [52, 51, 51]
    cameras = [dict(eye=[0, 0, 0], at=[x, 0, -1], up=[0, 1, 0], fov=90)
               for x in (-.005, 0, .005)]
    metrics = compute_micro_pan_metrics([frame]*3, cameras)
    assert metrics["passed"] and metrics["dark_edge_churn_p95"] == 0.
    assert metrics["dark_edge_churn_raw_p95"] > .05
    assert metrics["dark_edge_on_max"] == metrics["dark_edge_off_max"] == 0

    # A weaker middle frame confirms at Sobel 24 but not at exactly 20.
    weaker = frame.copy()
    weaker[:, :50] = 45
    weaker[:, 51:] = 51
    metrics = _static([frame, weaker, frame])
    assert metrics["passed"] and metrics["dark_edge_churn_p95"] == 0.
    assert metrics["dark_edge_churn_raw_p95"] == 1.
    weaker[:, :50] = 46
    assert _static([frame, weaker, frame])["dark_edge_off_max"] == 97


def test_half_pixel_pan_preserves_bilinear_edge_residual():
    # At the center pixel, each neighbor sees the edge exactly half a pixel away.
    size = 101
    center = size//2
    camera = dict(eye=[0, 0, 0], at=[0, 0, -1], up=[0, 1, 0], fov=90)
    cameras = [dict(camera, at=[dx/size, 0, -1]) for dx in (-1, 0, 1)]
    edge = np.zeros((size, size, 3), dtype="u1")
    edge[:, center:] = 200
    _, heat = temporal._micro_pan([edge]*3, cameras)
    # The two bilinear samples are 200 and 100. The center is 200.
    assert heat[center, center] == pytest.approx(50.)


def test_magnified_pan_requires_unclipped_samples_throughout_sobel_and_dilation():
    h, w = 96, 160
    center = dict(eye=[0, 0, 0], at=[0, 0, -1], up=[0, 1, 0], fov=95)
    row, col = np.indices((h, w))
    cx, cy = (w-1)/2, (h-1)/2
    focal = h / (2*np.tan(np.deg2rad(center["fov"])/2))
    x, y = (col-cx)/focal, (row-cy)/focal
    cameras = [center]*3
    raw = np.ones((h, w), bool)
    old = (row >= 2) & (row <= h-3) & (col >= 2) & (col <= w-3)
    for i, yaw, fov in [(0, -18, 66), (2, 21, 75)]:
        s, c = np.sin(np.deg2rad(yaw)), np.cos(np.deg2rad(yaw))
        cameras[i] = dict(center, at=[s, 0, -c], fov=fov)
        depth = x*s + c
        scale = h / (2*np.tan(np.deg2rad(fov)/2)*depth)
        u, v = cx + (x*c-s)*scale, cy + y*scale
        raw &= (depth > 0) & (u >= 0) & (u <= w-1) & (v >= 0) & (v <= h-1)
        old &= (depth > 0) & (u >= 2) & (u <= w-3) & (v >= 2) & (v <= h-3)
    # A constant nonzero residual reveals exactly which centers contributed.
    blank = np.zeros((h, w, 3), dtype="u1")
    _, heat = temporal._micro_pan([blank, blank+20, blank], cameras)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(raw, 2), (5, 5))
    safe = windows.all(axis=(-1, -2))
    assert safe.any() and (old & ~safe).any()
    np.testing.assert_array_equal(heat > 0, safe)


def _static(frames):
    camera = dict(eye=[0, 0, 0], at=[0, 0, -1], up=[0, 1, 0], fov=55)
    return compute_micro_pan_metrics(frames, [camera]*len(frames))


@pytest.mark.parametrize("direction", ["on", "off"])
def test_contour_strobe_in_both_directions_and_union_denominator(direction):
    base = np.full((64, 128, 3), 135, dtype="u1")
    base[:, 5:7] = 20
    striped = base.copy()
    striped[:, 20:22] = 20
    frames = [base, striped, base] if direction == "on" else [striped, base, striped]
    metrics = _static(frames)
    assert not metrics["passed"]
    assert metrics["dark_edge_churn_p95"] == pytest.approx(.5)
    assert metrics[f"dark_edge_{direction}_max"] == metrics["dark_edge_union_min"] // 2
    assert any("dark_edge_churn_p95" in reason for reason in metrics["failures"])


def test_exact_highlight_cutoff_is_not_a_spike():
    base = np.full((8, 8, 3), [39, 77, 110], dtype="u1")
    assert _static([base, base+35, base])["highlight_sparkle_ratio"] == 0
    assert _static([base, base+36, base])["highlight_sparkle_ratio"] == 1


def test_bt601_global_jumps_pass_at_exact_thresholds():
    base = np.full((360, 640, 3), [39, 77, 110], dtype="u1")
    brighter = base + 5
    walk = compute_walk_glide_metrics([base]*6 + [brighter]*6)
    assert walk["second_order_luma_jump"] == 2.5 and walk["passed"]
    pan = _static([base, base, brighter])
    assert pan["mean_luma_jump"] == 2.5 and pan["passed"]
    peak = _static([base, base+6, base+6, base+6])
    assert peak["max_luma_jump"] == 6. and peak["passed"]
    brighter[0, 0, 2] += 1
    assert not compute_walk_glide_metrics([base]*6 + [brighter]*6)["passed"]
    assert not _static([base, base, brighter])["passed"]


def test_sparkle_uses_local_max_and_only_valid_pixels():
    camera = build_motion_tracks(settings())["micro_pan"][0]
    prev, mid, nxt = np.zeros((3, 8, 8, 3), dtype="u1")
    mid[2, 2] = mid[5, 5] = mid[0, 0] = 100
    nxt[3, 3] = 100
    metrics = compute_micro_pan_metrics([prev, mid, nxt], [camera]*3)
    # One spike survives among 4x4 valid centers. The other two are shifted or outside.
    assert metrics["highlight_sparkle_ratio"] == 1/16


def test_pan_rejects_no_overlap():
    camera = dict(eye=[0, 0, 0], at=[0, 0, -1], up=[0, 1, 0], fov=55)
    cameras = [camera, camera, dict(camera, at=[0, 0, 1])]
    with pytest.raises(ValueError, match="overlap"):
        compute_micro_pan_metrics(_glide(3), cameras)


def test_bt601_triplet_and_worst_frame():
    blank = np.zeros((12, 12, 3), dtype="u1")
    red = blank.copy()
    red[:, :, 0] = 255
    metrics = _static([blank, blank, red, blank, blank])
    assert metrics["worst_frame"] == 3
    assert metrics["max_luma_jump"] == pytest.approx(255*.299)
    assert metrics["second_order_mean"] == pytest.approx(2*255*.299/3)
    assert metrics["second_order_p99"] == pytest.approx(255*.299)
    assert metrics["highlight_sparkle_ratio"] == 1.
    assert metrics["dark_edge_churn_p95"] == 0


def test_pan_heatmap_excludes_nonoverlap():
    cameras = build_motion_tracks(settings())["micro_pan"][:3]
    blank = np.zeros((180, 320, 3), dtype="u1")
    metrics, heat = temporal._micro_pan([blank, blank+100, blank], cameras)
    assert metrics["second_order_mean"] == 100
    assert metrics["highlight_sparkle_ratio"] == 1
    assert (heat[:, :4] == 0).all() and (heat[:, -4:] == 0).all()
    assert (heat[10:-10, 10:-10] == 100).all()


@pytest.mark.parametrize("shape", [(72, 128, 3), (8, 10, 3)])
def test_walk_linear_ramp_is_diagnostic_only(shape):
    frames = [np.full(shape, 70 + 10*i, dtype="u1") for i in range(12)]
    metrics = compute_walk_glide_metrics(frames)
    assert metrics["passed"] is True and metrics["failures"] == []
    assert metrics["mean_luma_jump"] == metrics["max_luma_jump"] == pytest.approx(10.)
    assert metrics["second_order_luma_jump"] == metrics["lowfreq_second_order_mean"] == 0


def test_walk_balanced_color_change_at_low_frequency_limit():
    base = np.full((72, 128, 3), [10, 33, 52], dtype="u1")
    mid = base.copy()
    mid[:, :64] += 4
    mid[:, 64:] -= 4
    metrics = compute_walk_glide_metrics([base, mid, base])
    assert metrics["lowfreq_second_order_mean"] == 4. and metrics["passed"]
    mid[0, 0] += 1
    assert not compute_walk_glide_metrics([base, mid, base])["passed"]


def test_walk_global_lighting_pop():
    frames = [np.full((72, 128, 3), 100, dtype="u1") for _ in range(12)]
    frames[5] += 20
    metrics = compute_walk_glide_metrics(frames)
    assert not metrics["passed"] and metrics["worst_frame"] == 6
    assert metrics["second_order_luma_jump"] == pytest.approx(20.)
    assert len(metrics["failures"]) == 1 and "second_order_luma_jump" in metrics["failures"][0]


@pytest.mark.parametrize("h,w,cell_h,cell_w", [(72, 128, 8, 8), (6, 128, 1, 8), (72, 10, 8, 1)])
def test_walk_residual_uses_clamped_16_by_9_grid(h, w, cell_h, cell_w):
    blank = np.zeros((h, w, 3), dtype="u1")
    pop = blank.copy()
    pop[0, 0] = 128
    _, heat = temporal._walk_glide([blank, pop, blank])
    expected = np.zeros((h, w))
    expected[:cell_h, :cell_w] = 128 / (cell_h * cell_w)
    np.testing.assert_array_equal(heat, expected)


def test_walk_opposite_quadrant_pop():
    frames = [np.full((72, 128, 3), 100, dtype="u1") for _ in range(12)]
    frames[5][:36, :64] += 40
    frames[5][36:, 64:] -= 40
    # 20 mean error at the pop and 10 on either side, spread over 8 or 10 triplets.
    metrics = compute_walk_glide_metrics(frames[:10])
    assert not metrics["passed"] and metrics["worst_frame"] == 6
    assert metrics["second_order_luma_jump"] == 0
    assert metrics["lowfreq_second_order_mean"] == pytest.approx(5.)
    assert len(metrics["failures"]) == 1 and "lowfreq_second_order_mean" in metrics["failures"][0]
    boundary, heat = temporal._walk_glide(frames)
    assert boundary["lowfreq_second_order_mean"] == 4. and boundary["passed"]
    expected = abs(frames[5][..., 0].astype(float) - 100)
    expected[32:40] = 20  # The middle of nine rows straddles the quadrant boundary.
    np.testing.assert_array_equal(heat, expected)


@pytest.mark.parametrize("measure", [_static, compute_walk_glide_metrics])
@pytest.mark.parametrize("shape,dtype", [((64, 128), "u1"), ((64, 128, 4), "u1"),
                                         ((65, 128, 3), "u1"), ((64, 128, 3), "f4")])
def test_invalid_frames(measure, shape, dtype):
    with pytest.raises(ValueError, match="three"):
        measure(_glide(2))
    with pytest.raises(ValueError, match="RGB"):
        measure(_glide(2) + [np.zeros(shape, dtype)])


@pytest.mark.parametrize("unstable", [False, True])
def test_archive_capture_report_and_strip(tmp_path, monkeypatch, unstable):
    source, output = tmp_path/"delivered", tmp_path/"metrics"
    source.mkdir()
    archive = source/"Game.zip"
    config = dict(settings(), style="genshin", size=[800, 450])
    with ZipFile(archive, "w") as z:
        z.writestr("Game/world.json", json.dumps(config))
        z.writestr("Game/project.godot", "window/size/viewport_width=800\nwindow/size/viewport_height=450\n")
        z.writestr("Game/offline.gd", "shipped")
    original = archive.read_bytes()
    tracks = build_motion_tracks(config)
    calls = []

    def launch(godot, game, script, args, marker, *, render, metadata):
        folder, = args
        calls.append(folder)
        assert script == "_temporal_capture" and marker == "CAPTURE PASS temporal " and render
        driver = (game/f"{script}.gd").read_text()
        warmup, loop = driver.split("for i in range(config.views.size()):")
        assert "range(14)" in warmup and warmup.count("RenderingServer.force_draw(") == 1
        assert loop.count("RenderingServer.force_draw(") == 1
        assert loop.index("player.show_view(i)") < loop.index("await process_frame") < loop.index("force_draw(")
        assert loop.index("force_draw(") < loop.index("force_sync()") < loop.index("get_image()")
        current = json.loads((game/"world.json").read_text())
        assert current == dict(config, size=[128, 64], views=tracks[folder.name])
        assert (game/"offline.gd").read_text() == "shipped"
        assert (game/"project.godot").read_text() == (
            "window/size/viewport_width=128\nwindow/size/viewport_height=64\n")
        metadata.update(godot_version="4.7", rendering_device="Test device")
        for i, frame in enumerate(_glide(len(current["views"]))):
            if unstable and folder.name == "micro_pan" and i == 3:
                frame += 70
            path = folder / f"{i:02d}.png"
            Image.fromarray(frame).save(path)
        return str(len(current["views"]))

    monkeypatch.setattr(build, "launch", launch)
    report = evaluate_temporal(source, output, "mock", size=(128, 64))
    assert [p.name for p in calls] == list(tracks) and all(not p.exists() for p in calls)
    assert report == json.loads((output / "temporal_report.json").read_text())
    assert report["godot_version"] == "4.7" and report["rendering_device"] == "Test device"
    assert report["capture_cadence"] == "consecutive_frames"
    assert report["warmup_frames"] == 14 and report["settle_frames_per_pose"] == 0
    assert report["passed"] is not unstable and bool(report["failures"]) == unstable
    assert all("micro_pan" in reason for reason in report["failures"])
    assert report["thresholds"] == dict(walk_glide=temporal.WALK_GLIDE_THRESHOLDS,
                                        micro_pan=temporal.MICRO_PAN_THRESHOLDS)
    with Image.open(output/"temporal_strip.png") as strip:
        assert strip.width > strip.height and strip.mode == "RGB"
        strip.verify()
    assert list(source.iterdir()) == [archive] and archive.read_bytes() == original


@pytest.mark.parametrize("fault", ["count", "missing", "blank", "size"])
def test_temporal_capture_rejects_incomplete_or_bad_frames(tmp_path, monkeypatch, fault):
    def launch(*args, **kwargs):
        frame = _glide(1)[0]
        if fault == "blank":
            frame.fill(100)
        if fault != "missing":
            Image.fromarray(frame[:32] if fault == "size" else frame).save(tmp_path/"frames"/"00.png")
        return "0" if fault == "count" else "1"

    monkeypatch.setattr(build, "launch", launch)
    with pytest.raises(ValueError, match="Missing review cameras|Blank or wrong-sized"):
        temporal._capture("mock", tmp_path, dict(size=[128, 64], views=[{}]), tmp_path/"frames", {})


def test_rejects_output_inside_delivery_or_missing_world(tmp_path):
    source = tmp_path/"delivery"
    source.mkdir()
    with ZipFile(source/"Game.zip", "w") as z:
        z.writestr("Game/project.godot", "")
    with pytest.raises(ValueError, match="outside"):
        evaluate_temporal(source, source/"reports", "mock")
    with pytest.raises(ValueError, match="Game/world.json"):
        evaluate_temporal(source, tmp_path/"reports", "mock")
    assert not (source/"reports").exists()


@pytest.mark.parametrize("passed", [True, False])
def test_cli_exit_status_and_defaults(tmp_path, monkeypatch, passed):
    source, out = tmp_path/"delivery", tmp_path/"out"
    argv = ["temporal", str(source), "--out", str(out)]
    if not passed:
        argv.extend(["--godot", str(tmp_path/"engine"), "--size", "320", "180"])

    def evaluate(delivered_dir, out_dir, godot, *, size):
        assert (delivered_dir, out_dir) == (source, out)
        assert godot == ("default" if passed else tmp_path/"engine")
        assert size == ((640, 360) if passed else (320, 180))
        return dict(passed=passed, failures=[] if passed else ["unstable"])

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(temporal, "godot_executable", lambda path: path or "default")
    monkeypatch.setattr(temporal, "evaluate_temporal", evaluate)
    assert temporal.main() == (0 if passed else 1)
