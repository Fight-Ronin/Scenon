"""Regression tests for floor ramps, ceiling detection and indoor camera clearance."""
from types import SimpleNamespace

import numpy as np
import pytest

from scenon.create import frame


UP = np.array([0.0, 1.0, 0.0])
WALLS = np.repeat(np.eye(3)[[0, 2]], 60, axis=0)


def _roll(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _cameras(span=6.0):
    x = np.linspace(-span / 2, span / 2, 13)
    return np.column_stack((x, np.full_like(x, 1.5), np.zeros_like(x)))


def test_tilted_room_levels_floor_walls_and_camera_path():
    tilt = _roll(15)
    floor = tilt @ UP
    walls = WALLS @ tilt.T
    cams = _cameras() @ tilt.T
    normals = np.vstack((walls, np.tile(floor, (120, 1))))
    np.testing.assert_allclose(frame._wall_vertical_axis(normals), floor, atol=1e-12)
    selected = frame._select_level_normal(-2 * floor, normals, cams)
    np.testing.assert_allclose(selected, floor, atol=1e-12)
    level = frame._rotation_align_up(selected)
    np.testing.assert_allclose(level @ floor, UP, atol=1e-12)
    np.testing.assert_allclose((walls @ level.T)[:, 1], 0, atol=1e-12)
    np.testing.assert_allclose(cams @ level.T, _cameras(), atol=1e-12)


@pytest.mark.parametrize("wall_tilt", [0, 2.5])
def test_walls_override_monocular_ramp(wall_tilt):
    ramp = _roll(21) @ UP
    walls = WALLS @ _roll(wall_tilt).T
    # Short enough that camera spread alone would accept the ramp.
    selected = frame._select_level_normal(ramp, walls, _cameras(1.5))
    np.testing.assert_allclose(selected, _roll(wall_tilt) @ UP, atol=1e-12)


def test_floor_only_ramp_rejected_by_camera_heights():
    ramp = _roll(20) @ UP
    cams = _cameras()
    rotated_y = (cams @ frame._rotation_align_up(ramp).T)[:, 1]
    assert np.ptp(rotated_y) > 2 and np.std(rotated_y) > 0.35
    selected = frame._select_level_normal(ramp, np.tile(ramp, (120, 1)), cams)
    np.testing.assert_array_equal(selected, UP)


def test_wall_axis_requires_sufficient_independent_support():
    assert frame._wall_vertical_axis(WALLS[:99]) is None
    assert frame._wall_vertical_axis(np.tile(WALLS[0], (120, 1))) is None
    np.testing.assert_allclose(frame._wall_vertical_axis(WALLS[:100]), UP, atol=1e-12)


def test_wall_axis_ignores_nonfinite_x_and_z():
    bad = np.array([[np.nan, 0, 1], [1, 0, np.inf]])
    assert frame._wall_vertical_axis(np.vstack((WALLS[:99], bad))) is None
    np.testing.assert_allclose(frame._wall_vertical_axis(np.vstack((WALLS, bad))), UP)


def test_wall_axis_falls_back_on_svd_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(np.linalg, "svd", fail)
    assert frame._wall_vertical_axis(WALLS) is None


@pytest.mark.parametrize("x", [0.0, 1e-13, np.nan, np.inf])
def test_invalid_floor_normal_defaults_to_up(x):
    selected = frame._select_level_normal(np.array([x, 0, 0]), np.empty((0, 3)), _cameras(1))
    np.testing.assert_array_equal(selected, UP)


def test_invalid_cameras_do_not_mask_ramp():
    cams = np.vstack((_cameras(), [np.nan, 1, 0], [0, np.inf, 0]))
    selected = frame._select_level_normal(_roll(20) @ UP, np.empty((0, 3)), cams)
    np.testing.assert_array_equal(selected, UP)


def test_small_floor_tilt_preserved_even_on_long_camera_path():
    floor = _roll(5) @ UP
    selected = frame._select_level_normal(floor, WALLS, _cameras(20))
    np.testing.assert_allclose(selected, floor)


def _ceiling_samples(down_y, scene_size):
    points = np.zeros((scene_size, 3))
    points[:len(down_y), 1] = down_y
    normals = np.tile(UP, (scene_size, 1))
    normals[:len(down_y)] = -UP
    return points, normals


def test_ceiling_height_uses_only_overhead_slab():
    # Table undersides shift the overall median below the center of the ceiling slab.
    down_y = np.r_[np.linspace(2.9, 2.7, 71), np.full(30, 0.7)]
    detected, height = frame._estimate_ceiling(*_ceiling_samples(down_y, 2000))
    assert detected
    assert height == pytest.approx(2.8)


def test_stepped_ceiling_prefers_higher_tier_on_tie():
    down_y = np.repeat([2.5, 2.9, 0.75], [40, 40, 20])
    assert frame._estimate_ceiling(*_ceiling_samples(down_y, 1000)) == (True, 2.9)


def test_woodland_two_bands_below_downward_fraction():
    # Both bands qualify individually, but together cover only 74 of 200 samples.
    down_y = np.r_[np.linspace(0.2, 1.8, 126), np.repeat([2.5, 2.9], 37)]
    assert frame._estimate_ceiling(*_ceiling_samples(down_y, 1000)) == (False, None)


def test_woodland_foliage_is_not_a_ceiling():
    # At most seven scattered samples join the 15 clustered ones in a 24 cm slab.
    down_y = np.r_[np.linspace(0.2, 3.5, 85), np.full(15, 2.6)]
    assert np.median(down_y) > 1.8
    for scene_size in (2300, 1000):  # Also isolate the downward fraction gate.
        assert frame._estimate_ceiling(*_ceiling_samples(down_y, scene_size)) == (False, None)


def test_sparse_garden_patch_is_not_a_ceiling():
    samples = _ceiling_samples(np.full(22, 2.8), 4000)
    assert frame._estimate_ceiling(*samples) == (False, None)


@pytest.mark.parametrize("down_y", [
    np.full(19, 2.8),
    np.r_[np.full(19, 2.8), 1.8],
    np.r_[np.full(19, 2.8), 3.05],
    np.r_[np.full(44, 2.8), np.full(56, 0.7)],
    np.repeat([2.5, 2.9, 0.75], [40, 19, 41]),
])
def test_ceiling_requires_enough_inliers_in_one_overhead_slab(down_y):
    assert frame._estimate_ceiling(*_ceiling_samples(down_y, 500)) == (False, None)


def test_ceiling_includes_band_endpoint_and_minimum_support():
    down_y = np.repeat([2.5, 2.74], 10)
    assert frame._estimate_ceiling(*_ceiling_samples(down_y, 500)) == (True, 2.62)
    down_y = np.r_[np.full(45, 2.8), np.full(55, 0.7)]
    assert frame._estimate_ceiling(*_ceiling_samples(down_y, 3000)) == (True, 2.8)


def test_ceiling_includes_rounded_band_endpoint():
    down_y = np.repeat([2.40, 2.64], 10)
    assert frame._estimate_ceiling(*_ceiling_samples(down_y, 1000)) == (True, 2.52)


@pytest.mark.parametrize("shape", [(19, 3), (1, 3), (20,), (20, 2), (20, 4)])
def test_ceiling_rejects_mismatched_shapes(shape):
    points, normals = _ceiling_samples(np.full(20, 2.6), 20)
    assert frame._estimate_ceiling(points, np.zeros(shape)) == (False, None)
    assert frame._estimate_ceiling(np.zeros(shape), normals) == (False, None)


def test_ceiling_empty_or_nonfinite_samples():
    empty = np.empty((0, 3))
    assert frame._estimate_ceiling(empty, empty) == (False, None)
    points, normals = _ceiling_samples(np.full(40, 2.8), 40)
    points[:20, 0] = np.nan
    normals[20:, 2] = np.inf
    assert frame._estimate_ceiling(points, normals) == (False, None)


def test_ceiling_excludes_invalid_samples_from_support_fractions():
    points, normals = _ceiling_samples(np.r_[np.full(30, 2.8), np.full(60, 0.7)], 2060)
    normals[30:90, 0] = np.nan
    assert frame._estimate_ceiling(points, normals) == (True, 2.8)


def test_ceiling_optimal_two_band_handles_noisy_stepped_tiers():
    # Two 40-point tiers ([2.47, 2.53] and [2.75, 2.81]) where greedy middle [2.53, 2.75] would grab 42 and split both.
    down_y = np.repeat([2.47, 2.53, 2.75, 2.81, 0.75], [19, 21, 21, 19, 20])
    points, normals = _ceiling_samples(down_y, 900)
    has_ceil, ceil_y = frame._estimate_ceiling(points, normals)
    assert has_ceil is True
    assert ceil_y == pytest.approx(2.75, abs=0.07)

    # Disjoint prefix/suffix split: maximal first window [2.47..2.70] would swallow 5 inliers needed by the 2nd tier.
    split_y = np.repeat([2.47, 2.53, 2.70, 2.81, 0.75], [10, 10, 5, 15, 40])
    p2, n2 = _ceiling_samples(split_y, 1000)
    assert frame._estimate_ceiling(p2, n2) == (True, pytest.approx(2.81))


def _observe_samples(tmp_path, monkeypatch, samples, height=1.5):
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[:, :3, 3] = [[0, 1.5, 0], [2, height, 0]]
    capture = SimpleNamespace(
        poses=poses, frames=[{}, {}], K=np.repeat(np.eye(3)[None], 2, axis=0),
        depth=lambda i: np.ones((16, 16)),
        image=lambda i: np.zeros((16, 16, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(frame, "Capture", lambda *args, **kwargs: capture)
    monkeypatch.setattr(frame, "calibration_sha256", lambda capture: "synthetic")
    monkeypatch.setattr(frame, "sample_views", lambda capture, ids, stride: ids)
    monkeypatch.setattr(frame, "surface_samples", samples.__getitem__)

    return frame.observe_capture(tmp_path, tmp_path / "work")


def test_observe_capture_ignores_nan_floor_coordinate(tmp_path, monkeypatch):
    points, normals = _ceiling_samples(np.full(80, 2.6), 1000)
    points[80, 0] = np.nan
    samples = [(points[:80], normals[:80]), (points[80:], normals[80:])]
    obs = _observe_samples(tmp_path, monkeypatch, samples)
    assert np.isfinite(obs["floor_bounds"]).all()
    assert obs["has_ceiling"] is True
    assert obs["ceiling_y"] == 2.6


def test_observe_capture_woodland_keeps_open_sky(tmp_path, monkeypatch):
    down_y = np.r_[np.linspace(0.2, 3.5, 85), np.full(15, 2.6)]
    points, normals = _ceiling_samples(down_y, 2300)
    samples = [(points[:100], normals[:100]), (points[100:], normals[100:])]
    obs = _observe_samples(tmp_path, monkeypatch, samples)
    assert obs["has_ceiling"] is False
    assert obs["ceiling_y"] == 2.6


@pytest.mark.parametrize("pair", [
    None, ([], []), ([[1, 2, 3]],), ([[1, 2, 3]], None), (None, [[1, 2, 3]]),
    ([[1, 2, 3]], [[1, 2, 3]] * 2), ([1, 2, 3], [1, 2, 3]), ([[0, 1]], [[0, 1]]),
    ([[1, 2, 3]], [["x", "y", "z"]]), ([[1], [1, 2]], [[1, 2, 3]]),
    ([[np.nan, 0, 1]], [[1, 2, 3]]), ([[1, 2, 3]], [[1, 2, np.inf]]),
])
def test_ceiling_retry_rejects_malformed_samples(monkeypatch, pair):
    monkeypatch.setattr(frame, "sample_views", lambda capture, ids, stride: ids)
    monkeypatch.setattr(frame, "surface_samples", lambda view: pair)
    assert frame._resample_ceiling(None, [0], np.eye(4)) == (False, None)


@pytest.mark.parametrize("views", [None, [None], ([], [])])
def test_ceiling_retry_rejects_malformed_views(monkeypatch, views):
    monkeypatch.setattr(frame, "sample_views", lambda capture, ids, stride: views)
    assert frame._resample_ceiling(None, [0], np.eye(4)) == (False, None)


def test_ceiling_retry_preserves_sparse_overhead_fraction_in_either_order(monkeypatch):
    samples = [_ceiling_samples([], 180_000), _ceiling_samples([2.8] * 1100, 1100)]
    monkeypatch.setattr(frame, "sample_views", lambda capture, ids, stride: iter(ids))
    monkeypatch.setattr(frame, "surface_samples", samples.__getitem__)
    for ids in ([0, 1], [1, 0]):
        assert frame._resample_ceiling(None, ids, np.eye(4)) == (False, None)


def test_ceiling_retry_limits_stacked_rows_and_preserves_all_views(monkeypatch):
    ids = list(range(16))
    stacked = []
    stack = np.vstack

    def checked_stack(parts):
        rows = sum(len(part) for part in parts)
        assert rows <= 120_000
        stacked.append(rows)
        return stack(parts)

    def samples(i):
        points = np.full((150_001, 3), i, dtype=float)
        points[::2] = np.nan
        return [points, np.full_like(points, -i)]

    def estimate(points, normals):
        assert len(points) == 120_000 and np.isfinite(points).all()
        np.testing.assert_array_equal(np.unique(points[:, 0]), ids)
        np.testing.assert_array_equal(normals, -points)
        return True, 2.8

    monkeypatch.setattr(frame, "sample_views", lambda capture, ids, stride: iter(ids))
    monkeypatch.setattr(frame, "surface_samples", samples)
    monkeypatch.setattr(frame, "_estimate_ceiling", estimate)
    monkeypatch.setattr(frame.np, "vstack", checked_stack)
    assert frame._resample_ceiling(None, ids, np.eye(4)) == (True, 2.8)
    assert stacked == [120_000, 120_000]


def test_observe_capture_recovers_grazing_ceiling_without_reframing(tmp_path, monkeypatch):
    # A downward view sees the floor head-on. A level view sees the ceiling
    # only at the top of the image, where axial depth varies as 1 / (cy - v).
    h, w = 320, 160
    k = np.array([[400., 0, w/2], [0, 400., h/2], [0, 0, 1]])
    floor = np.full((h, w), 1.5)
    ceiling = np.zeros_like(floor)
    ceiling[:80] = 1.7 * k[1, 1] / (k[1, 2] - np.arange(80)[:, None])
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    poses[0, :3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    poses[1, :3, :3] = np.diag([1, -1, -1])
    poses[:, 1, 3] = 2.5
    poses[:, :3] = _roll(5) @ poses[:, :3]
    capture = SimpleNamespace(
        poses=poses, frames=[{}, {}], K=np.stack([k, k]), depth=[floor, ceiling].__getitem__,
        image=lambda i: np.zeros((h, w, 3), dtype=np.uint8),
    )
    monkeypatch.setattr(frame, "Capture", lambda *args, **kwargs: capture)
    monkeypatch.setattr(frame, "calibration_sha256", lambda capture: "synthetic")
    coarse, _ = frame.surface_samples(next(frame.sample_views(capture, [1], stride=8)))
    _, fine_normals = frame.surface_samples(next(frame.sample_views(capture, [1], stride=2)))
    assert len(coarse) == 0
    assert np.count_nonzero(fine_normals[:, 1] < -.72) >= 20

    obs = frame.observe_capture(tmp_path, tmp_path / "recovered", stride=8)
    assert obs["has_ceiling"] is True
    assert obs["ceiling_y"] == pytest.approx(3.2, abs=.001)

    # Supply only the original pass to check that the retry affects no geometry.
    sample_views = frame.sample_views
    monkeypatch.setattr(frame, "sample_views", lambda cap, ids, stride:
                        sample_views(cap, ids, stride) if stride == 8 else [])
    baseline = frame.observe_capture(tmp_path, tmp_path / "baseline", stride=8)
    assert baseline["has_ceiling"] is False
    for key in ("t_canon", "floor_rms_m", "floor_support_points", "wall_planes",
                "floor_bounds", "geometry_sample_frames"):
        assert obs[key] == baseline[key]


def test_observe_capture_minimal_samples_keep_default_ceiling(tmp_path, monkeypatch):
    samples = [_ceiling_samples([], 4), _ceiling_samples([], 5)]
    obs = _observe_samples(tmp_path, monkeypatch, samples)
    assert obs["has_ceiling"] is True
    assert obs["ceiling_y"] == 2.7


@pytest.mark.parametrize("measured, height, expected", [
    (2.4, 2.5, 2.7), (3.1, 2.5, 3.1), (2.4, 2.5004, 2.701),
    (2.4, 4.7, 4.9), (2.7004, 2.5004, 2.701), (5.0, 2.5, 4.5),
])
def test_observe_capture_indoor_camera_clearance(tmp_path, monkeypatch, measured, height, expected):
    x, z = np.mgrid[-3:4, -3:4]
    floor = np.column_stack((x.ravel(), np.zeros(x.size), z.ravel()))
    normals = np.tile(UP, (len(floor), 1))
    samples = [(floor, normals), (floor + measured * UP, -normals)]
    obs = _observe_samples(tmp_path, monkeypatch, samples, height)
    assert obs["has_ceiling"]
    max_cam_y = max(view["eye"][1] for view in obs["key_views"])
    assert max_cam_y == pytest.approx(height)
    assert obs["ceiling_y"] >= max_cam_y + 0.20
    assert obs["ceiling_y"] == pytest.approx(expected)
