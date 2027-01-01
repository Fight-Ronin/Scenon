"""Unit and engine integration tests for Scenon 8.0.2 (scenon create)."""
import json
import math
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import Mock, patch
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
import trimesh as tm

from scenon.core import layout
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.create import clearance
from scenon.create.agent import extract_json
from scenon.create.author import _anime_author_prompt, _compact_anchors, _world_author_prompt
from scenon.create.bind import bind_intent, infer_style_hint, sanitize_uid
from scenon.create.compile import (
    PLAYER_HEIGHT, PLAYER_RADIUS, _astar_grid, _build_walk_grid, _clip_triangle_polygon, _free_orbit_views,
    _overhead_bounds, _overhead_components, _plan_walk_route, _projected_areas,
    _projected_floor_tops, _projected_overlap_area, _sanitize_world_doc, _select_free_orbit_views,
    _union_polygon_area, _walk_waypoints,
    author_and_compile, build_delivery_settings, check_walk_corridor, compile_anime_spec,
)
from scenon.create.frame import _estimate_wall_planes, _select_key_frames, observe_capture
from scenon.create.pipeline import _load_binding, create_world
from scenon.create.refine import _depth_metrics, _has_valid_probe, _locked_and_relations, r0_fingerprint
from scenon.create.refine_gates import exposure_record
from scenon.creation.identity import partition
from scenon.delivery.build import check_endpoint
from scenon.delivery.config import validate


def _make_synthetic_capture(root: Path, n_frames: int = 12, yaw_deg: float = 25.0) -> Path:
    """Create a minimal calibrated Z-up OpenCV RGB-D capture of a rotated room with floor, walls and box."""
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "depth").mkdir(parents=True, exist_ok=True)

    w, h = 160, 120
    fx = fy = 120.0
    cx, cy = w / 2.0, h / 2.0
    k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], float)

    # Analytic axis-aligned boxes in canonical Y-up space, then rotated by yaw_deg into world.
    # Each box is (lo, hi, rgb_color).
    boxes = [
        (np.array([-2.2, -0.2, -2.2]), np.array([2.2, 0.0, 2.2]), np.array([190, 175, 150], np.uint8)),
        (np.array([-2.2, 0.0, -2.3]), np.array([2.2, 2.6, -2.1]), np.array([220, 215, 205], np.uint8)),
        (np.array([-2.3, 0.0, -2.2]), np.array([-2.1, 2.6, 2.2]), np.array([210, 205, 195], np.uint8)),
        (np.array([2.1, 0.0, -2.2]), np.array([2.3, 2.6, 2.2]), np.array([210, 205, 195], np.uint8)),
        (np.array([0.55, 0.0, -0.85]), np.array([1.05, 0.5, -0.35]), np.array([200, 60, 50], np.uint8)),
    ]
    rot_y = tm.transformations.rotation_matrix(math.radians(yaw_deg), [0, 1, 0])

    # _Y_UP maps Z-up -> Y-up, so its inverse maps Y-up -> Z-up for transforms.json.
    y_up = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], float)
    to_z_up = np.linalg.inv(y_up)

    u_grid, v_grid = np.meshgrid(np.arange(w), np.arange(h))
    dirs_cam = np.stack([(u_grid - cx) / fx, (v_grid - cy) / fy, np.ones_like(u_grid, float)], axis=-1)
    dirs_cam_norm = dirs_cam / np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
    cos_z = dirs_cam_norm[..., 2].reshape(-1)

    frames = []
    for i in range(n_frames):
        ang = math.radians(-35 + 70 * i / max(1, n_frames - 1))
        eye_can = np.array([1.2 * math.sin(ang), 1.35, 1.5 - 0.15 * math.cos(ang)])
        target_can = np.array([0.2, 0.5, -0.7])
        fwd_can = target_can - eye_can
        fwd_can /= np.linalg.norm(fwd_can)
        right_can = np.cross(fwd_can, np.array([0.0, 1.0, 0.0]))
        right_can /= np.linalg.norm(right_can)
        down_can = np.cross(fwd_can, right_can)
        pose_can = np.eye(4)
        pose_can[:3, 0] = right_can
        pose_can[:3, 1] = down_can
        pose_can[:3, 2] = fwd_can
        pose_can[:3, 3] = eye_can

        # Trace rays in canonical space against AABBs, then publish pose_yup = rot_y @ pose_can.
        ray_dirs = dirs_cam_norm.reshape(-1, 3) @ pose_can[:3, :3].T
        inv_d = np.where(np.abs(ray_dirs) > 1e-9, 1.0 / np.where(np.abs(ray_dirs) > 1e-9, ray_dirs, 1.0), 1e12)
        best_t = np.full(len(ray_dirs), np.inf)
        best_rgb = np.full((len(ray_dirs), 3), 210, dtype=np.uint8)
        for lo, hi, col in boxes:
            t0 = (lo - eye_can) * inv_d
            t1 = (hi - eye_can) * inv_d
            tmin = np.maximum(np.minimum(t0, t1).max(axis=1), 0.05)
            tmax = np.minimum(np.maximum(t0, t1).min(axis=1), best_t)
            hit = tmax >= tmin
            best_t[hit] = tmin[hit]
            best_rgb[hit] = col

        valid = np.isfinite(best_t)
        z_ax = np.where(valid, best_t * cos_z, 0.0).reshape(h, w)
        rgb = best_rgb.reshape(h, w, 3)
        depth_mm = np.clip(np.rint(z_ax * 1000.0), 0, 65000).astype(np.uint16)
        pose_yup = rot_y @ pose_can

        img_rel = f"images/frame_{i:04d}.jpg"
        dep_rel = f"depth/frame_{i:04d}.png"
        cv2.imwrite(str(root / img_rel), rgb[:, :, ::-1])
        cv2.imwrite(str(root / dep_rel), depth_mm)
        frames.append({
            "file_path": img_rel,
            "depth_file_path": dep_rel,
            "w": w, "h": h, "fl_x": fx, "fl_y": fy, "cx": cx, "cy": cy,
            "transform_matrix": (to_z_up @ pose_yup).tolist(),
        })

    write(root / "transforms.json", {
        "coordinate_convention": "opencv",
        "depth_scale": 0.001,
        "frames": frames,
    })
    return root


def _stub_runner(style: str, *, fail_first_compile: bool = False):
    """Deterministic offline runner mimicking Codex Stage 2 (bind) and Stage 3 (author)."""
    state = {"calls": 0, "bind_calls": 0, "stage3_attempts": 0, "critic_calls": 0}

    def run(prompt, images, model, usage):
        state["calls"] += 1
        if usage is not None:
            usage.append({"input_tokens": 100, "output_tokens": 50, "elapsed_s": 0.01})
        if "visual scene analyst" in prompt:
            state["bind_calls"] += 1
            return json.dumps({
                "style": style,
                "style_reason": f"Matched {style} from request.",
                "mood": {"tone": "warm", "palette_hex": ["#d6c4aa", "#c84b3a", "#6e8b5b"], "summary": "warm studio"},
                "objects": [
                    {
                        "uid": "RedBox",
                        "label": "red box on floor",
                        "role": "editable",
                        "material": "wood",
                        "approx_size": [0.5, 0.5, 0.5],
                        "anchors": [{"frame": 0, "u": 100, "v": 75, "part": "center"}],
                        "notes": "red painted storage box",
                    },
                    {
                        "uid": "AnchorLamp",
                        "label": "fixed lamp",
                        "role": "locked",
                        "material": "metal",
                        "approx_size": [0.35, 1.1, 0.35],
                        "anchors": [{"frame": 0, "u": 40, "v": 60, "part": "center"}],
                        "notes": "tall locked floor lamp",
                    },
                ],
                "relations": [],
                "walk_task": {
                    "description": "Walk from front-left to back-left",
                    "start": {"frame": 0, "u": 50, "v": 105},
                    # Keep the lifted span above 0.7 m so the stub uses both floor anchors.
                    "end": {"frame": 0, "u": 65, "v": 75},
                },
                "probe": {"uid": "RedBox", "shift_hint": [0.1, 0.0, 0.0]},
            })

        if "scene critic" in prompt:
            state["critic_calls"] += 1
            return json.dumps({"edits": []})
        state["stage3_attempts"] += 1
        if fail_first_compile and state["stage3_attempts"] == 1:
            return json.dumps({"groups": []}) if style in ("ink", "toon") else json.dumps({"room": {}})

        if style in ("lowpoly", "voxel"):
            doc = {
                "room": {
                    "assets": {
                        "FloorSlab": {"parts": [{"op": "box", "color": "#c8b89d", "size": [4.6, 0.2, 4.6], "at": [0, -0.1, 0]}]},
                        "BackWall": {"parts": [{"op": "box", "color": "#e0d8cc", "size": [4.6, 2.6, 0.2], "at": [0, 1.3, 0]}]},
                        "BoxAsset": {
                            "pitch": 0.04,
                            "parts": [
                                {"op": "box", "color": "#c84b3a", "size": [0.5, 0.44, 0.5], "at": [0, 0.22, 0]},
                                {"op": "box", "color": "#a83a2c", "size": [0.54, 0.06, 0.54], "at": [0, 0.47, 0]},
                            ],
                        },
                        "LampAsset": {
                            "pitch": 0.04,
                            "parts": [
                                {"op": "rod", "a": [0, 0, 0], "b": [0, 1.0, 0], "radius": 0.04, "color": "#4c4a46", "segments": 8},
                                {"op": "box", "color": "#f2e2b8", "size": [0.3, 0.24, 0.3], "at": [0, 1.12, 0]},
                            ],
                        },
                    },
                    "instances": [
                        {"id": "Floor", "asset": "FloorSlab", "at": [0, 0, 0], "yaw": 0},
                        {"id": "WallNorth", "asset": "BackWall", "at": [0, 0, -2.3], "yaw": 0},
                        {"id": "RedBox", "asset": "BoxAsset", "at": [1.1, 0, -0.6], "yaw": 0},
                        {"id": "AnchorLamp", "asset": "LampAsset", "at": [-1.4, 0, -1.3], "yaw": 0},
                    ],
                },
                "rig": {"lights": [["KeyLight", [0, 2.2, 0.4], "fff2dc", 5.0, 7.0, True, 0.35]]},
                "items": ["RedBox"],
                "guide": [[t * 2.5, -0.8, 1.5, 1.2 - 0.1 * t, 0.2, 0.8, -0.8, 60] for t in range(8)]
                + [[20.0, -0.8, 1.5, 1.2, 0.2, 0.8, -0.8, 60]],
            }
            return json.dumps(doc)

        spec = {
            "groups": [
                {
                    "uid": "Floor",
                    "at": [0, 0, 0],
                    "parts": [{"op": "box", "at": [0, -0.1, 0], "size": [4.6, 0.2, 4.6], "color": "#c8b89d", "family": "wood"}],
                },
                {
                    "uid": "WallNorth",
                    "at": [0, 0, -2.3],
                    "parts": [{"op": "box", "at": [0, 1.3, 0], "size": [4.6, 2.6, 0.2], "color": "#e0d8cc", "family": "matte"}],
                },
                {
                    "uid": "RedBox",
                    "at": [1.1, 0, -0.6],
                    "pattern": 1 if style == "ink" else 0,
                    "parts": [
                        {"op": "box", "at": [0, 0.22, 0], "size": [0.5, 0.44, 0.5], "color": "#c84b3a", "family": "wood", "r": 0.2},
                        {"op": "box", "at": [0, 0.47, 0], "size": [0.54, 0.06, 0.54], "color": "#a83a2c", "family": "wood", "r": 0.15},
                    ],
                },
                {
                    "uid": "AnchorLamp",
                    "at": [-1.4, 0, -1.3],
                    "parts": [
                        {"op": "rod", "a": [0, 0, 0], "b": [0, 1.0, 0], "r": 0.035, "color": "#4c4a46", "family": "metal"},
                        {"op": "loft", "at": [0, 1.15, 0], "size": [0.34, 0.26, 0.34],
                         "profile": [[0, 1.0, 1.0], [1, 0.65, 0.65]], "color": "#f5e3b3", "family": "emissive", "r": 1.0},
                    ],
                },
            ],
            "lighting": {
                "sun": [-38, 42, 0],
                "sun_energy": 1.3,
                "sun_color": "fff3dc",
                "ambient": 0.35,
                "ambient_color": "dbe6ff",
                "background": "cde0f5",
                "ink": 0.85 if style == "ink" else 0.35,
                "lights": [{"at": [0, 2.2, 0.4], "color": "fff2dc", "energy": 2.4, "range": 7.0, "shadow": False, "size": 0.4}],
            },
        }
        return json.dumps(spec)

    run.state = state
    return run


def test_helpers():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert sanitize_uid("red box #1") == "red_box_1"
    assert sanitize_uid("world") == "Item_world"
    assert infer_style_hint("做成温暖的动画风客厅") == "toon"
    assert infer_style_hint("Borderlands ink comic room") == "ink"
    assert infer_style_hint("体素风格工作间") == "voxel"
    assert infer_style_hint("low-poly diorama") == "lowpoly"
    # P1 #3 regression: common English substrings must not false-trigger "ink" or "cel".
    assert infer_style_hint("pink porcelain sink with brass link") is None


@pytest.mark.parametrize("resume", [False, True])
def test_empty_depth_fails_at_observe_before_agent_calls(tmp_path, monkeypatch, resume):
    cap = _make_synthetic_capture(tmp_path / "cap", n_frames=3)
    work = tmp_path / "work"
    if resume:
        assert observe_capture(cap, work)["usable_depth_frames"] == 3
    for path in (cap / "depth").glob("*.png"):
        assert cv2.imwrite(str(path), np.zeros((120, 160), np.uint16))
    message = "Calibrated capture has no usable depth maps; cannot ground 3D geometry"
    with pytest.raises(ValueError, match=message):
        observe_capture(cap, work)
    bind = Mock(wraps=bind_intent)
    monkeypatch.setattr("scenon.create.pipeline.bind_intent", bind)
    runner = _stub_runner("toon")
    with pytest.raises(ValueError, match=message):
        create_world(cap, tmp_path / "out", "Build a room", work_dir=work, resume=resume,
                     skip_deliver=True, runner=runner)
    bind.assert_not_called()
    report = read(work / "create_report.json")
    assert report["failed_stage"] == "observe"
    assert report["usage"] == []
    assert runner.state["calls"] == 0


def test_only_late_frame_has_usable_depth(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap", n_frames=7)
    for i in range(6):
        assert cv2.imwrite(str(cap / f"depth/frame_{i:04d}.png"), np.zeros((120, 160), np.uint16))
    obs = observe_capture(cap, tmp_path / "work", max_views=1)
    assert obs["usable_depth_frames"] == 1
    assert [v["frame"] for v in obs["key_views"]] == [6]
    assert obs["partition"]["fit"] == list(range(7))
    tm.creation.box().export(tmp_path / "Room.glb")
    metrics = _depth_metrics(tmp_path, obs, cap, split_key="fit_guard")
    assert metrics["views"] == [6]


def test_key_frames_backfill_with_rgb_before_using_held_out_views():
    poses = np.repeat(np.eye(4)[None], 12, axis=0)
    poses[:, 0, 3] = np.arange(len(poses))
    split = partition(poses)
    fit, guard, test = split["fit"], split["guard"], split["test"]
    assert set(_select_key_frames(poses, 2, set(range(12)))) <= set(fit)
    usable = [fit[0], guard[0], test[0]]
    assert _select_key_frames(poses, 2, usable) == sorted(usable[:2])
    for k in (3, 4, len(fit) + len(guard)):
        selected = _select_key_frames(poses, k, usable)
        assert len(set(selected)) == k
        assert set(usable[:2]) <= set(selected) <= set(fit + guard)


def test_stage1_geometry_independent_of_held_out_pixels(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap")
    before = observe_capture(cap, tmp_path / "work")
    test = before["partition"]["test"]
    assert test and set(before["geometry_sample_frames"]).isdisjoint(test)
    assert before["geometry_used_test_fallback"] is False
    for i in test:
        assert cv2.imwrite(str(cap / f"depth/frame_{i:04d}.png"), np.full((120, 160), 9000, np.uint16))
    after = observe_capture(cap, tmp_path / "work")
    assert before["calibration_sha256"] != after["calibration_sha256"]
    for key in ("t_canon", "floor_rms_m", "floor_support_points", "wall_yaw_deg", "floor_bounds",
                "ceiling_y", "has_ceiling", "wall_planes", "geometry_sample_frames"):
        assert json.dumps(before[key]) == json.dumps(after[key])


@pytest.mark.parametrize("axis,stride", [(0, 8), (2, 64)])  # Z-up, no depth stencils at stride 64.
def test_stage1_geometry_independent_of_held_out_pose(tmp_path, axis, stride):
    cap = _make_synthetic_capture(tmp_path / "cap")
    before = observe_capture(cap, tmp_path / "work", stride=stride)
    frame = before["partition"]["test"][0]
    transforms = read(cap / "transforms.json")
    transforms["frames"][frame]["transform_matrix"][axis][3] += 4
    write(cap / "transforms.json", transforms)
    after = observe_capture(cap, tmp_path / "work", stride=stride)
    assert before["partition"]["test"] == after["partition"]["test"]
    assert before["calibration_sha256"] != after["calibration_sha256"]
    for key in ("floor_bounds", "t_canon", "ceiling_y", "wall_planes"):
        assert before[key] == after[key]


def test_wall_planes_exclude_held_out_depth(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap")
    split = observe_capture(cap, tmp_path / "work")["partition"]
    for i in split["fit"] + split["guard"]:
        assert cv2.imwrite(str(cap / f"depth/frame_{i:04d}.png"), np.zeros((120, 160), np.uint16))

    obs = observe_capture(cap, tmp_path / "work", stride=2)
    assert obs["usable_depth_frames"] == len(split["test"]) > 0
    assert obs["geometry_used_test_fallback"] is True
    assert obs["geometry_sample_frames"] == sorted(split["test"])
    exposure = exposure_record(obs, {})
    assert exposure["geometry_sample_frames"] == sorted(split["test"])
    tm.creation.box().export(tmp_path / "Room.glb")
    assert _depth_metrics(tmp_path, obs, cap, split_key="test", exposure=exposure) is None
    assert obs["wall_plane_frames"] == []
    assert obs["wall_planes"] == {}


def test_held_out_depth_excludes_exposed_key_views(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap")
    obs = observe_capture(cap, tmp_path / "work")
    test = sorted(obs["partition"]["test"])
    assert test and set(test).isdisjoint(v["frame"] for v in obs["key_views"])

    # A cached observation may have shown test frames to binding and authoring.
    tm.creation.box().export(tmp_path / "Room.glb")
    obs["key_views"].append({"frame": test[0]})
    assert _depth_metrics(tmp_path, obs, cap, split_key="test") is None
    assert _depth_metrics(tmp_path, obs, cap, split_key="test", exposure={})["views"] == test[1:]
    obs["key_views"].extend({"frame": i} for i in test[1:])
    assert _depth_metrics(tmp_path, obs, cap, split_key="test", exposure={}) is None


def test_depth_metrics_validate_sampled_depth_before_view_cap(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap", n_frames=7)
    off_grid = np.full((120, 160), 1500, np.uint16)
    off_grid[::4, ::4] = 0
    for i in range(6):
        assert cv2.imwrite(str(cap / f"depth/frame_{i:04d}.png"), off_grid)
    obs = observe_capture(cap, tmp_path / "work")
    assert obs["usable_depth_frames"] == 7
    tm.creation.box().export(tmp_path / "Room.glb")
    assert _depth_metrics(tmp_path, obs, cap, split_key="fit_guard")["views"] == [6]


def test_depth_metrics_skip_empty_views_and_splits(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap", n_frames=3)
    assert cv2.imwrite(str(cap / "depth/frame_0000.png"), np.zeros((120, 160), np.uint16))
    obs = observe_capture(cap, tmp_path / "work")
    assert obs["usable_depth_frames"] == 2
    tm.creation.box().export(tmp_path / "Room.glb")
    metrics = _depth_metrics(tmp_path, obs, cap, split_key="fit_guard")
    assert metrics["views"] == [1, 2]
    obs["partition"]["test"] = [0]
    assert _depth_metrics(tmp_path, obs, cap, split_key="test") is None


def test_estimate_wall_planes_recovers_interior_room():
    rng = np.random.default_rng(42)
    points, normals = [], []
    expected = {"west_x": -2.4, "east_x": 1.8, "north_z": -1.6, "south_z": 2.1}
    for key, coord in expected.items():
        axis = 0 if key.endswith("_x") else 2
        pts = rng.uniform([-2.4, 0.3, -1.6], [1.8, 2.6, 2.1], size=(120, 3))
        pts[:100, axis] = coord + rng.uniform(-0.03, 0.03, 100)
        pts[100:, axis] = coord / 2  # A smaller parallel surface.
        nrm = np.zeros_like(pts)
        nrm[:, axis] = -np.sign(coord)
        points.append(pts)
        normals.append(nrm)
    walls = _estimate_wall_planes(np.vstack(points), np.vstack(normals))
    assert walls.keys() == expected.keys()
    for key, coord in expected.items():
        assert walls[key]["coord"] == pytest.approx(coord, abs=0.05)
        assert walls[key]["support"] == 100


@pytest.mark.parametrize("axis", [0, 2])
def test_estimate_wall_planes_omits_contradictory_pair(axis):
    # The two outward-facing sides of a divider point away from each other.
    normals = np.repeat([[1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1]], 60, axis=0)
    points = -2.0 * normals
    points[:, 1] = 1
    points[:, axis] = .3 * normals[:, axis]
    walls = _estimate_wall_planes(points, normals)
    assert walls.keys() == ({"north_z", "south_z"} if axis == 0 else {"west_x", "east_x"})


def test_wall_mode_spans_bin_boundary_despite_extreme_outlier():
    x = np.repeat([0., 1.04, 1.06, 1e9], [39, 36, 36, 1])
    points = np.column_stack((x, np.ones_like(x), np.zeros_like(x)))
    walls = _estimate_wall_planes(points, np.tile([1, 0, 0], (len(x), 1)))
    assert walls == {"west_x": {"coord": pytest.approx(1.05), "support": 72}}


def test_estimate_wall_planes_filters_weak_and_invalid_samples():
    points = np.zeros((100, 3))
    assert _estimate_wall_planes(points, np.tile([0, 1, 0], (100, 1))) == {}
    normals = np.tile([1., 0., 0.], (100, 1))
    points[:, 0] = -2
    points[:60, 1] = 1
    assert _estimate_wall_planes(points, normals) == {"west_x": {"coord": -2, "support": 60}}
    points[0, 2] = np.nan
    normals[1, 2] = np.inf
    assert _estimate_wall_planes(points, normals) == {}  # Below min_samples after filtering.
    points[:, 1] = 1
    points[:, 0] = np.repeat([0., 1., 2., 3.], 25)
    assert _estimate_wall_planes(points, normals) == {}  # No mode reaches min_inliers.
    assert _estimate_wall_planes(points, normals, min_inliers=20, min_fraction=0.3) == {}


def test_stage1_observe_and_stage2_bind(tmp_path):
    cap_dir = _make_synthetic_capture(tmp_path / "cap")
    work = tmp_path / "work"
    obs = observe_capture(cap_dir, work, max_views=4, stride=2)
    assert obs["wall_planes"]["north_z"]["support"] >= 40
    assert obs["wall_plane_frames"] and set(obs["wall_plane_frames"]).isdisjoint(obs["partition"]["test"])
    assert read(work / "stage1_observation.json")["wall_planes"] == obs["wall_planes"]

    t = np.asarray(obs["t_canon"], float)
    assert obs["wall_planes"]["north_z"]["coord"] == pytest.approx(t[2, 3] - 2.1, abs=0.05)
    np.testing.assert_allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-6)
    assert np.linalg.det(t[:3, :3]) == pytest.approx(1.0, abs=1e-6)
    # P0 #1 regression: verify wall normals align to canonical X/Z axes (modulo 90 deg) within 2 deg.
    from scenon.creation.observe import Capture, surface_samples, views as sample_views
    cap = Capture(cap_dir, load_sparse=False)
    nrms = np.vstack([surface_samples(v)[1] for v in sample_views(cap, [0, 5, 11], stride=2, transform=t)])
    horiz = nrms[np.abs(nrms[:, 1]) < 0.25]
    angles = np.arctan2(horiz[:, 2], horiz[:, 0])
    residual_deg = abs(math.degrees(0.25 * math.atan2(float(np.mean(np.sin(4 * angles))), float(np.mean(np.cos(4 * angles))))))
    assert residual_deg < 2.0, f"Wall yaw did not cancel: residual={residual_deg:.2f} deg"
    assert len(obs["key_views"]) == 4
    first_img = cv2.imread(obs["key_views"][0]["image"])
    assert first_img.shape[:2] == (120 + 34, 160 + 46)

    runner = _stub_runner("toon")
    binding = bind_intent(cap_dir, obs, "Warm anime room; keep lamp locked, red box movable.",
                          work, style="auto", runner=runner)
    assert binding["style"] == "toon"
    by_uid = {o["uid"]: o for o in binding["objects"]}
    assert by_uid["RedBox"]["origin"] == "observed"
    assert by_uid["RedBox"]["evidence"]
    assert by_uid["AnchorLamp"]["role"] == "locked"


def test_compact_anchors_keeps_first_four_valid_parts():
    invalid = [None, {}, {"xyz": [1, 2]}, {"xyz": (1, 2, 3)},
               *[{"part": part, "xyz": [1, 2, 3]} for part in (None, {}, True, "", "  ")],
               *[{"xyz": [1, x, 3]} for x in (True, "2", math.nan, math.inf)]]
    chair = {"uid": "Chair", "anchor_xyz": [1, 0.5, 2], "notes": "wood"}
    lifted = [*invalid, {"part": "seat", "xyz": [1, 0.4567, 2]}, *[{"xyz": [x, 1, 2]} for x in range(4)]]
    objects = [{**chair, "lifted_anchors": lifted}, {"uid": "Box", "lifted_anchors": invalid}]
    assert _compact_anchors({"objects": objects}) == [
        {**chair, "part_anchors": [
            {"part": "seat", "xyz": [1, 0.457, 2]},
            {"part": "part", "xyz": [0, 1, 2]},
            {"part": "part", "xyz": [1, 1, 2]},
            {"part": "part", "xyz": [2, 1, 2]},
        ]},
        {"uid": "Box"},
    ]


@pytest.mark.parametrize("style,author_prompt", [("lowpoly", _world_author_prompt), ("toon", _anime_author_prompt)])
def test_author_prompt_optional_grounding(style, author_prompt):
    obs = {"floor_bounds": [-3, 3, -2, 2], "ceiling_y": 2.6, "has_ceiling": True,
           "wall_planes": {}, "key_views": []}
    binding = {"intent": "Furnish the room", "style": style, "relations": [], **_minimal_binding()}
    empty = author_prompt(obs, binding)
    for key in ("wall_planes", "key_view_eyes", "relations", "part_anchors"):
        assert key not in empty

    obs["wall_planes"] = {"west_x": {"coord": -2.1004, "support": 300},
                          "east_x": {"coord": math.inf}, "other": {"coord": 0}}
    obs["key_views"] = ({"eye": [-2.5123, 1.5, 0]}, {}, {"eye": [0, False, 1]}, {"eye": [0, 1, math.nan]})
    seat = {"part": "seat", "xyz": [1, 0.45, 2]}
    lifted = [{"part": part, "xyz": [1, 2, 3]} for part in (None, {}, True, " ")]
    binding["objects"].append({"uid": "Chair", "lifted_anchors": [*lifted, seat]})
    support = {"kind": "support", "parent": "Chair", "child": "RedBox"}
    contact = {**support, "kind": "contact"}
    invalid = [None, [0, 1], [0, 0, 0], [1e-6, 0, 0], [True, 0, 0], ["1", 0, 0],
               [math.nan, 0, 0], [0, math.inf, 0]]
    binding["relations"] = [None, {}, {**support, "parent": False}, support, contact,
                            {**contact, "normal": (1, 0, 0)},
                            *[{**contact, "normal": n} for n in invalid]]
    prompt = author_prompt(obs, binding)

    def payload(key):
        data = prompt.split(f"- {key}", 1)[1].split(":", 1)[1]
        return json.JSONDecoder().raw_decode(data.lstrip())[0]

    assert payload("wall_planes") == {"west_x": -2.1}
    assert "doorway" in prompt and "Floor spanning floor_bounds" in prompt
    assert payload("key_view_eyes") == [[-2.512, 1.5, 0.0]] and "NEVER block" in prompt
    assert payload("grounded objects")[-1]["part_anchors"] == [seat]
    assert payload("relations") == [support, contact, {**contact, "normal": [1, 0, 0]}]
    assert "NaN" not in prompt and "Infinity" not in prompt
    assert "flush" in prompt and "footprint" in prompt and "backrests" in prompt


@pytest.mark.parametrize("style,author_prompt", [("lowpoly", _world_author_prompt), ("toon", _anime_author_prompt)])
@pytest.mark.parametrize("planes,views", [
    (None, "bad"), ([], [{"eye": [True, 0, 0]}]), ({"west_x": None}, 42),
    ({"west_x": {}}, None), ({"west_x": {"coord": True}}, [{}]),
    ({"west_x": {"coord": math.nan}}, [{"eye": [1, 2]}]),
    ({"west_x": {"coord": math.inf}}, [None]),
])
def test_author_prompt_omits_malformed_grounding(style, author_prompt, planes, views):
    obs = {"floor_bounds": [-3, 3, -2, 2], "ceiling_y": 2.6, "has_ceiling": True,
           "wall_planes": planes, "key_views": views}
    binding = {"intent": "Furnish the room", "style": style, "relations": "bad", **_minimal_binding()}
    prompt = author_prompt(obs, binding)
    for key in ("wall_planes", "key_view_eyes", "relations"):
        assert f"- {key}:" not in prompt


def test_author_and_compile_skips_null_byte_image_path(tmp_path):
    obs = {"floor_bounds": [-3, 3, -2, 2], "ceiling_y": 2.6, "has_ceiling": True,
           "key_views": [{"image": "bad\x00name"}, {"image": ""}]}
    binding = {"style": "toon", "intent": "Furnish", "objects": [{"uid": "Floor", "role": "static"}],
               "walk_task": {"start_xz": [-1, 0], "end_xz": [1, 0]}}
    seen_images = []

    def runner(prompt, images, *_args):
        seen_images.extend(images)
        return json.dumps({"groups": [{"uid": "Floor", "parts": [{"op": "box", "size": [6, 0.2, 4]}]}]})

    author_and_compile(obs, binding, tmp_path, runner=runner)
    assert seen_images == []


def test_anime_rotated_parts_rotate_in_place(tmp_path):
    """P0 #2 regression: rotated box/loft/ball parts with nonzero `at` must stay centered at `group.at + part.at`."""
    spec = {
        "groups": [
            {
                "uid": "WreathBox",
                "at": [1.0, 0.0, 2.0],
                "parts": [
                    {"op": "box", "at": [0.2, 1.5, 0.3], "size": [0.2, 0.08, 0.04], "rot": [0, 0, 25], "color": "#cc5533", "family": "fabric"},
                ],
            },
            {
                "uid": "TiltedBall",
                "at": [-0.5, 0.0, 0.5],
                "parts": [
                    {"op": "ball", "at": [0.3, 1.2, -0.2], "radii": [0.1, 0.2, 0.1], "rot": [15, 30, -20], "color": "#55aa44", "family": "foliage"},
                ],
            },
        ],
    }
    out = tmp_path / "anime"
    compile_anime_spec(spec, out, {"objects": []}, "toon")
    scene = Scene.load(out)
    box_center = scene.instances["WreathBox"].world_mesh().bounds.mean(axis=0)
    ball_center = scene.instances["TiltedBall"].world_mesh().bounds.mean(axis=0)
    np.testing.assert_allclose(box_center, [1.2, 1.5, 2.3], atol=1e-3)
    np.testing.assert_allclose(ball_center, [-0.2, 1.2, 0.3], atol=1e-3)


def test_anime_enforces_colliders_only_for_bound_editables(tmp_path):
    roles = {"Box": "editable", "Lamp": "locked", "Fixture": "static"}
    binding = {"objects": [{"uid": uid, "role": role} for uid, role in roles.items()]}
    groups = [
        {"uid": uid, "collider": False, "parts": [{"op": "box", "size": [0.2] * 3}]}
        for uid in [*roles, "Decoration"]
    ]
    compile_anime_spec({"groups": groups}, tmp_path, binding, "toon")
    scene = Scene.load(tmp_path)
    assert {uid: obj.collision for uid, obj in scene.instances.items()} == {
        "Box": True, "Lamp": False, "Fixture": False, "Decoration": False,
    }


@pytest.mark.parametrize("style, lighting, expected", [
    ("toon", {}, (0.95, 0.30, 0.85)),
    ("ink", {"sun_energy": 1.52, "ambient": 0.43, "window_glow": 2}, (1.15, 0.38, 1.1)),
    ("toon", {"sun_energy": -1, "ambient": 0, "window_glow": -1}, (0, 0.05, 0)),
])
def test_anime_exposure_limits(tmp_path, style, lighting, expected):
    spec = {"groups": [{"uid": "Box", "parts": [{"op": "box", "size": [1] * 3}]}], "lighting": lighting}
    settings = compile_anime_spec(spec, tmp_path, {"objects": []}, style)
    assert (settings["sun_energy"], settings["ambient"], settings["window_glow"]) == expected


@pytest.mark.parametrize("energies, expected", [
    ([1.1, 0.6666, 0], [1.1, 0.6666, 0]),  # No rescaling or rounding.
    ([2, 1, 0], [1.4, 0.7, 0]),           # Peak only.
    ([1.2, 1.2, 1, 0.6], [0.96, 0.96, 0.8, 0.48]),  # Total only.
    ([3, 2, 2, 2], [3.2 / 3] + [6.4 / 9] * 3),
    ([3, 7, 7], [3.2 * e / 17 for e in (3, 7, 7)]),  # Floating-point overshoot.
    # The unscaled sum exceeds 3.2 even though the relative sum suggests no scaling.
    ([0.8047106031987511, 1.0362847710690257, 1.3590046257322237],
     [0.8047106031987511, 1.0362847710690257, 1.3590046257322237]),
    ([1.1] * 3, [3.2 / 3] * 3),
    ([1e308, 1e308], [1.4, 1.4]),
    ([2.0, 0.0006], [1.4, 0.00042]),
    ([math.inf, 1.0], [1.1, 1.0]),
    ([math.nan, 1.0], [1.1, 1.0]),
    ([True, "1.5"], [1.1, 1.1]),
    ([-math.inf, None, -1], [1.1, 1.1, 0.0]),
    ([80, 20], [1.4, 0.35]),  # Peak is tighter, preserve the original 4:1 ratio.
])
def test_anime_light_energy_budget(tmp_path, energies, expected):
    lights = [{"at": [i, 2, 0], "energy": e} for i, e in enumerate(energies)]
    spec = {"groups": [{"uid": "Box", "parts": [{"op": "box", "size": [1] * 3}]}],
            "lighting": {"lights": lights}}
    settings = compile_anime_spec(spec, tmp_path, {"objects": []}, "ink")
    actual = [light["energy"] for light in settings["lights"]]
    assert all(math.isfinite(e) and 0 <= e <= 1.4 for e in actual)
    assert sum(actual) <= 3.2
    assert actual == pytest.approx(expected)
    valid = [(e, result) for e, result in zip(energies, actual)
             if type(e) in (int, float) and math.isfinite(e) and e > 0]
    for (a, x), (b, y) in zip(valid, valid[1:]):
        assert x > 0 and y > 0
        assert x / y == pytest.approx(a / b)


def test_anime_invalid_lighting_uses_finite_defaults(tmp_path):
    spec = {
        "groups": [{"uid": "Box", "parts": [{"op": "box", "size": [1] * 3}]}],
        "lighting": {
            "ambient": True, "sun_energy": math.nan, "window_glow": "0.2", "ink": -math.inf,
            "sun": [False, math.inf, 12],
            "lights": [{"at": [1, math.nan, 3], "range": None, "size": True}],
        },
    }
    settings = compile_anime_spec(spec, tmp_path, {"objects": []}, "ink")
    json.dumps(settings, allow_nan=False)
    assert settings["sun"] == [-38, 42, 12]
    assert (settings["ambient"], settings["sun_energy"], settings["window_glow"], settings["ink"]) == (
        0.30, 0.95, 0.85, 0.85)
    light, = settings["lights"]
    assert light["at"] == [1, 0, 3]
    assert (light["energy"], light["range"], light["size"]) == (1.1, 7.0, 0.35)


@pytest.mark.parametrize("views,images", [
    (None, []), (42, []),
    ((None, {}, {"image": 42}, {"image": ""}, {"image": "view.jpg"}), ["view.jpg"]),
])
def test_author_collects_only_valid_key_view_images(tmp_path, views, images):
    obs = {"floor_bounds": [-2, 2, -2, 2], "ceiling_y": 2.6, "has_ceiling": True, "key_views": views}
    binding = {"intent": "Furnish the room", "style": "toon", **_minimal_binding()}
    runner = Mock(return_value=json.dumps({"groups": [
        {"uid": "RedBox", "parts": [{"op": "box", "size": [1, 1, 1]}]},
    ]}))
    author_and_compile(obs, binding, tmp_path, runner=runner, max_repairs=0)
    assert runner.call_args.args[1] == [Path(image).resolve() for image in images]


def test_author_persists_finite_anime_lighting(tmp_path):
    obs = {"floor_bounds": [-2, 2, -2, 2], "ceiling_y": 2.6, "has_ceiling": True, "key_views": []}
    binding = {"intent": "Light the room", "style": "toon", **_minimal_binding()}
    runner = Mock(return_value="""{
        "groups": [{"uid": "RedBox", "parts": [{"op": "box", "size": [1, 1, 1]}]}],
        "lighting": {"sun_energy": NaN, "ambient": Infinity, "window_glow": 1e309,
                     "lights": [{"at": [0, -Infinity, 1], "energy": 1e309}]}
    }""")
    _, spec = author_and_compile(obs, binding, tmp_path, runner=runner, max_repairs=0)
    saved = read(tmp_path / "stage3_spec.json")
    json.dumps(saved, allow_nan=False)
    assert saved == spec
    lighting = saved["lighting"]
    assert (lighting["sun_energy"], lighting["ambient"], lighting["window_glow"]) == (0.95, 0.30, 0.85)
    light, = lighting["lights"]
    assert light["at"] == [0, 0, 1] and light["energy"] == 1.1


@pytest.mark.parametrize("items", [["Fixture", "Lamp", "Box"], ["Fixture"], []])
def test_world_items_exclude_fixed_objects_even_on_fallback(items):
    roles = {"Fixture": "static", "Lamp": "locked", "Box": "editable"}
    binding = {"objects": [{"uid": uid, "role": role} for uid, role in roles.items()]}
    instances = [{"id": uid, "asset": uid} for uid in ["Floor", *roles]]
    doc = {"room": {"instances": instances}, "items": items}
    assert _sanitize_world_doc(doc, binding)["items"] == ["Box"]


def test_author_repairs_missing_static_object(tmp_path):
    obs = {"floor_bounds": [-2, 2, -2, 2], "ceiling_y": 2.6, "has_ceiling": True, "key_views": []}
    binding = {
        "intent": "Keep the fixture in place", "style": "toon",
        "objects": [{"uid": "Fixture", "role": "static"}],
        "walk_task": {"start_xz": [0, 1], "end_xz": [0, -1]},
    }
    floor = {"uid": "Floor", "parts": [{"op": "box", "size": [4, 0.2, 4]}]}
    fixture = {"uid": "Fixture", "parts": [{"op": "box", "size": [0.2] * 3}]}
    runner = Mock(side_effect=[json.dumps({"groups": groups}) for groups in ([floor], [floor, fixture])])
    scene_dir, _ = author_and_compile(obs, binding, tmp_path, runner=runner)
    assert runner.call_count == 2
    assert "Fixture" in Scene.load(scene_dir).instances


def test_arch_hints_low_platform_and_resume_validation(tmp_path):
    """P1 #1, #2, #4 regressions: FloorLamp/WallClock stay unlocked, low platform doesn't shift floor_y, nested work_dir rejected."""
    from scenon.core.scene import Instance, Part

    scene = Scene(grouped=True)
    for uid, at, size in [
        ("Floor", [0, -0.1, 0], [5.0, 0.2, 5.0]),
        ("LowPlatform", [1.2, 0.07, 0.0], [1.2, 0.14, 1.2]),
        ("FloorLamp", [-1.5, 0.5, 0.0], [0.3, 1.0, 0.3]),
        ("WallClock", [0.0, 1.8, -2.0], [0.3, 0.3, 0.08]),
    ]:
        scene.instances[uid] = Instance(
            uid, tm.transformations.translation_matrix(at),
            {uid + "_m": Part(tm.creation.box(size), {"family": "matte"})},
        )
    sdir = tmp_path / "scene"
    scene.save(sdir)
    obs = {
        "floor_bounds": [-2.5, 2.5, -2.5, 2.5],
        "key_views": [{"eye": [0, 1.5, 2.0], "at": [0, 0.6, 0], "up": [0, 1, 0], "fov": 60}],
    }
    binding = {
        "intent": "Move floor lamp",
        "style": "toon",
        "style_reason": "test",
        "objects": [
            {"uid": "FloorLamp", "role": "editable", "origin": "observed"},
            {"uid": "WallClock", "role": "editable", "origin": "observed"},
        ],
        "relations": [],
        "walk_task": {"description": "walk", "start_xz": [-0.5, 1.5], "end_xz": [-0.5, -1.5]},
        "probe": {"uid": "FloorLamp", "shift_hint": [0.1, 0, 0]},
    }
    cfg = json.loads(build_delivery_settings(sdir, obs, binding, "toon", tmp_path).read_text())
    assert "Floor" in cfg["locked"]
    assert "FloorLamp" not in cfg["locked"] and "FloorLamp" in cfg["editable"]
    assert "WallClock" not in cfg["locked"] and "WallClock" in cfg["editable"]
    assert cfg["player"]["feet"][1] == pytest.approx(0.035, abs=1e-3)

    cap_dir = _make_synthetic_capture(tmp_path / "cap")
    dest = tmp_path / "dest"
    with pytest.raises(ValueError, match="outside destination"):
        create_world(cap_dir, dest, "Make a toon room", work_dir=dest / "nested", runner=_stub_runner("toon"))

    # Verify --resume invalidates Stage 2 & Stage 3 when --intent changes.
    work = tmp_path / "resume_work"
    runner = _stub_runner("toon")
    create_world(cap_dir, tmp_path / "o1", "Intent A", style="toon", work_dir=work, skip_deliver=True, refine_rounds=0, runner=runner)
    calls_1 = runner.state["calls"]
    create_world(cap_dir, tmp_path / "o2", "Intent B changed", style="toon", work_dir=work, resume=True, skip_deliver=True, refine_rounds=0, runner=runner)
    assert runner.state["calls"] == calls_1 + 2  # Both Stage 2 and Stage 3 re-ran for the changed intent.


def test_hero_cache_overlap_only_applies_to_genshin_delivery(tmp_path):
    dest = tmp_path / "out"
    work = dest / "nested"
    cap = _make_synthetic_capture(tmp_path / "cap")
    opts = dict(style="genshin", runner=_stub_runner("toon"), refine_rounds=0)
    with pytest.raises(ValueError, match="outside destination"):
        create_world(cap, dest, "Room", work_dir=work, **opts)
    with pytest.raises(ValueError, match="Hero cache"):
        create_world(cap, dest, "Room", hero_cache=dest / "cache", **opts)
    assert not dest.exists()
    report = create_world(cap, dest, "Room", work_dir=work, skip_deliver=True, **opts)
    assert report["status"] == "ok" and "delivery" not in report
    assert report["engineering_passed"] is True
    assert report["acceptance"] == dict(engineering_passed=True, final_hard_failures=0, reason=None)

    other = tmp_path / "toon"
    with pytest.raises(ValueError, match="Godot executable"):
        create_world(cap, other, "Room", style="toon", hero_cache=other, refine_rounds=0,
                     runner=_stub_runner("toon"))


def test_astar_route_avoids_center_obstacle(tmp_path):
    scene = Scene(grouped=True)
    from scenon.core.scene import Instance, Part

    def add_box(uid, at, size):
        pose = tm.transformations.translation_matrix(at)
        scene.instances[uid] = Instance(uid, pose, {uid + "_m": Part(tm.creation.box(size), {"family": "matte"})})

    add_box("Floor", [0, -0.1, 0], [5.0, 0.2, 5.0])
    # Four perimeter walls combined inside ONE single "Walls" group (its whole AABB spans the entire room!).
    walls = tm.util.concatenate([
        tm.creation.box([5.0, 2.6, 0.2]).apply_translation([0, 1.3, -2.5]),
        tm.creation.box([5.0, 2.6, 0.2]).apply_translation([0, 1.3, 2.5]),
        tm.creation.box([0.2, 2.6, 5.0]).apply_translation([-2.5, 1.3, 0]),
        tm.creation.box([0.2, 2.6, 5.0]).apply_translation([2.5, 1.3, 0]),
    ])
    scene.instances["Walls"] = Instance("Walls", np.eye(4), {"Walls_m": Part(walls, {"family": "matte"})})
    # Place a wide obstacle directly across x in [-0.7, 0.7], z in [-0.3, 0.3] blocking straight walk.
    add_box("Divider", [0, 0.5, 0], [1.4, 1.0, 0.6])

    obs = {"floor_bounds": [-2.5, 2.5, -2.5, 2.5]}
    player, routes = _plan_walk_route(scene, [0.0, 1.5], [0.0, -1.5], obs)
    assert player["height"] == PLAYER_HEIGHT
    assert player["radius"] == PLAYER_RADIUS
    assert len(routes) >= 1  # Must detour around the central divider despite single-group perimeter Walls.

    scene_dir = tmp_path / "scene"
    scene.save(scene_dir)
    obs["key_views"] = []
    binding = {
        "intent": "Walk around the divider",
        "objects": [{"uid": "Divider", "role": "editable"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    cfg = read(build_delivery_settings(scene_dir, obs, binding, "toon", tmp_path))
    validate(cfg, scene.instances.keys())
    _assert_clear_orbit_views(scene, cfg["views"])
    assert cfg["views"][0]["eye"] != cfg["views"][1]["eye"]
    for view in cfg["views"]:
        x, y, z = view["eye"]
        assert abs(x) < 2.4 and abs(z) < 2.4 and 1.0 < y < 2.45


@pytest.mark.parametrize("top", [0., .03])
def test_mixed_floor_supports_walking_but_blocks_raised_curb(top):
    scene = Scene()
    slab = tm.creation.box([4, .2, 4]).apply_translation([0, -.1, 0])
    curb = tm.creation.box([.2, .59, 2]).apply_translation([0, .295, 0])
    pose = tm.transformations.translation_matrix([3, top, -1])
    scene.add_world("Floor", None, pose, tm.util.concatenate([slab, curb]), {})

    floors, floor_y, obstacles = clearance._floor_geometry(scene, named=True)
    assert floor_y == pytest.approx(top)
    assert len(floors) == len(obstacles) == 1
    assert floors[0][0] == obstacles[0][0] == "Floor"
    np.testing.assert_allclose(floors[0][1].bounds, [[1, top, -3], [5, top, 1]], atol=1e-9)
    np.testing.assert_allclose(obstacles[0][1].bounds, [[2.9, top, -2], [3.1, top+.59, 0]], atol=1e-9)
    xs, zs, _, supported, free, by_uid, _ = _build_walk_grid(scene, {}, strict=True)
    center = (np.argmin(abs(xs-3)), np.argmin(abs(zs+1)))
    assert supported[center] and not free[center] and "Floor" in by_uid
    assert free[np.argmin(abs(xs-4)), center[1]]

    scene.instances["Floor"].collision = False
    assert clearance._floor_geometry(scene) == ([], 0., [])
    floors, _, obstacles = clearance._floor_geometry(scene, include_visuals=True)
    assert not floors and len(obstacles[0][1].faces) == len(slab.faces) + len(curb.faces)


@pytest.mark.parametrize("top", [.10, .16])
def test_elevated_legacy_floor_with_low_trim_remains_walkable(top):
    scene = Scene()
    slab = tm.creation.box([4, .2, 4]).apply_translation([0, top - .1, 0])
    edging = tm.creation.box([.05, .01, 4]).apply_translation([1.975, top + .005, 0])
    scene.add_world("Floor", None, np.eye(4), tm.util.concatenate([slab, edging]), {})
    floors, floor_y, obstacles = clearance._floor_geometry(scene)
    assert len(floors) == 1 and not obstacles
    assert floor_y == pytest.approx(top)
    obs = dict(floor_bounds=[-2, 2, -2, 2])
    assert check_walk_corridor(scene, [0, 1], [0, -1], obs, strict=True)["reachable"]


def test_isolated_curb_height_does_not_change_floor_or_free_cells():
    slab = tm.creation.box([4, .2, 4]).apply_translation([0, -.1, 0])
    expected = None
    for height in (.048, .10, .16, .161, .592):
        scene = Scene()
        curb = tm.creation.box([.2, height, 2]).apply_translation([0, height/2, 0])
        scene.add_world("Floor", None, np.eye(4), tm.util.concatenate([slab, curb]), {})
        xs, zs, y, _, free, obstacles, _ = _build_walk_grid(scene, {}, strict=True)
        assert y == pytest.approx(0) and "Floor" in obstacles
        assert free.any() and not free[np.argmin(abs(xs)), np.argmin(abs(zs))]
        if expected is None:
            expected = free
        np.testing.assert_array_equal(free, expected)


def test_mixed_floor_height_ignores_dense_trim_and_keeps_low_step_blocked():
    scene = Scene()
    slab = tm.creation.box([4, .2, 4]).apply_translation([0, -.1, 0])
    edging = tm.creation.box([.05, .024, 2]).subdivide().apply_translation([-1, .012, 0])
    step = tm.creation.box([.2, .048, 2]).apply_translation([0, .024, 0])
    post = tm.creation.box([.1, .5, .1]).apply_translation([1, .25, 0])
    scene.add_world("Platform", None, np.eye(4), tm.util.concatenate([slab, edging, step, post]), {})
    floors, floor_y, obstacles = clearance._floor_geometry(scene)
    assert floor_y == pytest.approx(0.)
    assert floors[0].bounds[1, 1] == pytest.approx(.024)
    assert obstacles[0][1].bounds[0, 0] == pytest.approx(-.1)


def test_tall_box_with_ground_level_underside_remains_an_obstacle():
    scene = Scene()
    box = tm.creation.box([2, 1.8, 2]).apply_translation([0, .9, 0])
    scene.add_world("Cabinet", None, np.eye(4), box, {})
    floors, _, obstacles = clearance._floor_geometry(scene)
    assert not floors and len(obstacles) == 1
    assert obstacles[0][0] == "Cabinet"
    np.testing.assert_allclose(obstacles[0][1].triangles, box.triangles)


def _corridor_scene(detour=True):
    scene = Scene()
    scene.add_world("Floor", None, np.eye(4), tm.creation.box([4.8, 0.2, 4.8]), {})
    if detour:
        divider = tm.creation.box([0.64, 1, 0.32]).apply_translation([0, 0.6, 0])
        scene.add_world("Divider", None, np.eye(4), divider, {})
    return scene


def test_fully_obstructed_corridor_reports_blockers():
    scene = _corridor_scene(detour=False)
    block = tm.creation.box([4.8, 1, 4.8]).apply_translation([0, .6, 0])
    scene.add_world("Block", None, np.eye(4), block, {})
    route = (scene, [0, 2], [0, -2], {})
    assert check_walk_corridor(*route) == dict(
        reachable=False, route_issue="no_free_walkable_floor", blocking_uids=["Block"], clearance_boxes=[],
    )
    with pytest.raises(ValueError, match="No supported walkable floor"):
        _walk_waypoints(*route, strict=True)


@pytest.mark.parametrize("detour", [False, True])
def test_reachable_corridor_reserves_compact_boxes_along_path(detour):
    scene = _corridor_scene(detour)
    floor_y = 0.1
    start, end = [0, 2], [0, -2]
    corridor = check_walk_corridor(scene, start, end, {})
    assert corridor["reachable"] and corridor["blocking_uids"] == []
    boxes = np.array(corridor["clearance_boxes"])
    np.testing.assert_allclose(boxes[:, 0, 1], floor_y + 0.05)
    np.testing.assert_allclose(boxes[:, 1, 1], floor_y + PLAYER_HEIGHT)
    radius = PLAYER_RADIUS + 0.08
    np.testing.assert_allclose(boxes[:, 1, ::2] - boxes[:, 0, ::2], 2 * radius)
    centers = boxes.mean(axis=1)[:, ::2]
    np.testing.assert_allclose(centers[[0, -1]], [start, end], atol=1e-9)
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    assert np.all((steps > 1e-9) & (steps <= radius + 1e-9))

    xs, zs, _, _, free, _, _ = _build_walk_grid(scene, {})
    cells = [(np.argmin(abs(xs - x)), np.argmin(abs(zs - z))) for x, z in (start, end)]
    path = _astar_grid(free, *cells)
    assert len(boxes) < len(path)
    for i, j in path:
        assert np.any(np.all(np.abs(centers - [xs[i], zs[j]]) <= radius, axis=1))
    for a, b, c in zip(path, path[1:], path[2:]):
        if not np.array_equal(np.subtract(b, a), np.subtract(c, b)):
            assert np.any(np.linalg.norm(centers - [xs[b[0]], zs[b[1]]], axis=1) < 1e-9)
    if detour:
        assert np.max(np.abs(centers[:, 0])) > 0.32 + radius


def test_detour_clearance_blocks_post_inside_turn():
    scene = _corridor_scene()
    corridor = check_walk_corridor(scene, [0, 2], [0, -2], {})
    assert corridor["reachable"]
    # The post is within PLAYER_RADIUS of the turn at (-0.24, 1.52).
    post = tm.creation.box([0.02, 1, 0.02]).apply_translation([-0.38, 0.6, 1.61])
    scene.add_world("Post", None, np.eye(4), post, {})
    report = layout.inspect(scene, {"Post"}, clearance=corridor["clearance_boxes"])
    assert not report["passed"] and "Post" in report["blocked"]


@pytest.mark.parametrize("reverse", [False, True])
def test_reachable_corridor_covers_snap_connector(reverse):
    near, far = [0, 0.2], [0, 2]
    start, end = (far, near) if reverse else (near, far)
    corridor = check_walk_corridor(_corridor_scene(), start, end, {})
    assert corridor["reachable"]
    boxes = np.array(corridor["clearance_boxes"])
    centers = boxes.mean(axis=1)[:, ::2]
    np.testing.assert_allclose(centers[[0, -1]], [start, end], atol=1e-9)
    snapped = [0, 0.56]
    radius = PLAYER_RADIUS + 0.08
    assert math.dist(near, snapped) > radius
    assert np.any(np.linalg.norm(centers - snapped, axis=1) < 1e-9)
    assert np.all(np.linalg.norm(np.diff(centers, axis=0), axis=1) <= radius + 1e-9)
    for point in np.linspace(near, snapped, 21):
        assert np.any(np.all((boxes[:, 0, ::2] <= point) & (point <= boxes[:, 1, ::2]), axis=1))


def test_free_orbit_prefers_clearance_behind_eye():
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    # The preferred 18% inset puts the left eye at x=-1.60, 6 cm in front of the panel.
    panel = tm.creation.box([0.1, 2.6, 5]).apply_translation([-1.71, 1.3, 0])
    scene.add_world("WallWest", None, np.eye(4), panel, {"collision": False})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    assert all(view["eye"][0] - panel.bounds[1, 0] >= 0.18 for view in views)
    assert views[0]["eye"][0] < 0
    assert views[1]["eye"] == pytest.approx([1.6, 2.15, 1.6])


@pytest.mark.parametrize("half_width, clearance", [(0.14, 0.08), (0.065, 0.03), (0.02, None)])
def test_free_orbit_prefers_tight_pair_over_spacious_single(half_width, clearance):
    scene = Scene()
    floor = tm.creation.box([1, 0.2, 4]).apply_translation([0, -0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    # Only the negative Z end admits an 18 cm eye box, all within a narrow cone.
    walls = tm.util.concatenate([
        tm.creation.box([0.5 - gap, 1.32, 2]).apply_translation([side * (0.5 + gap) / 2, 0.66, z])
        for z, gap in [(-1, 0.32), (1, half_width)] for side in (-1, 1)
    ])
    scene.add_world("Walls", None, np.eye(4), walls, {})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 1.32})
    if clearance is None:
        # Smaller tiers allow a farther single at y=1.14, too high for the largest tier.
        assert not opposing and len(views) == 1
        assert views[0]["eye"][1] < 1.32 - 0.20
        assert views[0]["eye"][2] < 0
        return
    assert opposing
    _assert_clear_orbit_views(scene, views)
    assert views[0]["eye"][2] < 0 < views[1]["eye"][2]
    assert clearance <= half_width - abs(views[1]["eye"][0]) < 0.18


def _dining_scene(table=None, floor_y=0.0):
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, floor_y - 0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    if table:
        bottom, top = table
        mesh = tm.creation.box([3.6, top - bottom, 1.6]).apply_translation([0, (bottom + top) / 2, 0])
        scene.add_world("DiningTable", None, np.eye(4), mesh, {})
    return scene


def _compiled_orbit_scene(tmp_path, *groups, table=False, floor_size=5):
    floor = {"uid": "Floor", "parts": [
        {"op": "box", "at": [0, -0.1, 0], "size": [floor_size, 0.2, floor_size]},
    ]}
    spec = {"groups": [floor, *groups]}
    if table:
        spec["groups"].append({"uid": "DiningTable", "parts": [
            {"op": "box", "at": [0, 1.28, 0], "size": [3.6, 0.2, 1.6]},
        ]})
    compile_anime_spec(spec, tmp_path, {"objects": []}, "toon")
    return Scene.load(tmp_path)


def test_free_orbit_prefers_clear_rack_views_at_tighter_clearance(tmp_path):
    # Diagonals graze the rack near the target. Only the narrow Z aisles
    # offer unobstructed views, with room for an 8 cm but not an 18 cm eye box.
    rack = {"uid": "Rack", "parts": [
        {"op": "box", "at": [x, 1.3, 0], "size": [0.04, 2.6, 0.26]}
        for x in (-0.09, 0.09)
    ]}
    walls = {"uid": "Walls", "parts": [
        {"op": "box", "at": [x, 1.3, z], "size": [0.06, 2.6, 2.1]}
        for x in (-0.2, 0.2) for z in (-1.45, 1.45)
    ]}
    scene = _compiled_orbit_scene(tmp_path, rack, walls)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    for view in views:
        x, _, z = view["eye"]
        assert abs(z) > 0.4 and 0.08 <= 0.17 - abs(x) < 0.18


@pytest.mark.parametrize("width", [5, 3.74])
@pytest.mark.parametrize("supported", [False, True])
def test_free_orbit_compiled_beveled_canopy(tmp_path, supported, width):
    canopy = {"uid": "Canopy", "parts": [
        {"op": "box", "at": [0, 1.3, 0], "size": [width, 0.2, width], "r": 0.1},
    ]}
    if supported:
        canopy["parts"].append({"op": "box", "at": [0, 0.6, 0], "size": [0.2, 1.2, 0.2], "r": 0.1})
    scene = _compiled_orbit_scene(tmp_path, canopy)
    mesh = scene.instances["Canopy"].world_mesh()
    vertices, faces, normals = mesh.vertices.copy(), mesh.faces.copy(), mesh.face_normals.copy()
    (lower, upper), = _overhead_bounds(mesh, 0.0)
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)
    np.testing.assert_array_equal(mesh.face_normals, normals)
    if supported:
        assert lower[1] == pytest.approx(1.2)
        assert np.all((upper - lower)[::2] >= 0.95 * width)
    else:
        half = width / 2
        np.testing.assert_allclose([lower, upper], [[-half, 1.2, -half], [half, 1.4, half]])

    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(0.99) for view in views)
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("thickness", [0.02, 0.20])
@pytest.mark.parametrize("width, bevel", [(4, 0), (3.8, 0.1)])
def test_free_orbit_thin_floor_canopy_coverage(tmp_path, thickness, width, bevel):
    # The canopy underside is at 1.2 m for either floor thickness.
    floor = {"uid": "Floor", "parts": [
        {"op": "box", "at": [0, -thickness / 2, 0], "size": [5, thickness, 5]},
    ]}
    canopy = {"uid": "Canopy", "parts": [
        {"op": "box", "at": [0, 1.3, 0], "size": [width, 0.2, width], "r": bevel},
    ]}
    compile_anime_spec({"groups": [floor, canopy]}, tmp_path, {"objects": []}, "toon")
    scene = Scene.load(tmp_path)
    # Counting both faces can double both sides of the coverage ratio.
    tops = _projected_floor_tops([scene.instances["Floor"].world_mesh()], 0.0)
    assert _projected_areas(tops).sum() == pytest.approx(25.0)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(0.99) for view in views)
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("length, width, depth, panel_y", [
    (5, 5, 4, 1.3),
    (8, 2.1, 3.9, 1.3),
    (8, 2.1, 3.9, 2.0),
])
def test_free_orbit_canopy_over_floor_gap_not_room_spanning(tmp_path, length, width, depth, panel_y):
    # The panel exceeds half the combined floor area but lies entirely in the gap.
    floor = {"uid": "Floor", "parts": [
        {"op": "box", "at": [x, -0.1, 0], "size": [1, 0.2, length]} for x in (-3.5, 3.5)
    ]}
    canopy = {"uid": "Canopy", "parts": [
        {"op": "box", "at": [0, panel_y, 0], "size": [width, 0.2, depth]},
    ]}
    compile_anime_spec({"groups": [floor, canopy]}, tmp_path, {"objects": []}, "toon")
    scene = Scene.load(tmp_path)
    tops = _projected_floor_tops([scene.instances["Floor"].world_mesh()], 0.0)
    (_, _, underside), = _overhead_components(scene.instances["Canopy"].world_mesh(), 0.0)
    assert _projected_overlap_area(underside, tops) == 0.0
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(2.15) for view in views)
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("yaw", [0, 45])
def test_free_orbit_overhanging_canopy_below_half_floor_coverage(tmp_path, yaw):
    # Overhanging slab shifted off the floor covers < 50% of floor area in both 0° and 45° orientations.
    canopy = {"uid": "Canopy", "at": [1.8, 0, 0], "yaw": yaw, "parts": [
        {"op": "box", "at": [0, 1.3, 0], "size": [2.6, 0.2, 5.0]},
    ]}
    scene = _compiled_orbit_scene(tmp_path, canopy)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(2.15) for view in views)
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("yaw", [0, 2, 3, 17, 38, 45, 52])
def test_free_orbit_exact_half_floor_canopy_rotation_invariant(tmp_path, yaw):
    # sqrt(12.5) square has exact 50% area (12.5 m^2) and fits inside 5 x 5 m at every yaw.
    side = math.sqrt(12.5)
    canopy = {"uid": "Canopy", "yaw": yaw, "parts": [
        {"op": "box", "at": [0, 1.3, 0], "size": [side, 0.2, side]},
    ]}
    scene = _compiled_orbit_scene(tmp_path, canopy)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(0.99) for view in views)
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("size, yaw", [(80, 90), (60, 51), (100, 60)])
def test_free_orbit_large_rotated_half_floor_canopy(size, yaw):
    # Opposite rotations produce coincident edges with slightly different round-off.
    scene = Scene()
    floor = tm.creation.box([size, 0.2, size]).apply_translation([0, -0.1, 0])
    canopy = tm.creation.box([size, 0.2, size / 2]).apply_translation([0, 1.3, 0])
    for uid, mesh, angle in [("Floor", floor, yaw), ("Canopy", canopy, yaw + 180)]:
        mesh.apply_transform(tm.transformations.rotation_matrix(math.radians(angle), [0, 1, 0]))
        scene.add_world(uid, None, np.eye(4), mesh, {})

    tops = _projected_floor_tops([floor], 0.0)
    (_, _, underside), = _overhead_components(canopy, 0.0)
    assert _projected_overlap_area(underside, tops) == pytest.approx(size * size / 2, abs=1e-4)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert [view["eye"][1] for view in views] == pytest.approx([0.99, 0.99])
    _assert_clear_orbit_views(scene, views)


def test_free_orbit_stacked_slabs_do_not_double_count_coverage(tmp_path):
    # Two flush stacked 3 x 2.5 m slabs cover 7.5 m^2 (30% of 25 m^2), NOT 15 m^2 (60%).
    stacked = {"uid": "DoubleTable", "parts": [
        {"op": "box", "at": [0, 1.25, 0], "size": [3.0, 0.1, 2.5]},
        {"op": "box", "at": [0, 1.35, 0], "size": [3.0, 0.1, 2.5]},
    ]}
    scene = _compiled_orbit_scene(tmp_path, stacked)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(2.15) for view in views)
    _assert_clear_orbit_views(scene, views)


def test_free_orbit_tapered_thin_floor_excludes_side_faces(tmp_path):
    # A thin tapered frustum floor has steep side faces within 4 cm of floor_y whose normal_y <= 0.5.
    scene = Scene()
    # 5x5 top at y=0, 5.02x5.02 bottom at y=-0.03 -> side face normal_y ≈ 0.316 <= 0.5.
    top = np.array([[-2.5, 0.0, -2.5], [2.5, 0.0, -2.5], [2.5, 0.0, 2.5], [-2.5, 0.0, 2.5]])
    bot = np.array([[-2.51, -0.03, -2.51], [2.51, -0.03, -2.51], [2.51, -0.03, 2.51], [-2.51, -0.03, 2.51]])
    verts = np.vstack([top, bot])
    faces = np.array([
        [0, 3, 2], [0, 2, 1],  # top (+Y)
        [4, 5, 6], [4, 6, 7],  # bottom (-Y)
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ])
    floor = tm.Trimesh(vertices=verts, faces=faces, process=False)
    tops = _projected_floor_tops([floor], 0.0)
    assert len(tops) == 2
    assert _union_polygon_area([[(float(p[0]), float(p[1])) for p in tri] for tri in tops]) == pytest.approx(25.0)
    scene.add_world("Floor", None, np.eye(4), floor, {})
    canopy = tm.creation.box([3.8, 0.2, 3.8]).apply_translation([0, 1.3, 0])
    scene.add_world("Canopy", None, np.eye(4), canopy, {})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(0.99) for view in views)
    _assert_clear_orbit_views(scene, views)


def test_floor_union_counts_shared_edges_and_reversed_duplicates_once():
    left = [(0, 0), (2, 0), (2, 2), (0, 2)]
    right = [(1, 0), (3, 0), (3, 2), (1, 2)]
    top = [(0, 2), (3, 2), (0, 3)]
    assert _union_polygon_area([left, right, top, left[::-1]]) == pytest.approx(7.5)
    clipped = _clip_triangle_polygon(left[:3], right[:3])
    assert _union_polygon_area([clipped]) == pytest.approx(0.5)


def test_floor_union_rejects_concave_contours():
    elbow = [(0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)]
    with pytest.raises(ValueError, match="convex"):
        _union_polygon_area([elbow, elbow])


@pytest.mark.parametrize("yaw", [0, 15, 45, 90, 151])
@pytest.mark.parametrize("z0, z1, expected", [
    (-8e-10, -1.5e-9, 0.0),       # Disjoint at both ends.
    (5e-10, -5e-10, 1.25e-10),    # Crosses the base halfway along it.
    (1.4e-13, 2e-13, 1.7e-13),    # Thin convex strip after clipping.
])
def test_projected_overlap_nearly_parallel_edges(yaw, z0, z1, expected):
    angle = math.radians(yaw)
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, s], [-s, c]])
    a = np.array([[[0, 0], [1, 0], [0, 1]]]) @ rotation
    b = np.array([[[0, z0], [1, z1], [1, -0.1]]]) @ rotation
    upper = min(_union_polygon_area(a), _union_polygon_area(b))
    ab = _projected_overlap_area(a, b)
    ba = _projected_overlap_area(b, a)
    assert 0 <= ab <= upper and 0 <= ba <= upper
    assert ab == pytest.approx(ba, abs=1e-18)
    if expected == 0:
        assert ab == ba == 0.0
        assert _union_polygon_area(np.vstack((a, b))) == pytest.approx(0.55 + z1 / 2, abs=1e-14)
    else:
        assert ab == pytest.approx(expected, abs=1e-16)


def test_projected_overlap_keeps_positive_slivers():
    sliver = np.array([[[0., 0.], [100., 0.], [100., 9e-8]]])
    line = np.array([[[0., 0.], [50., 0.], [100., 0.]]])
    assert _union_polygon_area(line) == 0.0
    assert _union_polygon_area(sliver) == pytest.approx(4.5e-6, abs=1e-18)
    assert _projected_overlap_area(sliver, sliver[:, ::-1]) == pytest.approx(4.5e-6, abs=1e-18)
    # The two determinant products round to 1.0 even though the vertices are noncollinear.
    delta = 2.0 ** -27
    assert _union_polygon_area([[(0, 0), (1 + delta, 1), (1, 1 - delta)]]) == delta ** 2 / 2


def test_projected_overlap_large_area_ratio():
    unit = np.array([[[0., 0.], [1., 0.], [0., 1.]]])
    large, small = unit * 1e8, unit * 0.2 + 1
    for a, b in [(small, large), (large, small)]:
        area = clearance._projected_overlap_area(a, b, floor_area=_union_polygon_area(b))
        assert area == pytest.approx(0.02, abs=1e-15)
        assert area <= min(_union_polygon_area(a), _union_polygon_area(b))
    # A partial intersection still needs a union after clipping duplicate faces.
    assert _projected_overlap_area(np.vstack((large, large)), small - [1.1, 0]) == pytest.approx(0.005)


def test_projected_overlap_tessellated_floor_timing():
    grid = np.linspace(0, 5, 33)
    vertices = np.stack(np.meshgrid(grid, grid), axis=-1)
    a, b = vertices[:-1, :-1], vertices[:-1, 1:]
    c, d = vertices[1:, 1:], vertices[1:, :-1]
    floor = np.stack([a, b, c, a, c, d], axis=2).reshape(-1, 3, 2)
    assert len(floor) == 2048
    floor_area = _union_polygon_area(floor)
    assert floor_area == pytest.approx(25.0)

    triangle = np.array([[[0., 0.], [0.2, 0.], [0., 0.2]]])
    start = perf_counter()
    areas = [
        clearance._projected_overlap_area(triangle + shift, floor, floor_area=floor_area)
        for shift in [(2.45, 2.45), (-0.1, 1.0), (4.9, 4.9), (6.0, 6.0)]
    ]
    # Swap the inputs to exercise culling on the overhead side without a cached area.
    areas.append(_projected_overlap_area(floor, triangle + 2.45))
    elapsed = perf_counter() - start
    assert areas == pytest.approx([0.02, 0.005, 0.01, 0.0, 0.02], abs=1e-10)
    assert elapsed < 0.2


def test_free_orbit_overlapping_rotated_floor_timing():
    # Each rotated square contributes two upward faces and many edge crossings.
    square = np.array([[-2., 0, -2], [-2, 0, 2], [2, 0, 2], [2, 0, -2]])
    angles = np.linspace(0, math.pi / 2, 200, endpoint=False)
    rotations = [tm.transformations.rotation_matrix(a, [0, 1, 0])[:3, :3] for a in angles]
    vertices = (square @ rotations).reshape(-1, 3)
    faces = np.array([[0, 1, 2], [0, 2, 3]]) + 4 * np.arange(200)[:, None, None]
    floor = tm.Trimesh(vertices, faces.reshape(-1, 3), process=False)
    assert len(_projected_floor_tops([floor], 0.0)) == 400
    scene = Scene()
    scene.add_world("Floor", None, np.eye(4), floor, {})
    # Force evaluation of the union. Counting overlapping floors separately
    # would make this low canopy appear to cover less than half the room.
    canopy = tm.creation.box([3.8, 0.2, 3.8]).apply_translation([0, 1.3, 0])
    scene.add_world("Canopy", None, np.eye(4), canopy, {})
    start = perf_counter()
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    elapsed = perf_counter() - start
    assert elapsed < 1.0
    assert opposing
    assert [view["eye"][1] for view in views] == pytest.approx([0.99, 0.99])


def test_free_orbit_without_overhead_skips_union(monkeypatch):
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    union = Mock(side_effect=AssertionError("Unexpected floor union"))
    monkeypatch.setattr("scenon.create.clearance._union_polygon_area", union)
    assert len(_free_orbit_views(scene, {})) == 2


def test_free_orbit_rotated_floor_gap_edge_contact_ignored(tmp_path):
    # Two 4 x 5 m floor slabs separated by a 3 m gap, with a 3 x 5 m canopy centered exactly
    # over the gap and everything rotated 49°: numerical edge-touching residue must not lower eyes.
    floor = {"uid": "Floor", "yaw": 49, "parts": [
        {"op": "box", "at": [-3.5, -0.1, 0], "size": [4.0, 0.2, 5.0]},
        {"op": "box", "at": [3.5, -0.1, 0], "size": [4.0, 0.2, 5.0]},
    ]}
    canopy = {"uid": "Canopy", "yaw": 49, "parts": [
        {"op": "box", "at": [0, 2.05, 0], "size": [3.0, 0.2, 5.0]},
    ]}
    compile_anime_spec({"groups": [floor, canopy]}, tmp_path, {"objects": []}, "toon")
    scene = Scene.load(tmp_path)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(2.15) for view in views)
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("yaw", [0, 45])
def test_free_orbit_compiled_table_rotation_in_small_room(tmp_path, yaw):
    table = {"uid": "DiningTable", "yaw": yaw, "parts": [
        {"op": "box", "at": [0, 1.28, 0], "size": [2.2, 0.2, 1.1]},
    ]}
    scene = _compiled_orbit_scene(tmp_path, table, floor_size=3)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    assert all(view["eye"][1] == pytest.approx(2.15) for view in views)
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("cover, size", [
    (None, None), ("Tablecloth", [3.6, 0.01, 1.6]), ("Placemat", [0.4, 0.01, 0.3]),
])
def test_free_orbit_compiled_table_in_low_room(tmp_path, cover, size):
    groups = []
    if cover:
        groups.append({"uid": cover, "parts": [{"op": "box", "at": [0, 1.385, 0], "size": size}]})
    scene = _compiled_orbit_scene(tmp_path, *groups, table=True)
    heights = []
    for ceiling in (1.800, 1.839, 1.841):
        views, opposing = _select_free_orbit_views(scene, {"ceiling_y": ceiling})
        assert opposing
        _assert_clear_orbit_views(scene, views)
        for view in views:
            assert view["eye"][1] > 1.5
            assert view["eye"][1] == pytest.approx(ceiling - 0.21)
            assert view["at"][1] == pytest.approx(1.39 if cover else 1.38)
        heights.append(views[0]["eye"][1])
    assert heights[0] < heights[1] < heights[2]
    assert heights[2] - heights[1] < 0.02


def _pendant(width):
    return {"uid": "Pendant", "parts": [
        {"op": "box", "at": [0, 1.525, 0], "size": [width, 0.15, width]},
        {"op": "box", "at": [0, 2.1, 0], "size": [0.03, 1, 0.03]},
    ]}


@pytest.mark.parametrize("width", [0.25, 1.0])
@pytest.mark.parametrize("table", [False, True])
def test_free_orbit_compiled_pendant_with_stem(tmp_path, width, table):
    scene = _compiled_orbit_scene(tmp_path, _pendant(width), table=table)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    expected_at = 1.38 if (table and width < 1.0) else 0.75
    assert all(view["at"][1] == pytest.approx(expected_at) for view in views)
    assert all(view["eye"][1] >= 1.85 - 1e-6 for view in views)


@pytest.mark.parametrize("width", [0.25, 1.0])
def test_free_orbit_prefers_clear_shelf_opening_over_occluded_pendant(tmp_path, width):
    # Only the +X diagonals see into the shelf. Opposing rays to the shade top
    # hit the stem at t = 1 - 0.015 / 1.6, inside the relaxed endpoint margin.
    shelf = {"uid": "Shelf", "parts": [
        {"op": "box", "at": [-0.075, 0.7, 0], "size": [0.05, 1.4, 0.28]},
        {"op": "box", "at": [0, 0.7, -0.125], "size": [0.2, 1.4, 0.03]},
        {"op": "box", "at": [0, 0.7, 0.125], "size": [0.2, 1.4, 0.03]},
    ]}
    scene = _compiled_orbit_scene(tmp_path, _pendant(width), shelf)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert not opposing
    _assert_clear_orbit_views(scene, views)
    assert all(view["at"][1] == pytest.approx(0.75) for view in views)
    bearings = [np.subtract(view["eye"], view["at"])[::2] for view in views]
    assert np.dot(*bearings) == pytest.approx(0)


@pytest.mark.parametrize("floor_y, ceiling, eye_heights, expected", [
    (0, 4.0, [], 2.2),
    (0, 4.0, [2.4, 2.56, 3.3, math.nan, math.inf, 1.1, 3.82, 4.2], 2.56),
    (0, 4.0, [1.5, 1.6], 2.2),
    (0, 2.6, [2.3, 2.4], 2.15),
    (-0.2, 4.0, [True, False, 2.4, 2.6], 2.5),  # True would pass the height bounds.
    (0, 1.0, [True, 0.5, 2.4], 0.79),
])
def test_free_orbit_median_eye_height(floor_y, ceiling, eye_heights, expected):
    table = (1.18, 1.38) if ceiling >= 2.6 else None
    scene = _dining_scene(table, floor_y=floor_y)
    obs = {"ceiling_y": ceiling, "key_views": [{"eye": [0, y, 0]} for y in eye_heights]}
    views, opposing = _select_free_orbit_views(scene, obs)
    assert opposing
    _assert_clear_orbit_views(scene, views)
    assert all(view["eye"][1] == pytest.approx(expected) for view in views)
    if table:
        assert all(view["at"][1] == pytest.approx(table[1]) for view in views)


@pytest.mark.parametrize("table", [(0.82, 0.96), (1.18, 1.38)])
@pytest.mark.parametrize("ceiling, expected", [(1.8, 1.59), (2.6, 2.15), (4.09, 2.2)])
def test_free_orbit_above_dining_table(table, ceiling, expected):
    scene = _dining_scene(table)
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": ceiling})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    for view in views:
        assert view["at"][1] == pytest.approx(table[1])
        assert view["eye"][1] > table[1]
        assert view["eye"][1] == pytest.approx(expected)


@pytest.mark.parametrize("width", [0.25, 1.0])
@pytest.mark.parametrize("table", [None, (0.82, 0.96), (1.18, 1.38)])
def test_free_orbit_avoids_pendant_underside(width, table):
    scene = _dining_scene(table)
    lamp = tm.creation.box([width, 0.35, width]).apply_translation([0, 1.625, 0])
    scene.add_world("Pendant", None, np.eye(4), lamp, {})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    assert all(view["at"][1] < 1.45 for view in views)


def test_free_orbit_falls_back_when_divider_blocks_tabletop():
    scene = _dining_scene((1.18, 1.38))
    divider = tm.creation.box([0.1, 1.22, 5]).apply_translation([0, 1.99, 0])
    scene.add_world("WallDivider", None, np.eye(4), divider, {})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    assert all(view["at"][1] == pytest.approx(0.75) for view in views)


@pytest.mark.parametrize("roof", [False, True])
def test_free_orbit_detects_low_canopy(roof):
    scene = _dining_scene()
    canopy = tm.creation.box([5, 0.2, 5]).apply_translation([0, 1.3, 0])
    scene.add_world("Canopy", None, np.eye(4), canopy, {})
    if roof:
        mesh = tm.creation.box([5, 0.2, 5]).apply_translation([0, 1.6, 0])
        scene.add_world("Roof_2", None, np.eye(4), mesh, {})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 4.0 if roof else 2.6})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    assert all(view["eye"][1] < 1.2 - 0.2 for view in views)


@pytest.mark.parametrize("ceiling", [2.6, 1.84, 1.2])
def test_free_orbit_keeps_lens_below_ceiling_slab(ceiling):
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    slab = tm.creation.box([5, 0.2, 5]).apply_translation([0, ceiling + 0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    scene.add_world("Ceiling", None, np.eye(4), slab, {})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 2.6})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    for view in views:
        assert view["eye"][1] + 0.18 + 0.02 < ceiling
        if ceiling == 2.6:
            assert view["eye"][1] == pytest.approx(2.15)


@pytest.mark.parametrize("ceiling, target_y", [(0.605, 0.295), (1.5, 1.295)])
def test_free_orbit_uses_18cm_tier_in_narrow_height_interval(ceiling, target_y):
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    if target_y > 0.75:
        divider = tm.creation.box([1, target_y, 0.2]).apply_translation([0, target_y / 2, 0])
        scene.add_world("Divider", None, np.eye(4), divider, {})
    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": ceiling})
    assert opposing
    _assert_clear_orbit_views(scene, views)
    for view in views:
        assert view["at"][1] == pytest.approx(target_y)
        assert max(0.4, target_y) < view["eye"][1] < ceiling - 0.20


def test_free_orbit_skips_18cm_tier_when_midpoint_rounds_to_divider_top():
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    divider = tm.creation.box([1, 1.4, 0.2]).apply_translation([0, 0.7, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    scene.add_world("Divider", None, np.eye(4), divider, {})

    views, opposing = _select_free_orbit_views(scene, {"ceiling_y": 1.6})
    assert opposing
    for view in views:
        assert 1.4 < view["eye"][1] < 1.6 - 0.15
    _assert_clear_orbit_views(scene, views)


@pytest.mark.parametrize("strict_slope, relaxed_slope, count", [
    (1.1, 40, 2),   # Prefer the clear 90-degree pair over a wider relaxed pair.
    (0.1, 40, 2),   # Only the relaxed pass has enough separation.
    (0.1, 0.1, 1),  # All clear views are within a narrow cone.
    (0, 0, 0),      # Fully occluded.
])
def test_free_orbit_fallback(tmp_path, monkeypatch, strict_slope, relaxed_slope, count):
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    box = tm.creation.box([0.4] * 3).apply_translation([0, 0.2, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    scene.add_world("Box", None, np.eye(4), box, {})

    # Block both corners on the left and limit the visible angle on the right.
    def clear(eye, at, tris, t_min, t_max):
        slope = strict_slope if t_max == 0.999 else relaxed_slope
        return abs(eye[2]) < slope * eye[0]

    monkeypatch.setattr(clearance, "_sightline_clear", clear)
    matched = {"eye": [0, 1.5, 2], "at": [0, 0.6, 0], "up": [0, 1, 0], "fov": 60}
    obs = {"key_views": [matched]}
    views = _free_orbit_views(scene, obs)
    assert len(views) == count
    if count == 2:
        angles = [math.atan2(v["eye"][2], v["eye"][0]) for v in views]
        expected = math.pi / 2 if strict_slope > 1 else 2 * math.atan(32)
        assert abs(angles[0] - angles[1]) == pytest.approx(expected)
    elif count == 1:
        x, y, z = views[0]["eye"]
        assert (x, y, abs(z)) == pytest.approx((1.6, 2.15, 0.05))

    scene_dir = tmp_path / "scene"
    scene.save(scene_dir)
    binding = {
        "intent": "Move the box",
        "objects": [{"uid": "Box", "role": "editable"}],
        "walk_task": {"start_xz": [-1, 1], "end_xz": [-1, -1]},
    }
    cfg = read(build_delivery_settings(scene_dir, obs, binding, "toon", tmp_path))
    validate(cfg, scene.instances.keys())
    assert cfg["views"] == [matched] + views
    assert f"Cameras: 1 matched + {count} free-orbit." in cfg["notes"]
    assert "fallback" in cfg["notes"].lower()


def _orbit_enclosure(opening_z):
    """Surround the target with walls, leaving an opening toward negative X."""
    scene = Scene()

    def add_box(uid, center, size):
        mesh = tm.creation.box(size).apply_translation(center)
        scene.add_world(uid, None, np.eye(4), mesh, {})

    x, z = 1.25, -0.875
    add_box("Floor", [0, -0.1, 0], [6.25, 0.2, 4.0625])
    add_box("Box", [x, 0.1, z], [0.125, 0.2, 0.125])
    # Keep the enclosure too small for an eye 0.8 m from the target at this ceiling height.
    add_box("WallNorth", [x, 0.65, z - 0.16], [1, 1.3, 0.1])
    add_box("WallSouth", [x, 0.65, z + opening_z + 0.05], [1, 1.3, 0.1])
    add_box("WallEast", [x + 0.55, 0.65, z], [0.1, 1.3, 1])
    return scene


@pytest.mark.parametrize("opening_z, count", [(0.4, 2), (0.334, 2), (0.33, 1)])
def test_free_orbit_through_wall_opening(opening_z, count):
    scene = _orbit_enclosure(opening_z)
    views = _free_orbit_views(scene, {"ceiling_y": 1.3})
    assert len(views) == count
    if count == 1:
        assert views[0]["eye"][::2] == pytest.approx([-2.5, -1.625])
        return

    _assert_clear_orbit_views(scene, views)
    eyes = sorted(view["eye"][::2] for view in views)
    assert all(x < 0 for x, z in eyes)
    if opening_z == 0.334:
        # At 0.5 m from the target the upper ray clears the wall by less than 1 mm.
        # These bearings straddle +/-pi and differ by exactly 45 degrees.
        assert eyes == [[-2.5, -1.625], [-2.5, 1.625]]


def test_delivery_without_free_orbit_requires_matched_view(tmp_path):
    scene = _orbit_enclosure(0.4)
    wall = tm.creation.box([0.1, 1.3, 1]).apply_translation([0.7, 0.65, -0.875])
    scene.add_world("WallWest", None, np.eye(4), wall, {})
    scene_dir = tmp_path / "scene"
    scene.save(scene_dir)
    binding = {
        "intent": "Move the box",
        "objects": [{"uid": "Box", "role": "editable"}],
        "walk_task": {"start_xz": [-1, 1], "end_xz": [-1, -1]},
    }
    obs = {"ceiling_y": 1.3, "key_views": []}
    with pytest.raises(ValueError, match="Delivery requires at least one matched or free-orbit camera view"):
        build_delivery_settings(scene_dir, obs, binding, "toon", tmp_path)
    assert not (tmp_path / "delivery_settings.json").exists()

    obs["key_views"] = [{"eye": [-1, 1, 1], "at": [-1, 0.6, 0], "up": [0, 1, 0], "fov": 60}]
    cfg = read(build_delivery_settings(scene_dir, obs, binding, "toon", tmp_path))
    validate(cfg, scene.instances.keys())
    assert cfg["views"] == obs["key_views"]


@pytest.mark.parametrize("ceiling", [None, "bad", True, float("nan"), float("inf"), -2, 0.6, 0.601, 1.5])
def test_free_orbit_floor_gaps_and_ceiling_limits(ceiling):
    from scenon.core.scene import Instance, Part

    scene = Scene(grouped=True)
    # The usual 18% inset falls in the hole between the two slabs.
    slabs = tm.util.concatenate([tm.creation.box([1, 0.2, 8]).apply_translation([x, -0.1, 0])
                                 for x in (-3.5, 3.5)])
    scene.instances["Floor"] = Instance("Floor", np.eye(4), {"slabs": Part(slabs, {})})
    views = _free_orbit_views(scene, {"ceiling_y": ceiling})
    assert len(views) == 2
    for view in views:
        x, y, z = view["eye"]
        assert 3 <= abs(x) < 4 and abs(z) < 4
        if ceiling in (0.601, 1.5):
            assert 0.4 < y < ceiling - 0.15
        else:
            assert y == pytest.approx(2.15)


@pytest.mark.parametrize("uid", ["Ceiling", "Fixture"])
def test_free_orbit_avoids_noncolliding_geometry(uid):
    from scenon.core.scene import Instance, Part

    scene = Scene(grouped=True)
    for name, y in [("Floor", -0.1), (uid, 2.15)]:
        mesh = tm.creation.box([5, 0.2, 5]).apply_translation([0, y, 0])
        scene.instances[name] = Instance(name, np.eye(4), {"mesh": Part(mesh, {})},
                                         {"collision": name == "Floor"})
    views = _free_orbit_views(scene, {"ceiling_y": 2.6})
    assert len(views) == 2
    for view in views:
        assert 0.4 < view["eye"][1] < 2.05 - 0.15


@pytest.mark.parametrize("grouped", [False, True])
def test_free_orbit_stays_below_overhead_panel(grouped):
    from scenon.core.scene import Instance, Part

    scene = Scene(grouped=True)
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    scene.instances["Floor"] = Instance("Floor", np.eye(4), {"floor": Part(floor, {})})
    # The default eye at 2.15 clears the panel's top but looks through it.
    panel = tm.creation.box([5, 0.1, 5]).apply_translation([0, 2, 0])
    if grouped:
        wall = tm.creation.box([5, 2, 0.1]).apply_translation([0, 1, -2.5])
        panel = tm.util.concatenate([wall, panel])
    scene.instances["CeilingPanel"] = Instance(
        "CeilingPanel", np.eye(4), {"mesh": Part(panel, {})}, {"collision": grouped},
    )
    views = _free_orbit_views(scene, {"ceiling_y": 2.6})
    assert len(views) == 2
    for view in views:
        assert 0.4 < view["eye"][1] <= 1.95 - 0.15
        assert view["at"][1] < 1.95


def _assert_clear_orbit_views(scene, views):
    assert len(views) == 2
    for view in views:
        eye, at = np.array(view["eye"]), np.array(view["at"])
        assert math.dist(eye, at) >= 0.8
        # Independently solve eye + t * (at - eye) = a + u * (b - a) + v * (c - a).
        for inst in scene.instances.values():
            for a, b, c in inst.world_mesh().triangles:
                system = np.column_stack((at - eye, a - b, a - c))
                if abs(np.linalg.det(system)) < 1e-12:
                    continue
                t, u, v = np.linalg.solve(system, a - eye)
                assert not (0.001 < t < 0.999 and min(u, v, 1 - u - v) >= -1e-9)


@pytest.mark.parametrize("edge", [2.5, -1.55])
def test_free_orbit_below_connected_walls_and_ceiling(edge):
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    # Extrude one inverted U. The short version ends above the eye but misses its sightline.
    profile = [[-2.5, 0], [-2.4, 0], [-2.4, 1.95], [2.4, 1.95],
               [2.4, 0], [2.5, 0], [2.5, 2.05], [-2.5, 2.05]]
    faces = [[0, 1, 2], [0, 2, 7], [2, 3, 6], [2, 6, 7], [3, 4, 5], [3, 5, 6]]
    shell = tm.creation.extrude_triangulation(profile, faces, height=edge + 2.5)
    shell.apply_transform(tm.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
    shell.apply_translation([-2.5, 0, 0])
    assert shell.is_volume and shell.body_count == 1
    scene.add_world("Walls", None, np.eye(4), shell, {"collision": False})
    views = _free_orbit_views(scene, {"ceiling_y": 2.6})
    _assert_clear_orbit_views(scene, views)
    for view in views:
        x, y, _ = view["eye"]
        assert x > edge or y < 1.95


@pytest.mark.parametrize("wall_x", [-1.0, -0.10])
def test_free_orbit_moves_past_noncolliding_partition(wall_x):
    scene = Scene()
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    scene.add_world("Floor", None, np.eye(4), floor, {})
    # At x=-0.10 the default left eye first hits the divider at t=0.90625.
    partition = tm.creation.box([0.1, 2.6, 5]).apply_translation([wall_x, 1.3, 0])
    scene.add_world("WallDivider", None, np.eye(4), partition, {"collision": False})
    views = _free_orbit_views(scene, {"ceiling_y": 2.6})
    _assert_clear_orbit_views(scene, views)
    leftmost = min(view["eye"][0] for view in views)
    assert leftmost - (wall_x + 0.05) >= 0.18
    if wall_x == -1.0:
        assert leftmost < 0
    else:
        # Only 5 cm separate the partition and target. Use two bearings on the clear side.
        assert views[0]["eye"][2] * views[1]["eye"][2] < 0


def test_free_orbit_avoids_small_panels_above_preferred_eyes():
    from scenon.core.scene import Instance, Part

    scene = Scene(grouped=True)
    floor = tm.creation.box([5, 0.2, 5]).apply_translation([0, -0.1, 0])
    scene.instances["Floor"] = Instance("Floor", np.eye(4), {"floor": Part(floor, {})})
    for uid, pos in [("ShadeA", -1.6), ("ShadeB", 1.6)]:
        panel = tm.creation.box([0.5, 0.1, 0.5]).apply_translation([pos, 2, pos])
        scene.instances[uid] = Instance(uid, np.eye(4), {uid: Part(panel, {})}, {"collision": False})
    views = _free_orbit_views(scene, {"ceiling_y": 2.6})
    assert len(views) == 2
    for view in views:
        x, y, z = view["eye"]
        for pos in (-1.6, 1.6):
            assert max(abs(x - pos), abs(z - pos)) > 0.25 or y <= 1.95 - 0.15


@pytest.mark.parametrize("hint", [[0.0001, 0, 0], [1, 0, 1]])
def test_probe_rounds_and_clamps_hint(tmp_path, hint):
    from scenon.core.scene import Instance, Part

    scene = Scene(grouped=True)
    for uid, at, size in [("Floor", [0, -0.1, 0], [5, 0.2, 5]), ("Box", [1, 0.2, 0], [0.4] * 3)]:
        scene.instances[uid] = Instance(uid, tm.transformations.translation_matrix(at),
                                        {uid + "_m": Part(tm.creation.box(size), {"family": "matte"})})
    scene_dir = tmp_path / "scene"
    scene.save(scene_dir)
    binding = {
        "intent": "Move the box",
        "objects": [{"uid": "Box", "role": "editable"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
        "probe": {"uid": "Box", "shift_hint": hint},
    }
    cfg = read(build_delivery_settings(scene_dir, {"key_views": []}, binding, "toon", tmp_path))
    assert 0 < math.hypot(*cfg["probe"]["shift"]) <= 0.25
    if hint[2]:
        assert cfg["probe"]["shift"][0] == cfg["probe"]["shift"][2] > 0
    validate(cfg, scene.instances.keys())


@pytest.mark.parametrize("left_gap, hint_x, expected_x", [
    (0.055, 0.1, -0.05),
    (0.025, -0.02, -0.02),  # Only the binding hint fits.
    (0.01, 0.1, None),
])
def test_probe_for_editable_child_between_static_fixtures(tmp_path, left_gap, hint_x, expected_x):
    scene = Scene()
    # Only negative X has room for a 5 cm probe in the wider configuration.
    for uid, at, size in [
        ("Floor", [0, -0.1, 0], [5, 0.2, 5]),
        ("Base", [1, 0.2, 0], [1, 0.4, 1]),
        ("Box", [1, 0.6, 0], [0.4] * 3),
        ("Left", [0.7 - left_gap, 0.6, 0], [0.2, 0.4, 1]),
        ("Right", [1.31, 0.6, 0], [0.2, 0.4, 1]),
        ("Front", [1, 0.6, 0.31], [0.4, 0.4, 0.2]),
        ("Back", [1, 0.6, -0.31], [0.4, 0.4, 0.2]),
    ]:
        scene.add_world(uid, None, np.eye(4), tm.creation.box(size).apply_translation(at), {})
    scene_dir = tmp_path / "scene"
    scene.save(scene_dir)
    binding = {
        "intent": "Move just the box",
        "objects": [{"uid": uid, "role": "editable" if uid == "Box" else "static"}
                    for uid in scene.instances if uid != "Floor"],
        "relations": [{"kind": "support", "parent": "Base", "child": "Box"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
        "probe": {"uid": "Base", "shift_hint": [hint_x, 0, 0]},
    }
    scene = Scene.load(scene_dir)
    locked, editable, relations = _locked_and_relations(scene, binding)
    assert editable == ["Box"] and "Base" in locked
    valid = _has_valid_probe(scene, locked, editable, relations, binding)
    obs = {"key_views": []}
    if expected_x is None:
        assert not valid
        with pytest.raises(ValueError, match="No collision-free probe shift"):
            build_delivery_settings(scene_dir, obs, binding, "toon", tmp_path)
        assert not (tmp_path / "delivery_settings.json").exists()
        return
    assert valid
    cfg = read(build_delivery_settings(scene_dir, obs, binding, "toon", tmp_path))
    assert cfg["probe"] == {"uid": "Box", "shift": [expected_x, 0, 0]}
    assert set(cfg["locked"]) == locked
    check_endpoint(scene, {"moved": ["Box"], "shift": cfg["probe"]["shift"]})


@pytest.mark.parametrize("role, kind, preferred", [
    ("locked", "support", "Pot"),
    ("static", "attach", "Pot"),
    ("static", "attach", "LockedTree"),
])
def test_probe_avoids_locked_coupled_object(tmp_path, role, kind, preferred):
    scene = Scene(grouped=True)
    from scenon.core.scene import Instance, Part

    for uid, at, size in [
        ("Floor", [0, -0.1, 0], [5.0, 0.2, 5.0]),
        ("LockedTree", [1.0, 0.6, 0], [0.4, 1.2, 0.4]),
        ("Pot", [1.0, 0.15, 0], [0.4, 0.3, 0.4]),
        ("FreeBox", [-1.2, 0.2, 0], [0.4, 0.4, 0.4]),
    ]:
        scene.instances[uid] = Instance(
            uid, tm.transformations.translation_matrix(at),
            {uid + "_m": Part(tm.creation.box(size), {"family": "matte"})},
        )
    scene_dir = tmp_path / "scene"
    scene.save(scene_dir)
    obs = {
        "floor_bounds": [-2.5, 2.5, -2.5, 2.5],
        "key_views": [{"eye": [0, 1.5, 2.0], "at": [0, 0.6, 0], "up": [0, 1, 0], "fov": 60}],
    }
    binding = {
        "intent": "Keep tree locked",
        "style": "toon",
        "style_reason": "test",
        "objects": [
            {"uid": "LockedTree", "role": role, "origin": "observed"},
            {"uid": "Pot", "role": "editable", "origin": "observed"},
            {"uid": "FreeBox", "role": "editable", "origin": "observed"},
        ],
        "relations": [{"parent": "Pot", "child": "LockedTree", "kind": kind}],
        "walk_task": {"description": "walk", "start_xz": [-0.2, 1.5], "end_xz": [-0.2, -1.5]},
        "probe": {"uid": preferred, "shift_hint": [0.1, 0, 0]},
    }
    settings_path = build_delivery_settings(scene_dir, obs, binding, "toon", tmp_path)
    cfg = json.loads(settings_path.read_text())
    assert "LockedTree" in cfg["locked"] and "LockedTree" not in cfg["editable"]
    # Moving Pot would also move the fixed tree.
    assert cfg["probe"]["uid"] == "FreeBox"


@pytest.mark.parametrize("intent, style, error", [
    ("  ", "auto", ValueError),
    ("A room", "unknown", ValueError),
    ("A room", "auto", FileExistsError),
])
def test_create_prevalidation_leaves_no_work_dir(tmp_path, intent, style, error):
    work = tmp_path / "work"
    dest = tmp_path / "dest"
    if error is FileExistsError:
        dest.mkdir()
    with pytest.raises(error):
        create_world(tmp_path / "cap", dest, intent, style=style, work_dir=work)
    assert not work.exists()


@pytest.mark.parametrize("stage, function", [
    ("ingest", "_resolve_capture"),
    ("observe", "observe_capture"),
    ("bind", "bind_intent"),
    ("author", "author_and_compile"),
    ("refine", "refine_scene"),
    ("prepare_delivery", "build_delivery_settings"),
    ("deliver", "deliver"),
])
def test_create_reports_stage_failure(tmp_path, monkeypatch, stage, function):
    cap = _make_synthetic_capture(tmp_path / "cap")
    work, dest = tmp_path / "work", tmp_path / "dest"
    runner = _stub_runner("toon")
    failure = RuntimeError("stage interrupted")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(f"scenon.create.pipeline.{function}", fail)
    with pytest.raises(RuntimeError) as caught:
        create_world(cap, dest, "A toon room", work_dir=work, runner=runner, godot="unused")
    assert caught.value is failure
    report = read(work / "create_report.json")
    assert report["status"] == "failed"
    assert report["failed_stage"] == stage
    assert report["error"] == "RuntimeError: stage interrupted"
    assert report["intent"] == "A toon room"
    assert report["work_dir"] == str(work)
    assert report["destination"] == str(dest)
    assert report["elapsed_s"] >= 0
    assert report["usage"] == [{"input_tokens": 100, "output_tokens": 50, "elapsed_s": 0.01}] * runner.state["calls"]
    if stage != "ingest":
        assert report["capture_dir"] == str(cap.resolve())
    if stage in ("author", "refine", "prepare_delivery", "deliver"):
        assert report["style"] == "toon"
        assert report["style_reason"] == "Matched toon from request."
    if stage in ("refine", "prepare_delivery", "deliver"):
        assert Path(report["scene_dir"]).is_dir()
    if stage in ("prepare_delivery", "deliver"):
        assert report["refinement"]["rounds_executed"] >= 0
    if stage == "deliver":
        assert report["delivery_settings"] == str(work / "delivery_settings.json")


@pytest.mark.parametrize("style", ["genshin", "endfield"])
def test_strict_acceptance_before_delivery_and_failed_preview(tmp_path, monkeypatch, style):
    from scenon.create.compare85 import _delivery_source

    cap = _make_synthetic_capture(tmp_path / "cap")
    work, dest = tmp_path / "work", tmp_path / "dest"
    stub = _stub_runner("toon")

    def runner(prompt, images, model, usage):
        data = json.loads(stub(prompt, images, model, usage))
        if "objects" in data:
            data["objects"].append(dict(data["objects"][0], uid="MissingBox"))
        return json.dumps(data)

    deliver = Mock(return_value={"verified": True})
    monkeypatch.setattr("scenon.create.pipeline.deliver", deliver)
    opts = dict(style=style, work_dir=work, runner=runner, refine_rounds=0, godot="unused")
    reason = "Engineering acceptance failed with 1 residual hard failure(s)"
    with pytest.raises(RuntimeError) as exc:
        create_world(cap, dest, "Room", **opts)
    failed = read(work / "create_report.json")
    assert failed["status"] == "failed" and failed["failed_stage"] == "acceptance"
    assert failed["error"] == str(exc.value) == reason
    assert failed["engineering_passed"] is False
    assert failed["acceptance"] == dict(engineering_passed=False, final_hard_failures=1, reason=reason)
    assert not (work / "delivery_settings.json").exists() and not dest.exists()
    deliver.assert_not_called()

    preview = create_world(cap, dest, "Room", resume=True, allow_failed_preview=True, **opts)
    deliver.assert_called_once()
    assert deliver.call_args.args[1].is_relative_to(work) and not dest.exists()
    assert preview["preview_destination"] == str(deliver.call_args.args[1])
    assert preview["preview_dir"] == preview["preview_destination"]
    saved = read(work / "create_report.json")
    assert preview["status"] == saved["status"] == "preview_failed"
    assert _delivery_source(saved, dest) == deliver.call_args.args[1] / "Source"
    assert preview["engineering_passed"] is False and preview["acceptance"] == failed["acceptance"]


@pytest.mark.parametrize("skip_deliver", [True, False])
def test_locked_only_failed_preview(tmp_path, monkeypatch, skip_deliver):
    cap = _make_synthetic_capture(tmp_path / "cap")
    work, dest = tmp_path / "work", tmp_path / "dest"
    stub = _stub_runner("toon")

    def runner(*args, **kwargs):
        data = json.loads(stub(*args, **kwargs))
        for obj in data.get("objects", []):
            obj["role"] = "locked"
        return json.dumps(data)

    deliver = Mock()
    monkeypatch.setattr("scenon.create.pipeline.deliver", deliver)
    report = create_world(cap, dest, "Room", style="genshin", work_dir=work, runner=runner,
                          allow_failed_preview=True, skip_deliver=skip_deliver, refine_rounds=0)
    assert report["status"] == read(work / "create_report.json")["status"] == "preview_failed"
    assert report["engineering_passed"] is False
    assert report["refinement"]["final_diagnosis"]["probe_ok"] is False
    if not skip_deliver:
        assert "no unlocked" in report["delivery_error"]
    assert "delivery_settings" not in report and not dest.exists()
    deliver.assert_not_called()


def test_create_report_write_error_preserves_original_failure(tmp_path, monkeypatch):
    def write_error(path, report):
        raise OSError("report unavailable")

    monkeypatch.setattr("scenon.create.pipeline.write", write_error)
    with pytest.raises(FileNotFoundError, match="missing_capture"):
        create_world(tmp_path / "missing_capture", tmp_path / "dest", "A room")


@pytest.mark.parametrize("style", ["lowpoly", "voxel", "ink", "toon"])
def test_offline_create_pipeline_all_styles_and_resume(tmp_path, style):
    cap_dir = _make_synthetic_capture(tmp_path / "cap")
    work = tmp_path / f"work_{style}"
    dest = tmp_path / f"out_{style}"
    runner = _stub_runner(style, fail_first_compile=(style == "ink"))

    report = create_world(
        cap_dir, dest, f"Make a {style} room; keep lamp locked, red box movable.",
        style=style, work_dir=work, skip_deliver=True, runner=runner,
    )
    assert report["status"] == read(work / "create_report.json")["status"] == "ok"
    assert report["style"] == style
    scene_dir = Path(report["scene_dir"])
    if style == "lowpoly":
        assert scene_dir.name == "LowPoly"
        assert not (scene_dir.parent / "Voxel").exists()
    elif style == "voxel":
        assert scene_dir.name == "Voxel"
        assert not (scene_dir.parent / "LowPoly").exists()
    else:
        assert (scene_dir / "world.glb").is_file()
        assert (scene_dir / "world.json").is_file()
    if style == "ink":
        assert runner.state["stage3_attempts"] == 2  # Verified automatic 1-turn compile repair.

    # Re-run with --resume: Stage 1, 2, 3 and refinement checkpoints are reused with zero new LLM calls.
    calls_before = runner.state["calls"]
    create_world(
        cap_dir, dest, f"Make a {style} room; keep lamp locked, red box movable.",
        style=style, work_dir=work, resume=True, skip_deliver=True, runner=runner,
    )
    assert runner.state["calls"] == calls_before


@pytest.mark.parametrize("reuse_binding,missing_field", [
    (False, "usable_depth_frames"), (True, "usable_depth_frames"), (False, "wall_plane_frames"),
    (False, "geometry_sample_frames"), (True, "geometry_sample_frames"),
])
def test_resume_legacy_observation_rebuilds_in_new_frame(tmp_path, reuse_binding, missing_field):
    cap = _make_synthetic_capture(tmp_path / "cap", n_frames=3)
    work = tmp_path / "work"
    obs_path = work / "stage1_observation.json"
    bind_path = work / "stage2_binding.json"
    meta_path = work / "rounds/r0/meta.json"
    record_path = work / "rounds/r1/record.json"
    options = dict(style="toon", work_dir=work, resume=True, skip_deliver=True, refine_rounds=1, polish=True)

    # Generate real bindings and both rounds in a frame shifted by half a metre.
    old_obs = observe_capture(cap, work)
    old_obs["t_canon"][0][3] += 0.5
    write(obs_path, old_obs)
    # Reproduce an actual pre-manifest writer. A sealed observation must never be downgraded.
    with patch("scenon.create.pipeline.save_manifest"):
        create_world(cap, tmp_path / "out", "A room", runner=_stub_runner("toon"), **options)
    old_binding = read(bind_path)
    old_meta = read(meta_path)
    old_record = read(record_path)
    del old_obs[missing_field]
    if missing_field == "wall_plane_frames":
        old_obs["wall_planes"] = {"west_x": {"coord": 99, "support": 100}}
    write(obs_path, old_obs)
    if reuse_binding:
        # Keep the binding identical so only the changed frame invalidates the rounds.
        source = tmp_path / "binding.json"
        write(source, old_binding)
        options["reuse_binding"] = source

    runner = _stub_runner("toon")
    create_world(cap, tmp_path / "out", "A room", runner=runner, **options)
    observation = read(obs_path)
    binding = read(bind_path)
    assert observation["t_canon"][0][3] == pytest.approx(old_obs["t_canon"][0][3] - 0.5)
    if reuse_binding:
        assert runner.state["bind_calls"] == 0
        assert binding == old_binding
    else:
        assert runner.state["bind_calls"] == 1
        old_x = old_binding["objects"][0]["anchor_xyz"][0]
        assert binding["objects"][0]["anchor_xyz"][0] == pytest.approx(old_x - 0.5)
    assert runner.state["stage3_attempts"] == 1
    assert runner.state["critic_calls"] == 1
    meta = read(meta_path)
    assert meta == r0_fingerprint(cap, binding, "toon", observation=observation)
    assert meta != old_meta
    record = read(record_path)
    assert record["fingerprint"] != old_record["fingerprint"]
    assert record["fingerprint"]["observation_sha256"] == meta["observation_sha256"]


@pytest.mark.parametrize("interrupt_at", ["observe", "bind"])
def test_resume_rebinds_after_interrupted_observation_rebuild(tmp_path, monkeypatch, interrupt_at):
    work = tmp_path / "work"
    cap, old_binding = _seed_binding(work)
    obs_path = work / "stage1_observation.json"
    bind_path = work / "stage2_binding.json"
    legacy = read(obs_path)
    del legacy["usable_depth_frames"]
    write(obs_path, legacy)
    options = dict(work_dir=work, resume=True, skip_deliver=True, refine_rounds=0)

    def interrupt_after_write(*args, **kwargs):
        observe_capture(*args, **kwargs)
        raise RuntimeError("interrupted")

    with monkeypatch.context() as patch:
        if interrupt_at == "observe":
            patch.setattr("scenon.create.pipeline.observe_capture", interrupt_after_write)
        else:
            patch.setattr("scenon.create.pipeline.bind_intent", Mock(side_effect=RuntimeError("interrupted")))
        with pytest.raises(RuntimeError, match="interrupted"):
            create_world(cap, tmp_path / "out", old_binding["intent"], runner=_stub_runner("toon"), **options)

    assert read(obs_path)["usable_depth_frames"] > 0
    assert not bind_path.exists()
    runner = _stub_runner("toon")
    create_world(cap, tmp_path / "out", old_binding["intent"], runner=runner, **options)
    assert runner.state["bind_calls"] == 1
    assert read(bind_path)["intent"] == old_binding["intent"]


def _seed_binding(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap")
    obs = observe_capture(cap, tmp_path)
    binding = bind_intent(cap, obs, "Make a toon room", tmp_path, runner=_stub_runner("toon"))
    binding["walk_task"] = {"description": "Walk down the center", "start_xz": [0, 1.5], "end_xz": [0, -1.5]}
    return cap, binding


def _assert_bound_route(report, cfg, task):
    diagnosis = read(Path(report["work_dir"]) / "rounds/r0/diagnosis.json")
    assert diagnosis["route_reachable"] is True
    assert report["refinement"]["final_hard_failures"] == 0
    start = cfg["player"]["feet"][::2]
    end = cfg["routes"][-1]["to"] if cfg["routes"] else cfg["player"]["at"][::2]
    # One half-cell diagonal on the 8 cm walk grid, plus rounding.
    assert math.dist(start, task["start_xz"]) < 0.06
    assert math.dist(end, task["end_xz"]) < 0.06


def _minimal_binding():
    return {
        "objects": [{"uid": "RedBox", "role": "locked"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }


@pytest.mark.parametrize("start, end", [(1.0, 1.2), (0.1, 0.3)])
def test_reuse_binding_accepts_exact_minimum_walk_span(tmp_path, start, end):
    source = tmp_path / "binding.json"
    walk = {"start_xz": [start, 0], "end_xz": [end, 0]}
    write(source, _minimal_binding() | {"walk_task": walk})
    assert _load_binding(source, "A toon room", "toon")["walk_task"] == walk


@pytest.mark.parametrize("duplicate", ["RedBox", "redbox"])
def test_reuse_binding_rejects_duplicate_uid_lock_defeat(tmp_path, duplicate):
    binding = _minimal_binding()
    binding["objects"].append({"uid": duplicate, "role": "editable"})
    source = tmp_path / "permissions.json"
    write(source, binding)
    work = tmp_path / "work"
    work.mkdir()
    checkpoint = work / "stage2_binding.json"
    write(checkpoint, _minimal_binding())
    with pytest.raises(ValueError, match="duplicate uid"):
        create_world(tmp_path / "cap", tmp_path / "dest", "A toon room",
                     reuse_binding=source, work_dir=work, skip_deliver=True)
    assert read(checkpoint) == _minimal_binding()
    assert read(source) == binding


@pytest.mark.parametrize("alias", ["direct", "symlink", "hardlink", "case"])
def test_reuse_binding_rejects_same_path_before_writing(tmp_path, alias):
    work = tmp_path / "work"
    work.mkdir()
    checkpoint = work / "stage2_binding.json"
    write(checkpoint, _minimal_binding())
    source = checkpoint
    if alias == "symlink":
        source = tmp_path / "alias.json"
        source.symlink_to(checkpoint)
    elif alias == "hardlink":
        source = tmp_path / "alias.json"
        source.hardlink_to(checkpoint)
    elif alias == "case":
        source = work / checkpoint.name.upper()
        if not source.exists():
            pytest.skip("Case-sensitive filesystem")
    with pytest.raises(ValueError, match="reuse_binding cannot point to the active work_dir stage2_binding.json"):
        create_world(tmp_path / "cap", tmp_path / "dest", "An ink room",
                     reuse_binding=source, work_dir=work, skip_deliver=True)
    assert list(work.iterdir()) == [checkpoint]
    assert read(checkpoint) == _minimal_binding()


@pytest.mark.parametrize("changes", [
    {"objects": []}, {"objects": [None]},
    {"objects": [{"uid": "bad name", "role": "locked"}]},
    {"objects": [{"uid": "RedBox", "role": "unlocked"}]},
    {"objects": [{"uid": "RedBox", "role": "static", "origin": [0, math.inf, 0]}]},
    {"objects": [{"uid": "RedBox", "role": "editable", "anchor_xyz": [0, 0, math.nan]}]},
    *[{"objects": [{"uid": "RedBox", "role": "locked", "base_y": y}]}
      for y in (True, "0", math.inf, math.nan)],
    *[{"objects": [{"uid": "RedBox", "role": "locked", "span_xyz": span}]}
      for span in (None, [1, 2], [1, 0, 1], [-1, 1, 1], [1, True, 1], [1, 1, math.inf])],
    {"walk_task": None}, {"walk_task": {"start_xz": [0, 1]}},
    {"walk_task": {"start_xz": [True, 1], "end_xz": [0, -1]}},
    {"walk_task": {"start_xz": [0, 1], "end_xz": [0, math.inf]}},
    {"walk_task": {"start_xz": [0, 0], "end_xz": [0, 0]}},
    {"walk_task": {"start_xz": [0, 0], "end_xz": [0.03, 0.03]}},
    {"walk_task": {"start_xz": [0, 0], "end_xz": [0.06, 0]}},
    {"relations": {}}, {"relations": [None]}, {"relations": [{"parent": "RedBox", "kind": "contact"}]},
    {"relations": [{"parent": "RedBox", "child": "AnchorLamp", "kind": "invalid"}]},
    {"relations": [{"parent": "RedBox", "child": "AnchorLamp", "kind": "support"}] * 2},
    *[{"relations": [{"parent": "RedBox", "child": "AnchorLamp", "kind": "contact", "normal": normal}]}
      for normal in (None, [1, 0], [0, 0, 0], [0, True, 0], [0, math.nan, 0])],
    {"probe": []}, {"probe": {"uid": ""}}, {"probe": {"uid": "RedBox", "shift_hint": [0, False, 0]}},
    {"probe": {"uid": "RedBox", "shift_hint": [0, 1]}},
])
def test_reuse_binding_rejects_malformed_fields_before_writing(tmp_path, changes):
    binding = _minimal_binding()
    binding["objects"].append({"uid": "AnchorLamp", "role": "static"})
    source = tmp_path / "binding.json"
    source.write_text(json.dumps(binding | changes))  # Include nonstandard NaN and Infinity inputs.
    work = tmp_path / "work"
    with pytest.raises(ValueError, match="--reuse-binding"):
        create_world(tmp_path / "cap", tmp_path / "dest", "A voxel room",
                     reuse_binding=source, work_dir=work, skip_deliver=True)
    assert not work.exists()


@pytest.mark.parametrize("changes", [{}, {"style": "unknown"}])
def test_reuse_binding_auto_requires_style(tmp_path, changes):
    source = tmp_path / "binding.json"
    write(source, _minimal_binding() | changes)
    with pytest.raises(ValueError, match="style"):
        create_world(tmp_path / "cap", tmp_path / "dest", "Keep the room style",
                     reuse_binding=source, work_dir=tmp_path / "work", skip_deliver=True)
    assert not (tmp_path / "work").exists()


def test_reuse_binding_across_styles(tmp_path):
    cap, original = _seed_binding(tmp_path)
    original["relations"] = [{"parent": "AnchorLamp", "child": "RedBox", "kind": "contact"}]
    source = tmp_path / "stage2_binding.json"
    write(source, original)

    for style, requested, intent in [
        ("lowpoly", "lowpoly", "Restyle the toon room"),
        ("voxel", "voxel", "Restyle the room"),
        ("ink", "auto", "Make an ink room"),
        ("toon", "auto", "Keep the room style"),
    ]:
        work = tmp_path / style
        runner = _stub_runner(style)
        report = create_world(cap, tmp_path / f"out_{style}", intent, style=requested,
                              reuse_binding=source, work_dir=work, skip_deliver=True,
                              runner=runner)
        assert runner.state["bind_calls"] == 0
        assert runner.state["stage3_attempts"] == 1
        binding = read(work / "stage2_binding.json")
        assert binding["intent"] == intent
        assert binding["style"] == report["style"] == style
        assert (binding["style_reason"] == original["style_reason"]) == (style == "toon")
        for key in ("objects", "relations", "walk_task", "probe"):
            assert binding[key] == original[key]

        scene_dir = Path(report["scene_dir"])
        scene = Scene.load(scene_dir)
        if style in ("lowpoly", "voxel"):
            assert scene_dir.name == {"lowpoly": "LowPoly", "voxel": "Voxel"}[style]
        else:
            assert scene.settings["ink"] == (0.85 if style == "ink" else 0.35)
        cfg = read(work / "delivery_settings.json")
        validate(cfg, scene.instances.keys())
        _assert_bound_route(report, cfg, original["walk_task"])
        assert set(scene.instances) == {"Floor", "WallNorth", "RedBox", "AnchorLamp"}
        assert set(cfg["locked"]) == {"Floor", "WallNorth", "AnchorLamp"}
        assert cfg["editable"] == ["RedBox"]
        assert cfg["relations"] == original["relations"]
        matched = read(work / "stage1_observation.json")["key_views"]
        assert len(cfg["views"]) == len(matched) + 2
        assert cfg["views"][:-2] == [{k: v[k] for k in ("eye", "at", "up", "fov")} for v in matched]
        assert f"Cameras: {len(matched)} matched + 2 free-orbit." in cfg["notes"]
        assert "fallback" not in cfg["notes"].lower()
        assert cfg["views"][-2]["eye"] != cfg["views"][-1]["eye"]
        for view in cfg["views"][-2:]:
            assert view["eye"][1] > view["at"][1]
            assert view["at"][1] == pytest.approx(0.75)
            assert math.dist(view["eye"], view["at"]) >= 0.8
            for inst in scene.instances.values():
                lo, hi = inst.world_mesh().bounds
                assert not np.all((lo <= view["eye"]) & (view["eye"] <= hi))
    assert read(source) == original


def test_permission_flip(tmp_path):
    _run_permission_flip(tmp_path)


@pytest.mark.skipif(not os.getenv("GODOT"), reason="Set GODOT to verify permission changes in the shipped game")
def test_permission_flip_godot(tmp_path):
    _run_permission_flip(tmp_path, godot=os.environ["GODOT"])


def _run_permission_flip(tmp_path, *, godot=None):
    """Only RedBox's permission changes, including when resuming the same toon draft."""
    cap, binding = _seed_binding(tmp_path)
    red = next(o for o in binding["objects"] if o["uid"] == "RedBox")
    binding["objects"].append(dict(red, uid="SideCube", label="side cube", anchor_xyz=[-1.3, 0.2, 0.7],
                                   origin="inferred", evidence=[], lifted_anchors=[]))
    source = tmp_path / "permissions.json"
    work = tmp_path / "work"
    stub = _stub_runner("toon")

    def runner(prompt, images, model, usage):
        doc = json.loads(stub(prompt, images, model, usage))
        if "groups" in doc:
            doc["groups"].append({"uid": "SideCube", "at": [-1.3, 0, 0.7], "parts": [
                {"op": "box", "at": [0, 0.2, 0], "size": [0.4, 0.4, 0.4], "color": "#577aae"},
            ]})
        return json.dumps(doc)

    snapshots = []
    for role, probe in [("editable", "RedBox"), ("locked", "SideCube")]:
        red["role"] = role
        write(source, binding)
        dest = tmp_path / role
        report = create_world(cap, dest, binding["intent"], style="toon", reuse_binding=source,
                              work_dir=work, resume=True, runner=runner, godot=godot, skip_deliver=not godot)
        assert report["style"] == "toon"
        scene_dir = Path(report["scene_dir"])
        cfg = read(work / "delivery_settings.json")
        scene = Scene.load(scene_dir)
        validate(cfg, scene.instances.keys())
        _assert_bound_route(report, cfg, binding["walk_task"])
        assert ("RedBox" in cfg["locked"]) == (role == "locked")
        assert set(cfg["editable"]) == ({"RedBox", "SideCube"} if role == "editable" else {"SideCube"})
        assert set(read(work / "rounds/r0/diagnosis.json")["locked"]) == set(cfg["locked"])
        assert cfg["probe"]["uid"] == probe
        check_endpoint(scene, {"moved": [probe], "shift": cfg["probe"]["shift"]})
        snapshots.append(((scene_dir / "world.glb").read_bytes(), read(scene_dir / "world.json"), cfg["views"]))

        if godot:
            # verify.gd attempts to select every locked UID and checks every object's transform.
            with ZipFile(dest / "Game.zip") as archive:
                shipped = json.loads(archive.read("Game/world.json"))
            assert shipped["locked"] == cfg["locked"]
            for phase in ("save", "reopen"):
                result = report["delivery"][phase]
                assert result["passed"] and result["moved"] == [probe]
                assert result["locked"] == len(shipped["locked"])
                assert result["undo"] and result["redo"]
            assert report["delivery"]["reopen"]["save_roundtrip"]

    assert stub.state["stage3_attempts"] == 2
    assert snapshots[0] == snapshots[1]


@pytest.mark.skipif(not os.getenv("GODOT"), reason="Set GODOT to run full 8.0.2 delivery smoke tests")
@pytest.mark.parametrize("style", ["lowpoly", "voxel", "ink", "toon"])
def test_create_full_godot_delivery(tmp_path, style):
    cap_dir = _make_synthetic_capture(tmp_path / "cap")
    dest = tmp_path / f"published_{style}"
    work = tmp_path / f"private_{style}"
    runner = _stub_runner(style)

    report = create_world(
        cap_dir, dest, f"Build a {style} space; lock lamp, red box movable.",
        style=style, godot=os.environ["GODOT"], work_dir=work, runner=runner,
    )
    assert (dest / "Game.zip").is_file()
    assert (dest / "Review.html").is_file()
    assert (dest / "verified.json").is_file()
    assert report["delivery"]["save"]["passed"]
    assert report["delivery"]["reopen"]["save_roundtrip"]
    with ZipFile(dest / "Game.zip") as zf:
        assert "Game/project.godot" in zf.namelist()
        assert not any("stage1" in n or "ingest" in n for n in zf.namelist())


def test_legacy_walk_uses_observation_bounds_without_slab():
    route = Scene(), [0, 1], [0, -1], {"floor_bounds": [-2, 2, -2, 2]}
    assert check_walk_corridor(*route)["reachable"]
    assert _plan_walk_route(*route)[0]["walk_m"] == pytest.approx(2, abs=.08)
    with pytest.raises(ValueError, match="No supported walkable floor"):
        _plan_walk_route(*route, strict=True)


def test_legacy_lift_ignores_malformed_contact_normal(tmp_path):
    from scenon.create.bind import lift_binding
    from scenon.creation.observe import Capture

    cap = _make_synthetic_capture(tmp_path/"cap")
    obs = observe_capture(cap, tmp_path)
    raw = dict(objects=[dict(uid=uid, role="editable", anchors=[]) for uid in ("A", "B")],
               relations=[dict(kind="contact", parent="A", child="B", normal=[0, 0, 0])])
    capture = Capture(cap, load_sparse=False)
    binding = lift_binding(capture, obs, raw, forced_style="toon")
    assert binding["relations"] == [dict(kind="contact", parent="A", child="B")]
    with pytest.raises(ValueError, match="contact normal"):
        lift_binding(capture, obs, raw, forced_style="genshin")


def test_estimate_floor_y_ignores_low_tail_noise_and_prefers_floor_over_tabletop():
    from scenon.create.frame import _estimate_floor_y

    rng = np.random.default_rng(84)
    # 10% noisy low-tail points at y=0.0, real floor (30%) at y=1.20, counters (60%) at y=2.10.
    up_y = np.concatenate([
        rng.normal(0.0, 0.04, 400),
        rng.normal(1.20, 0.02, 1200),
        rng.normal(2.10, 0.03, 2400),
    ])
    assert _estimate_floor_y(up_y) == pytest.approx(1.20, abs=0.03)

    # Real floor (30%) at y=0.00 must still win over a larger tabletop (70%) at y=0.75.
    up_y2 = np.concatenate([
        rng.normal(0.0, 0.02, 600),
        rng.normal(0.75, 0.02, 1400),
    ])
    assert _estimate_floor_y(up_y2) == pytest.approx(0.0, abs=0.03)

    # Distinct higher planes 10 cm or 20 cm above floor, or a single low outlier, must not skew floor.
    for h_step in (0.10, 0.20):
        assert _estimate_floor_y(np.r_[np.zeros(300), np.full(700, h_step)]) == pytest.approx(0.0, abs=1e-6)
    assert _estimate_floor_y(np.r_[-0.10, np.zeros(999)]) == pytest.approx(0.0, abs=1e-6)


def test_grounded_context_lines_includes_ceiling_closure_when_indoor():
    from scenon.create.author import _grounded_context_lines

    indoor = _grounded_context_lines({"has_ceiling": True, "ceiling_y": 2.75}, {"relations": []})
    assert "has_ceiling: true (ceiling_y=2.75)" in indoor and "soffits" in indoor
    outdoor = _grounded_context_lines({"has_ceiling": False, "ceiling_y": 2.75}, {"relations": []})
    assert "has_ceiling: false" in outdoor and "Span Ceiling" not in outdoor


def test_strict_corridor_and_route_agree_on_68cm_passage_and_reject_59cm_passage():
    def _passage_scene(gap_width, z_lo, z_hi, floor_size=4.0):
        s = Scene()
        s.add_world("Floor", None, np.eye(4), tm.creation.box([floor_size, 0.2, floor_size]).apply_translation([0, -0.1, 0]), {})
        half = gap_width / 2.0
        side_w = (floor_size - gap_width) / 2.0
        depth = z_hi - z_lo
        zc = 0.5 * (z_lo + z_hi)
        s.add_world("L", None, np.eye(4), tm.creation.box([side_w, 1.0, depth]).apply_translation([-(half + side_w / 2.0), 0.5, zc]), {})
        s.add_world("R", None, np.eye(4), tm.creation.box([side_w, 1.0, depth]).apply_translation([+(half + side_w / 2.0), 0.5, zc]), {})
        return s

    # 68 cm passage: strict AND non-strict corridor and route planner must agree (no 0.12 snap shortfall).
    s68 = _passage_scene(0.68, -2.0, -0.5)
    for start, end in (([0.0, -1.2], [0.0, 1.2]), ([0.08, 1.2], [0.0, -0.77])):
        c68 = check_walk_corridor(s68, start, end, {}, strict=True)
        assert c68["reachable"]
        _plan_walk_route(s68, start, end, {}, strict=True)
    pts_ns, _ = _walk_waypoints(s68, [0.0, 1.2], [0.0, -1.2], {}, strict=False)
    assert math.dist(pts_ns[-1], [0.0, -1.2]) <= 0.45
    s68_ns = _passage_scene(0.68, -2.0, -0.5, floor_size=4.14)
    pts_ns2, _ = _walk_waypoints(s68_ns, [0.0, 1.2], [0.0, -0.7683], {}, strict=False)
    assert math.dist(pts_ns2[-1], [0.0, -0.7683]) <= 0.45
    s68_round = _passage_scene(0.68, -2.0, -0.5, floor_size=4.055)
    assert check_walk_corridor(s68_round, [0.04, 1.2], [0.04, -0.8079], {}, strict=True)["reachable"]
    _plan_walk_route(s68_round, [0.04, 1.2], [0.04, -0.8079], {}, strict=True)

    # 59 cm passage: blocked under strict check, and non-strict corridor agrees with non-strict planner.
    s59 = _passage_scene(0.59, -2.0, 2.0)
    assert not check_walk_corridor(s59, [0.0, -1.2], [0.0, 1.2], {}, strict=True)["reachable"]
    assert check_walk_corridor(s59, [0.0, -1.2], [0.0, 1.2], {}, strict=False)["reachable"]
    _plan_walk_route(s59, [0.0, -1.2], [0.0, 1.2], {}, strict=False)

    # Delivered centerline waypoints must be completely covered by clearance_boxes.
    s67 = _passage_scene(0.67, -0.1, 0.1, floor_size=5.6)
    c67 = check_walk_corridor(s67, [1.28, -2.4], [1.2, 1.2], {}, strict=True)
    assert c67["reachable"]
    pts_xz, _ = _walk_waypoints(s67, [1.28, -2.4], [1.2, 1.2], {}, strict=True)
    boxes = np.asarray(c67["clearance_boxes"])
    for a, b in zip(pts_xz, pts_xz[1:]):
        for t in np.linspace(0.0, 1.0, 21):
            p = np.asarray(a) + t * (np.asarray(b) - np.asarray(a))
            assert np.any(np.all((boxes[:, 0, ::2] <= p) & (p <= boxes[:, 1, ::2]), axis=1))


def test_genshin_repairs_geometry_before_freeze(tmp_path):
    obs = observe_capture(_make_synthetic_capture(tmp_path / "cap"), tmp_path)
    binding = dict(intent="Dining", style="genshin", objects=[dict(uid="DiningTable", role="locked",
                   notes="Long rectangular dining table")], walk_task=dict(start_xz=[0, 1], end_xz=[0, -1]))
    slab = dict(op="box", size=[4, .2, 4], at=[0, -.1, 0])
    top = dict(op="box", size=[2, .08, .5], at=[0, .8, 0])
    step = dict(top, size=[1, .08, .5], at=[.5, .8, .5])
    bad = [dict(uid="Floor", parts=[slab, dict(op="box", size=[.2, .1, 1], at=[0, .05, 0])]),
           dict(uid="DiningTable", parts=[top, step])]
    good = [dict(uid="Floor", parts=[slab]), dict(uid="DiningTable", yaw=37, parts=[top])]
    prompts = []

    def runner(prompt, images, model, usage):
        assert not (tmp_path / "stage3_spec.json").exists()
        prompts.append(prompt)
        return json.dumps(dict(groups=bad if len(prompts) == 1 else good))

    author_and_compile(obs, binding, tmp_path, runner=runner)
    assert "Floor top_y" in prompts[1] and "DiningTable tabletop rectangular occupancy" in prompts[1]
    assert read(tmp_path / "stage3_spec.json")["groups"] == good


def test_strict_author_repairs_locked_penetration_and_keeps_attachment(tmp_path):
    obs = observe_capture(_make_synthetic_capture(tmp_path / "cap"), tmp_path)
    objects = [dict(uid=uid, role=role) for uid, role in
               (("StoneFireplace", "locked"), ("WoodStove", "static"), ("Flue", "locked"))]
    binding = dict(intent="Room", style="genshin", objects=objects,
                   relations=[dict(kind="attach", parent="StoneFireplace", child="Flue")],
                   walk_task=dict(start_xz=[0, 1], end_xz=[0, -1]))
    box = dict(op="box", size=[1, 1, 1], at=[0, .5, 0])
    prompts = []

    def runner(prompt, images, model, usage):
        assert not (tmp_path / "stage3_spec.json").exists()
        prompts.append(prompt)
        return json.dumps(dict(groups=[
            dict(uid="StoneFireplace", parts=[box]),
            dict(uid="WoodStove", at=[.8 if len(prompts) == 1 else 1.2, 0, 0], parts=[box]),
            dict(uid="Flue", parts=[dict(box, size=[.2, 1, .2], at=[0, 1.3, 0])]),
        ]))

    author_and_compile(obs, binding, tmp_path, runner=runner)
    assert len(prompts) == 2 and "StoneFireplace / WoodStove" in prompts[1]
    assert "XYZ overlap bounds" in prompts[1] and "Flue / StoneFireplace" not in prompts[1]
    assert read(tmp_path / "stage3_spec.json")["groups"][1]["at"][0] == 1.2


def test_genshin_rejects_enclosure_and_support_defects_but_allows_round_table():
    from scenon.create.geometry import validate_genshin_geometry

    scene = Scene()
    scene.add_world("DiningTable", None, np.eye(4), tm.creation.cylinder(radius=.5, height=.12), {})
    binding = dict(objects=[dict(uid="DiningTable", notes="A round dining table")])
    validate_genshin_geometry(scene, binding)
    for uid, x in [("StoneFireplace", 0), ("Walls", .949), ("Stove", 0)]:
        scene.add_world(uid, None, np.eye(4), tm.creation.box().apply_translation([x, 0, 2]), {})
    binding["relations"] = [dict(kind="support", parent="StoneFireplace", child="Stove")]
    with pytest.raises(ValueError) as exc:
        validate_genshin_geometry(scene, binding)
    assert "StoneFireplace -> Stove support" in str(exc.value)
    assert "Walls" in str(exc.value) and "51 L" in str(exc.value)


def test_genshin_fitted_carpet_retains_bound_support_and_clears_legs(tmp_path):
    from scenon.create.compile import compile_spec
    from scenon.create.geometry import collision_diagnostics, validate_genshin_geometry

    binding = dict(style="genshin", intent="Carpeted room", objects=[
        dict(uid="CrimsonCarpet", role="locked", notes="Fitted carpet throughout"),
        dict(uid="Sofa", role="editable")], walk_task=dict(start_xz=[-1, 1], end_xz=[-1, -1]),
        relations=[dict(kind="support", parent="CrimsonCarpet", child="Sofa")])
    obs = dict(floor_bounds=[-2, 2, -2, 2], ceiling_y=3, has_ceiling=True)
    prompt = _anime_author_prompt(obs, binding)
    for term in ("wall-to-wall", "[-0.01, 0.0]", "woven_rug", "side returns", "foreground sofa", "soft warm"):
        assert term in prompt

    def slab(uid, width, bottom, top, collider=True):
        return dict(uid=uid, collider=collider, parts=[
            dict(op="box", at=[0, (bottom + top)/2, 0], size=[width, top - bottom, width],
                 family="fabric", material_id="woven_rug")])

    def build(folder, floor_top, carpet_bottom, carpet_top, collider):
        groups = [slab("Floor", 4, -.2, floor_top), slab("CrimsonCarpet", 3.8, carpet_bottom, carpet_top, collider),
                  slab("Sofa", 1, 0, .7)]
        return Scene.load(compile_spec(dict(groups=groups), tmp_path/folder, binding, "genshin"))

    bad = build("bad", 0, -.007, .003, False)
    with pytest.raises(ValueError) as exc:
        validate_genshin_geometry(bad, binding)
    for issue in ("Recess Floor", "CrimsonCarpet intersects Floor", "CrimsonCarpet intersects Sofa"):
        assert issue in str(exc.value)
    good = build("good", -.01, -.01, 0, True)
    validate_genshin_geometry(good, binding)
    assert not collision_diagnostics({u: i.world_mesh() for u, i in good.instances.items()})["collisions"]
    del good.instances["CrimsonCarpet"]
    with pytest.raises(ValueError, match="exact uid CrimsonCarpet"):
        validate_genshin_geometry(good, binding)


def test_genshin_recessed_bookcase_wall_requires_sealed_return():
    from scenon.create.geometry import validate_genshin_geometry

    def box(lo, hi):
        return tm.creation.box(bounds=[lo, hi])

    binding = dict(objects=[dict(uid="Bookcase", label="Recessed bookcase")])
    scene = Scene()
    scene.add_world("Bookcase", None, np.eye(4), box([3.801, 0, -3.02], [5.001, 1.8, -2.688]), {})
    main = box([5.152, 0, -1.336], [5.292, 2.792, 6.524])
    side = box([5.012, 0, -3.02], [5.152, 1.85, -1.476])
    scene.add_world("Walls", None, np.eye(4), tm.util.concatenate([main, side]), {})
    with pytest.raises(ValueError, match="0.1400 m vertical slit"):
        validate_genshin_geometry(scene, binding)
    scene.add_world("WallEast", None, np.eye(4), box([5.152, 0, -1.476], [5.292, 1.85, -1.336]), {})
    validate_genshin_geometry(scene, binding)


@pytest.mark.parametrize("tamper", ["binding", "observation", "missing_manifest"])
def test_resume_validates_completed_checkpoint_before_authoring(tmp_path, tamper):
    cap = _make_synthetic_capture(tmp_path / "cap")
    work = tmp_path / "work"
    opts = dict(style="toon", work_dir=work, skip_deliver=True, refine_rounds=0)
    create_world(cap, tmp_path / "out", "Room", runner=_stub_runner("toon"), **opts)
    if tamper == "missing_manifest":
        (work / "checkpoint_manifest.json").unlink()
        (work / "create_report.json").unlink()
    else:
        path = work / ("stage2_binding.json" if tamper == "binding" else "stage1_observation.json")
        write(path, dict(read(path), edited=True))
    runner = _stub_runner("toon")
    with patch("scenon.create.pipeline.author_and_compile") as author:
        with pytest.raises(ValueError, match="digest mismatch|Missing checkpoint manifest"):
            create_world(cap, tmp_path / "out", "Room", runner=runner, resume=True, **opts)
        author.assert_not_called()
    assert runner.state["calls"] == 0


@pytest.mark.parametrize("style", ["toon", "genshin"])
def test_resume_authenticates_round_zero_before_compiling(tmp_path, style):
    from hashlib import sha256

    cap, work = _make_synthetic_capture(tmp_path / "cap"), tmp_path / "work"
    opts = dict(style=style, work_dir=work, skip_deliver=True, refine_rounds=1, runner=_stub_runner("toon"))
    create_world(cap, tmp_path / "out", "Room", **opts)
    recipe = work / "rounds/r0/spec.json"
    assert read(work / "checkpoint_manifest.json")["r0_spec_sha256"] == sha256(recipe.read_bytes()).hexdigest()
    draft = read(recipe)
    draft["groups"][2]["at"][0] += .25
    write(recipe, draft)
    with patch("scenon.create.pipeline.compile_spec") as compile_draft:
        with pytest.raises(ValueError, match="r0_spec_sha256 digest mismatch"):
            create_world(cap, tmp_path / "out", "Room", resume=True, **opts)
        compile_draft.assert_not_called()


def test_zero_round_resume_preserves_refined_checkpoint_even_if_sealing_fails(tmp_path):
    from scenon.core.glb import geometry_digest
    from scenon.create.edit_io import checkpoint_inputs

    cap, work = _make_synthetic_capture(tmp_path / "cap"), tmp_path / "work"
    stub = _stub_runner("toon")

    def overlapping_draft(*args):
        doc = json.loads(stub(*args))
        if "groups" in doc:
            # Overlap the locked lamp so deterministic settlement changes the accepted pose.
            doc["groups"][2]["at"] = [-1.17, 0, -1.3]
        return json.dumps(doc)

    opts = dict(style="toon", work_dir=work, skip_deliver=True)
    first = create_world(cap, tmp_path / "out", "Room", runner=overlapping_draft, refine_rounds=1, **opts)
    accepted = checkpoint_inputs(work)
    assert first["refinement"]["accepted_edits"]
    assert accepted.spec != read(work / "rounds/r0/spec.json")
    opts.update(resume=True, refine_rounds=0, runner=lambda *args: pytest.fail("Expected cached resume"))
    with patch("scenon.create.pipeline.save_manifest", side_effect=OSError("failed to seal")):
        with pytest.raises(OSError, match="failed to seal"):
            create_world(cap, tmp_path / "out", "Room", **opts)
    assert checkpoint_inputs(work) == accepted
    resumed = create_world(cap, tmp_path / "out", "Room", **opts)
    current = checkpoint_inputs(work)
    assert current.spec == accepted.spec
    assert geometry_digest(Path(resumed["scene_dir"])) == accepted.manifest["geometry_sha256"]
    assert current.manifest == accepted.manifest


def test_view_swap_after_verification_cannot_be_sealed(tmp_path, monkeypatch):
    from scenon.create import frame

    cap, work = _make_synthetic_capture(tmp_path / "cap"), tmp_path / "work"

    def swap(*args, **kwargs):
        result = frame.verified_views(*args, **kwargs)
        Path(args[0]["key_views"][0]["image"]).write_bytes(b"replacement")
        return result

    monkeypatch.setattr("scenon.create.pipeline.verified_views", swap)
    with pytest.raises(ValueError, match="view digest mismatch"):
        create_world(cap, tmp_path / "out", "Room", style="toon", work_dir=work,
                     skip_deliver=True, refine_rounds=0, runner=_stub_runner("toon"))
    assert not (work / "checkpoint_manifest.json").exists()


def test_create_publishes_only_after_manifest_finalization(tmp_path, monkeypatch):
    cap = _make_synthetic_capture(tmp_path / "cap")
    dest, work = tmp_path / "dest", tmp_path / "work"

    def deliver_draft(scene, staged, *args, **kwargs):
        assert staged != dest and not dest.exists()
        staged.mkdir()
        (staged / "Review.html").touch()
        return {}

    monkeypatch.setattr("scenon.create.pipeline.deliver", deliver_draft)
    with patch("scenon.create.pipeline.save_manifest", side_effect=OSError("manifest failed")) as save:
        with pytest.raises(OSError, match="manifest failed"):
            create_world(cap, dest, "Room", style="toon", godot="unused", work_dir=work,
                         runner=_stub_runner("toon"), refine_rounds=0)
        save.assert_called_once()
    assert not dest.exists() and not list(tmp_path.glob("scenon-edit-*"))
    assert read(work / "create_report.json")["failed_stage"] == "checkpoint"


def test_untextured_checkpoint_ignores_stale_asset_plan(tmp_path):
    from scenon.create.edit import edit_world

    cap = _make_synthetic_capture(tmp_path / "cap")
    work = tmp_path / "work"
    work.mkdir()
    (work / "asset_plan.json").write_text("stale and unreadable")
    opts = dict(style="toon", runner=_stub_runner("toon"), work_dir=work, skip_deliver=True, refine_rounds=0)
    for resume in (False, True):
        create_world(cap, tmp_path / "unused", "Room", resume=resume, **opts)
        assert read(work / "checkpoint_manifest.json")["asset_plan_sha256"] is None
    replay = edit_world(work, tmp_path / "dest", "Keep", runner=lambda *args: '{"edits":[]}', skip_deliver=True)
    assert replay["status"] == "ok" and not (Path(replay["out_work"]) / "asset_plan.json").exists()


def test_fresh_zero_round_ignores_stale_round_zero(tmp_path):
    from scenon.create.edit_io import checkpoint_inputs

    cap, work = _make_synthetic_capture(tmp_path / "cap"), tmp_path / "work"
    opts = dict(style="toon", work_dir=work, runner=_stub_runner("toon"), skip_deliver=True)
    create_world(cap, tmp_path / "out", "Room", refine_rounds=1, **opts)
    stale = work / "rounds/r0/spec.json"
    stale.write_bytes(b"invalid old recipe")
    for resume in (False, True):
        create_world(cap, tmp_path / "out", "Room", refine_rounds=0, resume=resume, **opts)
        assert checkpoint_inputs(work).manifest["r0_spec_sha256"] is None
    create_world(cap, tmp_path / "out", "Room", refine_rounds=1, resume=True, **opts)
    assert checkpoint_inputs(work).manifest["r0_spec_sha256"]


@pytest.mark.parametrize(("failure", "legacy"), [
    ("create_report.json", False), ("checkpoint_manifest.json", False), ("create_report.json", True),
])
def test_resume_finalization_restores_prior_checkpoint(tmp_path, monkeypatch, failure, legacy):
    from scenon.create import edit_io, pipeline

    cap, work = _make_synthetic_capture(tmp_path / "cap"), tmp_path / "work"
    opts = dict(style="toon", work_dir=work, runner=_stub_runner("toon"), skip_deliver=True, refine_rounds=0)
    if legacy:
        with patch.object(pipeline, "save_manifest"):
            create_world(cap, tmp_path / "out", "Room", **opts)
    else:
        create_world(cap, tmp_path / "out", "Room", **opts)
    prior = edit_io.checkpoint_inputs(work)
    names = ("create_report.json", "checkpoint_manifest.json", "stage1_observation.json")
    original = {work / name: (work / name).read_bytes() for name in names if (work / name).exists()}
    assert prior.manifest is None if legacy else prior.manifest["alive"] is False

    def fail_write(path, doc):
        write(path, doc)
        if path.name == failure:
            assert doc["alive"] and doc["manifest_version"] == 1
            raise OSError("report write failed")

    atomic = edit_io._atomic

    def fail_manifest(path, data):
        if path.name == failure == "checkpoint_manifest.json" and json.loads(data)["alive"]:
            raise OSError("manifest write failed")
        atomic(path, data)

    monkeypatch.setattr(pipeline, "write", fail_write)
    monkeypatch.setattr(edit_io, "_atomic", fail_manifest)
    with pytest.raises(OSError, match="write failed"):
        create_world(cap, tmp_path / "out", "Room", resume=True, alive=True, **opts)
    assert {path: path.read_bytes() for path in original} == original
    assert edit_io.checkpoint_inputs(work, resume=not legacy) == prior


@pytest.mark.parametrize("failure", ["compile", "acceptance", "seal"])
def test_textured_resume_stages_plan_until_accepted(tmp_path, monkeypatch, failure):
    from scenon.create import assets, edit_io, pipeline, restyle

    cap, work = _make_synthetic_capture(tmp_path / "cap"), tmp_path / "work"
    opts = dict(style="genshin", work_dir=work, runner=_stub_runner("toon"), skip_deliver=True, refine_rounds=0)
    create_world(cap, tmp_path / "out", "Room", **opts)
    prior = edit_io.checkpoint_inputs(work)
    plan, manifest = work / "asset_plan.json", work / "checkpoint_manifest.json"
    original = plan.read_bytes(), manifest.read_bytes()
    audit, compile_spec = assets._audit, pipeline.compile_spec
    monkeypatch.setattr(assets, "_audit", lambda diag: dict(audit(diag), candidate=True))

    def fail_candidate(*args, asset_plan, **kwargs):
        if asset_plan.data.get("accepted", {}).get("candidate"):
            assert asset_plan.document != original[0]
            assert plan.read_bytes() == original[0]
            if failure == "compile":
                raise RuntimeError("candidate compile failed")
        return compile_spec(*args, asset_plan=asset_plan, **kwargs)

    monkeypatch.setattr(pipeline, "compile_spec", fail_candidate)
    if failure == "acceptance":
        monkeypatch.setattr(pipeline, "engineering_acceptance", Mock(side_effect=RuntimeError("candidate acceptance failed")))
    if failure == "seal":
        monkeypatch.setattr(pipeline, "save_manifest", Mock(side_effect=RuntimeError("candidate seal failed")))
    with pytest.raises(RuntimeError, match=f"candidate {failure} failed"):
        create_world(cap, tmp_path / "out", "Room", resume=True, **opts)
    assert (plan.read_bytes(), manifest.read_bytes()) == original
    assert edit_io.checkpoint_inputs(work, resume=True) == prior
    assert restyle._checkpoint(work, "genshin", None)[3] == prior.plan
