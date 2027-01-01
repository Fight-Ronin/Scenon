"""Floor clearance, wide-angle registration and solid camera enclosures."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
import trimesh as tm

from scenon.adapters import sfm
from scenon.core.scene import Scene
from scenon.create import frame, geometry


def _observe(tmp_path, monkeypatch, heights, floor_y, lower_count=0):
    n = len(heights)
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    poses[:, 0, 3] = np.arange(n)
    poses[:, 1, 3] = heights
    capture = SimpleNamespace(
        frames=[{} for _ in heights], poses=poses, K=np.repeat(np.eye(3)[None], n, axis=0),
        depth=lambda i: np.ones((16, 16)), image=lambda i: np.zeros((16, 16, 3), np.uint8),
    )
    x, z = np.mgrid[1:14, 2:15]
    points = np.column_stack((x.ravel(), np.full(x.size, floor_y), z.ravel()))
    points[:lower_count, 1] = -1.25
    normals = np.tile([0., 1., 0.], (len(points), 1))

    def samples(capture, ids, stride):
        return zip(np.array_split(points, len(ids)), np.array_split(normals, len(ids)))

    monkeypatch.setattr(frame, "Capture", lambda *a, **kw: capture)
    monkeypatch.setattr(frame, "calibration_sha256", lambda capture: "synthetic")
    monkeypatch.setattr(frame, "sample_views", samples)
    monkeypatch.setattr(frame, "surface_samples", lambda pair: pair)
    return frame.observe_capture(tmp_path, tmp_path / "work", max_views=n, stride=2)


@pytest.mark.parametrize("lower_count,expected", [(0, .32), (11, .32), (12, -1.25)])
def test_downhill_eyes_use_lower_support_or_clearance(tmp_path, monkeypatch, lower_count, expected):
    heights = np.linspace(2.4, .5, 6)
    obs = _observe(tmp_path, monkeypatch, heights, 1., lower_count)
    assert -obs["t_canon"][1][3] == pytest.approx(expected)
    assert len(obs["key_views"]) == len(heights)
    assert min(view["eye"][1] for view in obs["key_views"]) >= .18


def test_clearance_includes_downhill_camera_outside_geometry_sample(tmp_path, monkeypatch):
    heights = np.full(12, 1.4)
    heights[6] = -.25
    obs = _observe(tmp_path, monkeypatch, heights, 0.)
    assert 6 not in obs["geometry_sample_frames"]
    assert obs["key_views"][6]["eye"][1] == .18


def test_indoor_floor_and_transform_unchanged(tmp_path, monkeypatch):
    floor_y = .375
    obs = _observe(tmp_path, monkeypatch, [floor_y + 1.4] * 3, floor_y)
    expected = np.eye(4)
    expected[:3, 3] = [-7., -floor_y, -8.]
    assert np.asarray(obs["t_canon"]).tobytes() == expected.tobytes()
    assert all(view["eye"][1] == 1.4 for view in obs["key_views"])


def test_exact_indoor_clearance_keeps_supported_floor(tmp_path, monkeypatch):
    obs = _observe(tmp_path, monkeypatch, [.29] * 3, .11, lower_count=12)
    assert -obs["t_canon"][1][3] == pytest.approx(.11)


@pytest.mark.parametrize("params,fy,dist", [
    ((28., 16., 12., 0.), 28., [0., 0., 0., 0.]),
    ((28., 16., 12., -.21), 28., [-.21, 0., 0., 0.]),
    ((28., 23., 16., 12., 0., 0., 0., 0.), 23., [0., 0., 0., 0.]),
    ((28., 23., 16., 12., -.28, .08, -.015, .021), 23., [-.28, .08, -.015, .021]),
])
def test_detail_undistortion_matches_opencv(params, fy, dist):
    image = np.random.default_rng(4).random((72, 64, 3), dtype=np.float32)
    key = sfm.Keyframe("frame.jpg", "frame", 0., (32, 24))
    k = np.array([[28., 0., 15.5], [0., fy, 11.5], [0., 0., 1.]])
    view = sfm.CameraView(key, key.size, k, np.eye(4), np.arange(0), params)
    result = sfm._detail_image(image, view)
    assert result.shape == image.shape and np.isfinite(result).all()
    full_k = np.array([[56., 0., 31.5], [0., 3 * fy, 35.5], [0., 0., 1.]])
    # Independently project each target ray, then use the same interpolation
    # as detail export. cv2.undistort can quantize the sampling grid differently.
    y, x = np.indices(image.shape[:2])
    rays = np.stack(((x - 31.5) / 56., (y - 35.5) / (3 * fy), np.ones_like(x)), axis=-1)
    pixels, _ = cv2.projectPoints(rays.reshape(-1, 3), np.zeros(3), np.zeros(3), full_k, np.array(dist))
    grid = pixels.reshape(*image.shape[:2], 2).astype(np.float32)
    expected = cv2.remap(image, grid, None, cv2.INTER_LINEAR) if any(dist) else image
    np.testing.assert_array_equal(result, expected)


def _reconstruction(frames, registered, params, error):
    camera = Mock(width=64, height=48, params=params)
    camera.calibration_matrix.side_effect = lambda: np.array([[40., 0., 32.], [0., 40., 24.], [0., 0., 1.]])
    images = {}
    for i, key in enumerate(frames[:registered]):
        image = Mock(camera=camera, has_pose=True)
        pose = np.eye(4)[:3]
        pose[0, 3] = .1 * i
        image.cam_from_world.return_value.inverse.return_value.matrix.return_value = pose
        image.get_observation_points2D.return_value = [Mock(point3D_id=1)]
        images[key.name] = image
    point = Mock(error=error, xyz=np.array([0., 0., 2.]))
    point.track.length.return_value = 2
    model = Mock(cameras={1: camera}, points3D={1: point, 2: Mock(error=np.nan), 3: Mock(error=np.inf)})
    model.num_reg_images.return_value = registered
    model.find_image_with_name.side_effect = images.get
    return model


def _lens_backend(primary, secondary):
    colmap = Mock(CameraModelId=sfm.pycolmap.CameraModelId)
    smaller = Mock()
    smaller.num_reg_images.return_value = 2
    colmap.incremental_mapping.side_effect = [{0: smaller, 3: primary}, {7: secondary} if secondary else {}]

    def undistort(output, model_path, images, num_threads):
        (output / "images").mkdir(parents=True)
        (output / "images" / "model").write_text(model_path.name)

    def reconstruction(sparse):
        model_id = (sparse.parent / "images" / "model").read_text()
        return {"3": primary, "7": secondary}[model_id]

    colmap.undistort_images.side_effect = undistort
    colmap.Reconstruction.side_effect = reconstruction
    return colmap


@pytest.mark.parametrize("registered,k1,error,other_count,other_error,expected", [
    (17, .18, 1.2, 20, .1, "clean"),       # All three thresholds are inclusive for the fast pass.
    (20, -.19, 1., 20, .9, "opencv"),      # Exactly 10% reduction.
    (20, .01, 1.5, 20, 1., "opencv"),
    (16, .01, .8, 17, 1.4, "opencv"),      # More images take priority.
    (4, .01, .8, 10, 1.4, "opencv"),       # Rescue a model below the usable minimum.
    (20, .22, 1., 20, .91, "radial"),
    (20, .22, 1., 19, .2, "radial"),
    (20, .22, 1., 0, .2, "radial"),
    (20, .22, 1., 20, .1, "unsupported"),
])
def test_sfm_lens_selection(tmp_path, registered, k1, error, other_count, other_error, expected):
    frames = [sfm.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(20)]
    radial = (40., 32., 24., k1)
    opencv = (40., 42., 32., 24., -.2, .03, .01, .02)
    primary = _reconstruction(frames, registered, radial, error)
    secondary = _reconstruction(frames, other_count, opencv, other_error)
    colmap = _lens_backend(primary, secondary if other_count else None)
    if expected == "unsupported":
        colmap.CameraModelId = Mock()
    use_opencv = expected == "opencv"
    views, points = sfm.run_sfm(frames, tmp_path, "auto", colmap=colmap)
    models = ["SIMPLE_RADIAL"]
    if expected not in {"clean", "unsupported"}:
        models.append("OPENCV")
    assert [call.kwargs["camera_model"] for call in colmap.ImageReaderOptions.call_args_list] == models
    assert colmap.incremental_mapping.call_count == len(models)
    for call, folder in zip(colmap.incremental_mapping.call_args_list, [tmp_path, tmp_path / "opencv"]):
        assert call.args == (folder / "database.db", tmp_path / "input", folder / "models")
    paths = [tmp_path / "models/3"] if registered >= 5 else []
    if "OPENCV" in models and other_count >= 5:
        paths.append(tmp_path / "opencv/models/7")
    calls = colmap.undistort_images.call_args_list
    assert [call.args[1] for call in calls] == paths
    assert all(call.args[2] == tmp_path / "input" and call.kwargs == {"num_threads": 4} for call in calls)
    assert (tmp_path / "undistorted/images/model").read_text() == ("7" if use_opencv else "3")
    assert len(views) == (other_count if use_opencv else registered)
    assert all(v.radial == (opencv if use_opencv else radial) for v in views)
    np.testing.assert_array_equal(points, [[0., 0., 2.]])


def test_opencv_with_no_usable_points_retains_primary(tmp_path):
    frames = [sfm.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(6)]
    radial = (40., 32., 24., .01)
    primary = _reconstruction(frames, 5, radial, .6)
    secondary = _reconstruction(frames, 6, (40., 42., 32., 24., -.2, .03, .01, .02), 4.1)
    colmap = _lens_backend(primary, secondary)
    views, points = sfm.run_sfm(frames, tmp_path, "auto", colmap=colmap)
    assert colmap.Reconstruction.call_count == 2
    assert len(views) == 5 and all(v.radial == radial for v in views)
    np.testing.assert_array_equal(points, [[0., 0., 2.]])
    assert (tmp_path / "undistorted/images/model").read_text() == "3"


def test_fewer_usable_views_lose_despite_more_registrations(tmp_path):
    frames = [sfm.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(7)]
    radial = (40., 32., 24., .2)
    primary = _reconstruction(frames, 6, radial, .6)
    secondary = _reconstruction(frames, 7, (40., 42., 32., 24., -.2, .03, .01, .02), .1)
    for key in frames[-2:]:
        secondary.find_image_with_name(key.name).get_observation_points2D.return_value = []
    colmap = _lens_backend(primary, secondary)
    views, _ = sfm.run_sfm(frames, tmp_path, "auto", colmap=colmap)
    assert colmap.Reconstruction.call_count == 2
    assert len(views) == 6 and all(v.radial == radial for v in views)


def test_unset_errors_cannot_win_lens_selection(tmp_path):
    frames = [sfm.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(5)]
    radial = (40., 32., 24., .2)
    primary = _reconstruction(frames, 5, radial, .6)
    secondary = _reconstruction(frames, 5, (40., 42., 32., 24., -.2, .03, .01, .02), 1.5)
    secondary.points3D.update({4: Mock(error=-1.), 5: Mock(error=-1.)})
    colmap = _lens_backend(primary, secondary)
    views, _ = sfm.run_sfm(frames, tmp_path, "auto", colmap=colmap)
    assert colmap.incremental_mapping.call_count == 2
    assert all(v.radial == radial for v in views)
    assert sfm._mean_error(secondary) == 1.5
    del secondary.points3D[1]
    assert sfm._mean_error(secondary) == np.inf


def test_opencv_recovers_from_fewer_than_five_usable_primary_views(tmp_path):
    frames = [sfm.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(5)]
    primary = _reconstruction(frames, 5, (40., 32., 24., .01), .6)
    primary.find_image_with_name(frames[-1].name).get_observation_points2D.return_value = []
    opencv = (40., 42., 32., 24., -.2, .03, .01, .02)
    secondary = _reconstruction(frames, 5, opencv, 1.5)
    views, _ = sfm.run_sfm(frames, tmp_path, "auto", colmap=_lens_backend(primary, secondary))
    assert len(views) == 5 and all(v.radial == opencv for v in views)
    assert (tmp_path / "undistorted/images/model").read_text() == "7"


def test_failed_optional_fit_retains_working_primary(tmp_path):
    frames = [sfm.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(5)]
    params = (40., 32., 24., .01)
    primary = _reconstruction(frames, 5, params, .6)
    primary.cameras[2] = Mock(params=(45., 32., 24., -.23))
    colmap = Mock(CameraModelId=sfm.pycolmap.CameraModelId)
    colmap.incremental_mapping.side_effect = [{1: primary}, RuntimeError("mapping failed")]
    colmap.Reconstruction.return_value = primary
    with pytest.warns(RuntimeWarning, match="OPENCV calibration failed"):
        views, _ = sfm.run_sfm(frames, tmp_path, "auto", colmap=colmap)
    assert len(views) == 5 and all(v.radial == params for v in views)


def _obstacle(uid="Wall", mesh=None, collision=True):
    scene = Scene()
    transform = np.eye(4)
    transform[:3, 3] = [2., 1.5, 3.]
    if mesh is None:
        mesh = tm.creation.box([4., 3., .2])
    scene.add_world(uid, None, transform, mesh, {"collision": collision})
    return scene


@pytest.mark.parametrize("uid", ["Wall", "Building", "FloorLamp"])
def test_camera_inside_solid_and_opt_in_validation(uid):
    scene = _obstacle(uid)
    binding = {"objects": [{"uid": uid, "role": "static"}], "relations": []}
    obs = {"key_views": [{"eye": [2., 1.4, 4.]}]}
    assert not list(geometry.camera_eye_errors(scene, obs))
    geometry.validate_strict_geometry(scene, binding, observation=obs)
    obs["key_views"].append({"eye": [2., 1.4, 3.], "frame": 42})
    error = (f"{uid} encloses calibrated camera eye 1; "
             "pull wall or obstacle back to keep camera sightlines clear.")
    assert list(geometry.camera_eye_errors(scene, obs)) == [error]
    geometry.validate_strict_geometry(scene, binding)
    with pytest.raises(ValueError) as exc:
        geometry.validate_strict_geometry(scene, binding, observation=obs)
    assert str(exc.value) == error


def test_strict_geometry_preserves_locked_collisions_with_or_without_eyes():
    scene = _obstacle("Cabinet")
    scene.instances["Bookcase"] = _obstacle("Bookcase").instances["Bookcase"]
    binding = {"objects": [{"uid": uid, "role": "locked"} for uid in scene.instances]}
    for obs in (None, {"key_views": [{"eye": [2., 1., 3.]}]}):
        with pytest.raises(ValueError, match="Locked collision Bookcase / Cabinet") as exc:
            geometry.validate_strict_geometry(scene, binding, observation=obs)
        assert ("camera eye" in str(exc.value)) == (obs is not None)


def test_camera_aabb_filters_invalid_and_distant_eyes(monkeypatch):
    contains = Mock(return_value=[True])
    monkeypatch.setattr(tm.Trimesh, "contains", contains)
    eyes = [None, [2, 1], [2, np.inf, 3], [np.nan, 1, 3], ["x", 1, 3],
            [2, 4, 3], [-1, 1, 3], [2, 1, 2], [2, 1, 3]]
    errors = list(geometry.camera_eye_errors(_obstacle(), {"key_views": [dict(eye=e) for e in eyes]}))
    assert len(errors) == 1 and "camera eye 8;" in errors[0]
    contains.assert_called_once()
    np.testing.assert_array_equal(contains.call_args.args[0], [[2, 1, 3]])


def test_camera_skips_slabs_visuals_and_open_meshes():
    obs = {"key_views": [{"eye": [2., 1.4, 3.]}]}
    opened = tm.creation.box()
    opened.update_faces(np.arange(10))
    for scene in (_obstacle("FloorSlab_2"), _obstacle("Ceiling"), _obstacle(collision=False),
                  _obstacle(mesh=opened), _obstacle(mesh=tm.Trimesh())):
        assert not list(geometry.camera_eye_errors(scene, obs))


@pytest.fixture
def without_rtree(monkeypatch):
    def missing_index(self, points):
        raise ModuleNotFoundError("No module named 'rtree'", name="rtree")

    monkeypatch.setattr(tm.Trimesh, "contains", missing_index)


def test_camera_inside_touching_boxes_without_rtree(without_rtree):
    first = tm.creation.box([1., 2., 2.])
    second = first.copy().apply_translation([1., 0., 0.])
    mesh = tm.util.concatenate([first, second])
    assert mesh.is_watertight
    obs = {"key_views": [{"eye": [2., 1.5, 3.]}, {"eye": [2.5, 1.5, 3.]}]}
    errors = list(geometry.camera_eye_errors(_obstacle(mesh=mesh), obs))
    assert len(errors) == 1 and "camera eye 0;" in errors[0]


def test_camera_inside_seamed_solid_alongside_open_mesh(without_rtree):
    box = tm.creation.box()
    box.unmerge_vertices()
    opened = tm.creation.box().apply_translation([2., 0., 0.])
    opened.update_faces(np.arange(10))
    mesh = tm.util.concatenate([box, opened])
    assert not mesh.is_watertight
    obs = {"key_views": [{"eye": [2., 1.5, 3.]}, {"eye": [4., 1.5, 3.]}]}
    errors = list(geometry.camera_eye_errors(_obstacle(mesh=mesh), obs))
    assert len(errors) == 1 and "camera eye 0;" in errors[0]


def test_camera_in_open_space_within_bounds_without_rtree(without_rtree):
    scene = _obstacle(mesh=tm.creation.icosphere(radius=1.))
    obs = {"key_views": [{"eye": [2.9, 1.5, 3.9]}, {"eye": [2., 1.5, 3.]},
                         {"eye": [3., 1.5, 3.]}]}
    errors = list(geometry.camera_eye_errors(scene, obs))
    assert len(errors) == 1 and "camera eye 1;" in errors[0]


def test_optional_opencv_oserror_retains_working_primary(tmp_path, monkeypatch):
    frames = [sfm.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(5)]
    radial = (40., 32., 24., .25)
    primary = _reconstruction(frames, 5, radial, .6)
    backend = _lens_backend(primary, primary)
    real_mkdir = Path.mkdir

    def fail_opencv_mkdir(self, *args, **kwargs):
        if self.name == "models" and self.parent.name == "opencv":
            raise FileExistsError(self)
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail_opencv_mkdir)
    views, _ = sfm.run_sfm(frames, tmp_path, "auto", colmap=backend)
    assert len(views) == 5 and all(v.radial == radial for v in views)


def test_production_author_validator_rejects_enclosed_camera():
    from scenon.create import author

    scene = _obstacle()
    binding = {"style": "genshin", "objects": [{"uid": "Wall", "role": "locked"}]}
    obs = {"key_views": [{"eye": [2., 1.5, 3.]}]}
    author.validate_strict_geometry(scene, binding)
    with pytest.raises(ValueError, match="Wall encloses calibrated camera eye 0;"):
        author.validate_strict_geometry(scene, binding, obs)


def test_author_and_compile_passes_observation_to_strict_validator(tmp_path, monkeypatch):
    import json
    from scenon.create import author, batch_author
    from scenon.tests.test_batch_author import _binding, _observation

    monkeypatch.setattr(batch_author, "author_images", lambda *_: [])
    validate = Mock(wraps=author.validate_strict_geometry)
    monkeypatch.setattr(author, "validate_strict_geometry", validate)
    floor = dict(uid="Floor", parts=[dict(op="box", size=[6, .2, 6], at=[0, -.1, 0])])
    wall_hit = dict(uid="Prop0", parts=[dict(op="box", size=[2, 3, 2], at=[2, 1.5, 3])])
    wall_clear = dict(uid="Prop0", parts=[dict(op="box", size=[.2, 3, 2], at=[-2, 1.5, 0])])
    obs = dict(_observation(), key_views=[{"eye": [2., 1.5, 3.], "target": [0., 1., 0.]}])
    binding = _binding(1, "genshin")
    binding["objects"][0]["role"] = "locked"
    responses = iter([json.dumps({"groups": [floor, wall_hit]}), json.dumps({"groups": [floor, wall_clear]})])
    author.author_and_compile(obs, binding, tmp_path, runner=lambda *a, **kw: next(responses), max_repairs=1)
    assert validate.call_count == 2
    assert validate.call_args_list[0].args[2] is obs
    assert validate.call_args_list[1].args[2] is obs
