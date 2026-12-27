"""A calibrated plane with a one-pixel hole and a camera with no target files."""
from dataclasses import replace
import json
import sys

import cv2
import numpy as np
import pytest
import trimesh

from scenon.creation import splat
from scenon.creation.__main__ import main
from scenon.creation.observe import Capture, reproject, surface_samples, views
from scenon.creation.verify import View


@pytest.fixture
def capture(tmp_path):
    frames = []
    for i, shift in enumerate((-1, 1, 0)):
        pose = np.eye(4)
        pose[0, 3] = shift / 12
        frames.append(dict(w=33, h=25, fl_x=24., fl_y=24., cx=16., cy=12.,
                           transform_matrix=pose.tolist(), file_path=f"{i}.png",
                           depth_file_path=f"d{i}.png"))
        if i != 2:
            depth = np.full((25, 33), 2000, np.uint16)
            depth[12, 16 - shift] = 0
            assert cv2.imwrite(str(tmp_path / f"d{i}.png"), depth)
            assert cv2.imwrite(str(tmp_path / f"{i}.png"), np.full((25, 33, 3), 100, np.uint8))
    meta = dict(coordinate_convention="opencv", depth_scale=.001, frames=frames)
    (tmp_path / "transforms.json").write_text(json.dumps(meta))
    return Capture(tmp_path)


def test_only_supported_gaps_are_filled(capture):
    src = list(views(capture, [0, 1], 1))
    field = splat.fit_views(src, [capture.image(i) for i in range(2)])
    camera = capture.K[2], capture.poses[2], (25, 33)
    base = reproject(src, *camera)
    predicted, evidence = splat.reference(field, 2, *camera)
    assert not base[12, 16] and evidence["filled"][12, 16]
    assert predicted.depth[12, 16] == pytest.approx(2.)
    np.testing.assert_array_equal(predicted.depth[base > 0], base[base > 0])
    np.testing.assert_array_equal(capture.depth(0), src[0].depth)
    assert splat.query(field, capture, 2, [8, 12])["method"] == "reprojection"
    # Turn the target away. Unknown does not count as empty space.
    capture.poses[2, :3, :3] @= np.diag([-1., 1., -1.])
    miss = splat.query(field, capture, 2, [16, 12])
    assert miss["depth_m"] is None and miss["xyz"] is None


def test_mask_and_depth_boundaries(capture):
    v = next(views(capture, [0], 1))
    depth = np.full((5, 5), 2.)
    mask = np.ones_like(depth, bool)
    mask[2, 2] = False
    v = View("masked", v.K, v.cam_to_world, depth, mask)
    points, normals = surface_samples(v)
    assert len(points) == 4
    np.testing.assert_allclose(normals, [[0, -1, 0]] * 4)
    assert reproject([v], v.K, v.cam_to_world, depth.shape)[2, 2] == 0
    depth[:, 2:] = 4.
    far, _ = surface_samples(v)
    assert len(far) == 2
    np.testing.assert_allclose(far[:, 1], 4.)


def test_bad_fit_inputs(capture):
    src = list(views(capture, [0, 1], 1))
    images = [capture.image(i) for i in range(2)]
    with pytest.raises(ValueError, match="Repeated"):
        splat.fit_views([src[0], replace(src[0], name="copy")], images)
    with pytest.raises(ValueError, match="RGB"):
        splat.fit_views(src, [images[0][:10], images[1]])
    with pytest.raises(ValueError, match="distinct"):
        splat.fit_views(src[:1], images[:1])


def test_cli_uses_only_source_rasters(capture, tmp_path, capsys, monkeypatch):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["creation", str(tmp_path), *args])
        main()
        return json.loads(capsys.readouterr().out)

    raw = run("query", "0", "17", "12")
    assert raw["depth_m"] is None and "reference" not in raw
    flags = ["--gs-from", "0", "1", "--stride", "1"]
    point = run("query", "2", "16", "12", *flags)
    assert point["method"] == "gs" and point["reference"]["sources"] == [0, 1]
    np.testing.assert_allclose(point["xyz"], [0, 2, 0], atol=1e-5)
    box = trimesh.creation.box([5., 1., 5.])
    box.apply_translation([0, 2.5, 0])
    path = tmp_path / "plane.glb"
    box.export(path)
    report = run("inspect", str(path), "--frames", "2", *flags)
    assert "gs:2" in report["views"] and report["within"] == 1.
    with pytest.raises(SystemExit):
        run("query", "1", "16", "12", *flags)
    with pytest.raises(SystemExit):
        run("inspect", str(path), "--frames", "2", *flags, "--journal", str(tmp_path / "log"))
    assert not (tmp_path / "log").exists()
