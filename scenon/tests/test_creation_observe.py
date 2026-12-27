"""Synthetic calibrated scene. A fixed point lies 2 m in front of three cameras."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scenon.creation.observe import Capture


class TestCapture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        frames = []
        for i in range(3):
            pose = np.eye(4)
            pose[:3, 3] = [i / 4, 1, 2]
            frames.append(dict(file_path=f"{i}.png", depth_file_path=f"d{i}.png",
                               w=17, h=13, fl_x=16., fl_y=12., cx=8., cy=6.,
                               transform_matrix=pose.tolist()))
            cv2.imwrite(str(self.path / f"{i}.png"), np.full((13, 17, 3), [1, 2, 3], np.uint8))
            d = np.full((13, 17), 2000, np.uint16)
            d[0, 0] = 0
            if i == 2:
                d[6, 4] = 1400
            cv2.imwrite(str(self.path / f"d{i}.png"), d)
        self.meta = dict(coordinate_convention="opencv", depth_scale=.001, frames=frames,
                         provenance=dict(scale_applied=.25))
        self.metadata = self.path / "transforms.json"
        self.metadata.write_text(json.dumps(self.meta))
        self.c = Capture(self.path)

    def test_calibration(self):
        c = self.c
        np.testing.assert_array_equal(c.image(1)[0, 0], [3, 2, 1])
        np.testing.assert_allclose(c.unproject(0, [8, 6], 2), [0, 4, -1])
        uv = [[7, 2], [12, 9]]
        np.testing.assert_allclose(c.project(2, c.unproject(2, uv, [1, 2])), uv)
        self.assertTrue(np.isnan(c.project(0, [0, 1, -1])).all())
        self.assertEqual(c.xyz.shape, (0, 3))

    def test_depth_disagreement(self):
        q = self.c.query(0, [8, 6])
        json.dumps(q, allow_nan=False)
        self.assertEqual(q["xyz"], [0, 4, -1])
        self.assertAlmostEqual(q["projections"][1]["delta_m"], -.6, places=5)
        self.assertAlmostEqual(q["median_abs_delta_m"], .3, places=5)
        missing = self.c.query(0, [0, 0])
        self.assertIsNone(missing["xyz"])
        self.assertIsNone(missing["median_abs_delta_m"])
        self.assertEqual(missing["projections"], [])

    def test_invalid_pixel(self):
        for i, uv in [(-1, [0, 0]), (0, [np.nan, 0]), (0, [17, 12]), (0, [0, -1])]:
            with self.subTest(i=i, uv=uv), self.assertRaises(ValueError):
                self.c.query(i, uv)

    def test_triangulate(self):
        fit = self.c.triangulate({0: [8, 6], 1: [6, 6], 2: [4, 6]})
        np.testing.assert_allclose(fit["xyz"], [0, 4, -1], atol=1e-10)
        self.assertAlmostEqual(fit["max_error_px"], 0)
        self.assertGreater(fit["max_parallax_deg"], 10)
        bad = self.c.triangulate({0: [8, 6], 1: [6, 8], 2: [4, 6]})
        self.assertGreater(bad["max_error_px"], 1)

    def test_reject_degenerate(self):
        for obs in [{0: [8, 6]}, {0: [8, 6], 1: [8, 6]}, {0: [8, 6], 1: [10, 6]}]:
            with self.subTest(obs=obs), self.assertRaises(ValueError):
                self.c.triangulate(obs)

    @unittest.skipUnless(find_spec("pycolmap"), "requires video extra")
    def test_retained_sfm(self):
        sparse = self.path / "sfm/undistorted/sparse"
        sparse.mkdir(parents=True)
        (sparse / "cameras.txt").write_text("1 PINHOLE 17 13 16 12 8.5 6.5\n")
        (sparse / "images.txt").write_text("".join(
            f"{i+1} 1 0 0 0 {-i} 0 0 1 {i}.png\n{8.5 - i*2} 6.5 1\n"
            for i in range(3)))
        (sparse / "points3D.txt").write_text("1 0 0 8 50 60 70 0 1 0 2 0 3 0\n")
        c = Capture(self.path)
        np.testing.assert_allclose(c.xyz, [[0, 4, -1]])
        np.testing.assert_array_equal(c.rgb, [[50, 60, 70]])
        self.assertEqual(c.query(0, [8, 6])["neighbors"][0]["track"]["2"], [4, 6])
        self.assertEqual(c.query(0, [9, 6], radius=.5)["neighbors"], [])
        c.export(self.path / "out")
        self.assertIn("element vertex 1", (self.path / "out/cloud.ply").read_text())
        self.assertEqual(len(json.loads((self.path / "out/poses.json").read_text())), 3)
        self.meta["provenance"]["scale_applied"] = .5
        self.metadata.write_text(json.dumps(self.meta))
        with self.assertRaisesRegex(ValueError, "calibration"):
            Capture(self.path)
