"""Calibrated planes with exact pixel-to-world correspondences."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import trimesh

from scenon.creation.residuals import detect
from scenon.creation.verify import View


class TestResiduals(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "scene.glb"
        self.panel(2.)
        self.k = np.array([[100., 0., 50.], [0., 100., 50.], [0., 0., 1.]])

    def panel(self, z):
        scene = trimesh.Scene()
        mesh = trimesh.creation.box([8, 8, 1]).apply_translation([0, 0, z + .5])
        scene.add_geometry(mesh, node_name="panel")
        scene.export(self.path)

    def view(self, name, x, *, patches=True, depth=2., mask=None):
        pose = np.eye(4)
        pose[0, 3] = x
        image = np.full((100, 100), depth)
        if patches:
            a = 40 - round(100 * x)
            b = 68 - round(50 * x)
            image[40:50, a:a + 12] = 1.
            image[40:50, b:b + 10] = 3.
        return View(name, self.k, pose, image, mask)

    def test_signed_front_surfaces_and_counts(self):
        result = detect(self.path, [self.view("a", 0), self.view("b", .2)],
                        tolerance=.05, voxel=.035)
        json.dumps(result, allow_nan=False)
        g = result["groups"]["panel"]
        self.assertEqual((g["pixels"], g["missing"], g["excess"]), (20000, 240, 200))
        self.assertEqual(g["views"]["b"]["missing"], 120)
        missing, excess = result["clusters"]
        self.assertEqual(missing["kind"], "missing")
        self.assertEqual(missing["views"]["b"]["bbox"], [20, 40, 32, 50])
        np.testing.assert_allclose(missing["bounds"], [[-.1, -.1, 1], [.01, -.01, 1]])
        self.assertEqual(missing["owners"], {"panel": 240})
        self.assertAlmostEqual(missing["baseline_m"], .2)
        self.assertAlmostEqual(missing["median_delta_m"], 1.)
        self.assertEqual(excess["kind"], "excess")
        self.assertEqual(excess["views"]["b"]["bbox"], [58, 40, 68, 50])
        np.testing.assert_allclose(excess["bounds"], [[.36, -.2, 2], [.54, -.02, 2]])
        self.assertAlmostEqual(excess["median_delta_m"], -1.)
        self.assertEqual(excess["scale"], "local")

    def test_unmatched_rays(self):
        self.panel(-3.)
        views = [self.view("a", 0, patches=False, depth=3.),
                 self.view("b", .3, patches=False, depth=3.)]
        result = detect(self.path, views)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["groups"]["panel"]["pixels"], 0)
        self.assertEqual(result["views"]["a"]["unmatched"], 10000)
        region = result["clusters"][0]
        self.assertEqual(region["kind"], "missing")
        self.assertEqual(region["scale"], "large")
        self.assertEqual(region["unmatched"], region["pixels"])
        self.assertEqual(region["owners"], {})
        self.assertIsNone(region["median_delta_m"])

    def test_baseline_mask_and_conflicts(self):
        a, b = self.view("a", 0), self.view("b", .2)
        for other in [self.view("repeat", 0), self.view("near", .01),
                      self.view("masked", .2, mask=np.indices(a.depth.shape)[0] < 40)]:
            self.assertFalse(detect(self.path, [a, other])["clusters"])
        # Two unobstructed cameras see the panel where the edits are claimed.
        other = [self.view("c", .1, patches=False), self.view("d", -.1, patches=False)]
        self.assertFalse(detect(self.path, [a, b] + other)["clusters"])
        # A nearer occluder in a third camera cannot disprove either patch.
        c = self.view("nearer", .1, patches=False, depth=.5)
        result = detect(self.path, [a, b, c])
        self.assertEqual(len(result["clusters"]), 2)
        self.assertTrue(all(r["conflict_votes"] == 0 for r in result["clusters"]))

    def test_empty_and_invalid_evidence(self):
        a = self.view("a", 0, patches=False)
        self.assertFalse(detect(self.path, [a])["clusters"])
        for views in ([], [a, a], [self.view("void", 0, patches=False, depth=np.nan)]):
            with self.assertRaises(ValueError):
                detect(self.path, views)
        with self.assertRaises(ValueError):
            detect(self.path, [a], voxel=0)
