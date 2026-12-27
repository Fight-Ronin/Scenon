"""Synthetic fit cameras observing a point on a plane at Z=2 m."""
import json
import unittest

import numpy as np

from scenon.creation.tracking import track
from scenon.creation.verify import View


class TestTracking(unittest.TestCase):
    def setUp(self):
        self.images = {}
        self.views = []
        self.seed = dict(uid="label", view="a", uv=[50, 30], group="chair")
        self.add("a")

    def add(self, name, x=0., z=2.):
        k = np.array([[100., 0, 50], [0, 100, 30], [0, 0, 1]])
        pose = np.eye(4)
        pose[0, 3] = x
        self.images[name] = np.full((61, 101, 3), [240, 70, 20], np.uint8)
        view = View(name, k, pose, np.full((61, 101), z, float))
        self.views.append(view)
        return view

    def result(self):
        data = track(self.views, self.images, [self.seed])
        json.dumps(data, allow_nan=False)
        self.assertEqual(list(data), ["label"])
        return data["label"]

    def test_reappear(self):
        self.add("wall", .1).depth[30, 45] = 1
        self.add("away", 2.)
        self.add("gap", .2, np.nan)
        self.add("back", -.4)
        r = self.result()
        self.assertEqual(r["point"], [0, 0, 2])
        self.assertEqual(r["best"], ["a", "back"])
        self.assertTrue(r["confirmed"])
        self.assertEqual([v["state"] for v in r["views"].values()],
                         ["support", "occluded", "outside", "unknown", "support"])
        self.assertEqual(r["views"]["back"]["uv"], [70, 30])

    def test_duplicate_baselines(self):
        self.add("copy")
        self.add("jitter", .01)
        self.assertFalse(self.result()["confirmed"])
        for i, x in enumerate([.2, .2, -.3, .5, -.7, .9]):
            self.add(str(i), x)
        best = self.result()["best"]
        self.assertEqual(len(best), 4)
        self.assertTrue({"copy", "jitter"}.isdisjoint(best))
        self.assertFalse({"0", "1"}.issubset(best))

    def test_lookalikes_and_color(self):
        self.add("far", .2).depth[30, 40] = 3
        self.add("blue", .3)
        self.images["blue"][:] = [10, 20, 210]
        self.images["blue"][30, 40] = self.images["a"][30, 50]  # 10 cm away
        r = self.result()
        self.assertFalse(r["confirmed"])
        for name in ("far", "blue"):
            self.assertEqual(r["views"][name]["state"], "conflict")

    def test_local_search(self):
        self.add("shift", .2)
        self.images["shift"][30, 40] = 0
        r = self.result()["views"]["shift"]
        self.assertEqual(r["state"], "support")
        self.assertAlmostEqual(r["error_m"], .02)

    def test_rotated_cameras_and_mask(self):
        self.views[0].cam_to_world[:3, :3] = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]
        self.add("behind", 3.)
        side = self.add("side", 2.)
        side.cam_to_world[2, 3] = -2
        masked = self.add("masked", 2.)
        masked.cam_to_world[2, 3] = -2
        self.views[-1] = View(masked.name, masked.K, masked.cam_to_world,
                              masked.depth, np.zeros_like(masked.depth))
        r = self.result()
        self.assertEqual(r["point"], [2, 0, 0])
        self.assertEqual(r["best"], ["a", "side"])
        self.assertEqual(r["views"]["behind"]["state"], "outside")
        self.assertEqual(r["views"]["masked"]["state"], "unknown")

    def test_missing_seed_depth_never_snaps(self):
        self.views[0].depth[30, 50] = 0
        self.add("other", .3)
        r = self.result()
        self.assertIsNone(r["point"])
        self.assertFalse(r["confirmed"])
        self.assertIsNone(r["views"]["other"]["uv"])
