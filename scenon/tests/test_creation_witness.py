"""Analytic depth and editable group controls for anchor witnesses."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from scenon.creation import witness
from scenon.creation.verify import View


def anchor(uid, group="front", point=(0, 0, 2), radius=.15, action="keep"):
    return dict(uid=uid, groups=[group], point=point, radius=radius, action=action)


class TestWitness(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "example.glb"
        scene = trimesh.Scene()
        for name, x, z in (("front", 0, 2), ("back", 0, 3), ("side", .5, 2)):
            mesh = trimesh.creation.box([.26, .26, .2]).apply_translation([x, 0, z+.1])
            scene.add_geometry(mesh, node_name=name)
        scene.export(self.path)
        self.k = np.array([[20., 0, 8], [0, 20., 6], [0, 0, 1]])
        self.depth = np.full((13, 17), 2.)
        self.view = View("front", self.k, np.eye(4), self.depth)

    def test_group_ownership_occlusion_and_missing_geometry(self):
        items = [anchor("correct"), anchor("swapped", "side"), anchor("hidden", "back", (0, 0, 3)),
                 anchor("lost", "removed"), anchor("later", action="defer"),
                 anchor("merged", action="merge") | dict(groups=["front", "removed"])]
        # Reveal the rear box by translating the camera sideways.
        pose = np.eye(4)
        pose[0, 3] = .9
        side = View("side", self.k, pose, self.depth + 1.)
        with patch.object(witness, "render", wraps=witness.render) as render:
            report = witness.audit(self.path, [self.view, side], items)
            self.assertEqual(render.call_count, 2)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["correct"]["status"], "matched")
        self.assertEqual(report["correct"]["views"]["side"]["state"], "outside")
        self.assertEqual(report["swapped"]["status"], "missed")
        self.assertEqual(report["swapped"]["views"]["front"]["center_group"], "front")
        self.assertEqual(report["hidden"]["views"]["front"]["state"], "occluded")
        self.assertEqual(report["hidden"]["visible"], 1)
        self.assertEqual(report["hidden"]["matched"], 1)
        self.assertEqual(report["later"]["status"], "deferred")
        for uid in ("lost", "merged"):
            self.assertEqual(report[uid]["status"], "missing_group")
            self.assertEqual(report[uid]["missing_groups"], ["removed"])
            self.assertEqual(report[uid]["missed"], 1)

    def test_depth_error_and_holes(self):
        mask = np.ones_like(self.depth, bool)
        mask[6, 8] = False
        views = [View("masked", self.k, np.eye(4), self.depth, mask),
                 View("near", self.k, np.eye(4), self.depth-.4),
                 View("far", self.k, np.eye(4), self.depth+.4)]
        rows = witness.audit(self.path, views, [anchor("a"), anchor("none", point=None),
                                              anchor("behind", point=[0, 0, -2])])
        self.assertEqual(rows["a"]["visible"], 0)
        self.assertEqual(rows["a"]["views"]["masked"]["state"], "insufficient")
        self.assertEqual(rows["a"]["views"]["near"]["state"], "occluded")
        self.assertEqual(rows["a"]["views"]["far"]["state"], "insufficient")
        self.assertEqual(rows["behind"]["views"]["far"]["state"], "outside")
        self.assertEqual(rows["none"]["status"], "unobserved")
        self.assertEqual(witness.audit(self.path, [views[1]], [anchor("moved", point=[0, 0, 1.6])])
                         ["moved"]["status"], "missed")

    def test_neighbor_requires_observed_support_on_the_same_ray(self):
        # Center x=11 has no mesh. The adjacent side box starts at x=12.
        depth = self.depth.copy()
        depth[:, 12:] = 1.
        views = [self.view, View("blocked", self.k, np.eye(4), depth)]
        items = [anchor("wide", "side", [.3, 0, 2]), anchor("tiny", "side", [.3, 0, 2], .02)]
        rows = witness.audit(self.path, views, items)
        self.assertEqual(rows["wide"]["status"], "partial")
        self.assertEqual(rows["wide"]["views"]["front"]["sample"], [12, 6])
        self.assertEqual(rows["wide"]["views"]["blocked"]["state"], "missed")
        self.assertEqual(rows["tiny"]["matched"], 0)
        json.dumps(rows, allow_nan=False)

    def test_invalid_anchors(self):
        for items in ([anchor("a"), anchor("a")], [anchor("bad", radius=-1)],
                      [anchor("bad", point=[0, 0, np.nan])]):
            with self.assertRaises(ValueError):
                witness.audit(self.path, [self.view], items)
