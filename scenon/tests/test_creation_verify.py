"""Scene-independent tests with known optical Z and named GLB assemblies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import trimesh

from scenon.creation import verify
from scenon.creation.critique import examine
from scenon.creation.verify import View, decide, inspect, record, rollback


class TestCreationVerification(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.k = np.array([[12., 0., 4.], [0., 12., 3.], [0., 0., 1.]])
        self.depth = np.full((7, 9), 2.)
        self.view = View("front", self.k, np.eye(4), self.depth)

    def make(self, name, z, group="assembly"):
        scene = trimesh.Scene()
        scene.graph.update(frame_from="world", frame_to=group,
                           matrix=trimesh.transformations.translation_matrix([0, 0, z+.5]))
        scene.add_geometry(trimesh.creation.box([4., 4., 1.]), node_name="panel",
                           parent_node_name=group)
        path = self.root / (name + ".glb")
        scene.export(path)
        return path

    def test_projection_with_sparse_evidence_and_pose(self):
        path = self.make("front", 2.)
        pose = np.eye(4)
        pose[2, 3] = .5
        depth = self.depth.copy()
        mask = np.zeros_like(depth, bool)
        mask[1, 1:5] = True
        depth[1, 1:5] = [1.5, 1.7, np.nan, 0.]
        result = inspect(path, [View("moved", self.k, pose, depth, mask)])
        self.assertEqual(result["coverage"], 1.)
        self.assertEqual(result["within"], .5)
        self.assertAlmostEqual(result["score"], 2/3)
        self.assertEqual(result["groups"]["assembly"]["bounds"][0][2], 2.)
        details = result["views"]["moved"]["groups"]["assembly"]
        self.assertEqual(details["pixels"], 2)
        self.assertEqual(details["too_near"], 1)
        self.assertEqual(details["worst"]["x"], 2)
        self.assertEqual(details["worst"]["y"], 1)
        self.assertAlmostEqual(details["worst"]["delta_m"], -.2)
        json.dumps(result, allow_nan=False)

    def test_no_overlap_is_failure(self):
        report = inspect(self.make("behind", -2.), [self.view])
        self.assertEqual(report["score"], 0.)
        self.assertEqual(report["coverage"], 0.)
        self.assertEqual(report["views"]["front"]["missing"], 63)
        json.dumps(report, allow_nan=False)

    def test_cells_share_the_view_render_and_ignore_masked_pixels(self):
        path = self.make("panel", 2.)
        depth = np.full((13, 17), 2.)
        mask = np.ones_like(depth, bool)
        mask[0, :4] = False
        depth[3:6, 4:8] = 2.15
        view = View("odd", self.k, np.eye(4), depth, mask)
        with (patch.object(verify, "load_geometry", wraps=verify.load_geometry) as load,
              patch.object(verify, "depth_buffer", wraps=verify.depth_buffer) as render):
            report = examine(path, iter([view]))
        load.assert_called_once()
        render.assert_called_once()
        cells = report["views"]["odd"].pop("cells")
        self.assertEqual(report, inspect(path, [view], tolerance=.15))
        self.assertEqual(cells["0,0"]["pixels"], 8)
        self.assertEqual(cells["3,3"]["pixels"], 20)
        self.assertAlmostEqual(cells["1,1"]["score"], 2/3)
        self.assertAlmostEqual(cells["1,1"]["signed_m"], -.15)
        self.assertEqual(cells["1,1"]["owner"], "assembly")
        miss = examine(self.make("miss", -2.), [view])["views"]["odd"]["cells"]["0,0"]
        self.assertEqual(miss, dict(score=0., pixels=8, coverage=0., owner=None, signed_m=None))

    def test_world_wrapper_preserves_independent_edit_ids(self):
        scene = trimesh.Scene()
        for name, z in [("front", 2.5), ("back", 4.5)]:
            scene.add_geometry(trimesh.creation.box([4., 4., 1.]), node_name=name,
                               transform=trimesh.transformations.translation_matrix([0, 0, z]))

        def wrap(tree):
            roots = tree["scenes"][0]["nodes"]
            tree["scenes"][0]["nodes"] = [len(tree["nodes"])]
            tree["nodes"].append(dict(name="world", children=roots))

        path = self.root / "wrapped.glb"
        path.write_bytes(trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=wrap))
        self.assertAlmostEqual(inspect(path, [self.view])["score"], 1.)
        report = inspect(path, [self.view], groups=["back"])
        self.assertEqual(set(report["groups"]), {"front", "back"})
        self.assertEqual(report["score"], 0.)
        self.assertEqual(report["views"]["front"]["groups"]["back"]["too_far"], 63)

        def duplicate(tree):
            wrap(tree)
            tree["nodes"][1]["name"] = tree["nodes"][0]["name"]

        path.write_bytes(trimesh.exchange.gltf.export_glb(scene, tree_postprocessor=duplicate))
        with self.assertRaisesRegex(ValueError, "unique"):
            inspect(path, [self.view])

    def test_better_average_can_hide_view_regression(self):
        other = View("detail", self.k, np.eye(4), np.full_like(self.depth, 2.25))
        third = View("side", self.k, np.eye(4), self.depth)
        observations = [self.view, other, third]
        a = inspect(self.make("a", 2.25), observations)
        b = inspect(self.make("b", 2.), observations)
        self.assertGreater(b["score"], a["score"])
        self.assertIn("detail score regressed", decide(a, b)["reasons"])
        self.assertTrue(decide(a, b, max_drop=1.)["accepted"])

    def test_gate_protected_and_journal_recovery(self):
        folder = self.root / "journal"

        def attempt(name, z, group="assembly"):
            path = self.make(name, z, group)
            return record(folder, path, inspect(path, [self.view]), protected=["assembly"])

        a = attempt("initial", 2.25)
        b = attempt("displaced", 2., "replacement")
        c = attempt("improved", 2.)
        d = attempt("same", 2.)
        self.assertTrue(a["accepted"])
        self.assertFalse(b["accepted"])
        self.assertEqual(c["previous"], a["candidate"])
        self.assertTrue(c["accepted"])
        self.assertFalse(d["accepted"])
        self.assertEqual(d["active"], c["candidate"])
        self.assertTrue((folder / b["candidate"] / "world.glb").is_file())
        self.assertEqual(rollback(folder)["active"], a["candidate"])
        with self.assertRaises(ValueError):
            rollback(folder)

    def test_invalid_inputs_and_incompatible_observations(self):
        path = self.make("front", 2.)
        with self.assertRaises(ValueError):
            inspect(path, [self.view], groups=["absent"])
        with self.assertRaises(ValueError):
            inspect(path, [self.view, self.view])
        with self.assertRaises(ValueError):
            inspect(path, [View("void", self.k, np.eye(4), self.depth * 0)])
        with self.assertRaises(ValueError):
            inspect(path, [View("invalid", self.k, np.diag([1, 1, -1, 1]), self.depth)])
        changed = View("front", self.k, np.eye(4), self.depth + 1)
        with self.assertRaises(ValueError):
            decide(inspect(path, [self.view]), inspect(path, [changed]))
