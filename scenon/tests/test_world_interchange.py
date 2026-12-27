"""Independent furniture exchange. Tests need no Blender install or model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh as tm

from scenon.tests.test_world_job import design
from scenon.world import interchange, world


class AssetExport(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.doc = design()
        self.doc["room"]["instances"][0].update(at=[3, 1, 2], yaw=52)

    def test_fitted_parts_origins_and_materials(self):
        base = self.doc["room"]["assets"]["Cube"]
        base["parts"][0]["at"] = [1, 2, 3]
        replacement = dict(pitch=.08, surface={"roughness": .34}, fit_to=base, parts=[
            dict(op="box", name="Leg", size=[.3, 1, .6], at=[-.3, .5, 0], color="#ff0000",
                 repeat=dict(count=2, step=[.6, 0, 0])),
            dict(op="box", name="Leg", size=[1, .2, .9], at=[0, 1.1, 0], color="#ababab"),
        ])
        self.doc["room"]["assets"]["Cube"] = replacement
        manifest = interchange.export_asset(self.doc, "One", self.root)
        self.assertEqual(manifest, world.read(self.root / "asset.json"))
        self.assertEqual(manifest["instance"], self.doc["room"]["instances"][0])
        for style, info in manifest["styles"].items():
            source = world.solid(replacement, None, style != "LowPoly")
            scene = tm.load_scene(self.root / (style + ".glb"), process=False)
            self.assertEqual(len(scene.geometry), 3)
            np.testing.assert_allclose(scene.extents, source.extents, atol=1e-6)
            np.testing.assert_allclose(scene.bounds + info["pivot"], source.bounds, atol=1e-6)
            self.assertAlmostEqual(scene.bounds[0, 1], 0)
            self.assertAlmostEqual(scene.bounds[:, 0].mean(), 0)
            self.assertAlmostEqual(scene.bounds[:, 2].mean(), 0)
            for part in info["parts"]:
                name = part["name"]
                self.assertEqual(scene.graph.transforms.parents[name], "One")
                mesh = scene.geometry[scene.graph[name][1]]
                np.testing.assert_allclose(mesh.bounds.mean(axis=0), 0, atol=1e-6)
                self.assertEqual(len(mesh.faces), part["triangles"])
                self.assertLess(len(mesh.vertices), mesh.faces.size)
                self.assertAlmostEqual(mesh.visual.material.roughnessFactor, .34)
                self.assertEqual(mesh.visual.material.name, "Paint " + part["color"])
                if style == "VoxelSolid":
                    self.assertTrue(mesh.is_volume)
            if style != "VoxelSolid":
                self.assertEqual(sum(row["triangles"] for row in info["parts"]), len(source.faces))

    def test_diagonal_voxel_contacts_keep_independent_edges(self):
        from unittest.mock import patch
        # A diagonal contact surrounded above and below by filled cells.
        labels = np.ones((2, 2, 3), dtype=np.int32)
        labels[0, 1, 1] = labels[1, 0, 1] = 0
        with patch("scenon.world.voxel._grid", return_value=(labels, np.zeros(3))):
            mesh = interchange._closed_blocks([("test", None, "#ffeebb")], 1.)[0][1]
        self.assertTrue(mesh.is_volume)
        self.assertAlmostEqual(mesh.volume, labels.sum())

    def test_nonmovable_and_existing_destination(self):
        with self.assertRaisesRegex(ValueError, "movable"):
            interchange.export_asset(self.doc, "Wall", self.root)
        interchange.export_asset(self.doc, "One", self.root)
        self.assertFalse(list(self.root.glob("*.blend")))
        with self.assertRaises(FileExistsError):
            interchange.export_asset(self.doc, "One", self.root)
