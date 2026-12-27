"""Exercise Blender authoring without game engine dependencies."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scenon.tests.test_world_job import design
from scenon.world import job, workspace, world
from scenon.world.studio.designer import blender_path


@unittest.skipUnless(blender_path(), "Requires Blender")
class BlendWriter(unittest.TestCase):
    def test_emissive_instances_keep_independent_base_paint_and_pose(self):
        doc = design()
        cube = doc["room"]["assets"]["Cube"]
        cube["surface"] = {"emission": "#33aa00"}
        cube["parts"][0].update(at=[.25, .7, 0], color="#ff0000")
        doc["room"]["instances"].append(dict(id="Lamp", asset="Cube", yaw=52, at=[4, 0, 2]))
        doc["items"].append("Lamp")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "effective"
            source.mkdir()
            for name, data in doc.items():
                job.write(source / f"{name}.json", data)
            world.compile_world(source / "room.json", [], source, root)
            workspace.export_rooms(root, blender_path())
            for style in world.STYLES:
                folder = root / style
                manifest = world.read(folder / "manifest.json")
                # Emission stays with the instance, the artist edits opaque base colors.
                scene = world.read(folder / "baseline/scene.json")
                self.assertEqual({o["id"] for o in scene["objects"]}, {"One", "Lamp"})
                for row in scene["objects"]:
                    node = manifest[row["id"]]
                    self.assertEqual(node["emission"], "#33aa00")
                    np.testing.assert_allclose(row["transform"], node["transform"], atol=1e-6)
                    with np.load(folder / "baseline" / row["file"]) as data:
                        self.assertEqual(data["colors"].tolist(), ["#ff0000"])
