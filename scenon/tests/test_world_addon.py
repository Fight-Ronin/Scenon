"""Blender panel worker requests. Uses the native baseline format without bpy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh as tm
from PIL import Image

from scenon.tests.test_world_job import design
from scenon.world import job, world
from scenon.world.blender import addon, roundtrip


class PanelJobs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "project"
        self.doc = design()
        floor = self.project / "effective"
        floor.mkdir(parents=True)
        self.pieces = [
            ("Seat", tm.creation.box([1, .3, .5]).apply_translation([0, .85, 0]), "#6699cc"),
            ("Foot", tm.creation.box([.1, .7, .1]).apply_translation([0, .35, 0]), "#114455"),
        ]
        for style in world.STYLES:
            base = self.project / style / "baseline"
            base.mkdir(parents=True)
            row = dict(id="One", asset="Cube", file="0.npz", movable=True, pivot=[0, 0, 0])
            job.write(base / "scene.json", dict(scene_id="one", style=style, objects=[row]))
            arrays = {}
            for i, (_, mesh, _) in enumerate(self.pieces):
                arrays[f"v{i}"] = mesh.vertices
                arrays[f"f{i}"] = mesh.faces
            np.savez(base / "0.npz", names=["Seat", "Foot"], colors=["#6699cc","#114455"], **arrays)
        self.doc["room"]["assets"]["Cube"]["blender"] = {
            style: roundtrip.pack(self.pieces) for style in world.STYLES}
        job.write(floor / "room.json", self.doc["room"])

    def request(self, **kwargs):
        req = dict(action="regenerate", project=str(self.project), uid="One",
                   style="LowPoly", scene_id="one")
        return addon.run({**req, **kwargs}, self.root)

    def test_balance_preserves_extents_and_contacts_in_both_styles(self):
        for style in world.STYLES:
            result = self.request(style=style, shape=1, tint="#bf2424", strength=.9)
            self.assertEqual(result["style"], style)
            self.assertEqual(result["meta"]["pivot"], [0.,0.,0.])
            self.assertNotEqual(result["meta"]["parts"][0]["color"], "#6699cc")
            scene = tm.load_scene(result["path"], process=False)
            np.testing.assert_allclose(scene.bounds, [[-.5,0,-.25], [.5,1,.25]], atol=1e-6)
            bounds = sorted(m.bounds[:, 1].tolist() for m in scene.dump())
            self.assertAlmostEqual(bounds[0][1], bounds[1][0], places=6)
            self.assertGreater(bounds[1][0], .7)
        self.assertEqual(world.read(self.project / "effective/room.json"), self.doc["room"])

    def test_failure_and_local_art_have_no_model_calls(self):
        with self.assertRaisesRegex(ValueError, "revision"):
            self.request(scene_id="old")
        with self.assertRaisesRegex(ValueError, "furniture"):
            self.request(uid="Wall")
        with self.assertRaisesRegex(ValueError, "shape"):
            self.request(shape=1.01)
        image = self.root / "art.png"
        Image.new("RGB",(12,12),"#990011").save(image)
        with patch("scenon.world.author.request", side_effect=AssertionError):
            result = self.request(direction=str(image))
        self.assertNotEqual(result["meta"]["parts"][0]["color"], "#6699cc")

    def test_inspect_tags(self):
        self.doc["room"]["assets"]["Cube"]["blender"]["LowPoly"][0]["color"] = "#ffaa11"
        report = dict(One={"styles":["LowPoly"]}, Gone={"deleted":True})
        self.assertEqual(addon._changes(self.project, self.doc, report),
                         {"One":["Paint"], "Gone":["Deleted"]})
        report["One"].update(pose=np.eye(4).tolist())
        self.doc["room"]["assets"]["Cube"]["blender"]["LowPoly"].pop()
        self.assertEqual(addon._changes(self.project,self.doc,report)["One"],["Move","Mesh","Paint"])

    def test_atomic_result(self):
        spec = self.root / "job.json"
        job.write(spec, dict(action="unknown"))
        self.assertEqual(addon.main(spec), 1)
        self.assertFalse(world.read(self.root / "result.json")["ok"])
        job.write(spec, dict(action="regenerate", project=str(self.project), uid="One", style="Voxel"))
        self.assertEqual(addon.main(spec), 0)
        self.assertTrue(world.read(self.root / "result.json")["ok"])
        self.assertFalse((self.root / "result.tmp").exists())
