"""Blender revisions must be local, reversible, and replayable without Blender."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh as tm

from scenon.tests.test_world_designer import fake_generate
from scenon.tests.test_world_direction import profile
from scenon.tests.test_world_job import design
from scenon.world import interchange, replacement, world
from scenon.world.blender import roundtrip
from scenon.world.studio import designer
from scenon.world.job import read, write


def piece(color):
    mesh = tm.creation.box(extents=[.75,.5,1.25])
    mesh.apply_translation([1.5,0,-1])
    return [("Back", mesh, color), ("Pad", tm.creation.icosphere(subdivisions=1), "#882233")]


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.studio = designer.Studio(self.path, self.path/"exports", Path("godot"))
        doc = design()
        doc["room"]["instances"][0].update(at=[2,0,-3], yaw=35)
        doc["room"]["instances"].append(dict(id="Sibling", asset="Cube",at=[4,0,0]))
        doc["items"].append("Sibling")
        self.studio.room("Room", doc, self.path/"base")
        self.studio.art("Art", profile())
        self.doc = deepcopy(doc)
        self.state = dict(room=0, art=0, style="LowPoly", geometry=0, material=0, lighting=0, locked=[])
        self.build = self.enterContext(patch.object(designer,"generate",side_effect=fake_generate))
        self.enterContext(patch.object(designer,"blender_path",return_value=Path("blender")))
        self.reader = self.enterContext(patch("scenon.world.blender.blend_reader.read_asset",
            side_effect=lambda path,*_: (path.stem, piece("#4488aa"))))
        for name in ("LowPoly","Voxel"):
            (self.path/(name+".blend")).touch()

    def load(self, *names, state=None):
        return self.studio.handle(dict(action="import_blend", uid="One", state=state or self.state,
                                       paths=[str(self.path/(n+".blend")) for n in names]))

    def test_single_revised_style_pose_collision_and_shared_instances(self):
        result = self.load("Voxel")
        effective = read(Path(result["preview"]).parent/"design.json")
        original = self.doc["room"]["assets"]["Cube"]
        self.assertEqual(replacement.slot(effective,"Sibling"), original)
        self.assertEqual(effective["room"]["instances"][0]["at"], [2,0,-3])
        self.assertEqual(effective["room"]["instances"][0]["yaw"], 35)
        self.assertEqual(self.studio.rooms[0][0], self.doc)
        item = replacement.slot(effective,"One")
        for voxel in (False,True):
            src = world.solid(original,None,voxel)
            pieces, collision = world._parts_and_collision(item, None, voxel)
            mesh = world.paint(pieces)
            np.testing.assert_array_equal(mesh.bounds, src.bounds)
            np.testing.assert_array_equal(collision.triangles, src.triangles)
            if not voxel:
                np.testing.assert_array_equal(mesh.triangles, src.triangles)
            else:
                self.assertNotEqual(len(mesh.faces),len(src.faces))
        combined = self.load("LowPoly",state=result["state"])
        out = Path(self.studio.handle(dict(action="export",state=combined["state"]))["exported"])
        doc = read(out/"design.json")
        self.assertEqual(set(replacement.slot(doc,"One")["blender"]),set(world.STYLES))
        self.reader.side_effect = AssertionError("Recipe replay opened Blender")
        restored = self.studio.load(out/"studio.json")
        self.assertEqual(self.studio.recipe(restored["state"]), read(out/"studio.json"))
        meta = interchange.export_asset(doc,"One",self.path/"again")
        for info in meta["styles"].values():
            self.assertEqual([p["name"] for p in info["parts"]],["Back","Pad"])

    def test_previous_replacement_survives_draft(self):
        source = dict(parts=piece_recipe(),roughness=.3)
        write(self.path/"saved.json",source)
        first = self.studio.handle(dict(action="replace",state=self.state,uid="One",path=self.path/"saved.json"))
        next_state = self.load("LowPoly","Voxel",state=first["state"])["state"]
        self.studio.checkpoint(dict(states=[next_state],room=0))
        self.studio.furniture.clear()
        restored = self.studio.load(self.studio.draft)["state"]
        info = self.studio.blend_info()[str(restored["replacements"]["One"])]
        self.assertEqual(self.studio.furniture[info["previous"]],source)

    def test_invalid_pair_lock_and_build_failure_are_atomic(self):
        with self.assertRaises(ValueError):
            self.load("Voxel", state=dict(self.state,locked=["One"]))
        self.reader.assert_not_called()
        with self.assertRaises(ValueError):
            self.load("LowPoly","LowPoly")
        self.build.assert_not_called()
        self.build.side_effect = RuntimeError("failed route")
        with self.assertRaises(RuntimeError):
            self.load("LowPoly","Voxel")
        self.assertFalse(self.studio.cache)
        self.assertFalse(self.studio.furniture)
        self.assertEqual(self.studio.rooms[0][0], self.doc)

    def test_reject_corrupt_and_oversize_meshes(self):
        rows = roundtrip.pack(piece("#884433"))
        for key, value in [("faces","???"),("vertices",rows[0]["vertices"]+"AAAA"),("color","#zzzzzz")]:
            with self.assertRaises(ValueError):
                roundtrip.unpack([dict(rows[0],**{key:value})])
        with patch.object(roundtrip, "MAX_FACES", 3), self.assertRaises(ValueError):
            roundtrip.unpack(rows)


def piece_recipe():
    return [dict(op="box",size=[.9,.9,.9],at=[0,.45,0],color="#3388ff")]
