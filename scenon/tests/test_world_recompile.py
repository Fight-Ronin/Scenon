"""Multi-style edit semantics and atomic publication."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import trimesh as tm

from scenon.tests.test_world_job import design
from scenon.world import job, workspace, world
from scenon.world.blender import roundtrip


class RoomRecompile(unittest.TestCase):
    def test_layout_is_shared_but_geometry_and_colors_are_local(self):
        doc = design()
        doc["room"]["instances"].append(dict(id="B",asset="Cube",at=[4,0,0]))
        doc["items"].append("B")
        pose = np.eye(4)
        pose[0,3] = 2
        parts = roundtrip.pack([("Red",tm.creation.box(), "#aa2233")])
        changes = {"One":{"pose": pose.tolist()}}
        workspace._merge(changes, {"One":{"LowPoly":parts}, "C":{"copy":"B","pose":np.eye(4).tolist()}})
        workspace._apply(doc,changes)
        original, shared, clone = doc["room"]["instances"]
        self.assertEqual(original["at"],[2,0,0])
        self.assertEqual(shared["asset"], clone["asset"])
        self.assertNotEqual(shared["asset"], original["asset"])
        asset = doc["room"]["assets"][original["asset"]]
        self.assertEqual(world.parts(asset,None,False)[0][-1],"#aa2233")
        self.assertNotIn("Voxel",asset["blender"])
        self.assertNotIn("blender",doc["room"]["assets"]["Cube"])
        workspace._apply(doc,{"B":{"delete": True}})
        self.assertEqual(doc["items"],["One","C"])

    def test_never_silently_choose_between_conflicting_styles(self):
        first = np.eye(4)
        other = first.copy()
        other[0,3] = 2
        for colliding in ({"pose":other.tolist()}, {"delete":True}):
            with self.assertRaisesRegex(ValueError,"conflicting"):
                workspace._merge({"One":{"pose": first.tolist()}},{"One":colliding})
        with self.assertRaisesRegex(ValueError, "project"):
            with TemporaryDirectory() as tmp:
                base = Path(tmp)/"baseline"
                base.mkdir()
                job.write(base/"scene.json", {"scene_id":"a"})
                workspace._diff(base.parent, None, {"scene_id":"b"}, set(), {})

    def test_blender_only_and_atomic_failure(self):
        with TemporaryDirectory() as tmp, patch.object(job,"build_engine",side_effect=AssertionError):
            root = Path(tmp)
            src = root/"design.json"
            job.write(src,design())
            with patch.object(workspace,"export_rooms",side_effect=RuntimeError("writer failed")):
                with self.assertRaisesRegex(RuntimeError,"writer failed"):
                    job.generate(src, root/"out", None, blender=Path("fake"))
            self.assertFalse((root/"out").exists())
            with patch.object(workspace,"export_rooms",return_value={}) as writer:
                job.generate(src,root/"out",None,blender=Path("fake"))
                writer.assert_called_once()
            self.assertFalse((root/"out/Godot").exists())
            self.assertTrue((root/"out/Voxel/Room.glb").is_file())
