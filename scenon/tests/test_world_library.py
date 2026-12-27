"""Library and Blender handoff contracts. No external executables needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scenon.tests.test_world_designer import fake_generate
from scenon.tests.test_world_job import design
from scenon.tests.test_world_direction import profile
from scenon.world.studio import designer
from scenon.world.job import read, write


class LibraryTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"exports"
        self.state = dict(room=0, art=0, style="LowPoly", geometry=0, material=0, lighting=0, locked=[])
        self.generated = dict(parts=[dict(op="box", at=[0,.5,0], size=[.9,1,1], color="#cc4422")],
                              roughness=.55)
        self.model = self.enterContext(patch("scenon.world.author.request", side_effect=AssertionError))
        self.build = self.enterContext(patch.object(designer, "generate", side_effect=fake_generate))
        self.s = self.launch()

    def launch(self):
        s = designer.Studio(self.root, self.out, Path("godot"))
        s.room("Source", design(), self.root/"base")
        d = design()
        d["room"]["assets"]["Cube"]["parts"][0]["size"] = [3,1,2]
        d["room"]["assets"]["Unrelated"] = design()["room"]["assets"]["Cube"]
        for i, uid in enumerate(["Two","Locked","Fixed","Other"], 1):
            d["room"]["instances"].append(dict(id=uid, asset="Unrelated" if uid=="Other" else "Cube",
                                               at=[5*i,0,0]))
        d["items"] += ["Two","Locked","Other"]
        s.room("Target", d, self.root/"target")
        s.art("Art", profile())
        return s

    def favorite(self):
        write(self.root/"parts.json", self.generated)
        first = self.s.handle(dict(action="replace",uid="One",path=str(self.root/"parts.json"),state=self.state))
        req = dict(action="collect",uid="One",state=first["state"])
        self.assertEqual(self.s.handle(req), self.s.handle(req))
        self.assertEqual(len(list(self.s.favorites.glob("*.json"))), 1)

    def test_cross_scene_batch_skips_fixed_locked_and_other_prototypes(self):
        self.favorite()
        self.s = self.launch()
        state = dict(self.state, room=1, locked=["Locked"])
        result = self.s.handle(dict(action="reuse",uid="One",index=0,state=state,batch=True))
        self.assertEqual(result["applied"], ["One","Two"])
        self.assertEqual(result["usage"], [])
        updated = result["state"]
        self.assertEqual(updated["replacements"], {"One":0, "Two":0})
        self.assertNotIn("replacements", state)
        room = read(Path(result["preview"]).parent/"design.json")["room"]
        names = {i["id"]:i["asset"] for i in room["instances"]}
        self.assertEqual(names["One"], names["Two"])
        self.assertEqual(names["Locked"], names["Fixed"])
        self.assertNotEqual(names["One"], names["Fixed"])
        self.assertEqual(names["Other"], "Unrelated")
        self.assertEqual(room["assets"][names["One"]]["fit_to"]["parts"][0]["size"], [3,1,2])
        self.s.checkpoint(dict(room=1, states=[updated]))
        relaunch = self.launch()
        relaunch.shelf.clear()
        restored = relaunch.load(self.s.draft)["state"]
        self.assertEqual(relaunch.recipe(restored), self.s.recipe(updated))
        self.model.assert_not_called()

    def test_reuse_invalid_requests_and_atomic_failure(self):
        self.favorite()
        req = dict(action="reuse",uid="Two",index=0,state=dict(self.state,room=1,locked=["Locked"]),batch=True)
        for change in [dict(index=-1),dict(index=True),dict(uid="Fixed"),dict(uid="Locked"),dict(batch=1)]:
            with self.assertRaises(ValueError):
                self.s.handle(dict(req,**change))
        self.build.side_effect = RuntimeError("verification failed")
        with self.assertRaises(RuntimeError):
            self.s.handle(req)
        self.assertEqual(self.s.furniture, [self.generated])
        self.model.assert_not_called()

    @patch.object(designer, "blender_path", return_value=None)
    def test_glb_only_export_uses_selected_replacement(self, _):
        self.favorite()
        req = dict(action="extract",uid="One",state=dict(self.state,replacements={"One":0}))
        result = self.s.handle(req)
        self.assertFalse(result["native"])
        folder = Path(result["exported"])
        meta = read(folder/"asset.json")
        for style in ("LowPoly","Voxel","VoxelSolid"):
            self.assertTrue((folder/(style+".glb")).exists())
            self.assertEqual(meta["styles"][style]["parts"][0]["color"], "#cc4422")
        with patch("scenon.world.interchange.export_asset",side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                self.s.handle(req)
        self.assertEqual(list(folder.parent.iterdir()), [folder])
        self.model.assert_not_called()
