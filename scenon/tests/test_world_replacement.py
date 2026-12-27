"""Image generation is opt-in. Saved replacements replay without a model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from scenon.tests.test_world_designer import fake_generate
from scenon.tests.test_world_job import design
from scenon.world import replacement
from scenon.world.studio import designer
from scenon.world.job import read, write


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.s = designer.Studio(self.root, self.root / "out", Path("godot"))
        doc = design()
        doc["room"]["instances"].append(dict(id="Other", asset="Cube", at=[3,0,0]))
        self.s.room("Test", doc, preview=self.root / "base")
        self.state = dict(room=0, art=-1, style="LowPoly", geometry=0, material=0, lighting=0, locked=[])
        self.part = dict(parts=[dict(op="box", size=[.9,.9,.9], at=[0,.45,0], color="#223344")],
                         roughness=.4)
        self.parts = self.root / "part.json"
        write(self.parts, self.part)
        self.photo = self.root / "chair.png"
        Image.new("RGB", (28,32)).save(self.photo)
        self.build = self.enterContext(patch.object(designer, "generate", side_effect=fake_generate))
        self.model = self.enterContext(patch.object(replacement.author, "request"))

    def replace(self, path, uid="One", **changes):
        return self.s.handle(dict(action="replace", uid=uid, path=str(path), state=dict(self.state, **changes)))

    def test_replay_and_repeat_preserve_shared_original(self):
        state = self.replace(self.parts)["state"]
        self.assertNotIn("replacements", self.state)
        state = self.replace(self.parts, **state)["state"]
        out = Path(self.s.handle(dict(action="export", state=state))["exported"])
        self.assertEqual(read(out/"Furniture/One.json"), self.part)
        room = read(out/"design.json")["room"]
        one, other = room["instances"]
        self.assertNotEqual(one["asset"], other["asset"])
        original = design()["room"]["assets"]["Cube"]
        self.assertEqual(room["assets"][other["asset"]], original)
        self.assertEqual(room["assets"][one["asset"]]["fit_to"], original)
        self.s.checkpoint(dict(room=0, states=[state]))
        restored = self.s.load(self.s.draft)["state"]
        self.assertEqual(self.s.recipe(restored), self.s.recipe(state))
        self.assertEqual(self.s.recipe(self.s.load(out/"studio.json")["state"]), self.s.recipe(state))
        self.model.assert_not_called()

    def test_only_explicit_photo_generation_calls_model(self):
        ref = self.s.handle(dict(action="reference", path=str(self.photo)))
        self.assertTrue(Path(ref["image"]).exists())
        for uid, locks in [("Other", []), ("One", ["One"]), ("Unknown", [])]:
            with self.assertRaises(ValueError):
                self.replace(self.photo, uid, locked=locks)
        self.model.assert_not_called()
        self.model.side_effect = ["not JSON", json.dumps(self.part)]
        result = self.replace(self.photo)
        self.assertEqual(self.model.call_count, 2)
        prompt, images, *_ = self.model.call_args.args
        self.assertNotIn("Other", prompt)
        self.assertEqual(len(images), 1)
        self.assertEqual(self.s.recipe(result["state"])["replacements"], {"One":self.part})

    def test_reject_or_failed_verification_keeps_previous(self):
        previous = self.replace(self.parts)["state"]
        self.model.return_value = "{}"
        with self.assertRaisesRegex(ValueError, "No clear furniture"):
            self.replace(self.photo, **previous)
        self.assertEqual(self.model.call_count, 1)
        self.build.side_effect = RuntimeError("route failed")
        with self.assertRaisesRegex(RuntimeError, "route failed"):
            self.replace(self.parts, **previous)
        self.assertEqual(self.s.furniture, [self.part])
        self.assertTrue(Path(self.s.handle(dict(action="preview",state=previous))["preview"]).exists())

    def test_bad_geometry_and_bad_project_fail_before_publish(self):
        for change in [dict(op="trace"), dict(size=[1,1,.02]), dict(repeat=dict(count=999999))]:
            write(self.parts, dict(self.part, parts=[dict(self.part["parts"][0], **change)]))
            with self.assertRaises(ValueError):
                self.replace(self.parts)
        write(self.parts, dict(self.s.recipe(self.state), replacements=None))
        with self.assertRaises(ValueError):
            self.s.load(self.parts)
        self.assertEqual(len(self.s.rooms), 1)
        self.build.assert_not_called()
        self.assertFalse(self.s.furniture)
