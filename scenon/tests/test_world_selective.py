import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scenon.world import selective as sv


class Selection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        Image.new("RGB", (64, 48), "red").save(self.root / "ref.jpg")
        pair = {s: "ref.jpg" for s in sv.world.STYLES}
        self.items = [dict(id="x", reference="ref.jpg", versions={"initial":pair, "later":pair})]
        self.keys = {"x":{"A":"later", "B":"initial"}}
        self.vote = dict(row=1, LowPoly="AB", Voxel="BA", pair="A", reason="Good", action="stop")

    def choose(self, **changes):
        return sv.resolve(self.items, self.keys, [dict(self.vote, **changes)])[0]

    def test_pair(self):
        self.assertEqual(self.choose()["selected"], "initial")
        self.assertEqual(self.choose(LowPoly="A")["selected"], "later")
        self.assertEqual(self.choose(LowPoly="A", Voxel="B")["selected"], "later")
        self.assertEqual(self.choose(LowPoly="A", action="abstain")["selected"], "initial")
        self.assertEqual(self.choose(action="repair")["action"], "repair")

    def test_reject(self):
        for change in (dict(row=True), dict(LowPoly="AA"), dict(Voxel="C"), dict(reason=""),
                       dict(extra="ignored"), dict(action="replace"), dict(pair="B", LowPoly="A")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.choose(**change)
        with self.assertRaises(ValueError):
            sv.resolve(self.items, self.keys, [])

    def test_batch(self):
        path, dest = self.root / "input.json", self.root / "out"
        items = [dict(self.items[0], id=str(k)) for k in range(3)]
        path.write_text(json.dumps(items))

        def respond(prompt, images, model, usage):
            self.assertEqual(len(images), 1)
            self.assertNotIn("later", prompt)
            usage.append(dict(input_tokens=11, output_tokens=12))
            return json.dumps([dict(self.vote, row=i+1) for i in range(3)])

        with patch.object(sv.author, "request", side_effect=respond) as send:
            with self.assertRaises(ValueError):
                sv.review(path, dest)
            send.assert_not_called()
            results = sv.review(path, dest, send_game_views=True)
            send.assert_called_once()
            self.assertEqual([r["selected"] for r in results], ["initial"] * 3)
            self.assertEqual(sv.world.read(dest / "result.json"), results)
            with self.assertRaises(FileExistsError):
                sv.review(path, dest, send_game_views=True)
            send.assert_called_once()

    def test_bad_input(self):
        for bad in ([], self.items * 2, self.items * 4, [dict(self.items[0], versions={"bad":{}})],
                    [dict(self.items[0], reference=str(self.root.parent))]):
            with self.subTest(items=bad), self.assertRaises(ValueError):
                sv.sheet(bad, self.root, self.root / "output.jpg")
        Image.new("RGB", (30, 32)).save(self.root / "other.png")
        self.items[0]["versions"]["initial"]["Voxel"] = "other.png"
        with self.assertRaises(ValueError):
            sv.sheet(self.items, self.root, self.root / "out.jpg")
