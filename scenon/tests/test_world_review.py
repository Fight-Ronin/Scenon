"""Room comparison assembly uses the same route for both native files."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from scenon.core.json_io import read, write
from scenon.world.studio import review


class RoomReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        source = self.root / "effective"
        source.mkdir()
        write(source / "guide.json", [[t, x, 1, 0, 0, 1, -1, 65] for t, x in ((0, 0), (10, 2), (20, 0))])
        write(source / "items.json", ["Seat", "Desk"])
        self.blender = Path("Blender")
        self.output = self.root / "review.jpg"

    def render(self, blender, script, folder):
        self.assertEqual((blender, script), (self.blender, "studio/views.py"))
        self.assertEqual(folder.parent, self.root)
        shots = read(folder / "shots.json")
        self.assertEqual(shots["poses"], [[x, 1, 0, 0, 1, -1, 65] for x in (0, 2)])
        for index, name in enumerate(("LowPoly-0", "LowPoly-1", "Voxel-0", "Voxel-1")):
            Image.new("RGB", shots["size"], (50*index, 0, 0)).save(folder / (name+".png"))

    def test_matching_views_with_optional_evidence(self):
        for attached in (False, True):
            with self.subTest(attached=attached):
                if attached:
                    Image.new("RGB", (800, 600), "blue").save(self.root / "evidence.jpg")
                with patch.object(review.workspace, "_run", self.render):
                    review.make(self.root, self.blender)
                with Image.open(self.output) as im:
                    if attached:
                        self.assertGreater(im.getpixel((400, 400))[2], 240)
                    for i in range(4):
                        x = im.width-500-(1-i//2)*976
                        self.assertAlmostEqual(im.getpixel((x, 300+i%2*616))[0], i*50, delta=3)
                self.assertFalse(list(self.root.glob("review-*")))

    def test_invalid_route_stops_before_blender(self):
        write(self.root / "effective/guide.json", [])
        with patch.object(review.workspace, "_run") as run, self.assertRaises(ValueError):
            review.make(self.root, self.blender)
        run.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_incomplete_pair_does_not_publish(self):
        self.output.write_bytes(b"previous")
        with patch.object(review.workspace, "_run"), self.assertRaises(FileNotFoundError):
            review.make(self.root, self.blender)
        self.assertEqual(self.output.read_bytes(), b"previous")
        self.assertFalse(list(self.root.glob("review-*")))
