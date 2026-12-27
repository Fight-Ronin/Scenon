"""Local concept art is reusable, deterministic and independent of a provider."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from scenon.tests.test_world_job import design
from scenon.world import author, direction, localart


class LocalArtTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "art.png"

    def test_offline_replay_and_formats(self):
        image = Image.new("RGB", (192, 96), "#114477")
        image.paste("#ff9911", (90, 0, 102, 96))
        for suffix in [".png", ".jpg", ".webp"]:
            with self.subTest(suffix=suffix), patch.object(author, "request") as provider:
                path = self.path.with_suffix(suffix)
                image.save(path)
                profile = localart.analyze(path)
                replay = json.loads(json.dumps(profile, allow_nan=False))
                self.assertEqual(direction.checked(replay), localart.analyze(path))
                for light in ("key", "fill", "glow"):
                    self.assertGreaterEqual(max(bytes.fromhex(profile[light][1:])), 200)
                doc = design()
                result, _ = direction.direct(doc, replay, 1)
                self.assertEqual(doc["room"]["instances"], result["room"]["instances"])
                provider.assert_not_called()

    def test_tiny_and_transparent_colors(self):
        for color in ["#ffffff", "#000000", "#ff7316"]:
            Image.new("RGB", (1, 1), color).save(self.path)
            profile = localart.analyze(self.path)
            self.assertEqual(profile["palette"][0], color)
            self.assertGreaterEqual(len(set(profile["palette"])), 5)
            self.assertEqual(profile["detail"], 0)
            image = Image.new("RGBA", (1000, 1000), (0, 255, 0, 0))
            image.paste(color, (50, 50, 51, 51))
            image.save(self.path)
            self.assertEqual(profile, localart.analyze(self.path))

    def test_contours_and_accent(self):
        tiles = []
        for form in ("round", "square", "bevel"):
            image = Image.new("RGB", (192, 192), "#112244")
            draw = ImageDraw.Draw(image)
            if form == "bevel":
                draw.polygon([(96, 30), (162, 96), (96, 162), (30, 96)], fill="#ff8844")
            elif form == "square":
                draw.rectangle((32, 32, 160, 160), fill="#ff8844")
            else:
                draw.ellipse((32, 32, 160, 160), fill="#ff8844")
            image.save(self.path)
            profile = localart.analyze(self.path)
            self.assertEqual(profile["form"], form)
            self.assertEqual(profile["palette"][:2], ["#112244", "#ff8844"])
            self.assertGreater(profile["detail"], 0)
            self.assertNotIn(profile["tile"], tiles)
            tiles.append(profile["tile"])

    def test_exif_orientation(self):
        image = Image.new("RGB", (128, 128), "#eeeabb")
        image.paste("#223344", (52, 0, 76, 128))
        image.save(self.path)
        upright = localart.analyze(self.path)
        exif = Image.Exif()
        exif[274] = 6
        image.save(self.path, exif=exif)
        tagged = localart.analyze(self.path)
        image.transpose(Image.Transpose.ROTATE_270).save(self.path)
        self.assertEqual(tagged, localart.analyze(self.path))
        self.assertNotEqual(tagged["tile"], upright["tile"])

    def test_reject_invalid_and_oversized_before_decoding(self):
        self.path.write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            localart.analyze(self.path)
        Image.new("RGBA", (5, 5)).save(self.path)
        with self.assertRaisesRegex(ValueError, "visible"):
            localart.analyze(self.path)
        with patch.object(Image, "open") as reader:
            image = reader.return_value.__enter__.return_value
            image.width, image.height = 8000, 8001
            with self.assertRaisesRegex(ValueError, "64 MP"):
                localart.analyze(self.path)
            image.thumbnail.assert_not_called()
