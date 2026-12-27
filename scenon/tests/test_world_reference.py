"""Reference grading changes appearance only, before both world branches."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from scenon.style.color import hex_to_linear_rgb, linear_rgb_to_oklab
from scenon.world.reference import apply_reference


def _lab(hex_color):
    return linear_rgb_to_oklab(hex_to_linear_rgb(hex_color))


class WorldReferenceTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.image = Path(folder.name) / "art.png"
        self.room = {
            "assets": {
                "Bench": {
                    "pitch": .04,
                    "parts": [{"op": "box", "size": [1, .1, .5], "color": "#888888",
                               "cut": [{"op": "box", "size": [.1, .3, .1]}]}],
                    "surface": {"emission": "FFDB99", "collision": True, "roughness": .4},
                },
                "Tile": {"pattern": {"seed": 3, "palette": [
                    "#222222", "#444444", "#888888", "#DDDDDD", "#e12334", "#2366df",
                ]}},
            },
            "instances": [{"asset": "Bench", "id": "Seat", "at": [2, 1, 0], "yaw": 90},
                          {"asset": "Tile", "id": "Accent"}],
        }
        self.rig = {
            "lights": [["Key", [0, 2, 1], "ffdb99", 4, 8, True, .25],
                       ["Fill", [2, 2, 2], "#888888", 2, 2, False, 0]],
            "camera": [0, 2, 4, 0, 1, 0, 55],
        }

    def test_only_paint_emission_and_light_color_and_energy_change(self):
        Image.new("RGB", (12, 7), "#3377ee").save(self.image)
        before = deepcopy((self.room, self.rig))
        result = apply_reference(self.room, self.rig, self.image)
        self.assertEqual(result, apply_reference(self.room, self.rig, self.image))
        room, rig, report = result
        self.assertEqual(before, (self.room, self.rig))
        json.dumps(result, allow_nan=False)
        self.assertEqual(report["palette"], ["#3377ee"])
        self.assertFalse(report["monochrome"])
        mapping = report["color_map"]
        expected, lights = before
        bench = expected["assets"]["Bench"]
        bench["parts"][0]["color"] = mapping["#888888"]
        bench["surface"]["emission"] = mapping["#ffdb99"][1:]
        tile = expected["assets"]["Tile"]["pattern"]
        tile["palette"] = [mapping[c.lower()] for c in tile["palette"]]
        lights["lights"][0][2] = mapping["#ffdb99"][1:]
        lights["lights"][1][2] = mapping["#888888"]
        for light in lights["lights"]:
            light[3] *= report["light_energy_scale"]
        self.assertEqual((room, rig), (expected, lights))
        self.assertNotEqual(rig["lights"][0][2], "ffdb99")
        self.assertLess(_lab(mapping["#888888"])[2], -.04)
        self.assertGreater(_lab(mapping["#e12334"])[1], .04)
        self.assertGreater(_lab(mapping["#dddddd"])[0] - _lab(mapping["#222222"])[0], .55)

    def test_strength_interpolates_without_touching_source(self):
        Image.new("RGB", (1, 1), "#ee7810").save(self.image)
        room, rig, off = apply_reference(self.room, self.rig, self.image, 0)
        self.assertEqual((room, rig), (self.room, self.rig))
        self.assertIsNot(room["instances"], self.room["instances"])
        self.assertIsNot(rig["lights"], self.rig["lights"])
        self.assertEqual(off["light_energy_scale"], 1.)
        tint = []
        for strength in (0., .5, 1.):
            _, _, report = apply_reference(self.room, self.rig, self.image, strength)
            tint.append(_lab(report["color_map"]["#888888"])[2])
        self.assertTrue(np.all(np.diff(tint) > .02))

    def test_monochrome_preserves_neutral_ramp_and_distinct_accents(self):
        for value in (0, 127, 255):
            with self.subTest(value=value):
                Image.new("L", (15, 3), value).save(self.image)
                room, rig, report = apply_reference(self.room, self.rig, self.image)
                self.assertTrue(report["monochrome"])
                self.assertTrue(.81 < rig["lights"][0][3] / 4 < 1.13)
                colors = room["assets"]["Tile"]["pattern"]["palette"]
                ramp = np.array([_lab(c) for c in colors[:4]])
                self.assertTrue(np.all(np.diff(ramp[:, 0]) > .09))
                self.assertLess(abs(ramp[:, 1:]).max(), .003)
                self.assertGreater(np.linalg.norm(_lab(colors[4]) - _lab(colors[5])), .1)

    def test_palette_excludes_invisible_pixels_and_keeps_small_accents(self):
        image = Image.new("RGBA", (200, 40), (0, 255, 0, 0))
        image.paste("#443366", (0, 0, 90, 40))
        image.paste("#ff8833", (90, 0, 100, 40))
        image.save(self.image)
        _, _, profile = apply_reference(self.room, self.rig, self.image)
        self.assertEqual(profile["palette"], ["#443366", "#ff8833"])
        np.testing.assert_allclose(profile["weights"], [.9, .1], atol=.01)

    def test_bad_reference_or_strength(self):
        self.image.write_bytes(b"no image data")
        with self.assertRaisesRegex(ValueError, "reference image"):
            apply_reference(self.room, self.rig, self.image)
        Image.new("RGBA", (10, 1), (255, 0, 0, 0)).save(self.image)
        with self.assertRaisesRegex(ValueError, "visible"):
            apply_reference(self.room, self.rig, self.image)
        for strength in (-.01, 1.1, float("nan"), float("inf"), None, "1", True):
            with self.subTest(strength=strength), self.assertRaisesRegex(ValueError, "strength"):
                apply_reference(self.room, self.rig, self.image, strength)

    def test_tiny_bright_accent_is_visible_in_light_sources(self):
        image = Image.new("RGB", (100, 100), "#151224")
        image.paste("#ee7be3", (0, 0, 4, 100))
        image.save(self.image)
        room, rig, report = apply_reference(self.room, self.rig, self.image)
        tint = report["light_map"]["#ffdb99"]
        # Gamut fitting can reduce saturation. Check the direction of the tint.
        actual, accent = _lab(tint)[1:], _lab("#ee7be3")[1:]
        self.assertGreater(actual @ accent, .98 * np.linalg.norm(actual) * np.linalg.norm(accent))
        self.assertGreater(np.linalg.norm(actual), .07)
        self.assertEqual(room["assets"]["Bench"]["surface"]["emission"], tint[1:])
        self.assertEqual(rig["lights"][0][2], tint[1:])
