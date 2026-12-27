"""Tests for palette, surface finish and game-engine light authoring."""
from copy import deepcopy
import json
import unittest

from scenon.world.look import apply
from scenon.style.color import hex_to_linear_rgb, linear_rgb_to_oklab


class WorldLookTests(unittest.TestCase):
    def setUp(self):
        self.profile = dict(palette=["#183246", "#0c1528", "#4294ae", "#f99c4f", "#caeaff"],
                            key="#ffbb88", fill="#95d3ff", glow="#ff9911",
                            roughness=.4, energy=.85, contrast=1.2, strength=1.)
        self.room = {
            "assets": {
                "One": {"parts": [{"op": "box", "size": [1, .1, 1], "at": [0, i, 0], "color": c}
                                  for i, c in enumerate(["#222222", "#666666", "#aaaaaa", "#eeeeee"])]},
                "Two": {"parts": [{"op": "rod", "radius": .1, "a": [0, 0, 0],
                                   "b": [1, 1, 1], "color": "#aaaaaa"}],
                        "surface": {"roughness": .1, "emission": "ffaa99",
                                    "shadow": False, "collision": False}},
            },
            "instances": [{"id": "A", "asset": "One", "at": [3, 1, 2]},
                          {"id": "B", "asset": "Two", "at": [1, 2, 0]}],
        }
        self.rig = {"lights": [
            ["LightA", [0, 2, 1], "ffffff", 4, 6, True, .3],
            ["LightB", [3, 1, 1], "#ffffff", 2, 4, False, .5],
        ]}

    def test_only_appearance_changes(self):
        saved = deepcopy((self.room, self.rig))
        room, rig, report = apply(self.room, self.rig, self.profile)
        self.assertEqual(saved, (self.room, self.rig))
        self.assertEqual((room, rig, report), apply(self.room, self.rig, self.profile))
        json.dumps([room, rig, report], allow_nan=False)
        expected, lights = saved
        for name, asset in expected["assets"].items():
            for part in asset["parts"]:
                part["color"] = report["color_map"][part["color"]]
            for prop, (old, updated) in report["surfaces"][name].items():
                self.assertEqual(asset.setdefault("surface", {}).get(prop, .85), old)
                asset["surface"][prop] = updated
        lights["lights"][0][2:4] = ["ffbb88", 3.4]
        lights["lights"][1][2:4] = ["#95d3ff", 1.462]
        self.assertEqual((room, rig), (expected, lights))
        glossy = room["assets"]["Two"]["surface"]
        self.assertGreater(glossy["roughness"], .3)
        self.assertLess(glossy["roughness"], room["assets"]["One"]["surface"]["roughness"])
        self.assertNotEqual(glossy["emission"], "ffaa99")
        self.assertEqual(report["lights"]["LightB"]["role"], "fill")

    def test_none_zero_and_fallback(self):
        result = apply(self.room, self.rig, dict(self.profile, strength=0))
        self.assertEqual(result[:2], (self.room, self.rig))
        self.assertIsNot(result[0]["assets"], self.room["assets"])
        self.assertEqual(apply(self.room, {"lights": []}, self.profile)[1], {"lights": []})
        self.rig["lights"][0][5] = False
        self.rig["lights"][1][3] = 1000
        _, rig, report = apply(self.room, self.rig, dict(self.profile, energy=1.6))
        self.assertEqual(report["lights"]["LightB"]["role"], "key")
        self.assertEqual(rig["lights"][1][3], 1000)

    def test_contrast_and_finish(self):
        def span(contrast):
            _, _, report = apply(self.room, self.rig, dict(self.profile, contrast=contrast))
            values = [linear_rgb_to_oklab(hex_to_linear_rgb(c))[0] for c in report["color_map"].values()]
            self.assertEqual(values, sorted(values))
            return values[-1] - values[0]
        self.assertGreater(span(1.4), span(.6))
        dark = dict(self.profile, palette=["#222222"] * 5)
        _, _, matte = apply(self.room, self.rig, dict(dark, roughness=1))
        _, _, glossy = apply(self.room, self.rig, dict(dark, roughness=0))
        self.assertEqual(len(set(matte["color_map"].values())), 4)
        self.assertGreater(matte["surfaces"]["Two"]["roughness"][1],
                           glossy["surfaces"]["Two"]["roughness"][1])

    def test_invalid_profiles(self):
        for field, value in (("palette", ["red"] * 6), ("palette", []), ("key", None),
                             ("energy", 8), ("strength", True), ("roughness", float("nan")),
                             ("contrast", .59)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                apply(self.room, self.rig, dict(self.profile, **{field: value}))
