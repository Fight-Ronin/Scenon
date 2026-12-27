"""Counterexamples for RGB proof diagnostics. No render files required."""
import json
import unittest

import cv2
import numpy as np

from scenon.creation.art_review import evaluate


class TestArtReview(unittest.TestCase):
    def setUp(self):
        self.palette = ["#24384F", "f6ddae", "e75f41", "4ca595"]
        self.rgb = np.array([list(bytes.fromhex(p.strip("#"))) for p in self.palette],
                            dtype=np.uint8)
        image = np.full((160, 256, 3), self.rgb[1], np.uint8)
        image[110:] = self.rgb[3]
        image[35:134, 64:192] = self.rgb[0]
        image[40:105, 69:187] = self.rgb[2]
        image[58:90, 84:118] = self.rgb[1]
        image[58:90, 138:172] = self.rgb[1]
        self.image = image

    def test_degradations(self):
        rng = np.random.default_rng(4)
        views = dict(original=self.image, flat=np.full_like(self.image, self.rgb[1]),
                     blur=cv2.GaussianBlur(self.image, (31, 31), 5),
                     noise=rng.integers(0, 256, self.image.shape, dtype=np.uint8),
                     confetti=self.rgb[rng.integers(0, 4, self.image.shape[:2])],
                     wash=cv2.convertScaleAbs(self.image, alpha=2, beta=70))
        report = evaluate(views, palette=self.palette)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["views"].keys(), views.keys())
        clean = report["views"]["original"]["score"]
        self.assertGreater(clean, .7)
        self.assertLess(report["score"], clean)
        self.assertEqual(report["views"][report["weakest_view"]]["score"], 0)
        for name, result in report["views"].items():
            if name != "original":
                with self.subTest(name=name):
                    self.assertLess(result["score"], clean * .6)
                    self.assertGreaterEqual(result["score"], 0)
                    self.assertTrue(result["advice"])

    def test_palette_and_repeatability(self):
        images = {"hero": self.image[:, ::-1]}
        report = evaluate(images, palette=self.palette)
        self.assertEqual(report, evaluate(images, palette=self.palette))
        self.assertEqual(report["views"]["hero"]["palette_match"], 1)
        self.assertGreater(report["score"], evaluate(images, palette=["e612ef"])["score"])

    def test_invalid_input(self):
        for image in [self.image[..., 0], self.image[:0], self.image.astype(float), None]:
            with self.assertRaises(ValueError):
                evaluate({"x": image}, palette=self.palette)
        for palette in [[], ["zzzzzz"], ["abcdef00"], "ff0000", [123456]]:
            with self.assertRaises(ValueError):
                evaluate({"x": self.image}, palette=palette)
        with self.assertRaises(ValueError):
            evaluate({}, palette=self.palette)
