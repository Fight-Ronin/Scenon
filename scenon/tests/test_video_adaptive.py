"""Opt-in motion-aware keyframes for both supported source types."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from scenon.adapters import video_ingest as ingest
from scenon.tests.test_video_ingest import write_video


class AdaptiveKeyframeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        texture = np.random.default_rng(11).integers(20, 230, (144, 320, 3), dtype=np.uint8)
        # A pause, then a constant-speed pan across the same textured surface.
        self.images = [texture[:, x:x + 192] for x in [0] * 24 + list(range(4, 100, 4))]

    def test_photos_reallocate_budget_to_pan(self):
        source = self.tmp / "photos"
        source.mkdir()
        for i, image in enumerate(self.images):
            self.assertTrue(cv2.imwrite(str(source / f"shot_{i:03}.png"), image))
        original = ingest.extract_keyframes(source, self.tmp / "uniform", 8)
        self.assertEqual([f.timestamp for f in original[:4]], [i / 30 for i in range(0, 24, 6)])
        chosen = ingest.extract_keyframes(source, self.tmp / "adaptive", 8, 96, adaptive=True)
        indices = [round(f.timestamp * 30) for f in chosen]
        self.assertEqual(len(chosen), 8)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertLess(indices[0], 12)
        self.assertGreater(indices[-1], 42)
        self.assertGreater(sum(i >= 24 for i in indices), 4)
        self.assertEqual([f.source_stem for f in chosen], [f"shot_{i:03}" for i in indices])
        self.assertTrue(all(f.size == (96, 72) for f in chosen))

    def test_video_source_indices_and_pixels(self):
        path = self.tmp / "pan.avi"
        write_video(path, self.images, "MJPG", fps=20)
        out = self.tmp / "selected"
        chosen = ingest.extract_keyframes(path, out, 8, adaptive=True)
        self.assertEqual(len(chosen), 8)
        indices = [int(f.source_stem.removeprefix("frame_")) for f in chosen]
        self.assertGreater(sum(i >= 24 for i in indices), 4)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual([f.timestamp for f in chosen], [i / 20 for i in indices])
        with ingest._video(path) as reader:
            decoded = [image for _, image in ingest._video_frames(reader)]
        for frame, i in zip(chosen, indices, strict=True):
            ok, jpg = cv2.imencode(".jpg", decoded[i])
            self.assertTrue(ok)
            self.assertEqual((out / frame.name).read_bytes(), jpg.tobytes())

    def test_blur_static_and_short_sequences(self):
        sharp = self.images[0]
        blurry = cv2.GaussianBlur(sharp, (17, 17), 4)
        pairs = [(None, blurry), (None, sharp)] * 8
        self.assertEqual(ingest._adaptive_indices(pairs, 8), list(range(1, 16, 2)))
        self.assertEqual(ingest._adaptive_indices(pairs, 48), list(range(16)))
        flat = [(None, np.zeros_like(sharp))] * 48
        indices = ingest._adaptive_indices(flat, 8)
        self.assertEqual(len(indices), 8)
        self.assertTrue(all(5 <= gap <= 7 for gap in np.diff(indices)))
