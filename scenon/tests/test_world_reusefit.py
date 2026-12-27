"""Offline library reuse shares one authored design across differently sized targets."""
from copy import deepcopy
import unittest

import numpy as np

from scenon.tests.test_world_job import design
from scenon.world import replacement, world


class ReuseFitTests(unittest.TestCase):
    def test_resample_at_target_pitch_without_mutating_library_geometry(self):
        doc = design()
        original = replacement.slot(doc, "One")
        for width in (.002, 1., 1000.):
            with self.subTest(width=width):
                candidate = dict(roughness=.4, parts=[
                    dict(op="box", size=[width, .9, .8], at=[0, .45, 0], color="#2266bb"),
                    dict(op="box", size=[width*.1, .1, .8], at=[0, .95, 0], color="#337744",
                         repeat=dict(count=2, step=[width*.3, 0, 0])),
                ])
                saved = deepcopy(candidate)
                if width != 1.:
                    with self.assertRaisesRegex(ValueError, "does not fit"):
                        replacement.adapt(candidate, original, strict=True)
                assigned = replacement.adapt(candidate, original)
                updated = replacement.apply(doc, {"One": assigned}, [])
                asset = replacement.slot(updated, "One")
                for voxel in (False, True):
                    expected = world.solid(original, None, voxel)
                    pieces, collision = world._parts_and_collision(asset, None, voxel)
                    visible = world.solid(asset, None, voxel)
                    np.testing.assert_array_equal(collision.triangles, expected.triangles)
                    np.testing.assert_array_equal(visible.bounds, expected.bounds)
                    self.assertEqual({color for _, _, color in pieces}, {"#2266bb", "#337744"})
                    np.testing.assert_array_equal(world.paint(pieces).triangles, visible.triangles)
                self.assertEqual(candidate, saved)
                self.assertEqual(asset["parts"], saved["parts"])
                self.assertEqual(doc, design())

    def test_reuse_still_rejects_invalid_primitives(self):
        original = replacement.slot(design(), "One")
        for part in (dict(op="trace"), dict(op="box", cut=[]),
                     dict(op="rod", segments=500), dict(op="box", size=[1, 0, 1], color="#eeeeee")):
            with self.assertRaises(ValueError):
                replacement.adapt(dict(parts=[part], roughness=.5), original)
