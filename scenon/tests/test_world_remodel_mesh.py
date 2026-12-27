"""Structural and style checks on procedural replacement pieces."""
import unittest

import numpy as np

from scenon.world import remodel_mesh, voxel_opt
from scenon.world.blender import roundtrip


class RemodelSolid(unittest.TestCase):
    def test_replay_thin_offset_bounds(self):
        lo = np.array([-.14123, .87, -.12])
        hi = lo + [1.82, .00012, .48]
        for style in ("LowPoly", "Voxel"):
            for shape in remodel_mesh.SHAPES:
                with self.subTest(style=style, shape=shape):
                    mesh = remodel_mesh.build(shape, lo, hi, style)
                    data = roundtrip.pack([(shape, mesh, "#77AA11")])
                    [(label, copy, color)] = roundtrip.unpack(data)
                    self.assertEqual((label, color), (shape, "#77AA11"))
                    self.assertTrue(copy.is_volume)
                    self.assertEqual(copy.euler_number, 2)
                    np.testing.assert_array_equal(copy.bounds, [lo, hi])
                    np.testing.assert_array_equal(copy.faces, mesh.faces)
                    if shape != "box":
                        self.assertLess(copy.volume, .98 * np.prod(hi - lo))
                    if style == "Voxel":
                        self.assertIsNotNone(voxel_opt._rectangles(copy))
                    else:
                        self.assertLessEqual(len(copy.faces), 128)

    def test_orientation(self):
        for style in ("LowPoly", "Voxel"):
            for axis, letter in enumerate("xyz"):
                m = remodel_mesh.build("cylinder_" + letter, [-1]*3, [1]*3, style)
                # The axial second moment of a solid cylinder exceeds both radial ones.
                self.assertEqual(m.moment_inertia.diagonal().argmin(), axis)
            for shape, sign in (("arch", -1), ("taper", 1)):
                m = remodel_mesh.build(shape, [-1]*3, [1]*3, style)
                self.assertGreater(sign * m.center_mass[1], 0)

    def test_bad_inputs(self):
        for shape, hi, style in [
            ("code", [1]*3, "LowPoly"), ("box", [1]*3, "other"),
            ("arch", [1, 0, 1], "Voxel"), ("rounded", [1, 2], "LowPoly"),
            ("taper", [1, np.nan, 1], "LowPoly"),
        ]:
            with self.assertRaises(ValueError):
                remodel_mesh.build(shape, [0]*3, hi, style)
        with self.assertRaises(ValueError):
            remodel_mesh.build("rounded", [0, 12, 0], [1, 12.00000001, 1], "Voxel")
