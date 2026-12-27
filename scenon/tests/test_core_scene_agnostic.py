"""The shared visibility pass works without a capture adapter or scene manifest."""
import unittest

import numpy as np

from scenon.core.visibility import depth_buffer


class VisibilityTests(unittest.TestCase):
    def test_nearest_surface_keeps_original_face_index(self):
        triangle = np.array([[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]])
        vertices = np.vstack((-triangle, triangle * 2, triangle))
        intrinsics = np.array([[2., 0., 4.], [0., 2., 4.], [0., 0., 1.]])
        for order in ((0, 1, 2), (2, 1, 0)):
            with self.subTest(order=order):
                faces = np.arange(9).reshape(3, 3)[list(order)]
                depth, owner = depth_buffer(vertices, faces, np.eye(3), np.zeros(3),
                                            intrinsics, (9, 9), .01)
                self.assertAlmostEqual(depth[4, 4], 1.)
                self.assertEqual(owner[4, 4], order.index(2))
                self.assertTrue(np.isinf(depth[0, 0]))
                self.assertEqual(owner[0, 0], -1)
