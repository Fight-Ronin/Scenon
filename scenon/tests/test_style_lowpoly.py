"""Tests for metric reduction, face paint, thin objects and immutable inputs."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from scenon.style.lowpoly import _project_colors, lowpoly, within_deviation
from scenon.style.color import linear_rgb_to_oklab, oklab_to_linear_rgb


def _sheet(n):
    x, y = np.meshgrid(np.arange(n), np.arange(n))
    vertices = np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3) / (n - 1)
    base = (x + y * n)[:-1, :-1].reshape(-1, 1, 1)
    faces = (base + [[0, 1, n], [n, 1, n + 1]]).reshape(-1, 3)
    return vertices, faces


class LowPolyTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("fast_simplification"), "Install scenon[world] for mesh reduction")
    def test_triangle_soup_welds_and_preserves_the_border(self):
        source, faces = _sheet(12)
        soup = source[faces].reshape(-1, 3)
        indices = np.arange(len(soup)).reshape(-1, 3)
        colors = source[faces].mean(axis=1)
        before = [x.copy() for x in (soup, indices, colors)]
        result = lowpoly(soup, indices, colors, target=100, max_deviation_m=0.005)
        for x, y in zip(before, (soup, indices, colors)):
            np.testing.assert_array_equal(x, y)
        for x, y in zip(result, lowpoly(soup, indices, colors, target=100, max_deviation_m=0.005)):
            np.testing.assert_array_equal(x, y)
        positions, output, normals, rgba = result
        self.assertLessEqual(len(output), 100)
        self.assertEqual(len(positions), 3 * len(output))
        self.assertTrue(within_deviation(source, faces, positions, output, 0.005))
        border = source[((source[:, :2] == 0) | (source[:, :2] == 1)).any(axis=1)]
        for v in border:
            self.assertLess(np.linalg.norm(positions - v, axis=1).min(), 1e-6)
        np.testing.assert_allclose(normals[:, 2], 1.0)
        self.assertTrue(np.all((rgba >= 0) & (rgba <= 1)))
        np.testing.assert_array_equal(rgba[output[:, 0]], rgba[output[:, 1]])
        np.testing.assert_array_equal(rgba[output[:, 0]], rgba[output[:, 2]])

    def test_paint_uses_oklab_and_rejects_opposite_sheet(self):
        v, f = _sheet(2)
        tri = v[f]
        sample = tri.mean(axis=0, keepdims=True)
        src = np.concatenate((tri, sample[:, ::-1]))
        colors = np.eye(3, dtype=np.float32)
        rgb = _project_colors(src, colors, sample, np.array([[0.0, 0.0, 1.0]]))
        expected = oklab_to_linear_rgb(linear_rgb_to_oklab(colors[:2]).mean(axis=0))
        np.testing.assert_allclose(rgb[0], expected, atol=1e-5)

    def test_deviation_measures_faces_in_both_directions(self):
        v, f = _sheet(2)
        dense, dense_faces = _sheet(16)
        self.assertTrue(within_deviation(v, f, dense, dense_faces, 0.001))
        # A hole in the interior can leave the complete set of vertices intact.
        hole = np.delete(dense_faces, 220, axis=0)
        np.testing.assert_array_equal(np.unique(hole), np.unique(dense_faces))
        self.assertFalse(within_deviation(dense, dense_faces, dense, hole, 0.01))
        self.assertFalse(within_deviation(dense, hole, dense, dense_faces, 0.01))
        self.assertFalse(within_deviation(v, f, v + [0, 0, 0.08], f, 0.075))

    @unittest.skipUnless(find_spec("fast_simplification"), "Install scenon[world] for mesh reduction")
    def test_out_of_bounds_solver_result_falls_back(self):
        v, f = _sheet(2)
        with patch("fast_simplification.simplify", return_value=((v + 10) * 1000, f[:1])):
            pos, idx, _, _ = lowpoly(v, f, np.ones(f.shape), target=1, max_deviation_m=0.01)
        np.testing.assert_array_equal(pos[idx], v[f])

    def test_degenerate_faces_discarded_without_shifting_paint(self):
        v, f = _sheet(2)
        faces = np.vstack(([1, 1, 2], f))
        _, _, n, rgba = lowpoly(v, faces, np.eye(3), target=3, max_deviation_m=0.01)
        np.testing.assert_array_equal(rgba[::3, :3], np.eye(3)[1:])
        self.assertTrue(np.isfinite(n).all())
        with self.assertRaisesRegex(ValueError, "nondegenerate"):
            lowpoly(v, faces[:1], np.ones((1, 3)), target=1, max_deviation_m=0.01)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            lowpoly(v, [[1, 2, -1]], np.ones((1, 3)), target=1, max_deviation_m=0.01)
