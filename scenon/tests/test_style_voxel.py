"""World-metric sparse blocks, per-primitive ownership and corner lighting."""
import unittest

import numpy as np

from scenon.style.voxel import _corner_ao, _triangulate, voxelize, voxelize_group


def _sheet(width=4, color=(0.2, 0.6, 0.1)):
    points = np.array([[0, 0, 0], [width, 0, 0], [width, 2, 0], [0, 2, 0]], float)
    return points, np.array([[0, 1, 2], [2, 3, 0]]), np.tile(color, (2, 1))


def _specks(coords):
    # Each tiny triangle occupies exactly one of the requested lattice cells.
    v = np.array([[.2, .2, .2], [.7, .2, .2], [.2, .7, .2]])
    pts = (np.asarray(coords)[:, None, :] + v).reshape(-1, 3)
    return pts, np.arange(len(pts)).reshape(-1, 3), np.ones((len(coords), 3))


class VoxelMeshTests(unittest.TestCase):
    def test_plane_has_six_greedy_quads_and_outward_winding(self):
        p, f, n, rgba = voxelize(*_sheet(), origin=[0, 0, 0], pitch=.25, bake_ao=True)
        self.assertEqual((p.shape, f.shape), ((24, 3), (12, 3)))
        np.testing.assert_allclose(p.min(axis=0), 0)
        np.testing.assert_allclose(p.max(axis=0), [4, 2, .25])
        np.testing.assert_allclose(rgba, np.tile([.2, .6, .1, 1], (24, 1)))
        a, b, c = p[f].transpose(1, 0, 2)
        outward = np.cross(b-a, c-a)
        outward /= np.linalg.norm(outward, axis=1)[:, None]
        for corner in f.T:
            np.testing.assert_allclose(outward, n[corner])

    def test_shared_grid_removes_internal_faces_without_merging_bindings(self):
        a = _sheet(width=1)
        b = (a[0] + [1, 0, 0], a[1], a[2])
        left, right = voxelize_group([a, b], origin=[0, 0, 0], pitch=1., bake_ao=True)
        for pos, f, _, _ in (left, right):
            self.assertEqual(len(f), 10)
            self.assertFalse(np.any(np.all(pos[f, 0] == 1, axis=1)))
        self.assertEqual(left[0][:, 0].max(), right[0][:, 0].min())

    def test_hidden_binding_is_reported_instead_of_fake_faces(self):
        # All six neighbors of the inner cell are occupied.
        ring = _specks(np.concatenate((np.eye(3), -np.eye(3))))
        center = _specks([[0, 0, 0]])
        outer, hidden = voxelize_group([ring, center], origin=[0, 0, 0], pitch=1, bake_ao=True)
        self.assertIsNotNone(outer)
        self.assertIsNone(hidden)

    def test_palette_boundaries_and_sparse_large_offsets(self):
        pts, faces, rgb = _specks([[0, 0, 0], [1, 0, 0], [90000, 50000, -3000]])
        rgb[1] = [0, 0, 1]
        p, f, _, colors = voxelize(pts, faces, rgb, origin=[0, 0, 0], pitch=1, bake_ao=False)
        self.assertEqual(len(f), 2 * (5 + 5 + 6))
        self.assertEqual(np.count_nonzero(colors[:, 0] == 0), 20)
        self.assertEqual(p[:, 0].max(), 90001)
        self.assertTrue(np.all(colors[:, 3] == 1))

    def test_ambient_levels_and_diagonal(self):
        # Probe the (-u,-v) corner at four independent exterior cells.
        at = np.array([100, 200, 300, 400])
        occupied = np.array([199, 289, 299, 390, 399])
        levels = _corner_ao(occupied, at, 1, 10)
        np.testing.assert_array_equal(levels[:, 0], [3, 2, 1, 0])
        tris = _triangulate(np.array([[3, 0, 2, 0], [0, 3, 1, 3]]))
        self.assertEqual(set(tris[0]) & set(tris[1]), {1, 3})
        self.assertEqual(set(tris[2]) & set(tris[3]), {4, 6})

    def test_lit_corners_are_deterministic_and_optional(self):
        patch = _specks([[0, 0, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
        opts = dict(origin=[0, 0, 0], pitch=1)
        a = voxelize(*patch, **opts, bake_ao=True)
        b = voxelize(*patch, **opts, bake_ao=True)
        for x, y in zip(a, b, strict=True):
            self.assertEqual(x.tobytes(), y.tobytes())
        np.testing.assert_allclose(np.unique(a[-1][:, 3]), [0, 1/3, 2/3, 1])
        self.assertTrue(np.all(voxelize(*patch, **opts, bake_ao=False)[-1][:, 3] == 1))

    def test_rejects_invalid_pitch_and_coordinates(self):
        for pitch in [0, -1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                voxelize(*_sheet(), origin=[0, 0, 0], pitch=pitch, bake_ao=True)
        with self.assertRaises(ValueError):
            voxelize(*_sheet(), origin=[np.inf, 0, 0], pitch=.5, bake_ao=True)
