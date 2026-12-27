"""The game mesh may lose contact faces but must retain every visible colored cell."""
from collections import Counter
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np
import trimesh as tm

from scenon.world.interchange import _closed_blocks
from scenon.world.voxel_opt import optimize


def blocks(grid):
    materials = [("A", None, "#005544"), ("B", None, "#00ffaa")]
    with patch("scenon.world.voxel._grid", return_value=(grid, np.zeros(3))):
        return _closed_blocks(materials, 1.0)


def cells(grid):
    """Independent integer orbit over all outward directed exposed unit faces."""
    colors = ["", "#005544", "#00ffaa"]
    faces = Counter()
    for p in np.argwhere(grid):
        for axis, sign in product(range(3), (-1, 1)):
            neighbor = p.copy()
            neighbor[axis] += sign
            if 0 <= neighbor[axis] < grid.shape[axis] and grid[tuple(neighbor)]:
                continue
            corner = p.copy()
            corner[axis] += int(sign > 0)
            faces[tuple(corner), axis, sign, colors[grid[tuple(p)]]] += 1
    return faces


def rasterize(parts):
    """Attribute half a rectangle's coverage to each triangle on its own side."""
    faces = Counter()
    for _, mesh, color in parts:
        for tri, normal in zip(mesh.triangles, mesh.face_normals):
            lo, hi = tri.min(axis=0).astype(int), tri.max(axis=0).astype(int)
            axis = np.argmax(np.abs(normal))
            for corner in product(*(range(a, max(a+1, b)) for a, b in zip(lo, hi))):
                faces[corner, axis, int(normal[axis]), color] += .5
    return faces


class VoxelOptimization(unittest.TestCase):
    def test_internal_seams_holes_orientation_colors_and_input_immutability(self):
        grid = np.ones((11, 7, 4), int)
        grid[5:] = 2
        grid[3:7, 2:5] = 0
        grid[0, 0, 0] = 0
        parts = blocks(grid)
        rng = np.random.default_rng(87)
        for _, mesh, _ in parts:
            mesh.faces = rng.permutation(mesh.faces)
        before = [m.triangles.copy() for _, m, _ in parts]
        after = optimize(parts)
        self.assertEqual(rasterize(after), cells(grid))
        self.assertLess(sum(len(m.faces) for _, m, _ in after), sum(map(len, before)) // 10)
        for tri, (_, mesh, _) in zip(before, parts):
            np.testing.assert_array_equal(mesh.triangles, tri)

    def test_buried_part_and_anisotropic_grid(self):
        grid = np.ones((6, 4, 8), int)
        grid[1:-1, 1:-1, 1:-1] = 2
        parts = blocks(grid)
        for _, mesh, _ in parts:
            mesh.vertices *= [.026, .031, .020]
        reduced = optimize(parts)
        self.assertEqual(len(reduced), 1)
        self.assertEqual(len(reduced[0][1].faces), 12)
        np.testing.assert_array_equal(reduced[0][1].bounds, parts[0][1].bounds)

    def test_keep_non_grid_geometry_open_faces_and_real_gaps(self):
        parts = blocks(np.ones((5, 3, 4), int))
        sphere = tm.creation.icosphere(subdivisions=1)
        sheet = tm.creation.box()
        sheet.update_faces([0, 2])
        addon = tm.creation.box().apply_translation([-.5001, .5, .5])
        parts.extend([("addon", addon, "#123456"), ("sheet", sheet, "#eeeedd"),
                      ("sphere", sphere, "#334455")])
        reduced = optimize(parts)
        self.assertEqual(len(reduced[0][1].faces), 12)
        for original, result in zip(parts[1:], reduced[1:]):
            self.assertIs(original[1], result[1])

    def test_three_way_ambiguous_contact_is_not_cancelled(self):
        left = tm.creation.box()
        right = left.copy().apply_translation([1, 0, 0])
        parts = [("A", left, "#ffaa00"), ("B", right, "#ee3300"), ("C", right.copy(), "#000000")]
        result = optimize(parts)
        self.assertEqual(sum(len(m.faces) for _, m, _ in result), 36)
