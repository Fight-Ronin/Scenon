"""Check editable solids in both branches without invoking an author or game engine."""
from copy import deepcopy
import json
import unittest

import numpy as np
from scipy.ndimage import label

from scenon.world.form import adapt
from scenon.world.ops import expand
from scenon.world.validation import intersects
from scenon.world.voxel import _grid
from scenon.world.world import solid


def sample():
    parts = [
        dict(op="box", at=[0, .65, 0], size=[1, .12, .80], color="#EEDDCC"),
        dict(op="box", at=[0, .31, 0], size=[.16, .62, .16], color="#885533"),
    ]
    return {
        "assets": {
            "P": dict(pitch=.03, parts=parts),
            "Q": dict(parts=[dict(op="box", color="#013245", size=[2, .1, 4])]),
        },
        "instances": [
            dict(id="u", asset="P", at=[1, 0, 2], yaw=42),
            dict(id="v", asset="P", at=[1, 0, 5]),
            dict(id="w", asset="Q", at=[0, -.05, 0]),
        ],
    }


class WorldFormTests(unittest.TestCase):
    def test_distinct_geometry_both_branches_and_frozen_placements(self):
        room = sample()
        results = [set(), set()]
        for form in ("round", "bevel", "square"):
            revised, report = adapt(room, ["u", "v"], {"form": form, "detail": .75})
            self.assertEqual(revised["instances"], room["instances"])
            self.assertEqual(revised["assets"]["Q"], room["assets"]["Q"])
            self.assertEqual(report["changed_instances"], ["u", "v"])
            self.assertEqual(report["changed_assets"], ["P"])
            self.assertEqual(room, sample())
            json.dumps((revised, report), allow_nan=False)
            asset = revised["assets"]["P"]
            for branch, voxel in enumerate((False, True)):
                mesh = solid(asset, None, voxel)
                bounds = solid(room["assets"]["P"], None, voxel).bounds
                np.testing.assert_allclose(mesh.bounds, bounds, atol=1e-7)
                results[branch].add(mesh.triangles.tobytes())
            parts = expand(asset["parts"])
            self.assertGreater(len(parts), 2)
            for _, skirt, _ in parts[2:]:
                self.assertTrue(intersects(parts[0][1], skirt))
            cells, _ = _grid(parts, asset["pitch"])
            self.assertEqual(label(cells != 0)[1], 1)
        self.assertEqual([len(group) for group in results], [3, 3])

    def test_same_shape_family_responds_to_stroke_orientation(self):
        profile = dict(form="round", detail=.9)
        horizontal, vertical = [
            adapt(sample(), ["u", "v"], dict(profile, tile=[[0, 0, x, y, 5, 1]]))[0]
            for x, y in ((100, 0), (0, 100))
        ]
        self.assertNotEqual(horizontal["assets"]["P"], vertical["assets"]["P"])

    def test_shared_fixed_and_movable_asset_is_preserved(self):
        room = sample()
        result, report = adapt(room, ["u"], {"form": "bevel"})
        self.assertEqual(report["skipped_assets"], ["P"])
        self.assertEqual(room, result)

    def test_zero_strength_is_independent_and_invalid_profile_rejected(self):
        room = sample()
        original = deepcopy(room)
        result, report = adapt(room, ["u", "v"], dict(form="round", strength=0))
        self.assertEqual(result, room)
        self.assertFalse(report["changed_parts"])
        result["assets"]["P"]["parts"].clear()
        self.assertEqual(room, original)
        for extra in [dict(strength=2), dict(detail=float("nan")), dict(form="not_a_shape")]:
            with self.assertRaises(ValueError):
                adapt(room, ["u", "v"], {"form": "round", **extra})
