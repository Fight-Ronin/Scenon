"""Asset-local safety, independent of the language model and Blender."""
import unittest

import numpy as np
import trimesh as tm

from scenon.world.blender import edit_verify as ev
from scenon.world.world import _bounds


def box(y, height=1, width=1, color="#765432"):
    mesh = tm.creation.box(extents=[width, height, 1])
    mesh.apply_translation([0, y, 0])
    return ("Part", mesh, color)


class Verification(unittest.TestCase):
    def test_contact_preserved_and_unselected_parts_untouched(self):
        source = [box(0, width=2), box(1), box(2, width=2)]
        original = [m.vertices.copy() for _, m, _ in source]
        request = [{"ids":[1], "scale":[1.15,.8,1], "color":"#115599"}]
        report = ev.verify(source, request)
        self.assertTrue(report["repairs"])
        self.assertEqual(report["mesh_ids"], [1])
        self.assertEqual(report["paint_ids"], [1])
        result = ev.apply(source,report["ops"])
        np.testing.assert_array_equal(_bounds(result),_bounds(source))
        np.testing.assert_allclose(result[1][1].extents,[1.15,1,1])
        self.assertEqual(result[1][2],"#115599")
        for i in (0,2):
            np.testing.assert_array_equal(result[i][1].vertices,original[i])
            self.assertEqual(result[i][2],source[i][2])
        for i, (_, m, _) in enumerate(source):
            np.testing.assert_array_equal(m.vertices,original[i])
        self.assertEqual(request[0]["scale"],[1.15,.8,1])

    def test_contact_budget_and_pin(self):
        source = [box(0), box(1.15), box(3)]
        report = ev.verify(source,[{"ids":[1],"scale":[1,1.34,1]}])
        result = ev.apply(source,report["ops"])
        self.assertGreater(result[1][1].extents[1], 1)
        self.assertGreater(result[1][1].bounds[0,1], .5)
        self.assertTrue(report["repairs"])
        # The outer face must stay on the ground even if a centered scale was proposed.
        report = ev.verify(source,[{"ids":[0],"scale":[1,.8,1]}])
        self.assertEqual(report["ops"][0]["anchor"][1],0)
        self.assertEqual(ev.apply(source,report["ops"])[0][1].bounds[0,1],-.5)

    def test_explicit_paint_only_or_abstain(self):
        source = [box(0)]
        op = {"ids":[0],"scale":[1.25,1,1]}
        with self.assertRaises(ValueError):
            ev.verify(source,[op])
        report = ev.verify(source,[dict(op,color="#145622")])
        self.assertNotIn("scale",report["ops"][0])
        self.assertIn("Paint only",report["repairs"][-1])

    def test_reject_malformed_or_degenerate_data(self):
        source = [box(0)]
        paint = {"ids":[0],"color":"#775532"}
        for changes in ([paint,paint], [dict(paint,ids=[False])], [dict(paint,ids=[1])],
                        [dict(paint,color="#9900")], [dict(paint,scale=[1,0,1])],
                        [dict(paint,anchor=[1,1,float("nan")])], [dict(paint,translate=[1,0,0])]):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ev.verify(source,changes)
        mesh = source[0][1]
        mesh.faces[0] = 1
        with self.assertRaises(ValueError):
            ev.verify(source,[paint])
