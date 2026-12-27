"""Only the game mesh may lose geometry. Blender export must keep the editable pieces."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh as tm

from scenon.tests.test_world_job import design
from scenon.world import interchange, runtime_mesh, world
from scenon.world.blender import roundtrip
from scenon.world.job import read, write
from scenon.style.lowpoly import within_deviation


def piece(radius=.04):
    m = tm.creation.icosphere(subdivisions=2, radius=radius)
    return ("Cushion", m, "#823453")


class RuntimeMeshTests(unittest.TestCase):
    def test_simplifies_without_changing_input_or_bounds(self):
        p = piece()
        source = p[1]
        frozen = source.triangles.copy()
        (name, mesh, color), = runtime_mesh.optimize([p], False)
        self.assertEqual((name, color), (p[0], p[2]))
        self.assertLess(len(mesh.faces), len(frozen))
        self.assertTrue(mesh.is_volume)
        np.testing.assert_array_equal(source.triangles, frozen)
        np.testing.assert_array_equal(mesh.bounds, source.bounds)
        self.assertTrue(within_deviation(source.vertices, source.faces, mesh.vertices, mesh.faces, .0035))

    def test_hidden_faces_must_be_fully_contained(self):
        shell = tm.creation.box()
        hidden = tm.creation.box(extents=[.3,.3,.3])
        outside = hidden.copy().apply_translation([.6,0,0])
        parts = [("Body",shell,"#000000"),("Hidden",hidden,"#123456"),("Arm",outside,"#ffffff")]
        result = runtime_mesh.optimize(parts, False)
        self.assertEqual([r[0] for r in result], ["Body","Arm"])
        self.assertEqual(len(result[1][1].faces),10)
        self.assertEqual(len(outside.faces),12)
        shell.update_faces(np.arange(len(shell.faces)-1))
        self.assertIs(runtime_mesh.optimize(parts[:2],False)[0][1],shell)

    def test_failed_reduction_and_nonmanifold_parts_keep_source(self):
        parts = [piece()]
        with patch.object(runtime_mesh,"within_deviation",return_value=False):
            self.assertIs(runtime_mesh.optimize(parts,False),parts)
        m = parts[0][1]
        m.update_faces(np.arange(len(m.faces)-1))
        self.assertIs(runtime_mesh.optimize(parts,False),parts)
        with patch("scenon.world.voxel_opt.optimize",return_value=[piece(.01)]):
            self.assertIs(runtime_mesh.optimize(parts,True),parts)

    def test_compiler_only_changes_imported_style_and_preserves_edit_source(self):
        doc = design()
        base = doc["room"]["assets"]["Cube"]
        # A metre-wide, coarse sphere cannot meet the 3.5 mm error budget.
        base["parts"][0].update(size=[.08]*3, at=[0,.04,0])
        original = piece()
        doc["room"]["assets"]["Cube"] = dict(base, fit_to=base,
                                               blender={"LowPoly":roundtrip.pack([original])})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write(root/"room.json",doc["room"])
            for mode in (False, True):
                world.compile_world(root/"room.json",[],root,root/str(mode),optimize=mode)
            for style in world.STYLES:
                before,after = [root/str(mode)/style for mode in (False,True)]
                self.assertEqual((before/"Room.collision.glb").read_bytes(),(after/"Room.collision.glb").read_bytes())
                if style=="Voxel":
                    self.assertEqual((before/"Room.glb").read_bytes(), (after/"Room.glb").read_bytes())
                    self.assertFalse((after/"geometry.json").exists())
            stats = read(root/"True/LowPoly/geometry.json")["Cube"]
            self.assertEqual(stats["source"],len(original[1].faces))
            self.assertEqual(stats["runtime"],read(root/"True/LowPoly/manifest.json")["One"]["triangles"])
            self.assertLess(stats["runtime"],stats["source"])
            meta = interchange.export_asset(doc,"One",root/"raw")
            self.assertEqual(meta["styles"]["LowPoly"]["parts"][0]["triangles"],stats["source"])
            self.assertEqual(read(root/"room.json"),doc["room"])
