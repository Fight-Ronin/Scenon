"""Offline tests for the Blender-side import boundary."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh as tm

from scenon.world.blender.blend_reader import read_asset
from scenon.world.studio.designer import blender_path

BLENDER = blender_path()


class ReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_invalid_inputs_do_not_start_blender(self):
        source = self.root/"asset.glb"
        source.touch()
        with patch("scenon.world.blender.blend_reader.subprocess.run") as run:
            for name, engine in [("Valid", None), ("Bad/Name", Path("blender")), ("Valid", Path("blender"))]:
                with self.assertRaises(ValueError):
                    read_asset(source, name, engine)
            run.assert_not_called()

    def test_invalid_triangles_and_autoexec(self):
        source = self.root/"test.blend"
        source.touch()

        def simulate(cmd, **kwargs):
            self.assertLess(cmd.index("--disable-autoexec"), cmd.index(source.resolve()))
            np.savez(cmd[-1], style="LowPoly", names=["Seat"], colors=["#f0f0f0"],
                     v0=np.zeros((3, 3)), f0=[[0, 1, 2]])
            return subprocess.CompletedProcess(cmd, 0)

        with patch("scenon.world.blender.blend_reader.subprocess.run", side_effect=simulate):
            with self.assertRaisesRegex(ValueError, "degenerate"):
                read_asset(source, "Chair", Path("blender"))

    @unittest.skipUnless(BLENDER, "Requires Blender")
    def test_evaluated_asset_local_only(self):
        # Create a mirrored two-tone box with a modifier, a distant parent
        # pose, and unrelated geometry that would swamp its local bounds.
        builder = self.root/"create.py"
        builder.write_text('''
import bpy
import sys

root = bpy.data.objects.new("Seat", None)
scene = bpy.context.scene
scene.collection.objects.link(root)
scene.name = "VoxelSolid"
root.location = (100, 150, 200)
root.rotation_euler.z = 0.5
box = scene.objects["Cube"]
box.parent = root
box.location = (0, 3, 1)
box.scale.x = -1
box.data.materials.clear()
for rgb in [(1, 0, 0), (0, 0, 1)]:
    m = bpy.data.materials.new("Paint")
    m.use_nodes = True
    n = m.node_tree.nodes.get("Principled BSDF")
    n.inputs["Base Color"].default_value = (*rgb, 1)
    box.data.materials.append(m)
box.data.polygons[0].material_index = 1
box.modifiers.new("Repeat", "ARRAY").count = 2
bpy.ops.mesh.primitive_cube_add(location=(90, 0, 0))
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-2])
m.node_tree.links.new(m.node_tree.nodes.new("ShaderNodeRGB").outputs[0], n.inputs["Base Color"])
bpy.ops.wm.save_as_mainfile(filepath=sys.argv[-1])
''')
        valid, invalid = self.root/"valid.blend", self.root/"invalid.blend"
        subprocess.run([BLENDER, "--background", "--factory-startup", "--disable-autoexec",
                        "--python-exit-code", "1", "--python", builder, "--", valid, invalid],
                       check=True, capture_output=True, timeout=60)
        style, parts = read_asset(valid, "Seat", BLENDER)
        self.assertEqual(style, "Voxel")
        self.assertEqual([color for _, _, color in parts], ["#ff0000", "#0000ff"])
        self.assertEqual(sum(len(m.faces) for _, m, _ in parts), 24)
        bounds = np.stack([m.bounds for _, m, _ in parts])
        np.testing.assert_allclose(bounds[:, 0].min(axis=0), [-3, 0, -4], atol=2e-5)
        np.testing.assert_allclose(bounds[:, 1].max(axis=0), [1, 2, -2], atol=2e-5)
        self.assertAlmostEqual(tm.util.concatenate([m for _, m, _ in parts]).volume, 16, delta=1e-4)
        with self.assertRaisesRegex(ValueError, "named Other"):
            read_asset(valid, "Other", BLENDER)
        with self.assertRaisesRegex(ValueError, "constant Principled"):
            read_asset(invalid, "Seat", BLENDER)
