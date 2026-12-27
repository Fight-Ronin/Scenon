"""Exercise complete room authoring with Blender in background mode, without an engine."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scenon.tests.test_world_job import design
from scenon.world import job, workspace, world
from scenon.world.studio.designer import blender_path

BLENDER = blender_path()


@unittest.skipUnless(BLENDER, "Requires Blender")
class BlendRoomIO(unittest.TestCase):
    def test_room_pose_paint_duplicate_and_invalid_edits(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        src = root / "effective"
        src.mkdir()
        doc = design()
        # Offset ground pivot keeps artist rotation about the empty distinct
        # from rotation about the original runtime mesh origin.
        doc["room"]["assets"]["Cube"]["parts"][0]["at"] = [.25, .5, 0]
        doc["room"]["instances"].append(dict(id="Fixed", asset="Cube", at=[4, 0, 0]))
        for name, data in doc.items():
            job.write(src / f"{name}.json", data)
        world.compile_world(src / "room.json", [], src, root)
        workspace.export_rooms(root, BLENDER)
        baseline = {}
        for style in world.STYLES:
            info = world.read(root / style / "baseline/scene.json")
            baseline[style] = info["scene_id"]
            self.assertEqual(info["style"], style)
            self.assertEqual({o["id"]: o["movable"] for o in info["objects"]}, {"One": True, "Fixed": False})
        self.assertEqual(baseline["LowPoly"], baseline["Voxel"])

        script = root / "edit.py"
        script.write_text("""
from pathlib import Path
import bpy, math, sys

out = Path(sys.argv[-1])
scene = bpy.context.scene
obj = scene.objects["One"]
obj.location = (2, -3, 1)
obj.rotation_mode = "XYZ"
obj.rotation_euler.z = math.pi / 2
part = obj.children[0]
part.scale.x = -.5
shader = part.active_material.node_tree.nodes.get("Principled BSDF")
shader.inputs["Base Color"].default_value = (1, 0, 0, 1)
copy = obj.copy()
scene.collection.objects.link(copy)
copy.location.x += 3
child = part.copy()
scene.collection.objects.link(child)
child.parent = copy
bpy.ops.wm.save_as_mainfile(filepath=str(out / "Edit.blend"))
obj.rotation_euler.x = .5
bpy.ops.wm.save_as_mainfile(filepath=str(out / "Tilt.blend"))
obj.rotation_euler.x = 0
child.parent = None
bpy.ops.wm.save_as_mainfile(filepath=str(out / "Loose.blend"))
""")
        subprocess.run([BLENDER, "--background", "--factory-startup", "--disable-autoexec",
                        root / "LowPoly/Room.blend", "--python-exit-code", "1", "--python", script,
                        "--", root], check=True, capture_output=True, timeout=60)
        dest = root / "Edit"
        workspace._run(BLENDER, "read_world.py", root / "Edit.blend", dest)
        result = world.read(dest / "scene.json")
        self.assertEqual(result["scene_id"], baseline["LowPoly"])
        original, duplicate = [o for o in result["objects"] if o["id"] == "One"]
        self.assertNotEqual(original["name"], duplicate["name"])
        np.testing.assert_allclose(original["transform"],
                                   [[0, 0, 1, 2], [0, 1, 0, 1], [-1, 0, 0, 3.25], [0, 0, 0, 1]], atol=1e-6)
        self.assertAlmostEqual(duplicate["transform"][0][3], 5, places=5)
        with np.load(dest / original["file"]) as a, np.load(dest / duplicate["file"]) as b:
            self.assertEqual(a["colors"].tolist(), ["#ff0000"])
            np.testing.assert_allclose(np.ptp(a["v0"], axis=0), [.5, 1, 1])
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])
        for kind, expected in [("Tilt", "upright"), ("Loose", "hierarchy")]:
            with self.assertRaisesRegex(RuntimeError, expected):
                workspace._run(BLENDER, "read_world.py", root / f"{kind}.blend", root / kind)
            self.assertFalse((root / kind / "scene.json").exists())
