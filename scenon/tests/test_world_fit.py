"""Regression checks for single-instance replacement geometry and collision."""
from copy import deepcopy
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import trimesh as tm

from scenon.world import engine, job
from scenon.world.validation import validate
from scenon.world.world import solid, read, STYLES


def sample():
    original = dict(pitch=.08, parts=[
        dict(op="box", size=[.91, .4, .74], at=[.13, .2, -.09], color="#966331"),
        dict(op="box", size=[.87, .64, .1], at=[.13, .72, -.39], color="#966331"),
    ])
    replacement = dict(pitch=.07, fit_to=deepcopy(original), parts=[
        dict(op="rod", a=[0, .1, 0], b=[.13, 1.2, .05], radius=.4, segments=8, color="#663399")
    ])
    floor = dict(parts=[dict(op="box", size=[10, .1, 10], at=[0, -.05, 0], color="#555555")])
    return dict(
        room=dict(assets=dict(New=replacement, Old=original, Floor=floor), instances=[
            dict(id="Selected", asset="New", at=[1, 0, -1], yaw=37),
            dict(id="Neighbor", asset="Old", at=[-1, 0, -1]),
            dict(id="Ground", asset="Floor")]),
        items=["Selected", "Neighbor"], rig=dict(lights=[]),
        guide=[[t, 0, 1.5, 2, 0, .6, -1, 60] for t in (0, 20)])


class WorldFitTest(unittest.TestCase):
    def test_style_specific_bounds_and_normals(self):
        doc = sample()
        asset = doc["room"]["assets"]["New"]
        bounds = []
        for voxel in (False, True):
            original = solid(asset["fit_to"], None, voxel)
            mesh = solid(asset, None, voxel)
            np.testing.assert_array_equal(mesh.bounds, original.bounds)
            self.assertNotEqual(len(mesh.faces), len(original.faces))
            np.testing.assert_allclose(mesh.vertex_normals, np.repeat(mesh.face_normals, 3, axis=0))
            bounds.append(mesh.bounds)
        self.assertFalse(np.array_equal(*bounds))
        self.assertEqual(doc, sample())

    def test_reject_nested_external_unbounded_and_fixed_sources(self):
        source = sample()["room"]["assets"]["Old"]
        for invalid in (
            None, {}, dict(source, fit_to=source), dict(source, parts=[{"op": "trace"}]),
            dict(source, pitch=0), dict(parts=source["parts"]), dict(source, surface={"collision": False}),
            dict(source, parts=source["parts"] * 257), dict(source, surface={"original_collision": True}),
        ):
            doc = sample()
            asset = doc["room"]["assets"]["New"]
            asset["fit_to"] = invalid
            with self.assertRaises(ValueError):
                validate(doc)
            with self.assertRaises(ValueError):
                solid(asset, None, False)
        doc = sample()
        doc["room"]["instances"].append(dict(id="Fixed", asset="New"))
        with self.assertRaisesRegex(ValueError, "movable"):
            validate(doc)

    def test_reject_float32_collapse(self):
        asset = sample()["room"]["assets"]["New"]
        thin = dict(op="box", at=[1234, 0, 0], size=[.00001, 1, 1], color="#000000")
        asset["fit_to"]["parts"] = [thin]
        with self.assertRaisesRegex(ValueError, "Degenerate fit bounds"):
            solid(asset, None, False)
        asset = sample()["room"]["assets"]["New"]
        asset["parts"].append(dict(thin, at=[.5, 0, 0], size=[1e-8, .5, .5]))
        with self.assertRaisesRegex(ValueError, "Degenerate fitted triangles"):
            solid(asset, None, False)

    def test_rebuild_effective_keeps_local_faces(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = sample()
            job.write(root / "input.json", doc)
            with patch.object(job, "build_engine", return_value={}):
                job.generate(root / "input.json", root / "out", "godot")
                job.generate(root / "out/effective", root / "again", "godot")
            for folder in (root / "out", root / "again"):
                self.assertEqual(read(folder / "effective/room.json"), doc["room"])
                for style in STYLES:
                    sub = folder / style
                    rows = read(sub / "manifest.json")
                    self.assertEqual([uid for uid, row in rows.items() if row.get("original_collision")],
                                     ["Selected"])
                    scene = tm.load_scene(sub / "Room.glb", process=False)
                    shapes = tm.load_scene(sub / "Room.collision.glb", process=False)
                    self.assertEqual(list(shapes.graph.nodes_geometry), ["Selected"])
                    pose, key = shapes.graph["Selected"]
                    np.testing.assert_array_equal(pose, np.eye(4))
                    np.testing.assert_array_equal(shapes.geometry[key].triangles,
                                                  scene.geometry[scene.graph["Neighbor"][1]].triangles)

    def test_godot_reloads_original_collision(self):
        bundled = Path(__file__).resolve().parents[2] / "outputs/tools/Godot.app/Contents/MacOS/Godot"
        godot = shutil.which(os.getenv("GODOT") or str(bundled)) or shutil.which("godot")
        if not godot:
            self.skipTest("Godot unavailable")
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            doc = sample()
            before = deepcopy(doc)
            before["room"]["instances"][0]["asset"] = "Old"
            del before["room"]["assets"]["New"]
            for sub, data in (("before", before), ("after", doc)):
                (root / sub).mkdir()
                job.build(data, root / sub, godot, None, 1, False)
            for style in STYLES:
                self.assertFalse((root / "before" / style / "Room.collision.glb").exists())
            project = root / "after/Godot"
            (project / "compare.gd").write_text(COMPARE)
            engine._run(godot, project, "compare",
                        ["--headless", "--quit-after", "30", "-s", "compare.gd", "--", root / "before/Godot"],
                        "Compared both styles")


COMPARE = """extends SceneTree
func _initialize():
    var base=OS.get_cmdline_user_args()[0]
    for style in ["LowPoly","Voxel"]:
        var before=load(base+"/"+style+".scn").instantiate()
        var after=load("res://"+style+".scn").instantiate()
        for uid in ["Selected","Neighbor","Ground"]:
            var a=before.get_node(uid)
            var b=after.get_node(uid)
            assert(a.transform==b.transform)
            assert(a.mesh.get_aabb()==b.mesh.get_aabb())
            assert((a.mesh.get_faces()!=b.mesh.get_faces())==(uid=="Selected"))
            assert(a.get_node("Static/Shape").shape.get_faces()==b.get_node("Static/Shape").shape.get_faces())
        before.free()
        after.free()
    print("Compared both styles")
    quit()
"""
