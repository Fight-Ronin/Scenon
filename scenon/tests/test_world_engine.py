"""Godot adapter checks requiring neither a display nor an installed editor."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scenon.world import engine


class WorldEngineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        source = self.root / "effective"
        source.mkdir()
        (source / "items.json").write_text('["chair", "rug"]')
        (source / "rig.json").write_text('{"lights":[]}')
        (source / "walk.gd").write_text("not a trusted template")
        self.guide = source / "guide.json"
        self.guide.write_text(json.dumps([[t, x, 1, 0, 0, 1, -1, 60] for t, x in [(0, 0), (10, 1), (20, 0)]]))
        self.rows = []
        for style in ("LowPoly", "Voxel"):
            folder = self.root / style
            folder.mkdir()
            (folder / "manifest.json").write_text('{"chair":{}, "rug":{"collision":false}}')
            self.rows.append(dict(style=style, nodes=2, edits=2, attached=1, samples=600,
                                  obstructions=[], eye=[], missing=[]))

    def simulate(self, args, *, stdout, stderr, timeout):
        self.assertGreater(timeout, 0)
        project = self.root / "Godot"
        if "bake.gd" in args:
            for style in ("LowPoly", "Voxel"):
                (project / f"{style}.scn").write_bytes(b"scene")
                print("Baked", style, file=stdout)
        else:
            self.assertIn("verify.gd", args)
            args[-1].write_text(json.dumps(self.rows))
            print("Verification complete, errors 0", file=stdout)
        return subprocess.CompletedProcess(args, 0)

    def test_packaged_scripts_and_camera_samples(self):
        with patch.object(subprocess, "run", self.simulate):
            summary = engine.build_engine(self.root, Path("godot"))
        self.assertEqual(summary["verified"], self.rows)
        project = self.root / "Godot"
        self.assertIn("extends Node3D", (project / "walk.gd").read_text())
        route = json.loads((project / "cameras.json").read_text())["route"]
        self.assertEqual(len(route), 600)
        self.assertEqual(route[300], [1, 1, 0, 0, 1, -1, 60])

    def test_missing_collider_rejected_even_with_success_marker(self):
        self.rows[1]["attached"] = 0
        with patch.object(subprocess, "run", self.simulate), self.assertRaisesRegex(RuntimeError, "collision"):
            engine.build_engine(self.root, Path("godot"))

    def test_script_error_despite_zero_exit(self):
        def fail(args, **kwargs):
            print("SCRIPT ERROR: assertion failed", file=kwargs["stdout"])
            return self.simulate(args, **kwargs)
        with patch.object(subprocess, "run", fail), self.assertRaisesRegex(RuntimeError, "SCRIPT ERROR"):
            engine.build_engine(self.root, Path("godot"))

    def test_existing_project_rejected(self):
        (self.root / "Godot").mkdir()
        with patch.object(subprocess, "run") as run, self.assertRaises(FileExistsError):
            engine.build_engine(self.root, Path("godot"))
        run.assert_not_called()

    def test_degenerate_camera_rejected(self):
        self.guide.write_text("[[0,1,1,1,1,1,1,60],[20,1,1,1,1,1,1,60]]")
        with self.assertRaisesRegex(ValueError, "target"):
            engine.build_engine(self.root, Path("godot"))

    def test_bad_capture_releases_encoder(self):
        (self.root / "0000.jpg").write_bytes(b"broken")
        with patch("cv2.VideoWriter") as writer, self.assertRaisesRegex(RuntimeError, "0000.jpg"):
            engine._encode(self.root, self.root)
        writer.return_value.release.assert_called_once()
