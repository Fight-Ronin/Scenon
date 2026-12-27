"""Exercise Studio's filesystem protocol without starting Godot."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image

from scenon.tests.test_world_direction import profile
from scenon.tests.test_world_job import design
from scenon.world.studio import designer
from scenon.world.job import read, write


def fake_generate(source, dest, engine):
    godot = dest / "Godot"
    (godot / ".godot").mkdir(parents=True)
    (godot / "build.log").touch()
    for style in designer.STYLES:
        (godot / f"{style}.scn").write_bytes(b"built")
    shutil.copyfile(source, dest / "design.json")


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "exports"
        self.studio = designer.Studio(self.root, self.out, Path("godot"))
        self.studio.room("Draft", design(), preview=self.root / "base")
        self.studio.art("Paint", profile())
        self.state = dict(room=0, art=0, style="Voxel", geometry=25, material=70,
                          lighting=15, locked=[])
        self.build = self.enterContext(patch.object(designer, "generate", side_effect=fake_generate))

    def export(self, **changes):
        req = dict(action="export", state=dict(self.state, **changes))
        return Path(self.studio.handle(req)["exported"])

    def test_run_stages_only_godot_assets_and_catalog(self):
        with patch.object(designer.subprocess, "Popen") as launch:
            game = launch.return_value.__enter__.return_value
            game.poll.return_value = game.returncode = 0
            self.assertEqual(self.studio.run(), 0)
        ui = self.root / "ui"
        self.assertEqual(launch.call_args.args[0][1:3], ["--path", ui])
        self.assertEqual({p.name for p in ui.iterdir()}, {
            "Studio.tscn", "project.godot", "main.gd", "dual.gd", "catalog.json",
        })

    def test_reopen_rebuilds_original_and_remaps_catalog_indices(self):
        saved = self.export(locked=["One"])
        edited = read(saved / "design.json")
        self.assertNotEqual(edited, design())
        self.assertEqual(read(saved / "direction.json"), profile())
        # Reopening a dropped project must never trust accompanying native files.
        (saved / "Godot/Voxel.scn").write_bytes(b"untrusted")
        loaded = self.studio.handle(dict(action="load", path=str(saved / "studio.json")))
        # A separate scene is compiled, while a matching catalog profile keeps its thumbnail.
        self.assertEqual(loaded["state"], dict(self.state, room=1, art=0, locked=["One"]))
        self.assertEqual(len(loaded["arts"]), 1)
        base = Path(loaded["rooms"][1]["base"])
        self.assertEqual(read(base.parent / "design.json"), design())
        self.assertEqual((base / "Voxel.scn").read_bytes(), b"built")
        self.assertEqual(loaded["rooms"][1]["presets"], {})
        replay = self.export(**loaded["state"])
        self.assertEqual(read(replay / "design.json"), edited)
        self.assertEqual(read(replay / "studio.json"), read(saved / "studio.json"))

    def test_original_without_art_round_trips(self):
        saved = self.export(art=-1, geometry=0, material=0, lighting=0)
        self.assertEqual(read(saved / "design.json"), design())
        self.assertFalse((saved / "direction.json").exists())
        loaded = self.studio.load(saved / "studio.json")
        self.assertEqual(loaded["state"]["art"], -1)
        self.assertEqual(len(self.studio.arts), 1)

    def test_export_reuses_both_styles_without_overwriting_or_copying_logs(self):
        preview = self.studio.handle(dict(action="preview", state=self.state))
        first = self.export()
        (first / "Godot/Voxel.scn").write_bytes(b"designer edit")
        second = self.export(style="LowPoly")
        self.assertNotEqual(first, second)
        self.assertEqual((first / "Godot/Voxel.scn").read_bytes(), b"designer edit")
        for style in designer.STYLES:
            self.assertEqual((second / f"Godot/{style}.scn").read_bytes(), b"built")
        self.assertFalse((second / "Godot/.godot").exists())
        self.assertFalse((second / "Godot/build.log").exists())
        self.assertTrue((Path(preview["preview"]) / "build.log").exists())
        self.build.assert_called_once()
        locked = self.export(locked=["One"])
        self.assertEqual(read(locked / "design.json")["room"], design()["room"])

    def test_failure_leaves_no_partial_export_and_can_retry(self):
        self.build.side_effect = RuntimeError("build failed")
        with self.assertRaisesRegex(RuntimeError, "build failed"):
            self.export()
        self.assertFalse(self.studio.cache)
        self.build.side_effect = fake_generate
        with patch.object(shutil, "copytree", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                self.export()
        self.assertEqual(list(self.out.iterdir()), [])
        self.assertTrue((self.export() / "studio.json").exists())

    def test_dropped_image_only_supplies_art(self):
        path = self.root / "concept.png"
        Image.new("RGB", (48, 32), "#112233").save(path)
        result = self.studio.handle(dict(action="load", path=str(path)))
        self.assertEqual(result["arts"][result["art"]]["palette"][0], "#112233")
        self.build.assert_not_called()
        self.export(art=result["art"])
        self.assertEqual(self.build.call_args.args[0].suffix, ".json")

    def test_reject_bad_requests_before_build(self):
        for changes in [dict(room=False), dict(room=-1), dict(art=1), dict(art=-1),
                        dict(style="../other"), dict(geometry=101), dict(material=.5),
                        dict(lighting=True), dict(locked=["missing"]), dict(locked=["One", "One"]),
                        dict(art=-1, geometry=0, material=0, lighting=0, locked=""),
                        dict(preview="other")]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.export(**changes)
        with self.assertRaises(ValueError):
            self.studio.handle(dict(action="unknown", state=self.state))
        self.build.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_bad_project_does_not_pollute_catalog(self):
        saved = self.export()
        project = read(saved / "studio.json")
        before = self.studio.catalog()
        self.build.reset_mock()
        path = self.root / "drop.json"
        for data in [[], dict(project, scene_name={}), dict(project, art_name=[]),
                     dict(project, state=dict(project["state"], base="/untrusted")),
                     dict(project, direction=dict(profile(), tile=[]))]:
            write(path, data)
            with self.assertRaises(ValueError):
                self.studio.load(path)
            self.assertEqual(self.studio.catalog(), before)
        self.build.assert_not_called()

    def test_autosave_and_resume_with_reordered_library(self):
        self.studio.room("Second", design(), preview=self.root / "base2")
        second = dict(self.state, room=1, geometry=18, locked=["One"])
        self.studio.checkpoint(dict(room=1, states=[self.state, second]))
        self.build.assert_not_called()
        fresh = designer.Studio(self.root, self.out, Path("godot"))
        fresh.room("Second", design(), preview=self.root / "base2")
        fresh.room("Draft", design(), preview=self.root / "base")
        fresh.art("Other", profile())
        fresh.art("Paint", profile())
        result = fresh.load(self.studio.draft)
        self.assertEqual(result["state"], dict(second, room=0, art=1))
        self.assertEqual(result["states"][0], dict(self.state, room=1, art=1))
        self.assertEqual(len(fresh.rooms), 2)
        self.build.assert_not_called()
        fresh.checkpoint(dict(room=0, states=result["states"]))
        self.assertNotEqual(fresh.draft, self.studio.draft)
        self.assertEqual(read(fresh.draft), read(self.studio.draft))

    def test_failed_save_preserves_previous_draft(self):
        ui = self.root
        snapshot = dict(revision=1, room=0, states=[self.state])
        write(ui/"snapshot.json", snapshot)
        self.studio.flush(ui)
        self.assertEqual(read(ui/"saved.json"), {"revision":1})
        previous = read(self.studio.draft)
        write(ui/"snapshot.json", dict(snapshot, revision=2, states=[dict(self.state, geometry=67)]))
        with patch.object(self.studio, "checkpoint", side_effect=OSError("full")):
            self.studio.flush(ui)
        self.assertEqual(read(ui/"saved.json"), dict(revision=2, error="full"))
        self.assertEqual(read(self.studio.draft), previous)

    def test_restore_is_transactional_and_does_not_trust_paths(self):
        self.studio.checkpoint(dict(room=0, states=[self.state]))
        saved = read(self.studio.draft)
        row = saved["entries"][0]
        saved["entries"] = [dict(row, scene_name=name, base="/untrusted") for name in ("A", "B")]
        before = self.studio.catalog()
        with patch.object(self.studio, "build", side_effect=[self.root, ValueError("bad room")]):
            with self.assertRaisesRegex(ValueError, "bad room"):
                self.studio.restore(saved)
        self.assertEqual(self.studio.catalog(), before)
        saved["entries"][1]["state"]["locked"] = ["NotAnObject"]
        with self.assertRaises(ValueError):
            self.studio.restore(saved)
        self.build.assert_not_called()

    def test_local_assignments_reopen_even_if_art_order_changes(self):
        from scenon.tests.test_world_mixer import scene, asset
        original = scene()
        self.studio.room("Room", original, preview=self.root/"base")
        self.studio.art("Second", dict(profile(), form="square", roughness=.22))
        params = dict(art=1, geometry=56, material=95)
        state = dict(self.state, room=1, local={"One":params, "Rear":params})
        saved = self.export(**state)
        project = read(saved/"studio.json")
        self.assertEqual(project["local"][0]["ids"], ["One","Rear"])
        self.assertEqual(len(project["local"]), 1)
        base = read(self.export(room=1)/"design.json")
        edited = read(saved/"design.json")
        self.assertEqual(asset(base,"Two"), asset(edited,"Two"))
        self.assertNotEqual(asset(base,"One"), asset(edited,"One"))
        self.assertEqual(edited["rig"]["lights"], base["rig"]["lights"])
        fresh = designer.Studio(self.root, self.out, Path("godot"))
        fresh.art("Second", dict(profile(), form="square", roughness=.22))
        loaded = fresh.load(saved/"studio.json")["state"]
        self.assertEqual(loaded["local"]["Rear"]["art"], 0)
        self.assertEqual(loaded["art"], 1)
        out = Path(fresh.handle(dict(action="export", state=loaded))["exported"])
        self.assertEqual(read(out/"design.json"), edited)
        self.studio.checkpoint(dict(room=1, states=[state]))
        self.assertEqual(self.studio.load(self.studio.draft)["state"], state)

    def test_local_cache_and_lock_precedence(self):
        local = {"One":dict(art=0,geometry=88,material=65)}
        edited = read(self.export(local=local)/"design.json")
        locked = read(self.export(local=local,locked=["One"])/"design.json")
        self.assertEqual(locked["room"], design()["room"])
        self.assertNotEqual(edited["room"], locked["room"])
        self.assertEqual(read(self.export(local=local)/"design.json"), edited)
        other = read(self.export(local={"One":dict(art=0,geometry=0,material=65)})/"design.json")
        self.assertNotEqual(other["room"], edited["room"])
        self.assertEqual(self.build.call_count,3)

    def test_local_rejects_ambiguous_or_unsupported_controls(self):
        params = dict(art=0,geometry=88,material=65)
        for local in [[], {"Missing":params}, {"One":dict(params,lighting=1)},
                      {"One":dict(params,geometry=False)}, {"One":dict(params,art=-1)}]:
            with self.subTest(local=local), self.assertRaises(ValueError):
                self.export(local=local)
        project = self.studio.recipe(dict(self.state,local={"One":params}))
        project["local"] *= 2
        with self.assertRaises(ValueError):
            self.studio.unpack(project)
        self.build.assert_not_called()
