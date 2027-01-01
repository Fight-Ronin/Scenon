"""Exercise the module entry point without loading capture or rendering dependencies."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
import re
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from scenon.cli import main


ROOT = Path(__file__).resolve().parents[2]


class CliTests(unittest.TestCase):
    def setUp(self):
        self.raw = Path(self.enterContext(TemporaryDirectory()))

    def test_help_without_site_packages(self):
        canonical = ["world", "intent", "ingest", "create", "restyle", "theme", "deliver", "showcase", "doctor"]
        for name in [None, *canonical]:
            with self.subTest(command=name):
                args = [name] if name else []
                run = subprocess.run(
                    [sys.executable, "-E", "-B", "-S", "-m", "scenon", *args, "--help"],
                    cwd=ROOT, capture_output=True, text=True,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                if not name:
                    self.assertEqual(re.findall(r"^    ([a-z-]+)\s", run.stdout, re.M), canonical)
                    self.assertNotRegex(run.stdout, r"audit|plan|-room|SUPPRESS|\{")

    def test_removed_commands_are_unknown(self):
        for name in ("legacy", "build", "props", "open", "smoke", "stylize", "ingest-video"):
            with self.subTest(command=name), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                main([name, "--help"])
            self.assertEqual(exc.exception.code, 2)

    def test_hero_model_versions(self):
        from scenon.create import create

        with patch.dict(os.environ, TRIPO_API_KEY="test", MESHY_API_KEY="test"), redirect_stdout(StringIO()), \
                patch("scenon.create.pipeline.create_world", return_value=dict(status="ok", scene_dir="out")) as build:
            for name, default in (("tripo", "v3.5-20261108"), ("meshy", "meshy-7.5")):
                args = ["create", "input", "out", "--intent", "room", "--skip-deliver",
                        "--hero-provider", name, "--cloud-focal", "1"]
                main(args)
                self.assertEqual(build.call_args.kwargs["hero_provider"].model_version, default)
                main(args + ["--hero-model-version", "override"])
                self.assertEqual(build.call_args.kwargs["hero_provider"].model_version, "override")
                create("input", "out", "room", hero_provider=name, cloud_uids=["Lamp"], hero_model_version="pinned")
                self.assertEqual(build.call_args.kwargs["hero_provider"].model_version, "pinned")

    def test_invalid_hero_options_stop_before_godot(self):
        common = ["create", "input", "out", "--intent", "room"]
        secret = "credential-do-not-echo"
        cases = [
            ["--cloud-focal", "-1"],
            ["--cloud-uids", " "],
            ["--hero-provider", "none", "--hero-model-version", secret],
            ["--hero-provider", "none", "--hero-provider-url", secret],
            ["--hero-provider", "tripo", "--hero-provider-url", secret, "--cloud-focal", "1"],
            ["--hero-provider", "http", "--hero-provider-cmd", secret],
            ["--hero-provider", "http", "--hero-provider-url", f"https://user:{secret}@host:{secret}"],
            ["--hero-provider", "command", "--hero-provider-cmd", ""],
            ["--hero-provider", "command", "--hero-provider-cmd", "  "],
            ["--hero-provider", "command", "--hero-provider-cmd", "'' arg"],
            ["--hero-provider", "command", "--hero-provider-cmd", "'" + secret, "--cloud-uids", "Lamp"],
            ["--hero-provider", "command", "--cloud-focal", "1"],
            ["--hero-provider", "tripo", "--cloud-focal", "1"],
        ]
        with patch.dict(os.environ, SCENON_HERO_COMMAND="'" + secret, TRIPO_API_KEY=""), \
                patch("scenon.core.executables.godot_executable") as godot, \
                patch("scenon.create.pipeline.create_world") as create:
            for flags in cases:
                with self.subTest(flags=flags), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc:
                    main(common + flags)
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("error:", err.getvalue())
                self.assertNotIn("Traceback", err.getvalue())
                self.assertNotIn(secret, err.getvalue())
            godot.assert_not_called()
            create.assert_not_called()

    def test_restyle_external_hero_cache(self):
        cache = self.raw / "private cache"
        with patch("scenon.create.restyle.restyle_world", return_value={"review_html": "ok"}) as replay:
            with redirect_stdout(StringIO()):
                main(["restyle", "work", "out", "--style", "genshin", "--hero-cache", str(cache)])
        self.assertEqual(replay.call_args.kwargs["hero_cache"], cache)

    def test_explicit_hero_cloud_uids(self):
        with patch("scenon.create.pipeline.create_world", return_value=dict(status="ok", scene_dir="out")) as create:
            with redirect_stdout(StringIO()):
                main(["create", "input", "out", "--intent", "room", "--skip-deliver", "--hero-provider", "command",
                      "--hero-provider-cmd", "generate", "--hero-cloud-uids", "Chair", "Lamp"])
        self.assertEqual(create.call_args.kwargs["cloud_uids"], ["Chair", "Lamp"])
        self.assertEqual(create.call_args.kwargs["hero_provider"].provider_id, "command")

    def test_package_contents(self):
        config = tomllib.loads((ROOT / "pyproject.toml").read_text())
        self.assertEqual(config["project"]["scripts"], {
            "scenon": "scenon.cli:main",
            "scenon-designer": "scenon.world.studio.designer:main",
        })
        extras = config["project"]["optional-dependencies"]
        self.assertEqual(set(extras["all"]), set(extras["world"]) | set(extras["video"]))
        setup = config["tool"]["setuptools"]
        packages = setup["packages"]["find"]["include"]
        self.assertEqual(set(packages), {"scenon", "scenon.adapters", "scenon.core", "scenon.style",
                                         "scenon.world", "scenon.intent", "scenon.creation", "scenon.create",
                                         "scenon.world.blender", "scenon.world.ports", "scenon.world.studio",
                                         "scenon.delivery", "scenon.creation.hero_library",
                                         "scenon.creation.endfield_hero_library"})
        for init in (ROOT / "scenon").rglob("__init__.py"):
            self.assertIn(".".join(init.parent.relative_to(ROOT).parts), packages)

        def assets(package):
            folder = ROOT.joinpath(*package.split("."))
            return {p.relative_to(folder).as_posix() for pattern in setup["package-data"][package]
                    for p in folder.glob(pattern) if p.is_file()}

        self.assertEqual(assets("scenon.creation.hero_library"), {
            "index.json", "sofa_plush_01.glb", "armchair_oak_01.glb", "dining_chair_01.glb",
            "dining_table_01.glb", "side_table_01.glb", "chest_wood_01.glb", "cabinet_tall_01.glb",
            "lamp_floor_01.glb", "plant_potted_01.glb", "sideboard_low_01.glb",
            "sofa_compact_01.glb", "side_table_rect_01.glb",
        })
        self.assertEqual(assets("scenon.creation.endfield_hero_library"), {
            "index.json", "ef_sofa_modular_01.glb", "ef_sofa_compact_01.glb", "ef_armchair_frame_01.glb",
            "ef_dining_chair_01.glb", "ef_dining_table_01.glb", "ef_side_table_01.glb",
            "ef_side_table_rect_01.glb", "ef_chest_case_01.glb", "ef_cabinet_tall_01.glb",
            "ef_sideboard_low_01.glb", "ef_lamp_floor_01.glb", "ef_plant_planter_01.glb",
        })
        self.assertEqual(assets("scenon.world"), {
            "author.txt", "templates/project.godot", "templates/Walk.tscn", "templates/walk.gd",
            "templates/bake.gd", "templates/verify.gd",
        })
        self.assertEqual(assets("scenon.world.ports"), {"fbx_smoke.gd", "README.md", "ScenonSmoke.cs"})
        self.assertEqual(assets("scenon.world.studio"), {
            "Studio.tscn", "main.gd", "dual.gd", "project.godot",
        })
        self.assertEqual(assets("scenon.delivery"), {
            "templates/project.godot", "templates/Walk.tscn", "templates/walk.gd", "templates/bake.gd",
            "templates/verify.gd", "templates/offline.gd", "templates/ink.gd", "templates/atelier.gdshader",
            "templates/facets.gdshader", "templates/animation.gdshader", "templates/mood.gd", "templates/horizon.gd",
            "templates/atmosphere.gd", "templates/interact.gd",
            "templates/endfield_pbr.gdshader", "templates/genshin_contour.gdshader", "templates/genshin_stylized.gdshader",
        })
        self.assertEqual(assets("scenon.style"), {
            "themes/cyberpunk/style.json", "themes/medieval_tavern/style.json",
            "themes/ghibli_meadow/style.json",
        })

    def test_studio_and_doctor_share_blender_override(self):
        from scenon.world.studio.designer import blender_path

        with patch.dict(os.environ, BLENDER=sys.executable):
            self.assertEqual(blender_path(), Path(sys.executable))

    def test_doctor_json_and_human_output(self):
        model = self.raw / "depth.onnx"
        self.enterContext(patch.dict(os.environ, TRIPO_API_KEY="private-token", SCENON_HERO_COMMAND="private-command"))
        self.enterContext(patch.dict(os.environ, SCENON_MONO_MODEL=str(model), BLENDER=sys.executable))
        spec = self.enterContext(patch("importlib.util.find_spec", return_value=object()))
        self.enterContext(patch("importlib.metadata.version", return_value="1.2.3"))
        self.enterContext(patch("scenon.cli.godot_executable", return_value="/tools/godot"))
        self.enterContext(patch("shutil.which", side_effect=lambda name: name if name == sys.executable else None))
        self.enterContext(patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, stdout="4.7\n")))

        def report(*flags):
            with redirect_stdout(StringIO()) as out:
                code = main(["doctor", "--json", *flags])
            data = json.loads(out.getvalue())
            self.assertEqual(data["ok"], code == 0)
            return code, data

        code, data = report()
        self.assertEqual(code, 0)
        self.assertEqual(set(data["hero_providers"]), {"tripo", "meshy", "http", "command"})
        self.assertTrue(all(type(flag) is bool for flag in data["hero_providers"].values()))
        self.assertTrue(data["hero_providers"]["tripo"] and data["hero_providers"]["command"])
        self.assertEqual(data["python"], {"executable": sys.executable, "version": sys.version.split()[0]})
        self.assertEqual(set(data["core"]), {"numpy", "cv2", "PIL", "scipy", "trimesh"})
        self.assertEqual(set(data["optional_world"]), {"manifold3d", "fast_simplification"})
        self.assertEqual(set(data["optional_video"]), {"pycolmap", "onnxruntime", "mono_model"})
        self.assertTrue(all(dep == {"ok": True, "version": "1.2.3"} for dep in data["core"].values()))
        self.assertEqual(data["tools"]["godot"], {"ok": True, "version": "4.7", "path": "/tools/godot"})
        self.assertEqual(data["tools"]["blender"]["path"], sys.executable)
        self.assertFalse(data["optional_video"]["mono_model"]["exists"])
        self.assertEqual(report("--strict")[0], 1)
        model.write_bytes(b"test")
        code, data = report("--strict")
        self.assertEqual(code, 0)
        self.assertEqual(data["optional_video"]["mono_model"],
                         {"ok": True, "exists": True, "path": str(model), "size_bytes": 4})
        spec.side_effect = lambda name: None if name == "onnxruntime" else object()
        self.assertEqual(report()[0], 0)
        self.assertEqual(report("--strict")[0], 1)
        spec.side_effect = lambda name: None if name in ("numpy", "onnxruntime") else object()
        code, data = report()
        self.assertEqual(code, 1)
        self.assertEqual(data["core"]["numpy"], {"ok": False, "version": None})
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["doctor"]), 1)
        self.assertRegex(out.getvalue(), r"\[OK\]\s+python")
        self.assertIn("hero_providers", out.getvalue())
        self.assertNotIn("private-token", out.getvalue())
        self.assertNotIn("private-command", out.getvalue())
        self.assertRegex(out.getvalue(), r"\[MISSING\]\s+numpy")
        self.assertRegex(out.getvalue(), r'\[OPTIONAL\]\s+onnxruntime\s+pip install "scenon\[video\]"')
