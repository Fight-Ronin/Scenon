"""Build a standalone, single-style Game.zip from delivery/templates/.

Bake the configured scene as Atelier.scn with its runtime and shaders.
Verify save and reopen in separate Godot processes and optionally capture
review frames, all from a clean extraction of the shipping archive.
"""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from ..core.collision import collisions
from ..core.json_io import parse, write
from ..core.paths import rename_new
from ..core.styles import MOODS, STYLES, runtime_profile, style_excludes_shader, template_shaders, textured_style
from .config import prepare
from .textures import check_manifest, texture_manifest

TEMPLATES = Path(__file__).with_name("templates")


def launch(godot, game, script, args, marker, *, render=False, metadata=None):
    flags = (["--audio-driver", "Dummy", "--disable-render-loop", "--disable-vsync"]
             if render else ["--headless"])
    log = game.parent / f"{script}.log"
    cmd = [godot, "--path", game, "--fixed-fps", "60", "--log-file", log, *flags,
           "--script", f"res://{script}.gd", "--", *args]
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=180)
    output = result.stdout
    if metadata is not None:
        for line in output.splitlines():
            if line.startswith("Godot Engine v"):
                metadata["godot_version"] = line.split()[2].lstrip("v")
            if "Using Device #" in line:
                metadata["rendering_device"] = line.strip()
    lines = [line.removeprefix(marker) for line in output.splitlines() if line.startswith(marker)]
    if result.returncode or len(lines) != 1 or "ERROR:" in output:
        raise RuntimeError(f"Godot {script} failed ({result.returncode})\n{output[-4000:]}")
    return lines[0] if render else parse(lines[0])


def _resources(root, *, baked=False, mood=False, horizon=False, atmosphere=False, interact=False):
    """Keep the shipped project and template copy on the same allowlist."""
    top = {"project.godot", "Walk.tscn", "walk.gd", "bake.gd", "verify.gd", "offline.gd", "ink.gd",
           *template_shaders()}
    if mood:
        top.add("mood.gd")
    if horizon:
        top.add("horizon.gd")
    if atmosphere:
        top.add("atmosphere.gd")
    if interact:
        top.add("interact.gd")
    if baked:
        top.update(("Atelier.scn", "world.json"))
    if root.is_symlink():
        raise ValueError("Symlinked resource root")
    base = root.resolve(strict=True)
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if (path.is_symlink() or not path.resolve(strict=True).is_relative_to(base)
                or "\\" in str(relative) or ":" in str(relative) or ".." in relative.parts):
            raise ValueError(f"Unsafe resource path: {relative}")
        if (not path.is_file() or any(part.startswith(".") for part in relative.parts)
                or path.suffix in (".log", ".uid", ".import") or path.name == "override.cfg"):
            continue
        nested = (relative.parts[0] == "materials" and len(relative.parts) > 1
                  and path.suffix in (".gdshader", ".gdshaderinc", ".res", ".tres", ".png"))
        if relative.as_posix() in top or nested:
            yield relative, path


def bake(config, models, godot, scratch, archive):
    horizon = bool(config.get("outdoor_horizon"))
    if horizon and not (TEMPLATES / "horizon.gd").is_file():
        raise FileNotFoundError("outdoor_horizon requires templates/horizon.gd")
    atmosphere = bool(config.get("atmosphere"))
    interact = bool(config.get("interactions"))
    if atmosphere and not (TEMPLATES / "atmosphere.gd").is_file():
        raise FileNotFoundError("atmosphere requires templates/atmosphere.gd")
    if interact and not (TEMPLATES / "interact.gd").is_file():
        raise FileNotFoundError("interactions require templates/interact.gd")
    game = scratch / "Game"
    game.mkdir()
    reference = None
    if textured_style(config["style"]):
        reference = texture_manifest(models[0], config)
        # Supply selectors only. Expected pixels, factors and UV hashes stay in Python.
        config = dict(config, map_uv={name: {k: v["uv"] for k, v in row["maps"].items()}
                                      for name, row in reference.items()})
        config.pop("texture_manifest")
    runtime = "mood" in config or config.get("reflection_probe", False)
    resources = dict(mood=runtime, horizon=horizon, atmosphere=atmosphere, interact=interact)
    for relative, path in _resources(TEMPLATES, **resources):
        if style_excludes_shader(config["style"], relative.name):
            continue
        target = game / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    if runtime:
        scene = game / "Walk.tscn"
        scene.write_text(scene.read_text().replace("res://walk.gd", "res://mood.gd"))
        presets = {k: {name: value for name, value in asdict(preset).items() if value is not None}
                   for k, preset in MOODS[config["style"]].items()}
        config = dict(config, presets=presets)
    profile = runtime_profile(config["style"], mood_runtime=runtime)
    write(game / "world.json", dict(config, style_profile=profile))
    project = game / "project.godot"
    w, h = config.get("size", [1600, 900])
    text = project.read_text().replace("Scenon World", "Scenon " + profile["label"])
    # A single-style project can also open its pre-profile world.json.
    text += '\n[scenon]\nstyle_profile=' + json.dumps(profile, ensure_ascii=False, allow_nan=False) + '\n'
    project.write_text(text.replace("width=1600", f"width={w}").replace("height=900", f"height={h}"))
    stats = launch(godot, game, "bake", models, "BAKE PASS ")
    if (stats["groups"], stats["pieces"], stats["triangles"]) != (
            len(config["objects"]), len(config["parts"]), config["triangles"]):
        raise ValueError("Godot bake disagrees with source geometry")
    _archive(game, archive, **resources)
    if reference is not None:
        stats["textures"] = reference
    return stats


def _archive(game, archive, *, mood=False, horizon=False, atmosphere=False, interact=False):
    files = {f"Game/{relative.as_posix()}": path
             for relative, path in _resources(game, baked=True, mood=mood, horizon=horizon,
                                              atmosphere=atmosphere, interact=interact)}
    with ZipFile(archive, "w", ZIP_DEFLATED) as z:
        for name, path in sorted(files.items()):
            z.write(path, name)
    with ZipFile(archive) as z:
        if set(z.namelist()) != files.keys() or z.testzip() is not None:
            raise ValueError("Incomplete Game archive")


def verify(godot, game, config, stats):
    layout = game.parent / "probe.json"
    report = dict(style=config["style"], bake=stats)
    for phase in ("save", "reopen"):
        row = launch(godot, game, "verify", [phase, layout], "VERIFY PASS ")
        if not (row["passed"] and row["phase"] == phase and row["style"] == config["style"]
                and row["uid"] == config["probe"]["uid"] and row["undo"] and row["redo"]
                and row["groups"] == stats["groups"] and row["pieces"] == stats["pieces"]
                and row["locked"] == len(config["locked"]) and row["colliders"] > 0):
            raise ValueError(f"Incomplete {phase} verification")
        if textured_style(config["style"]):
            check_manifest(stats["textures"], row.get("textures"))
            if not row.get("isolated"):
                raise ValueError("Missing tint and selection isolation proof")
        report[phase] = row
    a, b = report["save"], report["reopen"]
    routes = ["spawn"] + ([r["id"] for r in config["routes"]] or ["return"])
    if (a["pid"] == b["pid"] or not b["save_roundtrip"] or a["moved"] != b["moved"]
            or [r["id"] for r in a["routes"] if r["passed"]] != routes):
        raise ValueError("Incomplete route or cross-process verification")
    return report


def check_endpoint(scene, edit):
    """Only compare visible shell intersections involving the translated group."""
    meshes = {uid: obj.world_mesh() for uid, obj in scene.instances.items()}
    moved = set(edit["moved"])
    before = set(collisions(meshes, moved))
    for uid in moved:
        meshes[uid].apply_translation(edit["shift"])
    after = set(collisions(meshes, moved))
    if after - before:
        raise ValueError(f"Edit introduces mesh intersections: {sorted(after - before)}")
    return {"before": sorted(before), "after": sorted(after)}


def capture(godot, game, config, folder, *, metadata=None):
    folder.mkdir()
    count = launch(godot, game, "offline", [folder, "proof"], "CAPTURE PASS proof ", render=True,
                   metadata=metadata)
    if int(count) != len(config["views"]):
        raise ValueError("Missing review cameras")
    frames = []
    for i in range(int(count)):
        path = folder / f"{i:02d}.png"
        with Image.open(path) as image:
            dark, bright = image.convert("L").getextrema()
            if list(image.size) != config.get("size", [1600, 900]) or dark == bright:
                raise ValueError(f"Blank or wrong-sized frame {i}")
        frames.append(f"{folder.name}/{path.name}")
    return frames


def deliver(source, destination, style, godot, *, settings=None, render=False):
    """Publish only after a clean extraction passes both Godot processes."""
    from .review import review

    dest = Path(destination).absolute()
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    if style not in STYLES:
        raise ValueError("Unknown delivery style")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp).resolve()
        output = scratch / "publish"
        output.mkdir()
        scene, config, models = prepare(source, output / "Source", style, settings)
        archive = output / "Game.zip"
        stats = bake(config, models, godot, scratch, archive)
        game = scratch / "unpacked" / "Game"
        with ZipFile(archive) as z:
            z.extractall(game.parent)
        report = verify(godot, game, config, stats)
        report["probe_intersections"] = check_endpoint(scene, report["save"])
        report["frames"] = capture(godot, game, config, output / "Views", metadata=report) if render else []
        write(output / "verified.json", report)
        (output / "Review.html").write_text(review(config, report), encoding="utf-8")
        rename_new(output, dest)
    return report
