"""Create and edit stylized worlds."""
import argparse
from importlib import metadata, util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

from .core.executables import blender_path, godot_executable


def ingest_video_cmd(args):
    from scenon.adapters.video_ingest import ingest_video

    result = ingest_video(args.input_path, args.output_dir, max_frames=args.max_frames,
                          max_edge=args.max_edge, matcher=args.matcher, scale_meters=args.scale_meters,
                          scene_height_m=args.scene_height_m, depth_dir=args.depth_dir, keep_sfm=args.keep_sfm,
                          depth_backend=args.depth_backend, mono_model=args.mono_model,
                          level_from_depth=args.level_from_depth, adaptive=args.adaptive,
                          retain_details=args.retain_details)
    print(json.dumps(result, indent=2, allow_nan=False))


def _package_check(module, *distributions):
    present = util.find_spec(module) is not None
    if present:
        for name in distributions or (module,):
            try:
                return {"ok": True, "version": metadata.version(name)}
            except metadata.PackageNotFoundError:
                continue
    return {"ok": present, "version": None}


def _model_check():
    path = Path(os.environ.get("SCENON_MONO_MODEL") or
                Path.home() / ".cache/scenon/depth_anything_v2_vits.onnx").expanduser()
    try:
        info = path.stat()
    except OSError:
        info = None
    exists = info is not None and stat.S_ISREG(info.st_mode)
    return {"ok": exists, "exists": exists, "path": str(path), "size_bytes": info.st_size if exists else 0}


def _tool_checks():
    try:
        godot = godot_executable(None)
    except ValueError:
        godot = None
    version = None
    if godot:
        try:
            result = subprocess.run([godot, "--version"], capture_output=True, text=True, timeout=5, check=True)
            version = result.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    blender = blender_path()
    return {
        "godot": {"ok": bool(godot), "path": godot, "version": version},
        "blender": {"ok": bool(blender), "path": str(blender) if blender else None},
    }


def doctor(args):
    core = {
        "numpy": _package_check("numpy"),
        "cv2": _package_check("cv2", "opencv-python-headless", "opencv-python",
                              "opencv-contrib-python-headless", "opencv-contrib-python"),
        "PIL": _package_check("PIL", "Pillow"),
        "scipy": _package_check("scipy"),
        "trimesh": _package_check("trimesh"),
    }
    world = {"manifold3d": _package_check("manifold3d"),
              "fast_simplification": _package_check("fast_simplification", "fast-simplification")}
    video = {"pycolmap": _package_check("pycolmap"), "onnxruntime": _package_check("onnxruntime"),
             "mono_model": _model_check()}
    tools = _tool_checks()
    try:
        from .adapters.hero_providers import provider_availability
        from .adapters.concept_providers import concept_provider_availability
    except ImportError:
        # Doctor must still report missing core dependencies in a bare installation.
        hero_providers = {}
        concept_providers = {}
    else:
        hero_providers = provider_availability()
        concept_providers = concept_provider_availability()
    checks = {**core, **world, **video, **tools}
    required = set(core)
    if args.strict:
        required.update(world, video, ("godot", "blender"))
    ok = all(checks[name]["ok"] for name in required)
    python = {"executable": sys.executable, "version": sys.version.split()[0]}
    if args.json:
        print(json.dumps(dict(python=python, core=core, optional_world=world, optional_video=video,
                              tools=tools, hero_providers=hero_providers, concept_providers=concept_providers,
                              ok=ok), indent=2))
    else:
        hints = {**dict.fromkeys(core, "pip install scenon"),
                 **dict.fromkeys(world, 'pip install "scenon[world]"'),
                 **dict.fromkeys(video, 'pip install "scenon[video]"'),
                 "mono_model": "Set SCENON_MONO_MODEL to a Depth Anything V2 Small ONNX file.",
                 "godot": "Install Godot and set GODOT to its executable.",
                 "blender": "Install Blender and set BLENDER to its executable."}
        print(f"{'[OK]':10} {'python':20} {python['version']} {sys.executable}")
        for name, check in checks.items():
            if check["ok"]:
                marker = "[OK]"
                detail = " ".join(filter(None, (check.get("version"), check.get("path"))))
                if "size_bytes" in check:
                    detail += f" ({check['size_bytes']} bytes)"
            else:
                marker = "[MISSING]" if name in required else "[OPTIONAL]"
                detail = hints[name]
            print(f"{marker:10} {name:20} {detail}".rstrip())
        print(f"{'[OPTIONAL]':10} {'hero_providers':20} " +
              " ".join(f"{name}={available}" for name, available in hero_providers.items()))
        print(f"{'[OPTIONAL]':10} {'concept_providers':20} " +
              " ".join(f"{name}={available}" for name, available in concept_providers.items()))
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m scenon", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND", title="commands")

    from scenon.world.command import register
    register(commands)

    from .intent.cli import configure
    configure(commands.add_parser("intent", help="Resolve global and local design permissions for a scene"))

    ingest = commands.add_parser("ingest", help="Calibrate overlapping video frames or photos, with supplied or estimated scale")
    ingest.add_argument("input_path", type=Path)
    ingest.add_argument("output_dir", type=Path)
    ingest.add_argument("--max-frames", type=int, default=48)
    ingest.add_argument("--adaptive", action="store_true", help="Space sharp views by elapsed time and image motion")
    ingest.add_argument("--retain-details", action="store_true", help="Also save aligned high-resolution RGB crops for inspection")
    ingest.add_argument("--max-edge", type=int, default=960, help="Maximum extracted image edge in pixels")
    ingest.add_argument("--matcher", choices=("auto", "sequential", "exhaustive"), default="auto",
                        help="Sequences of up to 30 frames always use exhaustive matching")
    ingest.add_argument("--scale-meters", type=float, help="Metres per SfM unit, overriding the height estimate")
    ingest.add_argument("--scene-height-m", type=float, default=2.6,
                        help="Estimated vertical scene span in metres")
    ingest.add_argument("--depth-dir", type=Path, help="Aligned single-channel uint16 PNGs in millimetres")
    ingest.add_argument("--depth-backend", choices=("auto", "mono-sfm", "stereo"), default="auto",
                        help="Use local monocular depth when available, or select a backend explicitly")
    ingest.add_argument("--mono-model", type=Path, help="Path to a Depth Anything V2 Small ONNX model")
    ingest.add_argument("--level-from-depth", action="store_true",
                        help="Refine world vertical (+Z) from dense depth surface normals to remove downward handheld camera pitch")
    ingest.add_argument("--keep-sfm", action="store_true", help="Retain the COLMAP database, models and images")
    ingest.set_defaults(run=ingest_video_cmd)

    from .create import configure as configure_create
    configure_create(commands.add_parser("create", help="Create an editable world with optional hero generation"))

    from .create.restyle import configure as configure_restyle
    configure_restyle(commands.add_parser("restyle", help="Replay a checkpoint and its verified assets offline in a new style"))
    from .style.theme_cli import configure as configure_theme
    configure_theme(commands.add_parser("theme", help="List, inspect, or compile StyleSpec theme packs"))
    from .create.edit import configure as configure_edit
    configure_edit(commands.add_parser("edit", **({"help": "Edit a Creation checkpoint in natural language"} if util.find_spec("numpy") else {})))

    from .delivery import configure as configure_delivery
    configure_delivery(commands.add_parser("deliver", help="Package and verify a standalone editable Godot world"))
    from .delivery.showcase import configure as configure_showcase
    configure_showcase(commands.add_parser("showcase", help="Build an offline interactive multi-world comparison showcase HTML"))

    diagnostics = commands.add_parser("doctor", help="Check Python dependencies, cached models, Godot and Blender")
    diagnostics.add_argument("--json", action="store_true", help="Print machine-readable diagnostics")
    diagnostics.add_argument("--strict", action="store_true", help="Also require world, video, Godot and Blender")
    diagnostics.set_defaults(run=doctor)

    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except subprocess.TimeoutExpired as exc:
        if args.command != "edit":
            raise
        stage = "Godot delivery" if "--script" in exc.cmd else "Edit planning"
        args.parser.error(f"{stage} timed out after {exc.timeout} seconds")
