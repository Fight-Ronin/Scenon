"""Keep help available before optional dependencies are installed."""
from pathlib import Path
import json
import sys

def register(commands):
    p = commands.add_parser("world", help="Generate editable Low Poly and Voxel worlds from a photo or design")
    p.add_argument("source", type=Path, help="Photo (sent to Codex), design.json or effective/ directory (offline)")
    p.add_argument("output", type=Path, help="New output directory")
    p.add_argument("--panorama", action="store_true", help="Input is a 2:1 equirectangular panorama")
    style = p.add_mutually_exclusive_group()
    style.add_argument("--reference", type=Path, help="Art reference image. Also sent to Codex for a new visual design")
    style.add_argument("--art-direction", type=Path, help="For saved designs, restyle forms, finishes and lights using one art image (sent to Codex) or an offline direction.json")
    p.add_argument("--strength", type=float, default=1., help="Local palette and light transfer, 0–1")
    p.add_argument("--render", action="store_true", help="Also record the Godot walkthrough (requires a display)")
    p.add_argument("--godot", metavar="PATH")
    p.add_argument("--blender-first", action="store_true", help="Create editable Room.blend files. Add --godot PATH for playable projects")
    p.add_argument("--blender", type=Path, help="Blender executable (implies --blender-first)")
    p.add_argument("--fbx", action="store_true", help="Also write runtime FBX files and verify them by reopening in Blender (implies --blender-first)")
    p.add_argument("--edit", type=Path, action="append", default=[], help="Recompile a Blender project directory with an edited Room.blend. Repeat once for the other style")
    p.add_argument("--model", help="Codex model override for image input")
    p.add_argument("--repairs", type=int, choices=(0,1,2), default=2, help="Max automatic corrections for a new image")
    p.set_defaults(run=main)

def main(args):
    from scenon.core.executables import blender_path, godot_executable
    try:
        import manifold3d
        from .job import generate
        options = {}
        if args.blender_first or args.blender or args.edit or args.fbx:
            blender = args.blender or blender_path()
            if not blender or not blender.is_file():
                raise ValueError("Install Blender or pass --blender PATH")
            options.update(blender=blender.resolve(), edits=args.edit, fbx=args.fbx)
        engine = Path(godot_executable(args.godot)) if args.godot or args.render or not options else None
        result = generate(args.source, args.output, engine, **options,
                          panorama=args.panorama, reference=args.reference, strength=args.strength,
                          model=args.model, render=args.render, repairs=args.repairs, art_direction=args.art_direction)
    except ImportError as e:
        print(f"Install scenon[world] before building ({e})", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"World task failed: {e}", file=sys.stderr)
        return 1
    print(json.dumps(dict(output=str(args.output), **result), ensure_ascii=False))
    return 0
