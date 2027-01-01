"""Offline StyleSpec tools. Keep registration and discovery independent of imaging libraries."""
from dataclasses import asdict
import json
from pathlib import Path


_CONTROLS = {code: f"\\x{code:02x}" for code in (*range(32), *range(127, 160))}


def configure(parser):
    actions = parser.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list", help="List built-in themes")
    inspect = actions.add_parser("inspect", help="Validate a built-in theme or local style pack")
    inspect.add_argument("source", metavar="PATH_OR_THEME")
    create = actions.add_parser("create", help="Compile a prompt or reference images into a theme directory")
    create.add_argument("dest", metavar="DEST", help="Directory for style.json and optional preview.png")
    create.add_argument("--prompt", metavar="TEXT", help="Describe the setting, colors and mood in English or Chinese")
    create.add_argument("--ref", type=Path, metavar="IMG", nargs="+", action="extend", default=[],
                        help="One to four local PNG, JPEG or WEBP files")
    create.add_argument("--base-style", choices=("auto", "genshin", "endfield"), default="auto")
    create.add_argument("--id", help="Theme identifier of 2 to 40 lowercase letters, digits, underscores or hyphens")
    create.add_argument("--label", help="Display name of up to 64 characters")
    create.add_argument("--mood", choices=("day", "golden", "night"))
    create.add_argument("--atmosphere", metavar="PRESET", help="Override the particle preset")
    create.add_argument("--preview", action="store_true", help="Include a PNG material and lighting sheet")
    for command in (listing, inspect, create):
        command.add_argument("--json", action="store_true", help="Print machine-readable output")
        command.set_defaults(run=run, parser=command)


def run(args):
    try:
        if args.action == "list":
            # Mirror style_spec.list_builtin_themes without importing Pillow under python -S.
            root = Path(__file__).resolve().parent / "themes"
            result = sorted(p.parent.name for p in root.glob("*/style.json") if p.is_file())
            lines = result
        elif args.action == "inspect":
            from ..core.style_spec import load_style_spec

            spec = load_style_spec(args.source)
            result = dict(id=spec.id, label=spec.label, base_style=spec.base_style, version=spec.version,
                          path=spec.source_path, spec_sha256=spec.spec_sha256, description=spec.description,
                          guidance=spec.guidance, palette=spec.palette, role_colors=dict(spec.role_colors),
                          materials={key: asdict(value) for key, value in spec.materials.items()},
                          lighting=dict(spec.lighting), emissive=asdict(spec.emissive) if spec.emissive else None,
                          atmosphere=asdict(spec.atmosphere) if spec.atmosphere else None)
            lines = [f"{spec.label} ({spec.id}, {spec.base_style})", spec.description,
                     f"Palette  {' '.join(spec.palette)}", spec.source_path, f"SHA-256  {spec.spec_sha256}"]
        else:
            if not args.dest.strip():
                args.parser.error("Destination must not be empty")
            from .theme_compiler import compile_theme, write_theme_pack

            doc = compile_theme(args.prompt, args.ref, base_style=args.base_style, theme_id=args.id,
                                label=args.label, mood=args.mood, atmosphere=args.atmosphere)
            result = write_theme_pack(Path(args.dest), doc, preview=args.preview, refs=args.ref)
            lines = [f"{doc['label']} ({result['id']}, {result['base_style']})", result["path"]]
            if result["preview"]:
                lines.append(result["preview"])
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print("\n".join(line.translate(_CONTROLS) for line in lines))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        args.parser.error(str(exc).translate(_CONTROLS))
    return 0
