"""Build a standalone Godot project from one native Scenon scene."""
from pathlib import Path

from ..core.styles import STYLES, textured_style


def configure(parser):
    parser.add_argument("source", type=Path, help="World build, single style directory or Creation export")
    parser.add_argument("destination", type=Path, help="New directory for Game.zip, Source and Review.html")
    parser.add_argument("--style", required=True, choices=STYLES)
    parser.add_argument("--settings", type=Path, help="Delivery overrides (player, routes, locks, edit probe, views)")
    parser.add_argument("--godot", help="Godot 4 executable, defaults to GODOT or godot on PATH")
    parser.add_argument("--render", action="store_true", help="Also render the review cameras using Forward+")
    parser.set_defaults(run=run)


def run(args):
    from ..core.executables import godot_executable
    from .build import deliver

    deliver(args.source, args.destination, args.style, godot_executable(args.godot),
            settings=args.settings, render=args.render)
    print(args.destination / "Review.html")
