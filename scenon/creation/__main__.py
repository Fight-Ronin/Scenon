"""Observe a capture or evaluate one editable scene from the command line."""
import argparse
import json
from pathlib import Path

from .observe import Capture, views
from .verify import inspect, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    query = sub.add_parser("query")
    query.add_argument("pixel", nargs=3, type=float, metavar="NUMBER")
    sub.add_parser("export").add_argument("dest", type=Path)
    run = sub.add_parser("inspect")
    run.add_argument("glb", type=Path)
    run.add_argument("--frames", type=int, nargs="+", required=True)
    run.add_argument("--tolerance", type=float, default=.10)
    run.add_argument("--journal", type=Path)
    for command in (query, run):
        command.add_argument("--stride", type=int, help="Sample step for inspection or GS (default 4)")
        command.add_argument("--gs-from", type=int, nargs="+", metavar="FRAME",
                             help="Predict from these separate RGB-D frames instead of reading target depth")
    args = parser.parse_args()
    sources = getattr(args, "gs_from", None)
    capture = Capture(args.raw, load_sparse=not sources)
    if args.command == "export":
        capture.export(args.dest)
        return
    if args.command == "query":
        frame, u, v = args.pixel
        if not frame.is_integer():
            parser.error("frame must be integral")
        frame = int(frame)
        if not sources and args.stride is not None:
            parser.error("query --stride requires --gs-from")
    stride = 4 if args.stride is None else args.stride
    if stride < 1:
        parser.error("--stride must be positive")
    field = None
    if sources:
        from . import splat
        targets = [frame] if args.command == "query" else args.frames
        if set(sources).intersection(targets):
            parser.error("GS source and target frames must be disjoint")
        if getattr(args, "journal", None):
            parser.error("Only measured views can enter the revision journal")
        if any(not 0 <= i < len(capture.frames) for i in [*sources, *targets]):
            parser.error("Frame outside the capture")
        if len(sources) < 2 or len(set(sources)) != len(sources):
            parser.error("GS requires two or more distinct source frames")
        images = (capture.image(i)[::stride, ::stride] for i in sources)
        field = splat.fit_views(views(capture, sources, stride), images)
    if args.command == "query":
        output = (capture.query(frame, (u, v)) if field is None else
                  splat.query(field, capture, frame, (u, v), stride=stride))
    else:
        seq = views(capture, args.frames, stride, field=field)
        output = inspect(args.glb, seq, tolerance=args.tolerance)
        if args.journal:
            output = record(args.journal, args.glb, output)
    if sources:
        output["reference"] = dict(provider="reprojection+gs", sources=sources, stride=stride,
                                   support_above=splat.MIN_SUPPORT, centers=len(field["center"]))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
