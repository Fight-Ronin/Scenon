"""One file-based job for the Blender panel, in the installed Scenon interpreter."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from scenon.core.json_io import read, write
from .. import direction, interchange, job, localart, look, workspace, world
from . import roundtrip


def _baseline(project, style):
    if style not in world.STYLES:
        raise ValueError("Choose LowPoly or Voxel")
    folder = project / style / "baseline"
    data = read(folder / "scene.json")
    if data["style"] != style:
        raise ValueError("Mismatched style baseline")
    return folder, data["scene_id"], {o["id"]: o for o in data["objects"]}


def _changes(project, doc, changes):
    """Separate moves, topology/shape and paint changes for the inspector."""
    assets = doc["room"]["assets"]
    names = {o["id"]: o["asset"] for o in doc["room"]["instances"]}
    originals = {}
    result = {}
    for uid, row in changes.items():
        if row.get("deleted"):
            result[uid] = ["Deleted"]
            continue
        tags = set()
        if "copy" in row:
            tags.add("New")
        elif "pose" in row:
            tags.add("Move")
        for style in row["styles"]:
            if style not in originals:
                originals[style] = _baseline(project, style)
            folder, _, objects = originals[style]
            old = workspace._parts(folder, objects[row.get("copy", uid)])
            new = roundtrip.unpack(assets[names[uid]]["blender"][style])
            if (len(old) != len(new) or any(
                    a != b or not np.array_equal(m.faces, n.faces) or m.vertices.shape != n.vertices.shape
                    or not workspace._close(m.vertices, n.vertices)
                    for (a, m, _), (b, n, _) in zip(old, new))):
                tags.add("Mesh")
            paints = {label: color for label, _, color in old}
            if any(name in paints and paints[name] != color for name, _, color in new):
                tags.add("Paint")
        result[uid] = [k for k in ("New", "Move", "Mesh", "Paint") if k in tags]
    return result


def _regenerate(req, dest):
    """Build just the selected hierarchy from the project's clean revision."""
    project = Path(req["project"])
    style, uid = req["style"], world.ident(req["uid"])
    baseline, scene_id, originals = _baseline(project, style)
    if req.get("scene_id", scene_id) != scene_id:
        raise ValueError("Choose the project matching this room revision")
    if uid not in originals or not originals[uid]["movable"]:
        raise ValueError("Select existing movable furniture")
    strength, shape = req.get("strength", .7), req.get("shape", 0.)
    if not 0 <= strength <= 1 or not -1 <= shape <= 1:
        raise ValueError("Expected strength in [0, 1] and shape in [-1, 1]")
    room = read(project / "effective/room.json")
    row = originals[uid]
    asset = room["assets"][row["asset"]]
    source = req.get("direction")
    tint = req.get("tint")
    if shape or ((source or tint) and strength):
        pieces = workspace._parts(baseline, row)
        palette = sorted({color for _, _, color in pieces})
        remap = dict(zip(palette, palette))
        if source:
            path = Path(source).resolve(strict=True)
            profile = (direction.checked(read(path)) if path.suffix.lower() == ".json"
                       else localart.analyze(path))
            remap = look._paint(palette, look._lab(profile["palette"]), profile["contrast"], strength)
        if tint:
            # Preserve the relative lightness of highlights, wood, upholstery and trim.
            paint = look._lab(list(remap.values()))
            target = look._lab([tint])[0]
            paint[:, 1:] += strength * (target[1:] - paint[:, 1:])
            paint[:, 0] += .16 * strength * (target[0] - paint[:, 0])
            remap = dict(zip(palette, look._hex(look._fit_gamut(paint))))
        if shape:
            # One strictly increasing map for all parts, including voxel contacts.
            # Keep both endpoints and every horizontal footprint fixed.
            low, high = (point[1] for point in world._bounds(pieces))
            if not high > low:
                raise ValueError("Cannot rebalance a flat asset")
            for _, mesh, _ in pieces:
                y = mesh.vertices[:, 1]
                y += .6 * shape * (y - low) * (high - y) / (high - low)
        parts = [(n, m, remap[c]) for n, m, c in pieces]
        asset = dict(asset, blender={style: roundtrip.pack(parts)})
    path = dest / ("VoxelSolid.glb" if style == "Voxel" else "LowPoly.glb")
    meta = interchange._export_glb(asset, uid, path)
    if not workspace._close(meta["pivot"], row["pivot"]):
        raise ValueError("Generated furniture no longer matches the original pivot")
    return dict(path=str(path), meta=meta, uid=uid, style=style)


def run(req, dest):
    action = req["action"]
    if action == "propose":
        if req.get("send_views") is True:
            from ..studio import feedback
            return feedback.propose(req)
        from ..agent_edit import propose
        return propose(req,dest)
    if action == "regenerate":
        return _regenerate(req, dest)
    if action not in ("detect", "generate", "export"):
        raise ValueError("Unknown Blender action")
    blender = Path(req["blender"]).resolve(strict=True)
    source = Path(req["source"] if action == "generate" else req["project"]).resolve(strict=True)
    edits = [] if action == "generate" else req["edits"]
    if action != "generate" and not edits:
        raise ValueError("Choose at least one room snapshot")
    if action == "detect":
        with TemporaryDirectory(dir=dest) as tmp:
            doc, rows = workspace.revise(source, edits, blender, Path(tmp))
            return dict(changes=_changes(source, doc, rows))
    output = Path(req["output"]).resolve()
    engine = Path(req["godot"]).resolve(strict=True) if req.get("godot") else None
    replay = req.get("room_replay")
    resume = req.get("resume")
    if resume and req.get("consent") is not True:
        raise ValueError("Confirm sending generated scene data for correction")
    if action == "generate" and source.suffix.lower() != ".json":
        if not source.is_file():
            raise ValueError("Choose a photo or design.json")
        if not replay and req.get("consent") is not True:
            raise ValueError("Confirm sending this room photo to Codex")
    summary = job.generate(source, output, engine, blender=blender, edits=edits,
                           replay=replay, resume=resume, review=req.get("review") is True,
                           panorama=req.get("panorama", False), fbx=req.get("fbx", False))
    result = dict(output=str(output))
    if "review" in summary:
        result["review"] = summary["review"]
    if action == "export":
        result["changes"] = _changes(source, read(output / "design.json"), summary["changes"])
    return result


def main(file):
    dest = file.resolve().parent
    try:
        result = dict(ok=True, **run(read(file), dest))
    except Exception as exc:
        result = dict(ok=False, error=str(exc) or type(exc).__name__)
        if getattr(exc, "scenon_attempt", None):
            result["attempt"] = exc.scenon_attempt
        print(result["error"], file=sys.stderr)
    pending = dest / "result.tmp"
    write(pending, result)
    pending.replace(dest / "result.json")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
