"""Blender is an authoring target. No engine is required for export or revision."""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import math
import subprocess
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
import trimesh as tm

from scenon.core.json_io import read, write
from .interchange import _export_glb
from .blender.roundtrip import pack
from .validation import validate
from .world import STYLES, _bounds, ident, read_effective


def _run(blender, script, *args):
    proc = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                           "--python-exit-code", "1", "--python", Path(__file__).parent / script,
                           "--", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    if proc.returncode:
        log = proc.stdout.decode(errors="replace")
        detail = next((s for s in log.splitlines() if s.startswith("Scenon import error:")), log[-1200:])
        raise RuntimeError(f"{script} failed. {detail}")


def _close(a, b):
    return np.allclose(a, b, atol=2e-5, rtol=0)


def export_rooms(root, blender):
    """Write editable files and reopen each to retain a baseline for subsequent diffs."""
    room = read(root/"effective/room.json")
    items = read(root/"effective/items.json")
    if len({uid.lower() for uid in items}) != len(items):
        raise ValueError("Movable IDs must be unique on case-insensitive filesystems")
    scene_id = uuid4().hex
    for style in STYLES:
        folder = root/style
        rows = read(folder/"manifest.json")
        with TemporaryDirectory(dir=folder, prefix="build-") as tmp:
            parts = folder/"parts"
            parts.mkdir()
            for uid in items:
                asset = room["assets"][rows[uid]["asset"]]
                glb = Path(tmp)/("VoxelSolid.glb" if style == "Voxel" else "LowPoly.glb")
                data = _export_glb(asset, uid, glb)
                write(parts/(uid+".json"), data)
                glb.rename(parts/(uid+".glb"))
            _run(blender, "blender/blend_world.py", folder, scene_id)
            parts.rename(Path(tmp)/"parts")
        baseline = folder/"baseline"
        _run(blender, "read_world.py", folder/"Room.blend", baseline)
        scene = read(baseline/"scene.json")
        if (scene['scene_id'] != scene_id or scene['style'] != style or len(scene['objects']) != len(rows)
                or {o["id"] for o in scene["objects"]} != rows.keys()):
            raise ValueError("Instance identity lost during Blender export")
        for o in scene["objects"]:
            uid = o["id"]
            if (o["asset"] != rows[uid]["asset"] or o["movable"] != (uid in items)
                    or not _close(o["transform"], rows[uid]["transform"])):
                raise ValueError(f"{uid}: unexpected Blender placement or asset")
    return {style: style+"/Room.blend" for style in STYLES}


def _parts(folder, row):
    filename = row["file"]
    if not filename.endswith(".npz") or not filename[:-4].isdigit():
        raise ValueError("Invalid Blender mesh record")
    with np.load(folder/filename, allow_pickle=False) as data:
        labels = zip(data["names"].tolist(), data["colors"].tolist(), strict=True)
        return [(name, tm.Trimesh(data[f"v{i}"], data[f"f{i}"], process=False), color)
                for i, (name, color) in enumerate(labels)]


def _equivalent(a, b):
    return len(a) == len(b) and all(
        n == k and c == d and np.array_equal(m.faces, other.faces)
        and m.vertices.shape == other.vertices.shape and _close(m.vertices, other.vertices)
        for (n, m, c), (k, other, d) in zip(a, b))


def _fresh(prefix, used):
    for i in range(1, 4097):
        name = f"{prefix[:53]}_v{i}"
        if name.lower() not in used:
            used.add(name.lower())
            return name
    raise ValueError("Exhausted scene identifiers")


def _diff(folder, current, edited, uid_pool, clones):
    """Resolve Blender hierarchy duplicates against the unedited instance IDs."""
    baseline = folder/"baseline"
    before = read(baseline/"scene.json")
    if edited["scene_id"] != before["scene_id"] or edited["style"] != before["style"]:
        raise ValueError("Choose a .blend from this project and revision")
    originals = {o["id"]: o for o in before["objects"]}
    grouped = defaultdict(list)
    for obj in edited["objects"]:
        uid = ident(obj["id"])
        old = originals.get(uid)
        if (not old or old['asset'] != obj['asset'] or old['movable'] != obj['movable']
                or not _close(old["pivot"], obj["pivot"])):
            raise ValueError(f"{uid}: changed identity or pivot")
        grouped[uid].append(obj)

    changes = {}
    for uid, old in originals.items():
        group = grouped[uid]
        if not group:
            if not old['movable']:
                raise ValueError(f"{uid}: cannot delete architecture")
            changes[uid] = {"delete": True}
            continue
        if len(group) > 1 and (not old["movable"] or not any(x["name"] == old["name"] for x in group)):
            raise ValueError(f"{uid}: keep the original hierarchy name when duplicating furniture")
        source = _parts(baseline, old)
        for obj in group:
            key = uid
            change = {}
            if len(group) > 1 and obj["name"] != old["name"]:
                pair = uid, obj["name"]
                if pair not in clones:
                    clones[pair] = _fresh(uid, uid_pool)
                key = clones[pair]
                change["copy"] = uid
            if key != uid or not _close(obj["transform"], old["transform"]):
                change["pose"] = obj["transform"]
            parts = _parts(current, obj)
            if not _equivalent(source, parts):
                change[edited["style"]] = pack(parts)
                if not _close(_bounds(source), _bounds(parts)):
                    change["resized"] = True
            if change:
                changes[key] = change
    return changes


def _merge(changes, delta):
    for uid, row in delta.items():
        previous = changes.setdefault(uid, {})
        if (previous and previous.get("delete") != row.get("delete")
                or ("pose" in previous and "pose" in row and not _close(previous["pose"], row["pose"]))):
            raise ValueError(f"{uid}: conflicting layout edits between styles")
        previous.update(row)


def _apply(doc, changes):
    """Apply shared layout once, and detach a prototype only on a local mesh edit."""
    room = doc["room"]
    assets = room["assets"]
    nodes = {n["id"]: n for n in room["instances"]}
    original = deepcopy(nodes)
    used = {key.lower() for key in assets}
    report = {}
    for uid, row in changes.items():
        if row.get("delete"):
            del nodes[uid]
            doc["items"].remove(uid)
            excluded = doc["rig"].get("ornament", {}).get("exclude", [])
            if uid in excluded:
                excluded.remove(uid)
            report[uid] = {"deleted": True}
            continue
        if "copy" in row:
            nodes[uid] = dict(original[row["copy"]], id=uid)
            doc["items"].append(uid)
        node = nodes[uid]
        if "pose" in row:
            pose = np.array(row["pose"])
            node.update(at=pose[:3, 3].round(6).tolist(),
                        yaw=round(math.degrees(math.atan2(pose[0, 2], pose[0, 0])), 5))
        styles = [style for style in STYLES if style in row]
        if styles:
            key = node["asset"]
            fresh = _fresh(uid, used)
            asset = deepcopy(assets[key])
            # For a same-envelope furniture edit retain the original solid as
            # the collision proxy, even if runtime optimization changes faces.
            if (uid in doc["items"] and "fit_to" not in asset and "blender" not in asset
                    and not row.get("resized")):
                asset["fit_to"] = deepcopy(asset)
            asset.setdefault("blender", {}).update({s: row[s] for s in styles})
            assets[fresh] = asset
            node["asset"] = fresh
        report[uid] = dict(styles=styles, **{k: v for k,v in row.items() if k in ("copy", "pose")})
    room["instances"] = list(nodes.values())
    needed = {o["asset"] for o in nodes.values()}
    room["assets"] = {k:v for k,v in assets.items() if k in needed}
    validate(doc)
    return report


def revise(project, paths, blender, work):
    """Merge one or both style edits into a fresh portable design."""
    if not 1 <= len(paths) <= 2:
        raise ValueError("Supply one .blend per edited style")
    doc = read_effective(project / "effective")
    validate(doc)
    used = {o["id"].lower() for o in doc["room"]["instances"]}
    used.update(row[0].lower() for row in doc["rig"]["lights"])
    changes, clones, seen = {}, {}, set()
    for i, path in enumerate(paths):
        path = Path(path).resolve(strict=True)
        if path.suffix.lower() != ".blend" or not path.is_file():
            raise ValueError("Expected an edited Room.blend")
        dest = work/f"edited-{i}"
        _run(blender, "read_world.py", path, dest)
        edited = read(dest/"scene.json")
        style = edited["style"]
        if style not in STYLES or style in seen:
            raise ValueError("Supply one .blend per edited style")
        seen.add(style)
        _merge(changes, _diff(project/style, dest, edited, used, clones))
    return doc, _apply(doc, changes)


def export_fbx(root, blender):
    dest = root/"FBX"
    _run(blender, "ports/fbx.py", root, dest)
    for style in STYLES:
        files = dest/style
        rows = read(root/style/"manifest.json")
        checks = read(files/"checks.json")
        expected = {(uid, False) for uid in rows}
        expected.update((uid, True) for uid,r in rows.items() if r.get("original_collision"))
        if ({(r["uid"], r["proxy"]) for r in checks["objects"]} != expected
                or checks["max_position_error_m"] > .0001 or checks["max_color_error"] > 1
                or not (files/"Room.fbx").stat().st_size
                or (len(expected) > len(rows) and not (files/"Colliders.fbx").stat().st_size)):
            raise ValueError(f"Failed FBX round trip for {style}")
    return {style: "FBX/"+style+"/Room.fbx" for style in STYLES}
