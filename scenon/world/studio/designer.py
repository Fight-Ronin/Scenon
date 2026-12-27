"""Offline Godot art direction studio. Keep native builds outside the UI process."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from scenon.core.executables import blender_path
from scenon.core.json_io import read, write
from .. import replacement
from ..direction import checked
from ..job import generate
from ..localart import analyze, _thumbnail
from ..mixer import mix
from ..validation import validate
from ..world import STYLES

SCHEMA = "scenon.studio.v1"
DRAFT = "scenon.draft.v1"
CONTROLS = {"geometry", "material", "lighting", "style", "locked"}


def local_layers(doc, rows, locked):
    """Validate even suppressed assignments so unlocking cannot revive invalid data."""
    if not isinstance(rows, list):
        raise ValueError("Expected a list of local directions")
    available = {n["id"] for n in doc["room"]["instances"]}
    layers = []
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"ids","direction","art_name","geometry","material"}
                or not isinstance(row["art_name"], str) or not isinstance(row["ids"], list) or not row["ids"]):
            raise ValueError("Invalid local direction")
        layer = dict(profile=checked(row["direction"]), geometry=percent(row["geometry"])/100,
                     material=percent(row["material"])/100, ids=[])
        for uid in row["ids"]:
            if not isinstance(uid, str) or uid not in available:
                raise ValueError("Unknown or repeated local object")
            available.remove(uid)
            if uid not in locked:
                layer["ids"].append(uid)
        if layer["ids"]:
            layers.append(layer)
    return layers


def percent(value):
    if type(value) not in (float, int) or not 0 <= value <= 100 or int(value) != value:
        raise ValueError("Mix amounts must be integer percentages")
    return int(value)


class Studio:
    def __init__(self, work, output, engine):
        self.work, self.output, self.engine = work, output, engine
        self.rooms, self.arts = [], []
        self.furniture = []
        self.cache = {}
        self.shelf = []
        self.favorites = output / "Favorites"
        for path in sorted(self.favorites.glob("*.json")):
            try:
                self._collect(path.stem, read(path))
            except (ValueError, OSError, TypeError, KeyError):
                continue  # A damaged favorite must not prevent opening a room.
        self.start = None
        self.states = []
        self.drafts = output / "Drafts"
        self.draft = self.drafts / (datetime.now().strftime("Draft-%Y%m%d-%H%M%S-") + uuid4().hex[:8] + ".json")

    def build(self, doc):
        # Never pass dropped paths to generate() as visual authoring inputs.
        source = self.work / "input.json"
        write(source, doc)
        dest = self.work / uuid4().hex
        generate(source, dest, self.engine)
        return dest

    def room(self, name, doc, preview=None):
        validate(doc)
        base = preview or self.build(doc) / "Godot"
        ids = [n["id"] for n in doc["room"]["instances"]]
        info = dict(name=name, base=str(base), ids=doc["items"] + sorted(set(ids)-set(doc["items"])),
                    movable=len(doc["items"]), presets={},
                    prototypes={n["id"]: n["asset"] for n in doc["room"]["instances"] if n["id"] in doc["items"]})
        self.rooms.append((doc, info))
        return len(self.rooms)-1

    def art(self, name, profile, image=None):
        checked(profile)
        thumb = ""
        if image:
            thumb = str(self.work / f"art{len(self.arts)}.png")
            _thumbnail(image).save(thumb)
        self.arts.append((profile, dict(name=name, image=thumb, palette=profile["palette"],
                                       form=profile["form"], hint=profile["rationale"])))
        return len(self.arts)-1

    def library(self, path):
        # Only an explicitly specified, trusted library may supply native scene caches.
        lib, root = read(path), path.resolve().parent
        if lib.get("furniture"):
            saved, self.shelf = self.shelf, []
            for row in lib["furniture"]:
                self._collect(row["name"], read(root/row["parts"]))
            for name, candidate in saved:
                self._collect(name, candidate)
        for art in lib["art"]:
            self.art(art["name"], read(root/art["profile"]), root/art["image"])
        for row in lib["rooms"]:
            self.room(row["name"], read(root/row["design"]), root/row["base"])
            self.rooms[-1][1]["presets"] = {str(i): str(root/p) for i,p in enumerate(row["presets"])}

    def _collect(self, name, parts):
        if not isinstance(parts, dict) or not isinstance(parts.get("parts"), list):
            raise ValueError("Invalid furniture")
        for i, (_, existing) in enumerate(self.shelf):
            if existing == parts:
                return i
        self.shelf.append((name, parts))
        return len(self.shelf)-1

    def shelf_info(self):
        return [dict(name=name, count=len(parts["parts"])) for name, parts in self.shelf]

    def collect(self, req):
        s, uid = req["state"], req["uid"]
        project = self.recipe(s)
        candidate = project.get("replacements", {}).get(uid)
        if candidate is None or uid in s["locked"]:
            raise ValueError("Select a generated piece of furniture")
        if "blender" in candidate:
            raise ValueError("Use Export 3D to save edited Blender meshes")
        replacement.adapt(candidate, replacement.slot(project["original"], uid))
        self.favorites.mkdir(exist_ok=True, parents=True)
        for path in self.favorites.glob("*.json"):
            try:
                if read(path) == candidate:
                    break
            except (OSError, ValueError):
                continue
        else:
            path = self.favorites / f"{uid}-{uuid4().hex[:8]}.json"
            tmp = path.with_suffix(".tmp")
            try:
                write(tmp, candidate)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        index = self._collect(path.stem, candidate)
        return dict(shelf=self.shelf_info(), index=index)

    def extract(self, req):
        from ..interchange import export_asset
        s, uid = req["state"], req["uid"]
        project = self.recipe(s)
        replacement.slot(project["original"], uid)
        doc = self.effective(project["original"], project["direction"], s, project.get("local", []),
                             project.get("replacements"))
        root = self.output / "Assets"
        root.mkdir(exist_ok=True, parents=True)
        target = root / (uid+"-"+uuid4().hex[:8])
        blender = blender_path()
        with TemporaryDirectory(dir=root, prefix=".asset-") as stage:
            data = Path(stage)/"data"
            data.mkdir()
            export_asset(doc, uid, data, blender=blender)
            for style in (*STYLES, "VoxelSolid"):
                for suffix in ((".glb", ".blend") if blender else (".glb",)):
                    if not (data/(style+suffix)).stat().st_size:
                        raise ValueError("Empty asset export")
            data.rename(target)
        return dict(exported=str(target), native=bool(blender))

    def blend_info(self):
        # The UI only needs small integer handles. Geometry stays in the worker.
        from collections import Counter
        result = {}
        for i, row in enumerate(self.furniture):
            if "blender" not in row:
                continue
            edits = row["blender"]
            colors = Counter(part["color"] for parts in edits.values() for part in parts)
            result[str(i)] = dict(styles=list(edits), counts={k: len(v) for k, v in edits.items()},
                                  palette=[color for color, _ in colors.most_common(8)],
                                  previous=self.furniture.index(row["source"]) if row["source"] else -1)
        return result

    def catalog(self):
        return dict(rooms=[r for _, r in self.rooms], arts=[a for _, a in self.arts], shelf=self.shelf_info(),
                    blend_info=self.blend_info())

    def load(self, path):
        path = path.resolve(strict=True)
        name = path.stem if path.name not in ("design.json", "direction.json") else path.parent.name
        if path.suffix.lower() != ".json":
            return dict(art=self.art(name, analyze(path), path))
        data = read(path)
        if not isinstance(data, dict):
            raise ValueError("Expected a design, direction or studio JSON object")
        if data.get("schema") == DRAFT:
            return self.restore(data)
        if data.get("schema") == SCHEMA:
            doc, art, state = self.unpack(data)
            return dict(state=self._reopen(data, state, self.room(data["scene_name"], doc)))
        if "room" in data:
            return dict(room=self.room(name, data))
        return dict(art=self.art(name, data))

    @classmethod
    def unpack(cls, data):
        if (not isinstance(data, dict) or data.get("schema") != SCHEMA
                or not {"original", "direction", "state"} <= data.keys()):
            raise ValueError("Incomplete Studio project")
        doc, art, state = data["original"], data["direction"], data["state"]
        if not isinstance(state, dict) or set(state) != CONTROLS:
            raise ValueError("Invalid studio state")
        if not all(isinstance(data.get(k), str) for k in ("scene_name", "art_name")):
            raise ValueError("Invalid studio names")
        if not isinstance(data.get("replacements", {}), dict):
            raise ValueError("Invalid replacements")
        cls.effective(doc, art, state, data.get("local", []), data.get("replacements"))
        return doc, art, state

    def _reopen(self, project, state, index):
        def resolve(row):
            if row["direction"] is None:
                return -1
            for j, (profile, info) in enumerate(self.arts):
                if profile == row["direction"] and info["name"] == row["art_name"]:
                    return j
            return self.art(row["art_name"], row["direction"])

        restored = dict(state, room=index, art=resolve(project))
        for row in project.get("local", []):
            j = resolve(row)
            for uid in row["ids"]:
                restored.setdefault("local", {})[uid] = dict(art=j, geometry=row["geometry"], material=row["material"])
        for uid, candidate in project.get("replacements", {}).items():
            if "blender" in candidate and candidate["source"]:
                self.furniture.append(candidate["source"])
            restored.setdefault("replacements", {})[uid] = len(self.furniture)
            self.furniture.append(candidate)
        return restored

    def restore(self, data):
        entries, active = data.get("entries"), data.get("active")
        if (not isinstance(entries, list) or type(active) is not int
                or not 0 <= active < len(entries)):
            raise ValueError("Invalid Studio draft")
        decoded = [self.unpack(row) for row in entries]
        states, used = [], set()
        start = len(self.rooms), len(self.arts), len(self.furniture)
        try:
            for row, (doc, art, state) in zip(entries, decoded):
                # Use catalog contents, never paths or indices from a previous session.
                i = next((n for n, (d, r) in enumerate(self.rooms)
                          if n not in used and d == doc and r["name"] == row["scene_name"]), None)
                if i is None:
                    i = self.room(row["scene_name"], doc)
                used.add(i)
                states.append(self._reopen(row, state, i))
        except Exception:
            del self.rooms[start[0]:]
            del self.arts[start[1]:]
            del self.furniture[start[2]:]
            raise
        return dict(states=states, state=states[active])

    def recipe(self, state):
        if not isinstance(state, dict) or set(state) - {"local","replacements"} != CONTROLS | {"room", "art"}:
            raise ValueError("Invalid controls")
        i, j = state["room"], state["art"]
        if type(i) is not int or type(j) is not int or not (0 <= i < len(self.rooms) and -1 <= j < len(self.arts)):
            raise ValueError("Unknown scene or direction")
        doc, room = self.rooms[i]
        art, info = self.arts[j] if j >= 0 else (None, dict(name="Original"))
        project = dict(schema=SCHEMA, original=doc, direction=art,
                       scene_name=room["name"], art_name=info["name"],
                       state={k:v for k,v in state.items() if k in CONTROLS})
        targets = state.get("local", {})
        if not isinstance(targets, dict):
            raise ValueError("Invalid local assignments")
        groups = {}
        for uid, params in sorted(targets.items()):
            if (uid not in room["ids"] or not isinstance(params, dict)
                    or set(params) != {"art","geometry","material"}
                    or type(params["art"]) is not int or not 0 <= params["art"] < len(self.arts)):
                raise ValueError("Invalid local assignment")
            key = params["art"], percent(params["geometry"]), percent(params["material"])
            groups.setdefault(key, []).append(uid)
        for (k, g, m), ids in groups.items():
            profile, details = self.arts[k]
            project.setdefault("local", []).append(dict(ids=ids, direction=profile, art_name=details["name"],
                                                         geometry=g, material=m))
        swaps = state.get("replacements", {})
        if not isinstance(swaps, dict):
            raise ValueError("Invalid replacements")
        for uid, index in swaps.items():
            if uid not in doc["items"] or type(index) is not int or not 0 <= index < len(self.furniture):
                raise ValueError("Invalid replacement")
            project.setdefault("replacements", {})[uid] = self.furniture[index]
        return project

    def checkpoint(self, snapshot):
        # Saving controls must not depend on a successful geometry bake.
        states = snapshot["states"]
        rows = [self.recipe(s) for s in states]
        ids = [s["room"] for s in states]
        if len(set(ids)) != len(ids) or snapshot["room"] not in ids:
            raise ValueError("Invalid room selection")
        self.drafts.mkdir(parents=True, exist_ok=True)
        tmp = self.draft.with_suffix(".tmp")
        try:
            write(tmp, dict(schema=DRAFT, active=ids.index(snapshot["room"]), entries=rows))
            tmp.replace(self.draft)
        finally:
            tmp.unlink(missing_ok=True)

    @staticmethod
    def effective(doc, art, state, local, replacements=None):
        values = [percent(state[k])/100 for k in ("geometry","material","lighting")]
        locks = state["locked"]
        if not isinstance(locks, list):
            raise ValueError("Expected a list of locked objects")
        if state["style"] not in STYLES:
            raise ValueError("Unknown style")
        if art is None:
            if any(values) or locks:
                raise ValueError("Choose a reference first")
            validate(doc)
            base = doc
        else:
            base = mix(doc, art, *values, locks)
        layers = local_layers(doc, local, set(locks))
        if layers:
            from ..mixer import apply_local
            base = apply_local(doc, base, layers)
        if replacements is not None:
            base = replacement.apply(base, replacements, locks)
        return base

    def replace(self, req):
        s, uid = req["state"], req["uid"]
        project = self.recipe(s)
        target = replacement.slot(project["original"], uid)
        if uid in s["locked"]:
            raise ValueError("Unlock the furniture first")
        if req["action"] == "import_blend":
            from ..blender.roundtrip import edited
            previous = project.get("replacements", {}).get(uid)
            candidate, styles = edited(uid, previous, req["paths"], blender_path())
            result = self._publish(s, [uid], candidate, [])
            return dict(result, imported=styles, blend_info=self.blend_info())
        if req["action"] == "reuse":
            index = req["index"]
            if type(index) is not int or not 0 <= index < len(self.shelf) or type(req.get("batch", False)) is not bool:
                raise ValueError("Invalid library selection")
            candidate = replacement.adapt(self.shelf[index][1], target)
            prototypes = self.rooms[s["room"]][1]["prototypes"]
            ids = [uid]
            if req.get("batch"):
                ids = [k for k, v in prototypes.items() if v == prototypes[uid] and k not in s["locked"]]
            return self._publish(s, ids, candidate, [])
        path = Path(req["path"]).resolve(strict=True)
        usage = []
        if path.suffix.lower() == ".json":
            candidate = replacement.adapt(read(path), target, strict=True)
        elif path.suffix.lower() in {".jpg",".jpeg",".webp",".png"}:
            candidate = replacement.infer(path, target, usage)
        else:
            raise ValueError("Expected a furniture photo or saved parts JSON")
        return self._publish(s, [uid], candidate, usage)

    def _publish(self, s, ids, candidate, usage):
        # Do not change the live recipe until both playable worlds passed verification.
        updated = dict(s, replacements={**s.get("replacements", {}), **dict.fromkeys(ids, len(self.furniture))})
        self.furniture.append(candidate)
        try:
            preview = self.handle(dict(action="preview",state=updated))
        except Exception:
            self.furniture.pop()
            raise
        return dict(**preview, state=updated, usage=usage, applied=ids)

    def handle(self, req):
        if req["action"] == "collect":
            return self.collect(req)
        if req["action"] == "extract":
            return self.extract(req)
        if req["action"] in ("replace", "reuse", "import_blend"):
            return self.replace(req)
        if req["action"] == "reference":
            path = Path(req["path"]).resolve(strict=True)
            thumb = self.work/"reference.png"
            if path.suffix.lower() == ".json":
                return dict(image="", name=path.name)
            _thumbnail(path).save(thumb)
            return dict(image=str(thumb), name=path.name)
        if req["action"] not in ("load","preview","export"):
            raise ValueError("Unknown action")
        if req["action"] == "load":
            return dict(**self.load(Path(req["path"])), **self.catalog())
        s = req["state"]
        project = self.recipe(s)
        i, j = s["room"], s["art"]
        art = project["direction"]
        effective = self.effective(project["original"], art, s, project.get("local", []),
                                   project.get("replacements"))
        assignments = tuple(sorted((uid, p["art"], p["geometry"], p["material"])
                                   for uid,p in s.get("local", {}).items()))
        key = (i, j, s["geometry"], s["material"], s["lighting"], tuple(sorted(s["locked"])),
               assignments, tuple(sorted(s.get("replacements",{}).items())))
        if key not in self.cache:
            dest = self.build(effective)
            if len(self.cache) >= 8:
                shutil.rmtree(self.cache.pop(next(iter(self.cache))))
            self.cache[key] = dest
        built = self.cache[key]
        result = dict(preview=str(built / "Godot"))
        for style in STYLES:
            report = built / style / "geometry.json"
            if report.is_file():
                rows = read(report)
                for node in effective["room"]["instances"]:
                    if node["asset"] in rows:
                        stats = result.setdefault("geometry", {}).setdefault(node["id"], {})
                        stats[style] = rows[node["asset"]]
        if req["action"] == "export":
            self.output.mkdir(exist_ok=True, parents=True)
            target = self.output / (datetime.now().strftime("Scene-%Y%m%d-%H%M%S-") + uuid4().hex[:6])
            with TemporaryDirectory(dir=self.output, prefix=".studio-") as stage:
                data = Path(stage)/"data"
                shutil.copytree(built, data, ignore=shutil.ignore_patterns("*.log", ".godot"))
                if art:
                    write(data/"direction.json", art)
                for uid, candidate in project.get("replacements", {}).items():
                    if "blender" in candidate:
                        continue  # Embedded in studio.json and design.json, not a procedural favorite.
                    (data/"Furniture").mkdir(exist_ok=True)
                    write(data/"Furniture"/(uid+".json"), candidate)
                write(data/"studio.json", project)
                data.rename(target)
            result["exported"] = str(target)
        return result

    def flush(self, ui):
        # Claim one complete snapshot. The UI may publish a newer one during disk I/O.
        claimed = ui/"saving.json"
        try:
            (ui/"snapshot.json").replace(claimed)
        except FileNotFoundError:
            return
        snapshot = read(claimed)
        result = dict(revision=snapshot["revision"])
        try:
            self.checkpoint(snapshot)
        except Exception as exc:
            result["error"] = str(exc)[:500]
        tmp = ui/"saved.tmp"
        write(tmp, result)
        tmp.replace(ui/"saved.json")

    def run(self, extra=()):
        ui = self.work/"ui"
        ui.mkdir()
        for name in ("project.godot", "Studio.tscn", "main.gd", "dual.gd"):
            shutil.copyfile(Path(__file__).with_name(name), ui / name)
        last = max(self.drafts.glob("Draft-*.json"), key=lambda p: p.stat().st_mtime_ns, default=None)
        write(ui/"catalog.json", dict(**self.catalog(), initial=self.start, states=self.states,
                                     last=str(last) if last else "", drafts=str(self.drafts)))
        request, answer = ui/"request.json", ui/"answer.json"
        with subprocess.Popen([self.engine, "--path", ui, "--log-file", self.work/"studio.log", *extra]) as game:
            next_save = 0
            while game.poll() is None:
                if time.monotonic() >= next_save:
                    self.flush(ui)
                    next_save = time.monotonic() + .25
                if request.exists():
                    try:
                        result = self.handle(read(request))
                    except Exception as exc:
                        result = {"error": str(exc)[:500]}
                    request.unlink()
                    tmp = ui/"reply.tmp"
                    write(tmp, result)
                    tmp.replace(answer)
                time.sleep(.03)
            self.flush(ui)
            return game.returncode


def main():
    from scenon.core.executables import godot_executable
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="*", help="design.json, studio.json, art images or direction.json")
    p.add_argument("--library", type=Path, help="Trusted demo library with prebuilt Godot scenes")
    p.add_argument("--output", type=Path, default=Path("Exports"))
    p.add_argument("--godot")
    args = p.parse_args()
    with TemporaryDirectory(prefix="scenon-studio-") as tmp:
        studio = Studio(Path(tmp), args.output.resolve(), Path(godot_executable(args.godot)))
        if args.library:
            studio.library(args.library)
        for path in args.inputs:
            data = studio.load(path)
            if "state" in data:
                studio.start = data["state"]
                studio.states = data.get("states", [])
        if not studio.rooms:
            p.error("Supply at least one world design, studio.json or a trusted library")
        return studio.run()


if __name__ == "__main__":
    raise SystemExit(main())
