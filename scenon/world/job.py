"""End-to-end, non-destructive static world tasks."""
import contextlib
import shutil
import json
from pathlib import Path
import sys
import time
import tempfile

from scenon.core.json_io import parse, read, write
from . import author
from .engine import build_engine
from .reference import apply_reference, swatches
from .world import DESIGN_KEYS, compile_world, read_effective
from .validation import validate, inspect_meshes, Intersection


def save_design(dest, doc):
    validate(doc)
    write(dest / "design.json", doc)


def repair(doc, error, model, usage):
    route = str(error).startswith("Camera route") or "guide.json" in str(error)
    overlap = isinstance(error, Intersection)
    prompt = author.PROMPT.read_text() + """
Correction only. Below is your existing design followed by the validation error.
Return ONLY a JSON list of [path,value] replacements, e.g.
[[["room","instances",2,"at"],[1,0,2]]]. Path is an array, integers index lists from zero.
Replace only the smallest necessary fields. Fix all similar violations. Preserve items,
identities, collision, style and space. For blocked routes move camera keys into clear space.
Do not delete objects. No prose.
"""
    if route:
        prompt += "Edit only the guide.\n"
    if overlap:
        allowed = {o["id"]: i for i, o in enumerate(doc["room"]["instances"]) if o["id"] in error.affected}
        prompt += ('Only change the listed instance transforms. Use a stable ID instead of counting indices. '
                   'Return complete fields, e.g. [[["room","instances","ID","at"],[1,0,2]]]. '
                   'Keep support height. Check all nearby objects before moving. Allowed IDs and indices: '
                   + json.dumps(allowed) + '\n')
    prompt += json.dumps(doc, separators=(',',':')) + "\n" + str(error)[:2000]
    edits = parse(author.request(prompt, [], model, usage))
    if not isinstance(edits, list) or not 1 <= len(edits) <= 64:
        raise ValueError("Expected targeted corrections")
    for path, value in edits:
        if not isinstance(path, list) or not path or path[0] not in DESIGN_KEYS:
            raise ValueError("Invalid repair path")
        if route and path[0] != "guide":
            raise ValueError("Only the camera route can be corrected")
        if overlap and len(path) >= 4 and type(path[2]) is str and path[2] in allowed:
            path[2] = allowed[path[2]]
        if overlap and not (len(path) >= 4 and path[:2] == ["room","instances"]
                            and type(path[2]) is int and path[2] >= 0
                            and doc["room"]["instances"][path[2]]["id"] in error.affected
                            and path[3] in ("at","yaw")):
            raise ValueError("Only the reported movable transforms can be corrected")
        target = doc
        for component in path[:-1]:
            target = target[component]
        target[path[-1]] = value


def build(doc, root, engine, reference, strength, render, prepared=None, direction=None):
    save_design(root, doc)
    effective = doc.copy()
    if direction is not None:
        from .direction import direct
        effective, report = direct(doc, direction, strength)
        validate(effective)
        write(root/"direction.json", direction)
        write(root/"style.json", report)
    if reference:
        room, rig, profile = apply_reference(doc["room"], doc["rig"], reference, strength, prepared=prepared)
        effective.update(room=room, rig=rig)
        write(root/"style.json", profile)
    dest = root/"effective"
    dest.mkdir()
    for name in DESIGN_KEYS:
        write(dest/(name+".json"), effective[name])
    with contextlib.redirect_stdout(sys.stderr):
        compile_world(dest/"room.json", [], dest, root)
    stats = inspect_meshes(root, doc)
    if engine is None:
        return {"geometry": stats}
    try:
        result = build_engine(root, engine, render=render)
    except RuntimeError as e:
        report = root/"verified.json"
        if report.exists() and report.stat().st_size:
            problems = []
            for row in read(report):
                for key in ('eye','obstructions','missing'):
                    if row[key]:
                        problems.append([row['style'],key,row[key][0],row[key][-1]])
            if problems:
                raise ValueError(f"Camera route violations, frames at 30 fps: {problems}") from e
        raise
    return {**result, "geometry": stats}


def _review(root, blender, parent, result):
    from .studio import review
    from .world import STYLES
    geometry = result["geometry"]
    base = geometry[STYLES[0]]
    ids = {read(root / s / "baseline/scene.json")["scene_id"] for s in STYLES}
    if len(ids) != 1:
        raise ValueError("Mismatched room revisions")
    review.make(root, blender)
    if not (root / "review.jpg").stat().st_size:
        raise ValueError("Empty review sheet")
    report = dict(revision=ids.pop(), parent=parent, sheet="review.jpg",
                  mode="export" if parent else result["input_kind"],
                  nodes=base["nodes"], items=base["items"],
                  triangles={s: geometry[s]["triangles"] for s in STYLES},
                  samples=sum(r["samples"] for r in result.get("verified", [])),
                  calls=len(result["usage"]), tokens=result["total_tokens"],
                  repairs=len(result["repairs"]))
    if result.get("aligned_openings"):
        report["openings"] = len(result["aligned_openings"])
    write(root / "review.json", report)
    return report


def generate(source, output, engine, *, panorama=False, reference=None, strength=1., model=None,
             render=False, repairs=2, art_direction=None, blender=None, edits=(), fbx=False,
             replay=None, review=False, resume=None):
    start = time.monotonic()
    source, output = Path(source).resolve(), Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new destination. Already exists: {output}")
    if not source.exists():
        raise FileNotFoundError(source)
    if fbx and not blender:
        raise ValueError("FBX export requires Blender")
    if engine is None and render:
        raise ValueError("Rendering requires Godot")
    if edits and (not blender or not source.is_dir() or reference or art_direction or panorama):
        raise ValueError("Use --edit with a Blender project directory and no other styling options")
    visual = source.is_file() and source.suffix.lower() != '.json'
    if replay and (not visual or reference or art_direction):
        raise ValueError("Choose a room photo and its previous design for replay")
    if resume and (not visual or replay or reference or art_direction):
        raise ValueError("Resume requires a photo and its unpublished attempt")
    if review and not blender:
        raise ValueError("Room review requires Blender")
    if panorama and not visual:
        raise ValueError("--panorama requires an image")
    if art_direction and (visual or reference):
        raise ValueError("--art-direction requires a saved design and excludes --reference")
    if not 0 <= strength <= 1 or (not reference and not art_direction and strength != 1):
        raise ValueError("--strength requires a style input and must be in [0, 1]")
    if reference:
        reference = Path(reference).resolve(strict=True)
    prepared = swatches(reference) if reference else None
    output.parent.mkdir(parents=True, exist_ok=True)
    usage, fixes = [], []
    work = Path(tempfile.mkdtemp(dir=output.parent, prefix=".world-"))
    try:
        if replay or resume:
            design = Path(replay or resume).resolve(strict=True)
            author.evidence(source, work / "evidence.jpg", panorama)
            if (design.suffix.lower() != ".json" or
                    (design.parent / "evidence.jpg").read_bytes() != (work / "evidence.jpg").read_bytes()):
                raise ValueError("Choose the design matching this photo and panorama mode")
            if resume:
                if design.name != "failed.json":
                    raise ValueError("Select failed.json from an unpublished photo job")
                previous = read(design)
                doc = read(design.parent / "reply.txt")
                shutil.copyfile(design.parent / "reply.txt", work / "reply.txt")
                usage.extend(previous["usage"])
                fixes.extend(previous["repairs"])
            else:
                doc = read(design)
        elif visual:
            print("Authoring from visual evidence...", file=sys.stderr, flush=True)
            text = author.author(source, work, panorama, reference if strength else None, model, usage)
            (work/'reply.txt').write_text(text, encoding='utf-8')
            doc = parse(text)
        elif edits:
            from .workspace import revise
            doc, changes = revise(source, edits, blender, work)
        elif source.is_dir():
            doc = read_effective(source)
        else:
            doc = read(source)
        direction = None
        if art_direction and strength:
            from .direction import infer
            validate(doc)
            direction = infer(art_direction, model, usage)
            write(work/"direction.json", direction)
        attempts = repairs if visual and not replay else 0
        aligned = []
        for attempt in range(1 + attempts):
            root = work/str(attempt)
            root.mkdir()
            try:
                if visual and review:
                    from .openings import align_inserts
                    validate(doc)
                    aligned.extend(align_inserts(doc))
                result = build(doc, root, engine, reference, strength, render, prepared, direction)
                break
            except (ValueError, KeyError, TypeError, IndexError) as error:
                if attempt >= attempts:
                    raise
                fixes.append(str(error)[:2000])
                print("Requesting targeted correction:", error, file=sys.stderr, flush=True)
                repair(doc, error, model, usage)
        if blender:
            from .workspace import export_rooms
            result["blender"] = export_rooms(root, blender)
            if fbx:
                from .workspace import export_fbx
                result["fbx"] = export_fbx(root, blender)
        if edits:
            write(root/"changes.json", changes)
            result["changes"] = changes
        if visual:
            (work/"evidence.jpg").rename(root/"evidence.jpg")
        elif edits and review and (source / "evidence.jpg").is_file():
            shutil.copyfile(source / "evidence.jpg", root / "evidence.jpg")
        result.update(schema="scenon.world.v1", input_kind=("panorama" if panorama else "photo") if visual else ("blender" if edits else "design"),
                      reference=bool(reference), usage=usage, repairs=fixes,
                      total_tokens=sum(r['input_tokens']+r['output_tokens'] for r in usage),
                      seconds=round(time.monotonic()-start,2))
        if direction is not None:
            result["art_direction"] = "direction.json"
        if replay:
            result["input_kind"] = "replay"
        if resume:
            result["resumed"] = dict(error=previous["error"], previous_calls=len(previous["usage"]))
        if aligned:
            result["aligned_openings"] = aligned
        if review:
            parent = read(source / "LowPoly/baseline/scene.json")["scene_id"] if edits else None
            result["review"] = _review(root, blender, parent, result)
            result["seconds"] = round(time.monotonic()-start, 2)
        write(root/"world.json", result)
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    except Exception as exc:
        if visual or usage or (work/"direction.json").exists():
            write(work/'failed.json', dict(error=str(exc), usage=usage, repairs=fixes))
            if (work/"reply.txt").is_file() and (work/"evidence.jpg").is_file():
                exc.scenon_attempt = str(work/"failed.json")
            print(f"Unpublished attempt and usage in {work}", file=sys.stderr)
        else:
            shutil.rmtree(work)
        raise
    shutil.rmtree(work)
    return result
