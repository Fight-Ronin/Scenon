"""Offline replay of a completed checkpoint with a new material and lighting policy."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..core.json_io import read, write
from ..core.paths import local_file, local_path
from ..core.styles import MOODS, WORLD_STYLE_MAP, textured_style


def configure(parser):
    parser.add_argument("work_dir", type=Path, metavar="WORK_DIR")
    parser.add_argument("destination", type=Path, metavar="DEST", help="New directory outside WORK_DIR")
    parser.add_argument("--style", required=True, choices=(*MOODS, *WORLD_STYLE_MAP),
                        help="Lowpoly and voxel require native World checkpoints")
    parser.add_argument("--mood", choices=tuple(MOODS["genshin"]), help="Initial lighting, press M to cycle in play")
    parser.add_argument("--project-artwork", action="store_true",
                        help="Use calibrated artwork and rug textures for Genshin and Endfield")
    parser.add_argument("--hero-cache", type=Path, metavar="DIR",
                        help="Private cache for offline hero replay (default: WORK_DIR/hero_cache)")
    parser.add_argument("--godot", help="Godot 4 executable")
    parser.add_argument("--render", action="store_true", help="Capture review cameras using Forward+")
    parser.set_defaults(run=run, parser=parser)


def run(args):
    try:
        result = restyle_world(args.work_dir, args.destination, style=args.style, godot=args.godot,
                               mood=args.mood, project_artwork=args.project_artwork, render=args.render,
                               hero_cache=args.hero_cache)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        args.parser.error(str(exc))
    print(result["review_html"])


def _optional(root, name):
    path = local_file(root, name, writing=True)
    return read(path) if path.exists() else None


def _checkpoint(work, style, mood):
    from .assets import _canonical
    from .bind import binding_fingerprint, validate_contacts
    from .pipeline import _validate_reused_binding

    observation, binding, spec = (read(local_file(work, name + ".json"))
                                  for name in ("stage1_observation", "stage2_binding", "stage3_spec"))
    origin = binding["style"]
    if style in WORLD_STYLE_MAP and "groups" in spec:
        raise ValueError(f"This Creation groups specification cannot convert to {style}. "
                         "It requires a native World design and can change mesh topology.")
    if origin in WORLD_STYLE_MAP:
        if style not in WORLD_STYLE_MAP or mood is not None or "room" not in spec:
            raise ValueError("A native World checkpoint requires lowpoly or voxel without --mood")
    elif origin not in MOODS or style not in MOODS or "groups" not in spec:
        raise ValueError("Expected a Creation checkpoint and a supported Creation style")
    if mood is not None and mood not in MOODS[style]:
        raise ValueError(f"Invalid mood {mood!r}")
    _validate_reused_binding(binding)
    if "binding_sha256" in binding or "calibration_sha256" in binding:
        if (binding.get("calibration_sha256") != observation.get("calibration_sha256")
                or binding.get("binding_sha256") != binding_fingerprint(binding, observation)):
            raise ValueError("Changed binding or observation fingerprint")
    if origin in MOODS:
        validate_contacts(binding, {g["uid"] for g in spec["groups"]})
    meta = _optional(work, "rounds/r0/meta.json") or {}
    report = _optional(work, "create_report.json") or {}
    if report.get("status", "ok") != "ok" or any(row.get("style", origin) != origin for row in (meta, report)):
        raise ValueError("Incomplete checkpoint or inconsistent source style")
    for key, value in (("binding_sha256", binding), ("observation_sha256", observation)):
        if key in meta and meta[key] != sha256(json.dumps(value, sort_keys=True).encode()).hexdigest():
            raise ValueError(f"Changed checkpoint {key}")
    plan = _optional(work, "asset_plan.json")
    for row in (meta, report):
        if "asset_plan_sha256" in row and (not plan or sha256(_canonical(plan)).hexdigest() != row["asset_plan_sha256"]):
            raise ValueError("Missing or changed asset_plan.json")
    summaries = (report.get("refinement"), _optional(work, "rounds/refine_summary.json"))
    digests = {s["final_diagnosis"]["geometry_sha256"] for s in summaries
               if s and "geometry_sha256" in s.get("final_diagnosis", {})}
    if len(digests) > 1:
        raise ValueError("Conflicting final geometry digests")
    return observation, binding, spec, plan, next(iter(digests), None)


def _reference(work, scratch, binding, spec, pins, digest, hero_cache=None):
    from ..core.scene import Scene
    from .assets import replay_asset_plan
    from .author import compile_spec
    from .refine_gates import geometry_digest

    origin = binding["style"]
    root = local_path(work / "creation_build")
    if root.exists():
        local_file(root, "world.glb")
        local_file(root, "world.json")
    else:
        if digest or (textured_style(origin) and pins is None):
            raise ValueError("Missing accepted creation_build or asset_plan.json for exact replay")
        plan = (replay_asset_plan(pins, spec, binding, source_style=origin, target_style=origin, hero_cache=hero_cache)
                if pins is not None else None)
        root = compile_spec(spec, scratch, binding, origin, asset_plan=plan)
    if digest and geometry_digest(root) != digest:
        raise ValueError("Accepted geometry digest differs from the final refinement")
    scene = Scene.load(root)
    if scene.settings.get("style", origin) != origin:
        raise ValueError("Accepted scene style differs from binding")
    imported = {uid for uid, obj in scene.instances.items()
                if any(p.material.get("projection") == "imported" for p in obj.parts.values())}
    pinned = {uid for uid, row in (pins or {}).get("assets", {}).items() if row.get("asset_id")}
    if imported != pinned:
        raise ValueError("Missing or mismatched accepted hero pins in asset_plan.json")
    return root, scene


def _interior_bounds(scene, observation):
    import numpy as np
    from ..delivery.config import validate_interior_bounds
    from .geometry import compiled_floor_bounds, room_heights

    if observation.get("has_ceiling") is not True:
        return None
    floor, ceiling = room_heights(scene, observation, require_ceiling_slab=True)
    if floor is None or ceiling is None:
        return None
    compiled = compiled_floor_bounds(scene)
    observed = observation.get("floor_bounds")
    if compiled is None and observed is None:
        return None
    bounds = np.array(compiled if compiled is not None else observed, float)
    if observed is not None:
        bounds[::2] = np.maximum(bounds[::2], observed[::2])
        bounds[1::2] = np.minimum(bounds[1::2], observed[1::2])
    x0, x1, z0, z1 = bounds
    try:
        return validate_interior_bounds([round(float(x), 6) for x in (x0, x1, floor, ceiling, z0, z1)])
    except ValueError:
        return None


def _check_diagnostics(before, after):
    from .refine_gates import regression

    reason = regression(before, after, before)
    if reason:
        raise ValueError(reason)
    if after["missing_bound"] or not after["route_reachable"] or not after["probe_ok"]:
        raise ValueError("Restyle requires complete bound geometry, a strict walk and a valid edit probe")
    if set(map(tuple, after["attachment_exemptions"])) - set(map(tuple, before["attachment_exemptions"])):
        raise ValueError("Introduced attachment exemption")


def _settings(work, scratch, original, candidate, observation, binding, target, reference, scene, mood):
    from .compile import build_delivery_settings
    from .refine_gates import diagnose

    before = diagnose(original, observation, binding, binding["style"], reference=reference, strict_route=True)
    # The triangle gate already established rigid placement. Attachment checks within
    # each export need its own vertex ordering because material batching can differ.
    after = diagnose(candidate, observation, target, target["style"], reference=reference,
                     attachment_reference=scene, strict_route=True)
    _check_diagnostics(before, after)
    archived = _optional(work, "delivery_settings.json")
    baseline = read(build_delivery_settings(original, observation, binding, binding["style"],
                                            scratch, strict_route=True, archived_views=(archived or {}).get("views")))
    path = build_delivery_settings(candidate, observation, target, target["style"], scratch,
                                   strict_route=True, archived_views=baseline["views"])
    settings = read(path)
    for key in ("player", "routes", "locked", "editable", "relations", "probe"):
        if baseline[key] != settings[key] or (archived is not None and archived.get(key) != baseline[key]):
            raise ValueError(f"Changed strict replay contract for {key}")
    if mood is not None:
        settings["mood"] = mood
        if textured_style(target["style"]) and (bounds := _interior_bounds(scene, observation)):
            settings.update(interior_bounds=bounds, reflection_probe=True)
    write(path, settings)
    return path


def restyle_world(work_dir: Path | str, destination: Path | str, *, style: str,
                  godot: str | None = None, mood: str | None = None,
                  project_artwork: bool = False, render: bool = False, hero_cache: Path | None = None) -> dict:
    from ..core.executables import godot_executable
    from ..core.scene import Scene
    from ..creation.restyle import assert_geometry_preserved, translate_spec
    from ..delivery.build import deliver
    from .assets import procedural_plan, replay_asset_plan
    from .author import _sanitize_anime_lighting, compile_spec, compile_world_spec
    from .compile import build_delivery_settings
    from .looks import lighting_defaults

    if project_artwork and style not in ("genshin", "endfield"):
        raise ValueError(f"--project-artwork requires --style genshin or endfield (got {style!r})")
    work, dest = local_path(work_dir), local_path(destination)
    if dest.is_relative_to(work) or work.is_relative_to(dest):
        raise ValueError("DEST must be disjoint from the source checkpoint")
    if dest.exists():
        raise FileExistsError(f"DEST must be new: {dest}")
    observation, binding, spec, pins, digest = _checkpoint(work, style, mood)
    engine = godot_executable(godot)
    origin = binding["style"]
    target = deepcopy(binding)
    target["style"] = style
    if style != origin:
        target["style_reason"] = f"Offline restyle from {origin}"
    grouped = style in MOODS
    hero_count = 0
    projection = dict(applied=[], skipped=[])
    with TemporaryDirectory(prefix="scenon-restyle-") as tmp:
        scratch = Path(tmp)
        if grouped:
            resolved_cache = Path(hero_cache) if hero_cache is not None else work / "hero_cache"
            original, reference = _reference(work, scratch / "reference", binding, spec, pins, digest, resolved_cache)
            translated = translate_spec(spec, origin, style, binding)
            if origin != style:
                base = _sanitize_anime_lighting(spec, origin)
                translated["lighting"] = dict(lighting_defaults(style), sun=base["sun"], lights=base["lights"])
            if pins is not None:
                plan = replay_asset_plan(pins, translated, binding, source_style=origin, target_style=style,
                                         hero_cache=resolved_cache)
                hero_count = len(plan.sources)
            else:
                plan = procedural_plan(target, translated) if textured_style(style) and style != origin else None
            candidate = compile_spec(translated, scratch, target, style, asset_plan=plan)
            scene = Scene.load(candidate)
            assert_geometry_preserved(reference, scene)
            if project_artwork:
                from .projection import project_observed_surfaces
                projection = project_observed_surfaces(candidate, observation, binding, translated, style=style)
                if projection["applied"]:
                    scene = Scene.load(candidate)
            settings = _settings(work, scratch, original, candidate, observation, binding, target, reference, scene, mood)
        else:
            if digest:
                from .refine_gates import geometry_digest
                root = local_path(work / "world_build" / WORLD_STYLE_MAP[origin])
                local_file(root, "Room.glb")
                local_file(root, "manifest.json")
                if geometry_digest(root) != digest:
                    raise ValueError("Accepted World digest differs from the final refinement")
            candidate = compile_world_spec(spec, scratch, target, style)
            settings = build_delivery_settings(candidate, observation, target, style, scratch)
        report = deliver(candidate, dest, style, engine, settings=settings, render=render)
    return dict(status="ok", source_style=origin, style=style, mood=mood, usage=[], hero_count=hero_count,
                geometry_preserved=grouped, route_preserved=grouped, projection=projection,
                delivery=report, review_html=str(dest / "Review.html"))


restyle = restyle_scene = restyle_world
