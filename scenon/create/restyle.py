"""Replay a completed checkpoint with new materials, lighting and optional generated heroes."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from ..core.json_io import read, write
from ..core.paths import atomic_write_text, local_file, local_path
from ..core.styles import MOODS, WORLD_STYLE_MAP, textured_style
from .edit_io import _optional as _optional, checkpoint_inputs, publication, refinement_observation_digest, scene_root


def configure(parser):
    parser.add_argument("work_dir", type=Path, metavar="WORK_DIR")
    parser.add_argument("destination", type=Path, metavar="DEST", help="New directory outside WORK_DIR")
    parser.add_argument("--style-spec", metavar="PATH_OR_THEME", default=None,
                        help="Local style.json, theme directory, or built-in theme name")
    parser.add_argument("--style", default=None, choices=(*MOODS, *WORLD_STYLE_MAP),
                        help="Lowpoly and voxel require native World checkpoints")
    parser.add_argument("--mood", choices=tuple(MOODS["genshin"]), help="Initial lighting, press M to cycle in play")
    parser.add_argument("--project-artwork", action="store_true",
                        help="Use calibrated artwork and rug textures for Genshin and Endfield")
    parser.add_argument("--hero-cache", type=Path, metavar="DIR",
                        help="Private cache for offline hero replay (default: WORK_DIR/hero_cache)")
    parser.add_argument("--hero-provider", choices=("none", "tripo", "meshy", "http", "command"),
                        help="Opt into 3D generation for selected props")
    parser.add_argument("--hero-endpoint", metavar="URL", help="HTTP hero service URL")
    parser.add_argument("--hero-command", metavar="CMD", help="Local generator command, parsed without a shell")
    parser.add_argument("--concept-provider", choices=("none", "gemini", "openai", "http", "command"),
                        help="Style each crop with a brief before sending it to --hero-provider")
    parser.add_argument("--concept-endpoint", metavar="URL", help="HTTP concept service URL")
    parser.add_argument("--concept-command", metavar="CMD", help="Local image editor command, parsed without a shell")
    parser.add_argument("--cloud-heroes", type=int, default=0, metavar="N",
                        help="Send up to N large props to the provider (0 to 12)")
    parser.add_argument("--cloud-uids", nargs="+", default=(), metavar="UID",
                        help="Send only these props, using capture crops or shaded mesh views")
    parser.add_argument("--replace-library-heroes", action="store_true",
                        help="Include props with a fitting library asset in automatic selection")
    parser.add_argument("--godot", help="Godot 4 executable")
    parser.add_argument("--alive", action="store_true", help="Enable style-driven ambient life and interactive props")
    parser.add_argument("--render", action="store_true", help="Capture review cameras using Forward+")
    parser.set_defaults(run=run, parser=parser)


def run(args):
    if args.style is None and args.style_spec is None:
        args.parser.error("Provide --style or --style-spec")
    try:
        result = restyle_world(args.work_dir, args.destination, style=args.style, godot=args.godot,
                               style_spec=args.style_spec,
                               mood=args.mood, project_artwork=args.project_artwork, render=args.render, alive=args.alive,
                               hero_cache=args.hero_cache, hero_provider=args.hero_provider,
                               hero_endpoint=args.hero_endpoint, hero_command=args.hero_command,
                               concept_provider=args.concept_provider, concept_endpoint=args.concept_endpoint,
                               concept_command=args.concept_command,
                               cloud_heroes=args.cloud_heroes, cloud_uids=args.cloud_uids,
                               replace_library_heroes=args.replace_library_heroes)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        args.parser.error(str(exc))
    print(result["review_html"])


def _checkpoint(work, style, mood):
    from .assets import _canonical
    from .bind import binding_fingerprint, validate_contacts
    from .pipeline import _validate_reused_binding

    observation, binding, spec, plan, report, manifest, prior = checkpoint_inputs(work)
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
    # A fresh run without refinement may share a work directory with old rounds.
    refined = not manifest or report.get("refinement") is not None
    meta = (_optional(work, "rounds/r0/meta.json") or {}) if refined else {}
    if report.get("status", "ok") != "ok" or any(row.get("style", origin) != origin for row in (meta, report)):
        raise ValueError("Incomplete checkpoint or inconsistent source style")
    if "binding_sha256" in meta and meta["binding_sha256"] != sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest():
        raise ValueError("Changed checkpoint binding_sha256")
    if "observation_sha256" in meta and meta["observation_sha256"] != refinement_observation_digest(observation):
        raise ValueError("Changed checkpoint observation_sha256")
    for row in (meta, report):
        if "asset_plan_sha256" in row and (not plan or sha256(_canonical(plan)).hexdigest() != row["asset_plan_sha256"]):
            raise ValueError("Missing or changed asset_plan.json")
    summaries = (report.get("refinement"), _optional(work, "rounds/refine_summary.json") if refined else None)
    digests = {s["final_diagnosis"]["geometry_sha256"] for s in summaries
               if s and "geometry_sha256" in s.get("final_diagnosis", {})}
    if len(digests) > 1:
        raise ValueError("Conflicting final geometry digests")
    return observation, binding, spec, plan, next(iter(digests), None), manifest, prior


def _reference(work, scratch, binding, spec, pins, digest, hero_cache=None, *, manifest=None, prior=None, edit=False):
    from ..core.glb import digest as file_digest, geometry_digest
    from ..core.scene import Scene
    from ..creation.restyle import active_theme_pack
    from .assets import replay_asset_plan
    from .author import compile_spec

    origin = binding["style"]
    root = scene_root(work, origin)
    expected = (manifest or {}).get("geometry_sha256")
    if local_file(root, "world.glb", writing=True).exists():
        local_file(root, "world.json")
    else:
        if not expected and (digest or (not edit and textured_style(origin) and pins is None)):
            raise ValueError("Missing accepted creation_build or asset_plan.json for exact replay")
        metadata = local_file(root, "world.json", writing=True)
        with active_theme_pack(prior):
            plan = (replay_asset_plan(pins, spec, binding, source_style=origin, target_style=origin,
                                      hero_cache=hero_cache) if pins is not None else None)
            root = compile_spec(spec, scratch, binding, origin, asset_plan=plan)
        if expected and metadata.exists() and file_digest(metadata) != file_digest(root / "world.json"):
            raise ValueError("Reconstructed geometry digest differs from retained metadata")
    actual = geometry_digest(root, native=False)
    if expected and actual != expected:
        raise ValueError("Accepted geometry digest differs from checkpoint manifest")
    if digest and actual != digest:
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
    from .theme_heroes import check_restyle_diagnostics

    check_restyle_diagnostics(before, after, before)


def _settings(work, scratch, original, candidate, observation, binding, target, reference, scene, mood, theme=None):
    from .compile import build_delivery_settings
    from .looks import theme_lighting
    from .refine_gates import diagnose
    from .theme_heroes import check_replay_contract

    before = diagnose(original, observation, binding, binding["style"], reference=reference, strict_route=True)
    # Accepted swaps have already passed independent rigid attachment checks.
    # Each export has its own vertex ordering because material batching can differ.
    after = diagnose(candidate, observation, target, target["style"], reference=reference,
                     attachment_reference=scene, strict_route=True)
    _check_diagnostics(before, after)
    archived = _optional(work, "delivery_settings.json")
    baseline = read(build_delivery_settings(original, observation, binding, binding["style"],
                                            scratch, strict_route=True, archived_views=(archived or {}).get("views")))
    path = build_delivery_settings(candidate, observation, target, target["style"], scratch,
                                   strict_route=True, archived_views=baseline["views"])
    settings = read(path)
    check_replay_contract(baseline, settings, archived)
    if theme is not None:
        settings.update(theme_lighting(theme), theme_id=theme.id, style_spec_sha256=theme.spec_sha256)
    if mood is not None:
        settings["mood"] = mood
        if textured_style(target["style"]) and (bounds := _interior_bounds(scene, observation)):
            settings.update(interior_bounds=bounds, reflection_probe=True)
    write(path, settings)
    return path


def restyle_world(work_dir: Path | str, destination: Path | str, *, style: str | None = None,
                  style_spec: str | Path | None = None, alive: bool = False,
                  godot: str | None = None, mood: str | None = None,
                  project_artwork: bool = False, render: bool = False, hero_cache: Path | None = None,
                  hero_provider=None, hero_endpoint=None, hero_command=None, cloud_heroes=0,
                  concept_provider=None, concept_endpoint=None, concept_command=None,
                  cloud_uids=(), replace_library_heroes=False) -> dict:
    from ..core.executables import godot_executable
    from ..core.glb import geometry_digest
    from ..core.scene import Scene
    from ..core.telemetry import hero_routes
    from ..creation.restyle import active_theme_pack, assert_geometry_preserved, translate_spec
    from ..delivery.build import deliver
    from ..delivery.review import review
    from .assets import _atomic, procedural_plan, replay_asset_plan
    from .author import _sanitize_anime_lighting, compile_spec, compile_world_spec
    from .compile import attach_alive, build_delivery_settings
    from .looks import lighting_defaults, resolve_theme
    from .theme_heroes import check_theme_provider, restyle_hero_plan

    if type(cloud_heroes) is not int or not 0 <= cloud_heroes <= 12:
        raise ValueError("--cloud-heroes must be an integer between 0 and 12")
    if isinstance(hero_provider, str) and hero_provider in ("", "none"):
        hero_provider = None
    if isinstance(concept_provider, str) and concept_provider in ("", "none"):
        concept_provider = None
    if concept_endpoint is not None or concept_command is not None:
        from ..adapters.concept_providers import validate_concept_options
        name = concept_provider if isinstance(concept_provider, str) else None
        validate_concept_options(name, endpoint=concept_endpoint, command=concept_command)
    if concept_provider is not None and hero_provider is None:
        raise ValueError("--concept-provider requires --hero-provider")
    if isinstance(concept_provider, str):
        from ..adapters.concept_providers import build_concept_provider
        concept_provider = build_concept_provider(concept_provider, endpoint=concept_endpoint, command=concept_command)
    if isinstance(hero_provider, str):
        from ..adapters.hero_providers import build_hero_provider
        hero_provider = build_hero_provider(hero_provider, endpoint=hero_endpoint, command=hero_command,
                                            concept_provider=concept_provider)
    elif concept_provider is not None:
        from ..adapters.concept_providers import ComposedHeroProvider
        hero_provider = ComposedHeroProvider(concept_provider, hero_provider)
    if hero_provider is None and (cloud_heroes or cloud_uids or replace_library_heroes):
        raise ValueError("--cloud-heroes, --cloud-uids and --replace-library-heroes require --hero-provider")
    style, theme = resolve_theme(style, style_spec, infer=None, work_dir=work_dir)
    check_theme_provider(theme, hero_provider)
    if style is None:
        raise ValueError("Provide --style or --style-spec")
    if hero_provider is not None and not textured_style(style):
        raise ValueError("--hero-provider requires genshin, endfield or a style spec")
    if project_artwork and style not in ("genshin", "endfield"):
        raise ValueError(f"--project-artwork requires --style genshin or endfield (got {style!r})")
    work, dest = local_path(work_dir), local_path(destination)
    if dest.is_relative_to(work) or work.is_relative_to(dest):
        raise ValueError("DEST must be disjoint from the source checkpoint")
    if dest.exists():
        raise FileExistsError(f"DEST must be new: {dest}")
    observation, binding, spec, pins, digest, manifest, prior = _checkpoint(work, style, mood)
    origin = binding["style"]
    target = deepcopy(binding)
    target["style"] = style
    if style != origin:
        target["style_reason"] = (f"Restyle from {origin}" if hero_provider is not None
                                  else f"Offline restyle from {origin}")
    grouped = style in MOODS
    hero_count = 0
    replaced = []
    projection = dict(applied=[], skipped=[])
    with publication(dest) as (scratch, _, output):
        if grouped:
            resolved_cache = Path(hero_cache) if hero_cache is not None else work / "hero_cache"
            if hero_provider is not None:
                resolved_cache = local_path(resolved_cache)
                if dest.is_relative_to(resolved_cache) or resolved_cache.is_relative_to(dest):
                    raise ValueError("DEST must be disjoint from the private hero cache")
            original, reference = _reference(work, scratch / "reference", binding, spec, pins, digest, resolved_cache,
                                             manifest=manifest, prior=prior)
            engine = godot_executable(godot)
            with active_theme_pack(theme):
                translated = translate_spec(spec, origin, style, binding, source_theme=prior)
                if origin != style:
                    base = _sanitize_anime_lighting(spec, origin)
                    translated["lighting"] = dict(lighting_defaults(style), sun=base["sun"], lights=base["lights"])
                if hero_provider is not None:
                    plan = restyle_hero_plan(
                        pins, translated, original, observation, binding, work, source_style=origin, target_style=style,
                        theme=theme, hero_provider=hero_provider, cloud_uids=cloud_uids, cloud_heroes=cloud_heroes,
                        replace_library=replace_library_heroes, hero_cache=resolved_cache)
                    replaced = plan.data["replaced_uids"]
                    hero_count = len(plan.sources)
                elif pins is not None:
                    plan = replay_asset_plan(pins, translated, binding, source_style=origin, target_style=style,
                                             hero_cache=resolved_cache)
                    hero_count = len(plan.sources)
                else:
                    needs_plan = textured_style(style) and (style != origin or theme is not None)
                    plan = procedural_plan(target, translated) if needs_plan else None
                candidate = compile_spec(translated, scratch, target, style, asset_plan=plan)
                scene = Scene.load(candidate)
                if replaced:
                    from .author import fixed_uids
                    from .refine_gates import _locked_snapshot
                    from .theme_heroes import check_hero_geometry

                    locked = _locked_snapshot(reference, fixed_uids(reference.instances, binding))
                    check_hero_geometry(reference, scene, replaced, locked)
                else:
                    assert_geometry_preserved(reference, scene)
                if project_artwork:
                    from .projection import project_observed_surfaces
                    projection = project_observed_surfaces(candidate, observation, binding, translated, style=style)
                    if projection["applied"]:
                        scene = Scene.load(candidate)
            settings = _settings(work, scratch, original, candidate, observation, binding, target, reference,
                                 scene, mood, theme)
        else:
            if manifest or digest:
                actual = geometry_digest(scene_root(work, origin), native=True)
                if manifest and actual != manifest["geometry_sha256"]:
                    raise ValueError("Accepted World geometry digest differs from checkpoint manifest")
                if digest and actual != digest:
                    raise ValueError("Accepted World digest differs from the final refinement")
            engine = godot_executable(godot)
            candidate = compile_world_spec(spec, scratch, target, style)
            settings = build_delivery_settings(candidate, observation, target, style, scratch)
        if alive:
            attach_alive(settings, scene if grouped else Scene.load(candidate), candidate, style=style,
                         theme=theme, mood=mood)
        info = dict(style_spec_id=theme.id, style_spec_sha256=theme.spec_sha256) if theme else {}
        report = deliver(candidate, output, style, engine, settings=settings, render=render)
        if hero_provider is not None:
            _atomic(output / "Source" / "restyle_asset_plan.json", plan.document)
            config = read(output / "Source" / "delivery.json")
            config.update(style=style, triangles=report["bake"]["triangles"])
            atomic_write_text(output / "Review.html", review(config, report, hero_plan=plan.data))
            info["hero_routes"] = hero_routes(plan.data)
    return dict(status="ok", source_style=origin, style=style, mood=mood, usage=[], hero_count=hero_count,
                geometry_preserved=grouped and not replaced, route_preserved=grouped, projection=projection,
                delivery=report, review_html=str(dest / "Review.html"), **info)


restyle = restyle_scene = restyle_world
