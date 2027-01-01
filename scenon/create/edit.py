"""Plan one natural-language turn and replay it against a Creation checkpoint."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
from time import monotonic

from ..core.executables import godot_executable
from ..core.json_io import parse, read, write
from ..core.styles import MOODS, textured_style
from . import agent, restyle
from .edit_io import (
    _case_insensitive as _case_insensitive, _disjoint as _disjoint, _paths as _paths,
    _prior_theme as _prior_theme, _snapshot as _snapshot, _stage_inputs as _stage_inputs,
    _write_theme as _write_theme, check_staged_views, publication, save_manifest,
)


def configure(parser):
    parser.add_argument("work_dir", type=Path, metavar="WORK_DIR")
    parser.add_argument("destination", type=Path, metavar="DEST", help="New delivery directory")
    parser.add_argument("--prompt", required=True, help="Natural-language edit or theme instruction")
    parser.add_argument("--style", choices=tuple(MOODS))
    parser.add_argument("--style-spec", metavar="PATH_OR_THEME", help="Local style.json, directory or built-in theme")
    parser.add_argument("--mood", choices=tuple(MOODS["genshin"]))
    parser.add_argument("--work-dir", type=Path, dest="out_work", metavar="OUT_WORK",
                        help="New chained checkpoint (defaults to DEST_work with --skip-deliver)")
    parser.add_argument("--hero-cache", type=Path, help="Private cache for offline hero replay")
    parser.add_argument("--model", help="Codex model for the edit plan")
    parser.add_argument("--godot", help="Godot 4 executable")
    parser.add_argument("--render", action="store_true", help="Capture review cameras using Forward+")
    parser.add_argument("--skip-deliver", action="store_true", help="Save the checkpoint without running Godot")
    parser.set_defaults(run=run, parser=parser)


def run(args):
    try:
        result = edit_world(args.work_dir, args.destination, args.prompt, style=args.style, style_spec=args.style_spec,
                            mood=args.mood, out_work=args.out_work, hero_cache=args.hero_cache, model=args.model,
                            godot=args.godot, render=args.render, skip_deliver=args.skip_deliver)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        args.parser.error(str(exc))
    print(result["scene_dir" if args.skip_deliver else "review_html"])


def _theme_contract():
    from ..creation.construct import PACKS
    keys = {name: sorted(pack.RECIPES) for name, pack in PACKS.items()}
    return f"""Generate style_spec ONLY for requested theme changes. Pure JSON, no paths, albedo, normal or orm.
Required style.json fields: version=1, id matching [a-z0-9][a-z0-9_-]{{1,39}}, nonempty label (<=64 chars),
description (<=500), base_style "genshin" or "endfield" (respect forced style), palette of 3-8 #rrggbb colors.
Optional fields only: guidance (<=2000), role_colors (keys [a-z0-9_]{{1,32}} to colors),
role_materials (up to 64 such keys to base-style material IDs), preserve_pigment_roles (up to 32 such
keys, unique ignoring underscores, to retain authored contrast on tinted or custom maps including heroes),
materials (material_id to object with optional tint_hex color, roughness_scale 0.1..3, metallic_bias -1..1,
normal_scale 0..2.5, tile_m [w,h] each 0.05..20). Use tints for a visible change. Exact IDs: {json.dumps(keys)}.
Both semantic fields require a letter or digit and match adjacent whole UID words or numbers ignoring
case and underscores. For role_materials the longest normalized match wins, then longer spelling, then
alphabetical order, with exact family as fallback. Valid explicit IDs win. Routing affects procedural
parts only and skips glass, unlit and emissive families. Imported heroes retain their material routes.
emissive may have primary_hex, secondary_hex colors and strength 0..3. lighting may have sun [x,y,z] degrees
with sun X negative (-65..-12), Y/Z -360..360, sun_energy 0..2.2, ambient 0.05..0.8, bloom_intensity 0..1,
ink 0..2 and colors sun_color, ambient_color, shadow_tint, outline_color, sky_top, sky_horizon, ground_horizon,
sky_ground. All colors #rrggbb."""


def _edit_prompt(prompt, obs, binding, spec, scene, locked, style, theme, mood, generate):
    from .corridor import open_floor_spots
    from .looks import ORGANIC_PART_GUIDANCE
    objects = {o["uid"]: o for o in binding["objects"]}
    table = []
    for uid, instance in scene.instances.items():
        row = objects.get(uid, {})
        low, high = instance.world_mesh().bounds.round(4).tolist()
        table.append(dict(uid=uid, role=row.get("role", "locked" if uid in locked else "editable"),
                          mount=row.get("mount"), bounds_min=low, bounds_max=high))
    context = dict(style=binding["style"], forced_style=style, theme=theme.id if theme else None, forced_mood=mood,
                   has_ceiling=obs.get("has_ceiling"), floor_bounds=obs.get("floor_bounds"), walk_task=binding.get("walk_task"),
                   objects=table, locked=sorted(locked), relations=binding.get("relations", []), open_floor_spots=open_floor_spots(scene, obs, binding.get("walk_task")))
    compact = json.dumps(spec, separators=(",", ":"))
    if len(compact) > 32000:
        compact = json.dumps(dict(groups=[dict(uid=g["uid"], at=g.get("at", [0, 0, 0]), yaw=g.get("yaw", 0))
                                          for g in spec["groups"]]), separators=(",", ":"))
    return f"""Edit this live Creation world. User instruction: {json.dumps(prompt)}
Return one strict JSON object only: {{"summary":"short description","style_spec":null,"mood":null,"edits":[]}}.
Change only what was requested. Mood may be day, golden or night. Leave unspecified changes null or [].
{_theme_contract() if generate else 'Keep style_spec null.'}
At most 12 sequential atomic edits in metres, Y up, yaw degrees, floor top y=0:
{{"op":"move","uid":"ID","delta":[dx,dy,dz]}}
{{"op":"rotate","uid":"ID","delta_yaw":degrees}}
{{"op":"remove","uid":"ID"}}
{{"op":"upsert","uid":"ID","mount":"floor|object|wall|ceiling","group":{{"uid":"ID","at":[x,y,z],"yaw":0,"parts":[]}}}}
Object mounts need vertical contact. For new mounts include "relation":{{"kind":"support|attach","parent":"ID"}}.
Wall and ceiling mounts must touch their surface or attach to a parent. Outdoors, hang only from an overhead parent.
Use complete groups for additions or replacements. Unique alphanumeric IDs starting with a letter.
Never move, rotate, remove or upsert locked UIDs or drag locked dependents. Attach is bidirectional,
support moves children with parents. Keep mounts flush, preserve relations, avoid collisions and the walk route.
Parts use op, color #rrggbb, family (wood, matte, metal, fabric, foliage, ceramic, glass, emissive),
optional rot XYZ degrees, and local coordinates. box(at,size,r bevel 0..1), loft(at,size,profile [[fraction,sx,sz],...]),
ball(at,radii), rod(a,b,r), pipe(path,r). {ORGANIC_PART_GUIDANCE}
Live scene (takes precedence over reference photos): {json.dumps(context, separators=(',', ':'))}
stage3_spec.json (large scenes show transforms only): {compact}"""


def _parse_plan(raw):
    fence = re.fullmatch(r"```(?:json)?(.*)```", raw.strip(), re.DOTALL | re.IGNORECASE)
    plan = parse(fence[1] if fence else raw)
    json.dumps(plan, allow_nan=False)
    return plan


def _request(message, views, scratch, style, explicit, mood, view_digests, **options):
    from .looks import resolve_theme

    images = views
    if len(images) > 4:
        images = [images[round(i * (len(images) - 1) / 3)] for i in range(4)]
    for attempt in range(2):
        check_staged_views(images, view_digests)
        raw = agent.request(message, images, **options)
        try:
            plan = _parse_plan(raw)
            if not isinstance(plan, dict) or not plan or plan.keys() - {"summary", "mood", "style_spec", "edits"}:
                raise ValueError("Expected an object with only summary, mood, style_spec and edits")
            if not isinstance(plan.get("summary", ""), str):
                raise ValueError("summary must be a string")
            edits = plan.get("edits", [])
            if not isinstance(edits, list) or len(edits) > 12 or not all(isinstance(e, dict) for e in edits):
                raise ValueError("edits must be a list of at most 12 objects")
            if mood is None and plan.get("mood") not in (None, "day", "golden", "night"):
                raise ValueError("mood must be day, golden or night")
            theme = plan.get("style_spec")
            generated, generated_sha = None, None
            if explicit is None and theme is not None:
                if not isinstance(theme, dict):
                    raise ValueError("style_spec must be an object or null")
                materials = theme.get("materials")
                if isinstance(materials, dict) and any(isinstance(v, dict) and {"albedo", "normal", "orm"} & v.keys()
                                                       for v in materials.values()):
                    raise ValueError("Generated themes cannot reference local textures (albedo, normal, orm)")
                path, data = scratch / f"style_{attempt}.json", (json.dumps(theme, indent=2, allow_nan=False) + "\n").encode()
                with path.open("xb") as f:
                    f.write(data)
                generated_sha, (_, generated) = sha256(data).hexdigest(), resolve_theme(style, path, infer=None)
            return plan, generated, generated_sha
        except ValueError as exc:
            if attempt:
                raise
            message += f"\nRepair this response: {raw[:32000]}\nValidation error: {exc}\nReturn corrected JSON only."


def _change(spec, binding, edit, relations, scene):
    from .bind import VALID_MOUNTS, _is_arch_uid
    from .refine import apply_spec_edit

    uid, op = edit["uid"], edit["op"]
    target = deepcopy(binding)
    objects = target["objects"]
    if op == "remove":
        target["objects"] = [o for o in objects if o["uid"] != uid]
        target["relations"] = [r for r in relations if uid not in (r["parent"], r["child"])]
        supported = {r["child"] for r in target["relations"] if r["kind"] == "support"}
        children = sorted({r["child"] for r in relations if r["kind"] == "support" and r["parent"] == uid
                           and r["child"] != uid} - supported)
        if children:
            raise ValueError(f"Cannot remove support parent {uid!r} while supported child(ren) {children} remain")
        if target.get("probe", {}).get("uid") == uid:
            target.pop("probe")
        if not target["objects"]:
            raise ValueError("Cannot remove the last bound object")
    elif op == "upsert":
        group = edit.get("group")
        if not isinstance(group, dict) or not isinstance(group.get("parts"), list):
            raise ValueError("Upsert requires a group with a parts list")
        if group.get("uid", uid) != uid:
            raise ValueError("Group UID must match edit UID")
        obj = next((o for o in objects if o["uid"] == uid), None)
        mount = edit.get("mount", (obj or {}).get("mount") or "floor")
        if not isinstance(mount, str) or mount not in VALID_MOUNTS:
            raise ValueError(f"Invalid mount {mount!r}")
        if obj is None:
            if _is_arch_uid(uid):
                raise ValueError("New props cannot use architectural UIDs")
            objects.append(dict(uid=uid, origin="invented", role="editable", mount=mount))
        elif mount != obj.get("mount"):
            obj["mount"] = mount
            if mount != "object":
                target["relations"] = [r for r in relations if r["kind"] != "support" or r["child"] != uid]
        if "relation" in edit:
            edge = edit["relation"]
            kinds = ("support", "attach") if mount == "object" else ("attach",) if mount in ("wall", "ceiling") else ()
            if (not isinstance(edge, dict) or edge.get("kind") not in kinds
                    or edge.get("child", uid) != uid or edge.get("parent") == uid
                    or edge.get("parent") not in {o["uid"] for o in objects}):
                raise ValueError(f"Invalid support or attach relation for {uid}")
            link = dict(kind=edge["kind"], parent=edge["parent"], child=uid)
            if link not in target.setdefault("relations", []):
                target["relations"].append(link)
    return apply_spec_edit(spec, edit, target["style"], relations=relations, scene=scene), target


def _rebuild_assets(assets, binding, spec, uid):
    """Retain verified bytes for untouched heroes and regenerate the procedural inventory."""
    from ..creation.hero import AssetPlan
    from .assets import procedural_plan

    data = procedural_plan(binding, spec).data
    old = assets.data
    for other in assets.sources:
        if other != uid:
            data["assets"][other] = old["assets"][other]
    data["provider_crop_frames"] = old.get("provider_crop_frames", [])
    return AssetPlan.freeze(data, assets.sources)


def _check_regression(current, after, before):
    from .refine_gates import regression

    if reason := regression(current, after, before):
        raise ValueError(reason)
    for key in ("confirmed_penetrations", "prop_collisions"):
        if added := set(map(tuple, after[key])) - set(map(tuple, current[key])):
            raise ValueError(f"Introduced {key}: {sorted(added)}")


def _bounds(scene, names):
    return {k: obj.world_mesh().bounds.round(5).tolist() for k, obj in scene.instances.items() if k in names}


def _repair_edits(failures, live, binding, options, obs=None):
    from .bind import VALID_MOUNTS
    from .corridor import open_floor_spots
    spots = open_floor_spots(live, obs, binding.get("walk_task"))
    rows = [dict(rejected_edit=edit, attempted_bounds=bounds, current_bounds=_bounds(live, names), open_floor_spots=spots)
            for edit, bounds, names in failures.values()]
    message = f"""Repair only these rejected edits. Return strict JSON {{"edits":[...]}} with at most one
correction per failure, keeping op, uid, valid mount and design. Omit edits you cannot fix.
World AABBs are [min,max] XYZ in metres, Y up. Leave clear space beyond obstacle bounds.
Use absolute group.at for upserts or delta from current bounds for moves. Seat floor props at y=0.
{json.dumps(rows)}"""
    try:
        plan = _parse_plan(agent.request(message, [], **options))
    except (ValueError, RuntimeError, OSError):
        return []
    if not isinstance(plan, dict) or plan.keys() != {"edits"} or not isinstance(plan["edits"], list):
        return []
    # Match each response once. Omitted, unrelated and malformed edits cannot erase failures.
    matched = {}
    mounts = {obj["uid"]: obj.get("mount") for obj in binding["objects"]}
    for edit in plan["edits"][:12]:
        if not isinstance(edit, dict):
            continue
        for i, (old, _, _) in failures.items():
            if i in matched or any(edit.get(k) != old.get(k) for k in ("op", "uid")):
                continue
            if edit.get("op") == "upsert" and isinstance(edit.get("uid"), str):
                mount = old.get("mount", mounts.get(edit["uid"], "floor"))
                if isinstance(mount, str) and mount in VALID_MOUNTS:
                    if edit.get("mount", mount) != mount:
                        continue
                    if "mount" in old:
                        edit["mount"] = mount
                elif "mount" not in old and "mount" in edit:
                    continue
                if isinstance(old.get("group"), dict) and isinstance(edit.get("group"), dict):
                    edit = dict(edit, group={**old["group"], **{k: edit["group"][k] for k in ("at", "yaw")
                                                                if k in edit["group"]}})
                elif isinstance(old.get("group"), dict):
                    continue
            matched[i] = edit
            break
    return sorted(matched.items())


def _compile_candidate(candidate, directory, target, plan, obs, edit):
    from ..core.scene import Scene
    from . import batch_author
    from .author import compile_spec

    style, uid = target["style"], edit["uid"]
    path = compile_spec(candidate, directory, target, style, asset_plan=plan)
    scene = Scene.load(path)
    if edit["op"] == "upsert" and style in MOODS and any(
            o["uid"] == uid and o.get("mount") == "floor" for o in target["objects"]):
        # Only this group is movable. All other meshes remain collision obstacles.
        group = next(g for g in candidate["groups"] if g["uid"] == uid)
        seated, lifts = batch_author.seat_shallow_floor_dips({"groups": [group]}, scene, obs, target)
        if uid in lifts:
            group["at"] = seated["groups"][0]["at"]
            edit["group"] = dict(edit["group"], at=group["at"])
            path = compile_spec(candidate, directory, target, style, asset_plan=plan)
            scene = Scene.load(path)
    return path, scene


def _apply(edits, scratch, obs, source, spec, assets, original, reference, locked, report, repairs, options):
    from ..core.scene import Scene
    from ..creation.restyle import assert_geometry_preserved
    from .author import compile_spec, validate_ground_mounts
    from .bind import _dependent_closure, sanitize_uid
    from .refine_gates import _locked_snapshot, _locked_unchanged, check_edit_permission, diagnose
    from .seating import valid_raw_uid

    style = report["style"]
    binding = dict(source, style=style)
    snap = _locked_snapshot(reference, locked)
    root = compile_spec(spec, scratch, binding, style, asset_plan=assets)
    base = Scene.load(root)
    # Toon and Ink cannot replay textured pins from a saved checkpoint. Only
    # unlocked imports may switch to their authored procedural fallback.
    fallback = {uid for uid, obj in reference.instances.items() if not textured_style(style) and uid not in locked
                and any(p.material.get("projection") == "imported" for p in obj.parts.values())}

    def preserved(scene):
        return Scene(instances={k: v for k, v in scene.instances.items() if k not in fallback})

    assert_geometry_preserved(preserved(reference), preserved(base))
    if not edits and not fallback:
        return root, spec, binding, assets
    before = current = diagnose(original, obs, source, source["style"], reference=reference, strict_route=True)
    if fallback:
        validate_ground_mounts(base, binding, compiled=True)
        current = diagnose(root, obs, binding, style, reference=reference, attachment_reference=base, strict_route=True)
        _check_regression(before, current, before)
    failures, superseded, live = {}, {}, base
    mounted = {o["uid"] for o in binding["objects"] if o.get("edit_origin") == "invented"}
    for attempt in range(repairs + 1):
        pending = enumerate(edits) if not attempt else _repair_edits(failures, live, binding, options, obs)
        if not pending:
            break
        for i, raw in pending:
            directory = scratch / f"{attempt}-{i}"
            scene = None
            try:
                op, uid = raw.get("op"), raw.get("uid")
                if op not in ("move", "rotate", "upsert", "remove") or not valid_raw_uid(uid):
                    raise ValueError("Invalid edit operation or UID")
                uid = sanitize_uid(uid).rstrip("_")
                edit = dict(raw, uid=uid)
                relations = binding.get("relations", [])
                # Rotation uses the same protected dependency closure as movement.
                allowed, reason = check_edit_permission(dict(edit, op="move") if op == "rotate" else edit, locked, relations)
                if not allowed:
                    report["refused_edits"].append(dict(edit, reason=reason))
                    continue
                if raw["uid"] != uid and (op != "upsert" or any(g["uid"] == uid for g in spec["groups"])):
                    raise ValueError("Existing UIDs must match exactly")
                if op == "upsert":
                    if any(g["uid"] != uid and g["uid"].lower() == uid.lower() for g in spec["groups"]):
                        raise ValueError(f"Ambiguous UID {uid}")
                    if isinstance(edit.get("group"), dict) and edit["group"].get("uid") == raw["uid"]:
                        edit["group"] = dict(edit["group"], uid=uid)
                candidate, target = _change(spec, binding, edit, relations, live)
                plan = assets
                if assets and op in ("remove", "upsert"):
                    plan = _rebuild_assets(assets, target, candidate, uid)
                path, scene = _compile_candidate(candidate, directory, target, plan, obs, edit)
                ok, reason = _locked_unchanged(snap, scene)
                if not ok:
                    raise ValueError(reason)
                required = mounted | {uid} if op == "upsert" else mounted
                if op in ("move", "rotate"):
                    moved = _dependent_closure(uid, relations)
                    required = mounted | {o["uid"] for o in target["objects"]
                                          if o["uid"] in moved and o.get("mount") in ("wall", "ceiling")}
                validate_ground_mounts(scene, target, compiled=True, required_mounts=required, observation=obs)
                after = diagnose(path, obs, target, style, reference=reference, attachment_reference=live,
                                 reference_relations=relations, strict_route=True, required_mounts=required)
                _check_regression(current, after, before)
            except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as exc:
                names = set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", str(exc)))
                if isinstance(uid, str):
                    names.add(uid)
                bounds = _bounds(scene, names) if scene and attempt < repairs else {}
                failures[i] = dict(raw, reason=str(exc)), bounds, names
                continue
            root, spec, binding, assets, current, live = path, candidate, target, plan, after, scene
            mounted = required
            failures.pop(i, None)
            for stale in [k for k, (old, _, _) in failures.items()
                          if k < i and valid_raw_uid(old.get("uid")) and sanitize_uid(old["uid"]).rstrip("_") == uid]:
                superseded[stale] = failures.pop(stale)[0]
            report["applied_edits"].append(edit)
        if not failures:
            break
    final_rejected = {**superseded, **{k: edit for k, (edit, _, _) in failures.items()}}
    report["rejected_edits"].extend(final_rejected[k] for k in sorted(final_rejected))
    return root, spec, binding, assets


def _settings(archived, stage, obs, binding, theme, mood):
    from ..core.scene import Scene
    from .compile import attach_alive, build_delivery_settings
    from .looks import theme_lighting

    root, style = stage / "creation_build", binding["style"]
    path = build_delivery_settings(root, obs, binding, style, stage, strict_route=True, archived_views=archived.get("views"))
    settings = read(path)
    if theme:
        settings.update(theme_lighting(theme))
    if mood:
        settings["mood"] = mood
    if textured_style(style) and obs.get("has_ceiling") and (bounds := restyle._interior_bounds(Scene.load(root), obs)):
        settings.update(interior_bounds=bounds, reflection_probe=True)
    write(path, settings)
    if archived.get("alive"):
        attach_alive(path, Scene.load(root), root, style=style, theme=theme, mood=mood)
    return path


def _save_assets(stage, binding, assets, cache, pins):
    from .assets import CLOUD, _cached, _canonical

    data = assets.data
    for key in ("accepted", "reference"):
        data.pop(key, None)
    data["binding_sha256"] = sha256(_canonical(binding)).hexdigest()
    for row in data["assets"].values():
        if row["route"] == CLOUD:
            raw, _ = _cached(cache, row["asset_id"], row["cache_hashes"], copy_to=stage / "hero_cache")
            if sha256(raw).hexdigest() != row["source_sha256"]:
                raise ValueError("Changed hero source")
    write(stage / "asset_plan.json", data)


def _save_checkpoint(stage, out, obs, binding, spec, views, assets, cache, pins, theme,
                     accepted_geometry, view_digests=None, theme_sha=None):
    from .bind import binding_fingerprint
    from .pipeline import _validate_reused_binding

    if views:
        (stage / "views").mkdir()
        obs["views_dir"] = str(out / "views")
        for file in views:
            _snapshot(file, stage / "views" / file.name, limit=8 << 20,
                      expected_sha256=(view_digests or {}).get(file.name))
        for view in obs["key_views"]:
            if view.get("image"):
                view["image"] = str(out / "views" / Path(view["image"]).name)
    # Stage 2 replay accepts only observed/inferred provenance strings.
    for obj in binding["objects"]:
        if obj.get("origin") == "invented":
            obj.update(origin="inferred", edit_origin="invented")
    _validate_reused_binding(binding)
    if "t_canon" in obs and "partition" in obs:
        binding["calibration_sha256"] = obs.get("calibration_sha256")
        binding["binding_sha256"] = binding_fingerprint(binding, obs)
    write(stage / "stage1_observation.json", obs)
    write(stage / "stage2_binding.json", binding)
    write(stage / "stage3_spec.json", spec)
    report = dict(status="ok", style=binding["style"])
    if assets:
        _save_assets(stage, binding, assets, cache, pins)
    if theme:
        _write_theme(stage, theme, expected_sha256=theme_sha)
    alive = read(stage / "delivery_settings.json").get("alive", False)
    save_manifest(stage, obs, binding, spec, theme, alive, report, location=out, view_digests=view_digests,
                  asset_plan_used=assets is not None, accepted_geometry=accepted_geometry)
    write(stage / "create_report.json", report)


def edit_world(work_dir, destination, prompt, *, style=None, style_spec=None, mood=None, out_work=None,
               hero_cache=None, model=None, godot=None, render=False, skip_deliver=False, runner=None, usage=None,
               max_edit_repairs: int | None = None) -> dict:
    """Apply a single edit plan, returning accepted operations and per-operation failures."""
    from ..core.glb import geometry_digest
    from ..creation.observe import Capture
    from ..creation.restyle import active_theme_pack, translate_spec
    from ..delivery.build import deliver
    from ..delivery.review import attach_edit_comparison
    from .assets import procedural_plan, replay_asset_plan
    from .author import _sanitize_anime_lighting
    from .frame import verified_views
    from .looks import lighting_defaults, resolve_theme
    from .refine_gates import _locked_and_relations

    start = monotonic()
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Expected a non-empty edit prompt")
    work, dest, out, cache = _paths(work_dir, destination, out_work, skip_deliver, hero_cache)
    if max_edit_repairs is None:
        max_edit_repairs = 1 if runner is None else 0
    if type(max_edit_repairs) is not int or max_edit_repairs not in (0, 1):
        raise ValueError("max_edit_repairs must be 0 or 1")
    if (style is not None and style not in MOODS) or mood not in (None, "day", "golden", "night"):
        raise ValueError("Invalid Creation style or mood")
    style, explicit = resolve_theme(style, style_spec, infer=None, work_dir=work)
    obs, binding, spec, pins, digest, manifest, prior = restyle._checkpoint(work, style or "genshin", mood)
    origin = binding["style"]
    if manifest is None and explicit is None and style in (None, origin):
        prior = _prior_theme(work, pins=pins)
    # An explicit Genshin selection returns to stock. Ordinary edits inherit the saved theme.
    inherit_theme = style is None or (prior and style == prior.base_style == "endfield")
    theme = explicit or (prior if inherit_theme else None)
    archived = restyle._optional(work, "delivery_settings.json") or {}
    metadata = manifest or restyle._optional(work, "create_report.json") or {}
    archived["alive"] = metadata.get("alive", archived.get("alive", "atmosphere" in archived))
    report = dict(status="ok", prompt=prompt, source_style=origin, usage=usage if usage is not None else [],
                  applied_edits=[], refused_edits=[], rejected_edits=[], delivery=None, review_html=None,
                  out_work=str(out) if out else None, scene_dir=str(out / "creation_build" if out else dest / "Source"))
    with publication(None if skip_deliver else dest, out) as (scratch, stage, delivery):
        views, theme, view_digests, theme_sha = _stage_inputs(work, scratch, theme, obs, manifest)
        if views and obs.get("capture_dir") and (Path(obs["capture_dir"]) / "transforms.json").is_file():
            relocated = [dict(v, image=str(p)) for v, p in zip(obs["key_views"], views, strict=True)]
            verified_views(dict(obs, key_views=relocated), Capture(obs["capture_dir"], load_sparse=False), scratch)
        original, reference = restyle._reference(work, scratch / "source", binding, spec, pins, digest, cache,
                                                 manifest=manifest, prior=prior, edit=True)
        engine = None if skip_deliver else godot_executable(godot)
        locked, _, _ = _locked_and_relations(reference, binding)
        message = _edit_prompt(prompt, obs, binding, spec, reference, locked, style, theme, mood,
                               explicit is None and style not in ("toon", "ink"))
        options = dict(model=model, runner=runner, usage=report["usage"])
        plan, generated, gen_sha = _request(message, views, scratch, style, explicit, mood, view_digests, **options)
        if generated:
            theme, theme_sha = generated, gen_sha
        style = style or (theme.base_style if theme else origin)
        mood = mood or plan.get("mood")
        same = (theme.spec_sha256 == prior.spec_sha256) if (theme and prior) else (not theme and not prior and style == origin)
        if not mood:
            inherited = archived.get("mood") if same else None
            mood = inherited if isinstance(inherited, str) and inherited in MOODS[style] else ("day" if theme else None)
        report.update(summary=plan.get("summary", ""), style=style, mood=mood, style_spec_id=theme.id if theme else None,
                      style_spec_sha256=theme.spec_sha256 if theme else None)
        with active_theme_pack(theme):
            # Even themes without explicit rules can change the treatment of artwork.
            if (not same or any(t and (t.role_materials or t.preserve_pigment_roles) for t in (prior, theme))
                    or any("_translated_color" in part or "_translated_material" in part
                           for group in spec["groups"] for part in group["parts"])):
                spec = translate_spec(spec, origin, style, binding, source_theme=prior)
            if style != origin:
                light = _sanitize_anime_lighting(spec, origin)
                spec["lighting"] = dict(lighting_defaults(style), sun=light["sun"], lights=light["lights"])
            assets = None
            if pins is not None and textured_style(style):
                assets = replay_asset_plan(pins, spec, binding, source_style=origin, target_style=style, hero_cache=cache)
            elif textured_style(style) and (theme or style != origin):
                assets = procedural_plan(dict(binding, style=style), spec)
            root, spec, target, assets = _apply(plan.get("edits", []), scratch, obs, binding, spec, assets,
                                                 original, reference, locked, report, max_edit_repairs, options)
            root.rename(stage / "creation_build")
        build = stage / "creation_build"
        accepted = geometry_digest(build, native=False)
        settings = _settings(archived, stage, obs, target, theme, mood)
        if delivery:
            report["delivery"] = deliver(build, delivery, style, engine, settings=settings, render=render)
            if geometry_digest(build, native=False) != accepted:
                raise ValueError("Accepted geometry digest changed during delivery")
            report["review_html"] = str(dest / "Review.html")
            if generated:
                _snapshot(Path(generated.source_path), delivery / "style.json", expected_sha256=theme_sha)
        if out:
            _save_checkpoint(stage, out, obs, target, spec, views, assets, cache, pins, theme,
                             accepted_geometry=accepted, view_digests=view_digests, theme_sha=theme_sha)
        report["elapsed_s"] = round(monotonic() - start, 3)
        if delivery:
            attach_edit_comparison(delivery, work, report, stage_dir=stage if out else None)
            write(delivery / "edit_report.json", report)
        if out:
            write(stage / "edit_report.json", report)
    return report
