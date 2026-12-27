"""Codex authoring and compilation of World and Creation specs."""
from collections.abc import Iterable
from contextlib import nullcontext
import json
import math
from pathlib import Path

import numpy as np

from ..core.json_io import write
from ..core.scene import Scene
from ..core.styles import WORLD_STYLE_MAP, get_profile
from ..creation.construct import World as CreationWorld
from ..world.validation import validate as validate_world_doc
from ..world.world import DESIGN_KEYS, compile_world
from . import agent, batch_author
from .bind import VALID_RELATIONS, _is_arch_uid, _is_floor_uid, sanitize_uid, validate_contacts
from .looks import (
    ENDFIELD_LIGHTING, GENSHIN_LIGHTING, STYLE_GUIDANCE, _anime_author_prompt, _compact_anchors,
    _finite_number, _grounded_context_lines, _hex6, _world_author_prompt, lighting_defaults,
)
from .seating import TOL, _iter_relations, _world_geometry, valid_raw_uid

FIXED_ROLES = frozenset({"locked", "static"})


def fixed_uids(scene_ids: Iterable[str], binding: dict) -> set[str]:
    """Explicitly editable objects override architectural name heuristics."""
    raw_roles = {obj["uid"]: obj["role"] for obj in binding["objects"]
                 if isinstance(obj, dict) and valid_raw_uid(obj.get("uid"))}
    canon_roles = {sanitize_uid(uid): role for uid, role in raw_roles.items()}
    primary, fallback = (raw_roles, canon_roles) if binding.get("style") in WORLD_STYLE_MAP else (canon_roles, raw_roles)
    return {
        uid for uid in scene_ids
        if (role := primary.get(uid, fallback.get(uid))) in FIXED_ROLES
        or (role != "editable" and _is_arch_uid(uid))
    }


def _sanitize_world_doc(doc: dict, binding: dict) -> dict:
    """Clean minor deterministic formatting slips before strict World validation."""
    out = json.loads(json.dumps(doc))
    room = out.setdefault("room", {})
    assets = room.setdefault("assets", {})
    instances = room.setdefault("instances", [])
    items = out.setdefault("items", [])

    # Drop any unused assets automatically so validation stays focused on real errors.
    used_assets = {inst.get("asset") for inst in instances if isinstance(inst, dict)}
    for name in list(assets):
        if name not in used_assets:
            del assets[name]

    # Normalize hex colors and ensure movable items satisfy validation's pitch requirement.
    inst_by_id = {inst["id"]: inst for inst in instances if isinstance(inst, dict) and "id" in inst}
    fixed = fixed_uids(inst_by_id, binding)
    items = [uid for uid in dict.fromkeys(items) if uid in inst_by_id and uid not in fixed]
    if not items:
        items = [uid for uid in inst_by_id if uid and uid not in fixed][:1]
    out["items"] = items

    for name, asset in assets.items():
        if not isinstance(asset, dict):
            continue
        for part in asset.get("parts", []):
            if isinstance(part, dict) and "color" in part:
                part["color"] = _hex6(part["color"])
        surf = asset.get("surface")
        if isinstance(surf, dict) and "emission" in surf:
            surf["emission"] = _hex6(surf["emission"])

    for uid in items:
        aname = inst_by_id[uid]["asset"]
        asset = assets.get(aname)
        if isinstance(asset, dict):
            asset.setdefault("pitch", 0.035)
            surf = asset.setdefault("surface", {})
            surf["collision"] = True

    rig = out.setdefault("rig", {})
    lights = rig.setdefault("lights", [])
    valid_lights = [row for row in lights if isinstance(row, list) and len(row) == 7]
    for row in valid_lights:
        row[2] = _hex6(row[2], "#fff4df").lstrip("#")
    # Preserve relative key/fill ratios if an author emits Blender-wattage energies (e.g. 100W) instead of Godot units.
    energies = [float(row[3]) for row in valid_lights if isinstance(row[3], (int, float)) and row[3] > 0]
    if energies and max(energies) > 12.0:
        scale = 5.0 / max(energies)
        for row in valid_lights:
            if isinstance(row[3], (int, float)) and row[3] > 0:
                row[3] = round(max(0.3, float(row[3]) * scale), 2)

    return out


def _finite_float(val, name):
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ValueError(f"{name} must be a number")
    try:
        number = float(val)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _finite_vec(val, n, name):
    if not isinstance(val, (list, tuple)) or len(val) != n:
        raise ValueError(f"{name} must have {n} coordinates")
    return [_finite_float(v, name) for v in val]


def _add_part(world, raw_uid, uid, part, style, textured):
    if not isinstance(part, dict):
        raise ValueError(f"Invalid part in {uid}")
    op = str(part.get("op", "")).lower()
    if op not in ("box", "loft", "ball", "rod", "pipe"):
        raise ValueError(f"Unsupported anime part op {op!r} in {uid}")
    color = _hex6(part.get("color", "#b8afa2"))
    family, _, material_id = batch_author.resolve_part_material(part, style if textured else None, raw_uid, uid)
    rot = part.get("rot")
    rotation = tuple(map(math.radians, _finite_vec(rot, 3, "rot"))) if rot is not None else ()

    # Rotate around the part center, or the centroid of the rod/pipe vertices.
    if op == "rod":
        points = [_finite_vec(part[k], 3, k) for k in ("a", "b")]
    elif op == "pipe":
        if not isinstance(part["path"], (list, tuple)) or len(part["path"]) < 2:
            raise ValueError("path needs at least two points")
        points = [_finite_vec(pt, 3, "path") for pt in part["path"]]
    else:
        points = [_finite_vec(part.get("at", [0, 0, 0]), 3, "at")]
    transform = nullcontext()
    if any(rotation):
        pivot = np.mean(points, axis=0)
        transform = world.local(at=pivot, rotate=rotation)
        points = (np.asarray(points) - pivot).tolist()

    with transform:
        if op in ("rod", "pipe"):
            r = max(.005, _finite_float(part.get("r", part.get("radius", .025)), "r"))
            segments = part.get("segments", 10) if op == "rod" else 10
            n = int(np.clip(_finite_float(part.get("n", segments), "n"), 4, 24 if op == "rod" else 20))
            if op == "rod":
                world.rod(*points, r, color, family, n=n, material_id=material_id)
            else:
                corners = max(0., _finite_float(part.get("corners", .05), "corners"))
                world.pipe(points, r, color, family, corners=corners, n=n, material_id=material_id)
        elif op == "ball":
            rad = part.get("radii", part.get("radius", [.15] * 3))
            radii = _finite_vec([rad] * 3 if isinstance(rad, (int, float)) else rad, 3, "radii")
            sub = int(np.clip(_finite_float(part.get("subdivisions", 1), "subdivisions"), 1, 3))
            world.ball(points[0], [max(.01, v) for v in radii], color, family, subdivisions=sub, material_id=material_id)
        else:
            size = [max(.01, v) for v in _finite_vec(part["size"], 3, "size")]
            axis = str(part.get("axis", "y")).lower()
            axis = axis if axis in ("x", "y", "z") else "y"
            r = _finite_float(part.get("r", 0. if op == "box" else 1.), "r")
            if op == "box":
                world.box(points[0], size, color, family, r=np.clip(r, 0., 1.), axis=axis, material_id=material_id)
            else:
                rows = (_finite_vec(row, 3, "profile") for row in part["profile"])
                profile = [[t, max(.02, a), max(.02, b)] for t, a, b in rows]
                shift = _finite_vec(part.get("shift", [0, 0]), 2, "shift") if axis == "y" else (0., 0.)
                world.loft(points[0], size, profile, color, family, r=np.clip(r, .05, 1.),
                           axis=axis, shift=shift, material_id=material_id)


def compile_anime_spec(spec: dict, scene_dir: Path, binding: dict, style: str, *,
                       asset_plan=None, check_contacts: bool = True) -> dict:
    """Compile a declarative Creation JSON spec through scenon.creation.construct.World."""
    if not isinstance(spec, dict) or not isinstance(spec.get("groups"), list) or not spec["groups"]:
        raise ValueError("Anime spec must contain a nonempty 'groups' list")

    bound_by_uid = {sanitize_uid(o["uid"]): o for o in binding["objects"]
                    if isinstance(o, dict) and valid_raw_uid(o.get("uid"))}
    profile = get_profile(style)
    world = CreationWorld(style=style)

    for idx, g in enumerate(spec["groups"]):
        raw_uid = g.get("uid") if isinstance(g, dict) else None
        if not valid_raw_uid(raw_uid):
            raise ValueError(f"Invalid group at index {idx}: missing or invalid uid")
        uid = sanitize_uid(raw_uid)
        try:
            at = _finite_vec(g.get("at", [0, 0, 0]), 3, "at")
            yaw_rad = math.radians(_finite_float(g.get("yaw", 0.), "yaw"))
            pattern = g.get("pattern", profile.default_pattern)
            if type(pattern) is not int:
                raise ValueError("pattern must be an integer")
            pattern = int(np.clip(_finite_float(pattern, "pattern"), -1, 3))
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            raise ValueError(f"Invalid group {uid}: {batch_author.safe_error_text(exc)}") from exc
        bound = bound_by_uid.get(uid)
        if bound and bound.get("origin") == "observed" and bound.get("evidence"):
            origin, evidence = "observed", list(bound["evidence"])
        else:
            origin, evidence = "inferred", []
        collider = True if bound and bound.get("role") == "editable" else bool(g.get("collider", True))
        shadow = bool(g.get("shadow", True))
        parts = g.get("parts") or []
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"Group {uid} has no parts")

        with world.group(uid, at=at, yaw=yaw_rad, origin=origin, evidence=evidence,
                         collider=collider, shadow=shadow, pattern=pattern):
            try:
                for part in parts:
                    _add_part(world, raw_uid, uid, part, style, profile.textured)
            except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
                msg = batch_author.safe_error_text(exc)
                if msg.startswith(("Unsupported anime part op ", f"Invalid part in {uid}")):
                    raise
                raise ValueError(f"Invalid part in {uid}: {msg}") from exc

    if check_contacts and profile.strict_gates:
        validate_contacts({"relations": _relations_for_contact_validation(binding, world.objects, ())}, world.objects)
    return world.save(scene_dir, asset_plan=asset_plan, **_sanitize_anime_lighting(spec, style))


def _sanitize_anime_lighting(spec: dict, style: str) -> dict:
    raw_light = spec.get("lighting") if isinstance(spec.get("lighting"), dict) else {}
    lights = []
    rows = raw_light.get("lights")
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("at"), list) and len(row["at"]) == 3:
            lights.append(
                {
                    "at": [_finite_number(v, 0.0) for v in row["at"]],
                    "color": _hex6(row.get("color", "fff3dc")).lstrip("#"),
                    "energy": _finite_number(row.get("energy"), 1.1, lo=0.0),
                    "range": _finite_number(row.get("range"), 7.0, 0.5, 30.0),
                    "shadow": bool(row.get("shadow", False)),
                    "size": _finite_number(row.get("size"), 0.35, 0.0, 4.0),
                    "attenuation": 1.35,
                }
            )
    # Scale the whole rig together to preserve key/fill ratios.
    energies = [light["energy"] for light in lights if light["energy"] > 0]
    if energies:
        peak = max(energies)
        rel_sum = sum(e / peak for e in energies)
        target_peak = min(peak, 1.4, 3.2 / rel_sum)
        # Account for a possible last-bit overshoot while keeping a single scale.
        if target_peak < peak or sum(energies) > 3.2:
            while sum((e / peak) * target_peak for e in energies) > 3.2:
                target_peak = math.nextafter(target_peak, 0.0)
            for light in lights:
                if light["energy"] > 0:
                    light["energy"] = (light["energy"] / peak) * target_peak

    profile = get_profile(style)
    textured = profile.textured
    defaults = lighting_defaults(style)
    default_sun = defaults["sun"]
    sun = raw_light.get("sun")
    if not isinstance(sun, list) or len(sun) != 3:
        sun = default_sun
    def color(key):
        value = _hex6(raw_light.get(key, defaults[key])).lstrip("#")
        return value.upper() if profile.uppercase_lighting else value

    extras = {}
    if textured:
        for key in ("sky_top", "sky_horizon", "ground_horizon", "sky_ground", "shadow_tint", "outline_color"):
            extras[key] = color(key)
        extras["bloom_intensity"] = _finite_number(raw_light.get("bloom_intensity"), defaults["bloom_intensity"], 0., 1.)
    else:
        extras["window_glow"] = _finite_number(raw_light.get("window_glow"), .85, 0., 1.1)
        extras["background"] = _hex6(raw_light.get("background", "cde0f5")).lstrip("#")
    return {
        **extras,
        "sun": [_finite_number(v, default) for v, default in zip(sun, default_sun)],
        "sun_energy": _finite_number(raw_light.get("sun_energy"), defaults["sun_energy"], 0., 2.2 if textured else 1.15),
        "sun_color": color("sun_color"),
        "ambient": _finite_number(raw_light.get("ambient"), defaults["ambient"], .05, .38),
        "ambient_color": color("ambient_color"),
        "ink": _finite_number(raw_light.get("ink"), defaults["ink"], 0., 2.),
        "lights": lights,
    }


def compile_world_spec(doc: dict, work_dir: Path, binding: dict, style: str) -> Path:
    """Validate and compile ONLY the requested World style (LowPoly OR Voxel)."""
    cleaned = _sanitize_world_doc(doc, binding)
    validate_world_doc(cleaned)
    native = WORLD_STYLE_MAP[style]
    world_root = Path(work_dir) / "world_build"
    effective = world_root / "effective"
    effective.mkdir(parents=True, exist_ok=True)
    for key in DESIGN_KEYS:
        write(effective / f"{key}.json", cleaned[key])
    compile_world(effective / "room.json", [], effective, world_root, styles=(native,))
    return world_root / native


def compile_spec(spec: dict, target_work: Path, binding: dict, style: str, *,
                 asset_plan=None, check_contacts: bool = True) -> Path:
    """Compile either a World (lowpoly/voxel) or Creation (ink/toon/genshin/endfield) spec into target_work."""
    if style in WORLD_STYLE_MAP:
        return compile_world_spec(spec, target_work, binding, style)
    scene_dir = Path(target_work) / "creation_build"
    compile_anime_spec(spec, scene_dir, binding, style, asset_plan=asset_plan, check_contacts=check_contacts)
    return scene_dir


def validate_strict_geometry(scene, binding):
    """Apply the same structural checks to fresh, cached and resolved scenes."""
    from .geometry import validate_genshin_geometry, validate_locked_collisions
    errors: list[str] = []
    try:
        validate_genshin_geometry(scene, binding)
    except ValueError as exc:
        errors.append(str(exc))
    try:
        validate_locked_collisions(scene, binding, fixed_uids(scene.instances, binding))
    except ValueError as exc:
        errors.append(str(exc))
    if errors:
        raise ValueError("\n".join(errors))


def _mount_relations(binding, instances, raw_to_inst, canon_owned, bounds, pending_required):
    # A second sanitization can strip a truncated trailing underscore. Never
    # use an ambiguous alias to choose between two distinct compiled groups.
    aliases = {}
    for uid in filter(valid_raw_uid, instances):
        for alias in {uid, sanitize_uid(uid)}:
            aliases.setdefault(alias, set()).add(uid)
    canon_to_inst = {canon: next(iter(uids)) for canon, uids in aliases.items() if len(uids) == 1}
    owned_instances = {v for v in raw_to_inst.values() if v is not None}

    def endpoint(token):
        if token in raw_to_inst:
            return raw_to_inst[token]
        if token in canon_owned:
            return canon_owned[token]
        if token in instances:
            return token
        if valid_raw_uid(token):
            key = sanitize_uid(token)
            candidate = canon_to_inst.get(key)
            return None if key in canon_owned or candidate in owned_instances else candidate

    def is_pending(raw, partner, uid):
        if not pending_required or partner is not None or not valid_raw_uid(raw):
            return False
        # Match endpoint's raw binding precedence without re-sanitizing a canonical ID.
        canon = sanitize_uid(raw) if raw in raw_to_inst else raw
        return canon != uid and canon in pending_required and not _is_floor_uid(canon)

    declared = set()
    valid_support, valid_coupled = set(), set()
    pending_support, pending_partners = set(), set()
    for edge in _iter_relations(binding):
        kind = edge["kind"]
        if kind not in VALID_RELATIONS:
            continue
        raw_parent, raw_child = edge["parent"], edge["child"]
        parent, child = endpoint(raw_parent), endpoint(raw_child)
        parent_floor = _is_floor_uid(raw_parent) or _is_floor_uid(parent)
        child_floor = _is_floor_uid(raw_child) or _is_floor_uid(child)
        if parent_floor or child_floor:
            if parent_floor and not child_floor and child in instances:
                declared.add(child)
            elif child_floor and not parent_floor and kind in ("attach", "contact") and parent in instances:
                declared.add(parent)
            continue
        if kind == "support":
            if child in instances:
                declared.add(child)
                if parent != child and bounds.get(parent) is not None:
                    valid_support.add(child)
                elif is_pending(raw_parent, parent, child):
                    pending_support.add(child)
                    pending_partners.add(child)
            continue
        # Keep the declaration even when the authored scene omitted one partner.
        if raw_parent != raw_child:
            for uid, partner, raw in ((parent, child, raw_child), (child, parent, raw_parent)):
                if uid in instances:
                    declared.add(uid)
                    if partner != uid and bounds.get(partner) is not None:
                        valid_coupled.add(uid)
                    elif is_pending(raw, partner, uid):
                        pending_partners.add(uid)
    # Only directed support can justify raising an explicit floor mount.
    return valid_support | pending_support, declared - valid_support - valid_coupled - pending_partners


def validate_ground_mounts(scene, binding, *, max_float_m: float = 0.05, compiled: bool = False,
                           pending_required: Iterable[str] = ()):
    """Check ground mounts, allowing raw instance IDs only in handcrafted scenes."""
    instances = getattr(scene, "instances", None)
    objects = binding.get("objects") if isinstance(binding, dict) else None
    if not isinstance(instances, dict) or not isinstance(objects, list):
        return
    bindings = [(o, sanitize_uid(o["uid"])) for o in objects if isinstance(o, dict) and valid_raw_uid(o.get("uid"))]
    # Even omitted objects reserve their canonical IDs against raw or alias matches.
    canon_owned = dict.fromkeys(canon for _, canon in bindings)
    raw_to_inst, mounted = {}, []
    for obj, canon in bindings:
        raw = obj["uid"]
        inst = canon if canon in instances else None
        if inst is None and not compiled and raw in instances and raw not in canon_owned:
            inst = raw
        raw_to_inst[raw] = inst
        canon_owned[canon] = inst
        mount = obj.get("mount")
        if inst is not None and isinstance(mount, str):
            mount = mount.strip().lower()
            if mount in ("floor", "object"):
                mounted.append((inst, mount))
    if not mounted:
        return

    _, bounds = _world_geometry(instances)
    supported, unsupported = _mount_relations(binding, instances, raw_to_inst, canon_owned, bounds,
                                               set(pending_required) - instances.keys())
    floors = [
        (box, float(box[1, 1])) for u, box in bounds.items()
        if valid_raw_uid(u) and _is_floor_uid(u) and getattr(instances[u], "collision", False)
        and box is not None and abs(box[1, 1]) <= .04 + TOL
    ]
    errors = []
    for uid, mount in mounted:
        if _is_floor_uid(uid) or uid.lower() == "ceiling" or uid in supported:
            continue
        if mount == "object" and uid not in unsupported:
            continue
        box = bounds[uid]
        if box is None:
            continue
        tops = (top for slab, top in floors
                if all(box[0, i] <= slab[1, i] + TOL and slab[0, i] <= box[1, i] + TOL for i in (0, 2)))
        base_plane = max(tops, default=0.)
        limit = base_plane + max_float_m
        if (min_y := box[0, 1]) > limit + TOL:
            target = round(base_plane, 4) or 0.
            errors.append(f"Floating floor-mounted object {uid} has min_y={min_y:.3f} m "
                          f"(> {limit:.2f} m). Seat its base flush on y={target:g}.")
    if errors:
        raise ValueError("\n".join(errors))


def _relations_for_contact_validation(binding, instances, missing_required):
    """Resolve bound contact IDs and defer only edges whose missing endpoints were reported."""
    raw_to_canon = {
        o["uid"]: sanitize_uid(o["uid"])
        for o in (binding.get("objects") if isinstance(binding.get("objects"), list) else [])
        if isinstance(o, dict) and valid_raw_uid(o.get("uid"))
    }
    missing_required_set = set(missing_required)
    filtered = []
    for edge in binding.get("relations", []):
        if edge["kind"] == "contact":
            p = raw_to_canon.get(edge["parent"], edge["parent"])
            c = raw_to_canon.get(edge["child"], edge["child"])
            missing = {p, c} - instances.keys()
            if p != c and missing and missing <= missing_required_set:
                continue
            edge = {**edge, "parent": p, "child": c}
        filtered.append(edge)
    return filtered


def author_and_compile(observation: dict, binding: dict, work_dir: Path, *,
                       model: str | None = None, usage: list[dict] | None = None,
                       runner=None, max_repairs: int = 1, asset_plan=None,
                       parallel_batches: bool | None = None) -> tuple[Path, dict]:
    """Run style-native Agent authoring and compile to World or Creation scene directory."""
    trace = []
    try:
        style = binding["style"]
        profile = get_profile(style)
        images = batch_author.author_images(observation, work_dir, profile.strict_gates)
        is_world = style in WORLD_STYLE_MAP
        prompt = _world_author_prompt(observation, binding) if is_world else _anime_author_prompt(observation, binding)

        batches = None
        if (not is_world and len(binding["objects"]) >= 10
                and (parallel_batches is True or (parallel_batches is None and runner is None))):
            batches = batch_author.partition_object_batches(binding, is_arch_uid_fn=_is_arch_uid)
        parallel = bool(batches and len(batches) > 1)
        request_prompt, request_images = prompt, images
        if any(not isinstance(o, dict) or not valid_raw_uid(o.get("uid")) for o in binding["objects"]):
            raise ValueError("Invalid binding uid")
        roles = {(o["uid"] if is_world else sanitize_uid(o["uid"])): o["role"] for o in binding["objects"]}
        if len(roles) != len(binding["objects"]):
            raise ValueError("Duplicate binding uids")
        required = {uid for uid, role in roles.items() if parallel or role in FIXED_ROLES}
        surgical_state = None
        for attempt in range(max_repairs + 1):
            spec = scene = raw_text = None
            entry = dict(attempt=attempt, mode="full_fallback" if attempt else "single")
            trace.append(entry)
            try:
                if parallel and attempt == 0:
                    entry.update(mode="parallel", batch_sizes=list(map(len, batches)))
                    raw_text = ""
                    patch = batch_author.author_anime_parallel(
                        observation, binding, images, batches=batches, model=model, usage=usage, runner=runner,
                        base_prompt_fn=_anime_author_prompt, compact_anchors_fn=_compact_anchors,
                        grounded_context_fn=_grounded_context_lines, is_arch_uid_fn=_is_arch_uid)
                else:
                    if surgical_state:
                        entry.update(mode="surgical", repair_uids=sorted(surgical_state[1]))
                    raw_text = agent.request(request_prompt, request_images, model=model, usage=usage, runner=runner)
                    patch = agent.extract_json(raw_text)
                if not is_world:
                    patch = batch_author.sanitize_spec_materials(patch, style)
                if surgical_state:
                    base, allowed = surgical_state
                    patch = batch_author.merge_repaired_spec(base, patch, allowed_uids=allowed)
                spec = patch
                scene_dir = compile_spec(spec, work_dir, binding, style, asset_plan=asset_plan, check_contacts=False)
                scene = Scene.load(scene_dir)
                if not is_world:
                    geometry = {"groups": spec["groups"]}
                    seated, lifted = batch_author.seat_shallow_floor_dips(geometry, scene, observation, binding)
                    if lifted:
                        spec["groups"] = seated["groups"]
                        entry["grounded_lifts"] = lifted
                        scene_dir = compile_spec(spec, work_dir, binding, style, asset_plan=asset_plan,
                                                 check_contacts=False)
                        scene = Scene.load(scene_dir)
                errors: list[str] = []
                if profile.strict_gates:
                    try:
                        validate_strict_geometry(scene, binding)
                    except ValueError as exc:
                        errors.append(str(exc))
                missing_required = sorted(required - scene.instances.keys())
                missing_required_reported = bool(missing_required and (
                    parallel or profile.strict_gates or surgical_state is not None or attempt < max_repairs
                ))
                if not is_world:
                    try:
                        validate_ground_mounts(scene, binding, compiled=True,
                                               pending_required=missing_required if missing_required_reported else ())
                    except ValueError as exc:
                        errors.append(str(exc))
                if missing_required_reported:
                    errors.append(f"Missing required fixed bound object ID(s): {missing_required}. "
                                  "Emit each using its exact uid.")
                if profile.strict_gates:
                    filtered_relations = _relations_for_contact_validation(binding, scene.instances, missing_required)
                    try:
                        validate_contacts({"relations": filtered_relations}, scene.instances)
                    except ValueError as exc:
                        errors.append(str(exc))
                if errors:
                    raise ValueError("\n".join(errors))
                if not is_world:
                    spec["lighting"] = _sanitize_anime_lighting(spec, style)
                write(Path(work_dir) / "stage3_spec.json", spec)
                entry["status"] = "ok"
                return scene_dir, spec
            except Exception as exc:
                entry.update(status="error", error=batch_author.safe_error_text(exc, 500))
                if attempt >= max_repairs or raw_text is None:
                    raise
                no_previous_output = spec is None and surgical_state is None and not raw_text
                request_images = images if profile.textured or no_previous_output else []
                request_prompt, surgical_state = batch_author.repair_request(
                    prompt, observation, binding, spec, raw_text, batch_author.safe_error_text(exc, None),
                    surgical_state=surgical_state, is_world=is_world, textured=profile.textured,
                    compact_anchors_fn=_compact_anchors, scene=scene)
    except Exception as exc:
        if not trace:
            trace.append(dict(attempt=-1, mode="setup", status="error", error=batch_author.safe_error_text(exc, 500)))
        raise
    finally:
        batch_author.write_stage3_trace(work_dir, trace)
    raise RuntimeError("Unreachable")
