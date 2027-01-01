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
from ..core.terrain import validate_instance, validate_part as validate_terrain
from ..creation import organic
from ..creation.construct import World as CreationWorld
from ..world.blender.roundtrip import pack
from ..world.ops import _Budget, _expand
from ..world.validation import validate as validate_world_doc
from ..world.voxel import blocks
from ..world.world import DESIGN_KEYS, compile_world, voxelize_solids
from . import agent, batch_author
from .bind import VALID_RELATIONS, _is_arch_uid, sanitize_uid, validate_contacts
from .elevation import _is_walkable_surface_uid, footprint_height, ground_triangles
from .looks import (
    ENDFIELD_LIGHTING, GENSHIN_LIGHTING, STYLE_GUIDANCE, _anime_author_prompt, _compact_anchors,
    _finite_number, _grounded_context_lines, _hex6, _world_author_prompt, lighting_defaults,
)
from .seating import TOL, _iter_relations, _world_geometry, valid_raw_uid, validate_object_support, validate_surface_mount
from .author_lighting import _sanitize_anime_lighting as _sanitize_anime_lighting

FIXED_ROLES = frozenset({"locked", "static"})
ORGANIC = ("canopy", "branch", "rock")


def fixed_uids(scene_ids: Iterable[str], binding: dict) -> set[str]:
    """Explicitly editable objects override architectural name heuristics."""
    raw_roles = {obj["uid"]: obj["role"] for obj in binding["objects"]
                 if isinstance(obj, dict) and valid_raw_uid(obj.get("uid"))}
    canon_roles = {sanitize_uid(uid): role for uid, role in raw_roles.items()}
    primary, fallback = (raw_roles, canon_roles) if binding.get("style") in WORLD_STYLE_MAP else (canon_roles, raw_roles)
    return {
        uid for uid in scene_ids
        if (role := primary.get(uid, fallback.get(uid))) in FIXED_ROLES
        or (role != "editable" and (_is_arch_uid(uid) or _is_walkable_surface_uid(uid)))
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
    if op not in ("box", "loft", "ball", "rod", "pipe", "terrain", *ORGANIC):
        raise ValueError(f"Unsupported anime part op {op!r} in {uid}")
    color = _hex6(part.get("color", "#b8afa2"))
    family, material_id = batch_author.compile_part_material(part, style if textured else None, raw_uid, uid)
    rot = part.get("rot")
    if op == "terrain":
        validate_terrain(part)
    rotation = tuple(map(math.radians, _finite_vec(rot, 3, "rot"))) if rot is not None else ()

    # Rotate around the part center or the centroid of its path.
    if op == "rod":
        points = [_finite_vec(part[k], 3, k) for k in ("a", "b")]
    elif op in ("pipe", "branch"):
        organic.check_path(part.get("path"), op)
        points = [_finite_vec(pt, 3, "path") for pt in part["path"]]
    else:
        points = [_finite_vec(part.get("at", [0, 0, 0]), 3, "at")]
    if op in ORGANIC:
        seed = organic.part_seed(part, uid, op, points)
    placement = transform = origin = nullcontext()
    if op == "branch" and "at" in part:
        placement = world.local(at=_finite_vec(part["at"], 3, "at"))
    if any(rotation):
        pivot = np.mean(points, axis=0)
        transform = world.local(at=pivot, rotate=rotation)
        if op == "branch":
            origin = world.local(at=-pivot)
        else:
            points = (np.asarray(points) - pivot).tolist()

    with placement, transform, origin:
        if op == "branch":
            r0 = _finite_float(part.get("r0", part.get("r", .08)), "r0")
            world.branch(points, r0, part.get("r1", max(.01, r0*.35)), color, family, part.get("flare", .25),
                         part.get("n", 10), part.get("gnarl", .10), seed, material_id=material_id)
        elif op == "terrain":
            world.terrain(points[0], part.get("size"), part.get("heights"), color, family, material_id=material_id)
        elif op in ("canopy", "rock"):
            size = _finite_vec(part.get("size"), 3, "size")
            if op == "canopy":
                world.canopy(points[0], size, color, family, part.get("density", 2), seed, material_id=material_id)
            else:
                crispness = _finite_float(part.get("crispness", .55), "crispness")
                world.rock(points[0], size, color, family, crispness, seed, material_id=material_id)
        elif op in ("rod", "pipe"):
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


def _build_anime_world(spec: dict, binding: dict, style: str, *, check_contacts: bool = True) -> CreationWorld:
    """Build an in-memory CreationWorld from a declarative anime spec."""
    if not isinstance(spec, dict) or not isinstance(spec.get("groups"), list) or not spec["groups"]:
        raise ValueError("Anime spec must contain a nonempty 'groups' list")

    organic.check_branch_budget(spec["groups"])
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

        if any(isinstance(p, dict) and str(p.get("op")).lower() == "terrain" for p in parts):
            validate_instance(g)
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
    return world


def spec_envelopes(spec: dict, binding: dict, style: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute local-space (span_xyz, base_offset) envelopes from spec without writing files."""
    world = _build_anime_world(spec, binding, style, check_contacts=False)
    envelopes = {}
    for uid, families in world._pieces.items():
        pose = np.linalg.inv(np.asarray(world.objects[uid]["transform"], float))
        verts = np.vstack([m.vertices for items in families.values() for m, _ in items])
        local = verts @ pose[:3, :3].T + pose[:3, 3]
        lo, hi = local.min(0), local.max(0)
        offset = (lo + hi) * 0.5
        offset[1] = lo[1]
        envelopes[uid] = (hi - lo, offset)
    return envelopes


def compile_anime_spec(spec: dict, scene_dir: Path, binding: dict, style: str, *,
                       asset_plan=None, check_contacts: bool = True) -> dict:
    """Compile a declarative Creation JSON spec through scenon.creation.construct.World."""
    world = _build_anime_world(spec, binding, style, check_contacts=check_contacts)
    return world.save(scene_dir, asset_plan=asset_plan, **_sanitize_anime_lighting(spec, style))


def _world_organics(assets, native, instances=None):
    """Lower Creation solids into World's portable, style-specific mesh format."""
    organic.check_branch_budget(assets, instances)
    for name, asset in assets.items():
        parts = asset.get("parts") if isinstance(asset, dict) else None
        if not isinstance(parts, list) or not 1 <= len(parts) <= 512:
            continue
        indices = {i for i, p in enumerate(parts) if isinstance(p, dict) and p.get("op") in ORGANIC}
        if not indices:
            continue
        if not isinstance(asset.get("blender", {}), dict) or native in asset.get("blender", {}):
            raise ValueError(f"Conflicting mesh override for {name}")
        # Reserve every tuft before expanding repeats and cuts in voxel paint order.
        budget = _Budget()
        budget.instances -= sum(organic.native_instances(parts[i]) for i in sorted(indices))
        if budget.instances < 0:
            raise ValueError("instance budget exceeded")
        offset = np.zeros(3)
        pieces = []
        for i, part in enumerate(parts):
            if i not in indices:
                pieces.extend(_expand(part, i, budget))
                continue
            # Only a standalone branch can move its voxel grid without affecting other solids.
            if native == "Voxel" and len(parts) == 1 and part["op"] == "branch" and "at" in part:
                offset = _finite_vec(part["at"], 3, "at")
                part = dict(part, at=[0, 0, 0])
            world = CreationWorld()
            with world.group("Solid"):
                _add_part(world, name, name, part, None, False)
            (mesh, color), = next(iter(world._pieces["Solid"].values()))
            budget.faces -= len(mesh.faces)
            if budget.faces < 0:
                raise ValueError("triangle budget exceeded")
            center = mesh.bounds.mean(0) + offset
            parts[i] = dict(op="box", color="#"+color, at=center.tolist(), size=mesh.extents.tolist())
            # Count crossings per tuft so overlapping foliage fills instead of cancelling.
            split = native == "Voxel" and part["op"] == "canopy"
            solids = mesh.split(only_watertight=False) if split else [mesh]
            pieces.extend((f"{part['op']}_{i}_{j}", m, "#"+color) for j, m in enumerate(solids))
        if native == "Voxel":
            pieces = voxelize_solids(pieces, _finite_float(asset.setdefault("pitch", .035), "pitch"), blocks)
            if np.any(offset):
                for _, mesh, _ in pieces:
                    mesh.apply_translation(offset)
        asset.setdefault("blender", {})[native] = pack(pieces)


def compile_world_spec(doc: dict, work_dir: Path, binding: dict, style: str) -> Path:
    """Validate and compile ONLY the requested World style (LowPoly OR Voxel)."""
    cleaned = _sanitize_world_doc(doc, binding)
    native = WORLD_STYLE_MAP[style]
    _world_organics(cleaned["room"]["assets"], native, cleaned["room"]["instances"])
    validate_world_doc(cleaned)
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


def validate_strict_geometry(scene, binding, observation=None):
    """Apply the same structural checks to fresh, cached and resolved scenes."""
    from .geometry import camera_eye_errors, validate_genshin_geometry, validate_locked_collisions
    errors: list[str] = []
    for fn, args in ((validate_genshin_geometry, (scene, binding)),
                     (validate_locked_collisions, (scene, binding, fixed_uids(scene.instances, binding)))):
        try:
            fn(*args)
        except ValueError as exc:
            errors.append(str(exc))
    if observation is not None:
        errors.extend(camera_eye_errors(scene, observation))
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
        return canon != uid and canon in pending_required and not _is_walkable_surface_uid(canon)

    declared = set()
    valid_support, valid_coupled = set(), set()
    pending_support, pending_partners = set(), set()
    for edge in _iter_relations(binding):
        kind = edge["kind"]
        if kind not in VALID_RELATIONS:
            continue
        raw_parent, raw_child = edge["parent"], edge["child"]
        parent, child = endpoint(raw_parent), endpoint(raw_child)
        parent_floor = _is_walkable_surface_uid(raw_parent) or _is_walkable_surface_uid(parent)
        child_floor = _is_walkable_surface_uid(raw_child) or _is_walkable_surface_uid(child)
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
                           pending_required: Iterable[str] = (), required_mounts=(), observation=None):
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
        if inst in required_mounts and mount in ("wall", "ceiling"):
            validate_surface_mount(scene, binding, inst, mount, observation or {})
        if inst is not None and isinstance(mount, str) and mount.strip().lower() in ("floor", "object"):
            mounted.append((inst, mount.strip().lower()))
    if not mounted:
        return

    meshes, bounds = _world_geometry(instances)
    supported, unsupported = _mount_relations(binding, instances, raw_to_inst, canon_owned, bounds,
                                               set(pending_required) - instances.keys())
    triangles = ground_triangles({u: mesh for u, mesh in meshes.items()
                                  if valid_raw_uid(u) and getattr(instances[u], "collision", False)}, TOL, compiled=compiled)
    errors = []
    for uid, mount in mounted:
        if uid in required_mounts and mount == "object":
            validate_object_support(scene, binding, uid)
        if _is_walkable_surface_uid(uid) or uid.lower() == "ceiling" or uid in supported:
            continue
        if mount == "object" and uid not in unsupported:
            continue
        box = bounds[uid]
        if box is None:
            continue
        seated_y = footprint_height(triangles, meshes[uid], TOL)
        if seated_y is None:
            errors.append(f"Floating floor-mounted object {uid} has no support beneath its base.")
            continue
        min_y = box[0, 1]
        if min_y - seated_y > max_float_m + TOL:
            limit = seated_y + max_float_m
            target = round(seated_y, 4) or 0.
            errors.append(f"Floating floor-mounted object {uid} has min_y={min_y:.3f} m "
                          f"(> {limit:.2f} m). Seat its base flush on y={target:g}.")
    if errors:
        raise ValueError("\n".join(errors))


def _relations_for_contact_validation(binding, instances, missing_required):
    """Resolve bound contact IDs and defer only edges whose missing endpoints were reported."""
    objects = binding.get("objects")
    raw_to_canon = {o["uid"]: sanitize_uid(o["uid"]) for o in (objects if isinstance(objects, list) else [])
                    if isinstance(o, dict) and valid_raw_uid(o.get("uid"))}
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

        allow_parallel = parallel_batches is True or (parallel_batches is None and runner is None)
        batches = None
        if allow_parallel and not is_world and len(binding["objects"]) >= 6:
            batches = batch_author.partition_object_batches(binding, is_arch_uid_fn=_is_arch_uid)
        batched = bool(batches and len(batches) > 1)
        request, request_images = prompt, images
        options = dict(model=model, usage=usage, runner=runner)
        roles = batch_author.binding_roles(binding, is_world)
        required = {uid for uid, role in roles.items() if batched or role in FIXED_ROLES}
        surgical_state, had_surgical = None, False
        for attempt in range(max_repairs + 1):
            had_surgical = had_surgical or surgical_state is not None
            spec = scene = raw_text = None
            entry = dict(attempt=attempt, mode="full_fallback" if attempt else "single")
            trace.append(entry)
            try:
                if batched and attempt == 0:
                    entry.update(mode="parallel", batch_sizes=list(map(len, batches)))
                    raw_text = ""
                    patch = batch_author.author_anime_parallel(
                        observation, binding, images, batches=batches, **options,
                        base_prompt_fn=_anime_author_prompt, compact_anchors_fn=_compact_anchors,
                        grounded_context_fn=_grounded_context_lines, is_arch_uid_fn=_is_arch_uid)
                    spec = batch_author.sanitize_spec_materials(patch, style)
                elif isinstance(request, batch_author.ParallelRepair):
                    base, allowed = surgical_state
                    entry.update(mode="surgical_parallel", repair_uids=sorted(allowed),
                                 repair_components=[list(c) for c, _ in request.components])
                    raw_text = ""
                    spec = batch_author.run_parallel_surgical_repair(
                        observation, binding, base, request.components, request_images, style=style,
                        compact_anchors_fn=_compact_anchors, scene=request.scene, **options)
                else:
                    if surgical_state:
                        entry.update(mode="surgical", repair_uids=sorted(surgical_state[1]))
                    raw_text = agent.request(request, request_images, **options)
                    spec = batch_author.parse_author_response(raw_text, style=style, is_world=is_world,
                                                              surgical_state=surgical_state)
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
                        validate_strict_geometry(scene, binding, observation)
                    except ValueError as exc:
                        errors.append(str(exc))
                missing_required = sorted(required - scene.instances.keys())
                missing_required_reported = bool(missing_required and (
                    batched or profile.strict_gates or had_surgical or attempt < max_repairs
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
                request, surgical_state = batch_author.repair_request(
                    prompt, observation, binding, spec, raw_text, batch_author.safe_error_text(exc, None),
                    surgical_state=surgical_state, is_world=is_world, textured=profile.textured,
                    compact_anchors_fn=_compact_anchors, scene=scene, parallel=allow_parallel)
    except Exception as exc:
        if not trace:
            trace.append(dict(attempt=-1, mode="setup", status="error", error=batch_author.safe_error_text(exc, 500)))
        raise
    finally:
        batch_author.write_stage3_trace(work_dir, trace)
    raise RuntimeError("Unreachable")
