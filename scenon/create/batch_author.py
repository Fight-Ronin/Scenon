"""Group-level Stage 3 repairs and concurrent authoring of related objects."""
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from ..core.json_io import write
from ..core.placement import _center_of_mass, _surface
from ..creation.construct import FAMILIES, SCALAR_FINISH, get_pack, is_explicit_scalar, part_family as _part_family
from ..creation.observe import Capture
from ..creation.restyle import (active_theme_pack, current_style_spec, get_theme_pack, matte_rewrite,
                                theme_part_family, translated_pigment, translated_source_family)
from . import agent
from .bind import _is_arch_uid, sanitize_uid
from .frame import verified_views
from .looks import ORGANIC_PART_GUIDANCE, OUTDOOR_FLOOR_MATERIAL_RULE, STYLE_GUIDANCE, theme_guidance
from .repair_split import extract_failing_uids, partition_repair_components, relation_neighbors
from .seating import _components, _iter_relations, _uid, resolve_endpoint, seat_shallow_floor_dips, valid_raw_uid

_GROUP_FORMAT = f"""Each group has uid, at, yaw, collider, shadow, pattern (0..3) and nonempty parts.
Use degrees for yaw and part rot. Each part has op, color "#rrggbb", family from {json.dumps(sorted(FAMILIES))}
and local geometry. Use box(at,size,r bevel 0..1), loft(at,size,profile [fraction,scaleA,scaleB] rows),
rod(a,b,r), ball(at,radii) or pipe(path,r).
{ORGANIC_PART_GUIDANCE}"""


def sanitize_material_id(material_id, family: str, style: str, uid: str) -> str | None:
    """Keep explicit materials accepted by the pack, otherwise let it choose automatically."""
    if not isinstance(material_id, str):
        return None
    pack = get_pack(style)
    if pack is None:
        return None
    try:
        return pack.resolve(material_id, family, uid)
    except ValueError:
        return None


def resolve_part_material(part, style, raw_uid, canon_uid) -> tuple[str, str, str | None]:
    """Return the compile family, saved family and material ID used by both."""
    theme = get_theme_pack(style)
    family = theme_part_family(part, theme, raw_uid, canon_uid)
    pack = get_pack(style)
    if pack is None or is_explicit_scalar(part, style):
        return family, family, None

    explicit = sanitize_material_id(part.get("material_id"), family, style, canon_uid)
    # A theme can authorize a cross-family ID for the canonical UID alone.
    # Keep the authored family so later themes can revalidate that authorization.
    if raw_uid != canon_uid and theme:
        override = theme.role_material(family, canon_uid)
        if explicit is not None and explicit == override:
            return family, family, explicit
        if explicit is None and (override or theme.role_material(family, raw_uid)):
            return family, family, None
    canon_key = explicit if explicit is not None else pack.resolve(None, family, canon_uid)
    saved_family, saved_material_id = family, None
    if canon_key is None:
        # Both exporters treat a scalar matte graphic as unlit.
        if family == "matte" and matte_rewrite(style, raw_uid, canon_uid):
            saved_family = "unlit"
    elif explicit is not None and sanitize_material_id(explicit, family, style, raw_uid) == explicit:
        saved_material_id = explicit
    elif explicit is not None or (raw_uid != canon_uid and pack.resolve(None, family, raw_uid) != canon_key):
        saved_family, saved_material_id = pack.RECIPES[canon_key][0], canon_key

    # World groups by source family. Only restore a hint for this style's saved rewrite.
    def can_compile_as(candidate):
        if raw_uid == canon_uid:
            return False
        if saved_material_id is not None:
            return (saved_family == pack.RECIPES[saved_material_id][0]
                    and sanitize_material_id(saved_material_id, candidate, style, canon_uid) == saved_material_id
                    and sanitize_material_id(saved_material_id, candidate, style, raw_uid) != saved_material_id)
        return candidate == "matte" and saved_family == "unlit" and matte_rewrite(style, raw_uid, canon_uid)

    compile_family = family
    hint = part.get("_compile_family")
    if (family == saved_family and explicit == saved_material_id
            and isinstance(hint, dict) and len(hint) == 2
            and hint.get("style") == style and isinstance(hint.get("family"), str)):
        candidate = hint["family"].lower()
        if candidate in FAMILIES and candidate != family and can_compile_as(candidate):
            compile_family = candidate
    return compile_family, saved_family, saved_material_id


def compile_part_material(part, style, raw_uid, uid):
    """Apply theme rules to the source family, falling back to the saved translation."""
    if is_explicit_scalar(part, style):
        return part["family"], SCALAR_FINISH
    family, _, key = resolve_part_material(part, style, raw_uid, uid)
    if original := translated_source_family(part, style, raw_uid, uid):
        theme = get_theme_pack(style)
        if theme and theme.role_material(original, uid):
            return original, None
        if part.get("material_id") is None:
            return family, SCALAR_FINISH
    return family, key


def _clone_value(value, memo=None):
    """Copy nested spec data without consuming a Python stack frame per container."""
    root = [None]
    memo = {} if memo is None else memo
    stack = [(value, root, 0, None)]
    while stack:
        obj, parent, key, tuple_items = stack.pop()
        if obj is None or isinstance(obj, (bool, int, float, str)):
            parent[key] = obj
        elif id(obj) in memo:
            parent[key] = memo[id(obj)]
        elif tuple_items is not None:
            parent[key] = memo[id(obj)] = tuple(tuple_items)
        elif isinstance(obj, dict):
            # Register mutable containers before visiting children, including back references.
            parent[key] = memo[id(obj)] = result = dict(obj)
            stack.extend((v, result, k, None) for k, v in obj.items())
        elif isinstance(obj, (list, tuple)):
            result = [None] * len(obj)
            if isinstance(obj, tuple):
                # Freeze only after every item has been copied.
                stack.append((obj, parent, key, result))
            else:
                parent[key] = memo[id(obj)] = result
            stack.extend((v, result, i, None) for i, v in enumerate(obj))
        else:
            parent[key] = deepcopy(obj, memo)
    return root[0]


def sanitize_spec_materials(spec: dict, style: str) -> dict:
    """Preserve the material baked with the canonical uid when restyling by raw uid."""
    if not isinstance(spec, dict):
        return spec

    def valid_group(group):
        return (isinstance(group, dict) and isinstance(group.get("uid"), str)
                and isinstance(group.get("parts"), list))

    result = {k: None for k in spec}
    memo = {id(spec): result}
    groups = spec.get("groups")
    if isinstance(groups, list):
        # Reserve every sanitized container before an arbitrary field can alias it.
        cleaned_groups = memo[id(groups)] = [None] * len(groups)
        reserved_parts_lists = set()
        for gi, group in enumerate(groups):
            if not valid_group(group):
                continue
            cleaned_groups[gi] = memo.setdefault(id(group), {})
            parts = group["parts"]
            if id(parts) in reserved_parts_lists:
                continue
            reserved_parts_lists.add(id(parts))
            cp_list = memo.setdefault(id(parts), [None] * len(parts))
            for pi, part in enumerate(parts):
                if isinstance(part, dict):
                    cp_list[pi] = memo.setdefault(id(part), {})

        # A shared part uses its first group's uid, even if it sanitizes to an empty dict.
        seen_parts = set()
        for gi, group in enumerate(groups):
            if not valid_group(group):
                cleaned_groups[gi] = _clone_value(group, memo)
                continue
            raw_uid = group["uid"]
            canon_uid = sanitize_uid(raw_uid) if valid_raw_uid(raw_uid) else raw_uid
            cleaned_parts = memo[id(group["parts"])]
            if id(group) not in seen_parts:
                cleaned_group = cleaned_groups[gi]
                cleaned_group.update((k, _clone_value(v, memo)) for k, v in group.items() if k != "parts")
                cleaned_group["parts"] = cleaned_parts
            for pi, part in enumerate(group["parts"]):
                if not isinstance(part, dict):
                    cleaned_parts[pi] = _clone_value(part, memo)
                    continue
                if id(part) in seen_parts:
                    continue
                seen_parts.add(id(part))
                cleaned = memo[id(part)]
                # A cycle can make the group or spec itself a part. Its sanitized fields win.
                cleaned.clear()
                cleaned.update((k, _clone_value(v, memo)) for k, v in part.items()
                               if k not in ("material_id", "_compile_family", "_translated_material",
                                            "_translated_color", "_explicit_scalar"))
                compile_family, saved_family, material_id = resolve_part_material(part, style, raw_uid, canon_uid)
                if saved_family != _part_family(part):
                    cleaned["family"] = saved_family
                if material_id is not None:
                    cleaned["material_id"] = material_id
                source_family = translated_source_family(part, style, raw_uid, canon_uid)
                if style == "genshin" and (pigment := translated_pigment(part)):
                    cleaned["_translated_color"] = pigment
                # Both synthesized IDs and matte-to-unlit UID rewrites are automatic.
                if raw_uid != canon_uid and ((material_id and material_id != part.get("material_id"))
                                              or (compile_family == "matte" and saved_family == "unlit")):
                    source_family = compile_family
                if source_family:
                    cleaned["_translated_material"] = dict(style=style, family=saved_family,
                                                           material_id=material_id, source_family=source_family)
                elif is_explicit_scalar(part, style):
                    cleaned["_explicit_scalar"] = dict(part["_explicit_scalar"])
                if compile_family != saved_family:
                    cleaned["_compile_family"] = {"style": style, "family": compile_family}
        if id(spec) in seen_parts:
            return result

    for k, v in spec.items():
        result[k] = memo[id(v)] if k == "groups" and isinstance(v, list) else _clone_value(v, memo)
    return result


def author_images(observation, work_dir, strict_gates):
    """Prepare the same keyframes once for all authoring calls."""
    if strict_gates or "capture_dir" in observation:
        capture = Capture(observation["capture_dir"], load_sparse=False)
        return verified_views(observation, capture, work_dir)
    raw_views = observation.get("key_views")
    return [Path(v["image"]) for v in (raw_views if isinstance(raw_views, (list, tuple)) else [])
            if isinstance(v, dict) and isinstance(v.get("image"), str)
            and v["image"] and "\x00" not in v["image"]]


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _frame(observation, binding):
    return {key: observation.get(key) for key in ("floor_bounds", "ceiling_y", "has_ceiling")} | {
        "style": binding["style"], "walk_task": binding.get("walk_task"),
    }


def safe_error_text(exc: BaseException, limit: int | None = 500) -> str:
    try:
        text = str(exc)
    except Exception:
        text = f"{type(exc).__name__}: <unprintable error>"
    return text[:limit].encode("utf-8", "replace").decode("utf-8")


def _safe_trace(value):
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {_safe_trace(k): _safe_trace(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_trace(v) for v in value]
    return value


def write_stage3_trace(work_dir, trace):
    """Best effort only, including when setup failed before creating the work directory."""
    try:
        path = Path(work_dir)
        path.mkdir(parents=True, exist_ok=True)
        write(path / "stage3_trace.json", _safe_trace(trace))
    except Exception:
        pass


def _subset(binding, selected_canon, *, include_shell=False):
    bound = {_uid(o): o for o in binding.get("objects", [])}
    raw_to_canon = {o["uid"]: uid for uid, o in bound.items()}
    known = bound.keys() | selected_canon
    objects = [o for uid, o in bound.items() if uid in selected_canon]
    relations = []
    for r in _iter_relations(binding):
        endpoints = {resolve_endpoint(r[k], raw_to_canon, known) for k in ("parent", "child")}
        if endpoints & selected_canon or (include_shell and endpoints.isdisjoint(bound)):
            relations.append(r)
    return dict(binding, objects=objects, relations=relations)


_UNSTABLE_SUPPORT = re.compile(
    r"^(?P<a>.+?) -> (?P<b>.+?) support gap=-?\d+(?:\.\d+)? m, stable=False\. "
    r"Center base under child on actual top and clear upper overhangs\.$"
)
_XZ_FRAME = np.array([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])


def _support_stability_hints(scene, error_text: str) -> str:
    instances = getattr(scene, "instances", None)
    if not isinstance(instances, dict):
        return ""
    hints = []
    for line in filter(None, map(str.strip, error_text.splitlines())):
        match = _UNSTABLE_SUPPORT.fullmatch(line)
        if not match:
            continue
        a_uid, b_uid = match["a"], match["b"]
        inst_a, inst_b = instances.get(a_uid), instances.get(b_uid)
        try:
            mesh_a_fn, mesh_b_fn = getattr(inst_a, "world_mesh", None), getattr(inst_b, "world_mesh", None)
            if not (callable(mesh_a_fn) and callable(mesh_b_fn)):
                continue
            mesh_a, mesh_b = mesh_a_fn(), mesh_b_fn()
            support = []
            gap, _, stable, _ = _surface(mesh_a, mesh_b, [0, 1, 0], support_out=support)
            com = _center_of_mass(mesh_b, _XZ_FRAME)
        except Exception:
            continue
        if gap is None or stable or not support or com is None:
            continue
        contact_xz = np.asarray(support, float)[:, [0, 2]].mean(axis=0)
        shift_xz = contact_xz - com
        if not (np.isfinite(com).all() and np.isfinite(contact_xz).all() and np.isfinite(shift_xz).all()):
            continue
        hints.append(
            f"- {a_uid} -> {b_uid}: child_com_xz={(com.round(3) + 0.0).tolist()}, "
            f"contact_center_xz={(contact_xz.round(3) + 0.0).tolist()}, "
            f"shift_upper_by_xz={(shift_xz.round(3) + 0.0).tolist()} m "
            "(shift upper parts by this delta or recenter/widen the base under child_com_xz)."
        )
    return ("\nMeasured support stability hints:\n" + "\n".join(hints)) if hints else ""


def build_surgical_repair_prompt(observation, binding, spec, error_text, failing_uids, *, compact_anchors_fn,
                                 scene=None) -> str:
    selected_canon = frozenset(failing_uids)
    selected = _subset(binding, selected_canon)
    floor_rule = ""
    if observation.get("has_ceiling") is False and any(u.lower() in ("floor", "floorslab", "ground") for u in failing_uids):
        floor_rule = "\n" + OUTDOOR_FLOOR_MATERIAL_RULE
    support_hints = _support_stability_hints(scene, error_text)
    current, others = [], []
    for group in spec["groups"]:
        if not isinstance(group, dict):
            continue
        uid = _uid(group)
        if uid in selected_canon:
            current.append(group)
        else:
            others.append(dict(uid=uid, at=group.get("at", [0, 0, 0]), yaw=group.get("yaw", 0)))
    # A truncated trailing underscore disappears if the compiler sanitizes the canonical ID again.
    raw_by_uid = {_uid(g): g["uid"] for g in [*current, *selected["objects"]]}
    requested = [raw_by_uid.get(u, u) if sanitize_uid(u) != u else u for u in failing_uids]
    return f"""Repair ONLY these exact group uids: {_json(requested)}.
Exact error:
{error_text[:1500]}{support_hints}
Canonical frame (metres, Y-up, floor y=0): {_json(_frame(observation, binding))}
Binding anchors: {_json(compact_anchors_fn(selected))}
Preserve supports, attachments and contact relations: {_json(selected["relations"])}
Current groups to repair: {_json(current)}
Other groups (keep clear, do not emit): {_json(others)}
{_GROUP_FORMAT}{floor_rule}
Return ONLY strict JSON {{"groups": [...]}} with complete repaired or newly added groups for those uids only.
No markdown or comments."""


def _duplicates(groups):
    return {uid for uid, count in Counter(map(_uid, groups)).items() if count > 1}


def _validate_groups(spec, *, strict_parts=True):
    if not isinstance(spec, dict) or not isinstance(spec.get("groups"), list) or not spec["groups"]:
        raise ValueError("Expected a nonempty 'groups' list")
    if duplicates := _duplicates(spec["groups"]):
        raise ValueError(f"Duplicate group uids: {sorted(duplicates)}")
    if strict_parts:
        for g in spec["groups"]:
            parts = g.get("parts")
            if not isinstance(parts, list) or not parts or not all(isinstance(p, dict) for p in parts):
                raise ValueError(f"Group {_uid(g)} needs a nonempty parts list of objects")
    return spec["groups"]


def merge_repaired_spec(base_spec: dict, patch_spec: dict, *, allowed_uids: Iterable[str] | None = None) -> dict:
    """Replace recipes at their first occurrence and keep unrelated scene data intact."""
    result, patch = _clone_value(base_spec), _clone_value(patch_spec)
    replacements = {_uid(g): g for g in _validate_groups(patch, strict_parts=True)}
    groups = {_uid(g): g for g in result["groups"]}
    duplicates = _duplicates(result["groups"])
    if allowed_uids is not None:
        # Scope already contains exact compiled IDs. Re-sanitizing can authorize a sibling.
        allowed = frozenset(allowed_uids)
        for uid in sorted(replacements.keys() - allowed):
            if uid in duplicates or replacements[uid] != groups.get(uid):
                raise ValueError(f"Repair patch modified unauthorized group {uid!r}")
            del replacements[uid]
    if duplicates - replacements.keys():
        raise ValueError("Repair patch left duplicate group uids unresolved")
    groups.update(replacements)
    result["groups"] = list(groups.values())
    lighting = patch.get("lighting")
    if allowed_uids is None and isinstance(lighting, dict) and (lighting or "lighting" not in result):
        result["lighting"] = lighting
    return result


@dataclass
class ParallelRepair:
    """Carry the failed scene into the next attempt for per-component support hints."""
    components: list[tuple[list[str], str]]
    scene: object


def repair_request(prompt, observation, binding, spec, raw_text, error, *, surgical_state, is_world, textured,
                   compact_anchors_fn, scene=None, parallel=False):
    """Pair the next request with its merge base and scope, or None for full replacement."""
    if not is_world and isinstance(spec, dict) and isinstance(spec.get("groups"), list) and spec["groups"]:
        failing = extract_failing_uids(error, spec, binding)
        try:
            safe_scope = _duplicates(spec["groups"]).issubset(failing)
        except ValueError:
            safe_scope = False
        if failing and safe_scope:
            if parallel and len(failing) > 1:
                components = partition_repair_components(error, spec, binding, failing)
                if len(components) > 1:
                    return ParallelRepair(components, scene), (spec, frozenset(failing))
            request = build_surgical_repair_prompt(observation, binding, spec, error, failing,
                                                   compact_anchors_fn=compact_anchors_fn, scene=scene)
            return request, (spec, frozenset(failing))
    if spec is None and surgical_state is not None:
        spec = surgical_state[0]
        error = f"Invalid repair patch ({error}). Recheck the original scene below."
    prev = json.dumps(spec, separators=(",", ":")) if isinstance(spec, dict) else raw_text[:6000]
    prev = prev[:60000 if textured else 12000]
    return (prompt + "\n\nThe previous output failed JSON parsing, validation or compilation "
            f"with this exact error:\n{error[:1500]}\n\nPrevious output:\n{prev}"
            "\n\nFix the error and return ONLY the complete corrected JSON object."), None


def parse_author_response(raw_text, *, style, is_world, surgical_state):
    """Validate a single response before replacing the current spec."""
    patch = agent.extract_json(raw_text)
    if is_world:
        return patch
    patch = sanitize_spec_materials(patch, style)
    if surgical_state:
        base, allowed = surgical_state
        return merge_repaired_spec(base, patch, allowed_uids=allowed)
    return patch


def _parallel_map(worker, count, style, usage):
    """Run with the caller's theme and collect isolated logs in submission order."""
    theme = current_style_spec(style)
    logs = [[] if usage is not None else None for _ in range(count)]

    def run(index):
        with active_theme_pack(theme):
            return worker(index, logs[index])

    try:
        with ThreadPoolExecutor(max_workers=min(count, 8)) as pool:
            # An early exception must not cancel pending requests or lose their usage.
            futures = [pool.submit(run, index) for index in range(count)]
            return [future.result() for future in futures]
    finally:
        if usage is not None:
            for log in logs:
                usage.extend(log)


def run_parallel_surgical_repair(observation, binding, spec, components, images, *, style, model, usage,
                                 runner, compact_anchors_fn, scene=None) -> dict:
    """Request all patches against the same scene, then enforce each scope independently."""
    def repair(index, log):
        uids, error = components[index]
        prompt = build_surgical_repair_prompt(observation, binding, spec, error, uids,
                                              compact_anchors_fn=compact_anchors_fn, scene=scene)
        raw = agent.request(prompt, images, model=model, usage=log, runner=runner)
        return sanitize_spec_materials(agent.extract_json(raw), style)

    patches = _parallel_map(repair, len(components), style, usage)
    merged = _clone_value(spec)
    by_uid = {_uid(g): g for g in merged["groups"]}
    for (uids, _), patch in zip(components, patches):
        allowed = frozenset(uids)
        validated = merge_repaired_spec(spec, patch, allowed_uids=allowed)
        for group in validated["groups"]:
            if _uid(group) in allowed:
                by_uid[_uid(group)] = group
    merged["groups"] = list(by_uid.values())
    return merged


def binding_roles(binding, is_world):
    """Validate IDs and key roles by the identifiers used in the compiled scene."""
    if any(not isinstance(o, dict) or not valid_raw_uid(o.get("uid")) for o in binding["objects"]):
        raise ValueError("Invalid binding uid")
    roles = {(o["uid"] if is_world else sanitize_uid(o["uid"])): o["role"] for o in binding["objects"]}
    if len(roles) != len(binding["objects"]):
        raise ValueError("Duplicate binding uids")
    return roles


def partition_object_batches(binding: dict, *, first_batch_size: int = 2, batch_size: int = 3,
                             max_batches: int = 8, is_arch_uid_fn=None) -> list[list[str]]:
    """Cluster by canonical ID, reserving shell components first, and return raw binding IDs."""
    if any(type(n) is not int or n < 1 for n in (first_batch_size, batch_size, max_batches)):
        raise ValueError("Batch sizes and max_batches must be positive integers")
    is_arch = is_arch_uid_fn or _is_arch_uid
    raw_by_uid = {_uid(obj): obj["uid"] for obj in binding["objects"]}
    raw_to_canon = {raw: uid for uid, raw in raw_by_uid.items()}
    if len(raw_by_uid) != len(binding["objects"]):
        raise ValueError("Duplicate binding uids")
    neighbors = relation_neighbors(binding, raw_by_uid, raw_to_canon)
    batches, remaining = [[]], []
    order = {uid: i for i, uid in enumerate(raw_by_uid)}
    for component in _components(neighbors):
        cluster = sorted(component, key=order.get)
        if any(map(is_arch, cluster)):
            batches[0].extend(cluster)
        else:
            remaining.append(cluster)
    for cluster in remaining:
        limit = first_batch_size if len(batches) == 1 else batch_size
        if batches[-1] and len(batches[-1]) + len(cluster) > limit and len(batches) < max_batches:
            batches.append([])
        batches[-1].extend(cluster)
    if len(batches) == 1:
        return [list(raw_by_uid.values())]
    return [[raw_by_uid[uid] for uid in batch] for batch in batches]


def _worker_batch_prompt(observation, binding, compact_anchors_fn, grounded_context_fn):
    style = binding["style"]
    pack = get_pack(style)
    if pack is not None:
        craft = "warm painted forms with fine contours" if style == "genshin" else "industrial sci-fi with precise bevels"
        allowed = {}
        for key, row in pack.RECIPES.items():
            allowed.setdefault(row[0], []).append(key)
        guidance = (f"Use {craft}. Match mood.palette_hex. "
                    f"Optional material_id must come from {_json(allowed)} (matching family) or be omitted.")
    else:
        guidance = STYLE_GUIDANCE[style]
    placement = "Use each exact uid once, at [anchor_x, base_y, anchor_z], front -Z before yaw."
    if any(isinstance(o, dict) and "mount" in o for o in binding.get("objects", [])):
        placement = ('Use each exact uid once, front -Z before yaw: seat mount="floor" objects flush on y=0 '
                     'at [anchor_x, 0, anchor_z]; place other objects at [anchor_x, base_y, anchor_z] '
                     '(or on their parent top).')
    return f"""Author only the assigned {style} object groups from the attached keyframes.
User intent: {binding.get("intent", "")}
Style guidance: {guidance}{theme_guidance(style)}
Mood: {_json(binding.get("mood", {}))}
Canonical frame (metres, Y-up, floor y=0): {_json(_frame(observation, binding))}
Use the shell plans only for clearance. Honor all object relations.{grounded_context_fn(observation, binding)}
Assigned anchors: {_json(compact_anchors_fn(binding))}
{placement} Keep the walk lane clear by 0.45 m.
Craft recognizable multi-part silhouettes at measured scale, base at local y=0.
{_GROUP_FORMAT}
Return ONLY strict JSON {{"groups": [...]}}. Do NOT emit Floor, Walls, Ceiling, or lighting. No markdown or comments."""


def merge_batch_specs(batch_specs, batches, is_arch_uid_fn) -> dict:
    """Prefer the assigned author when present, otherwise keep the first valid occurrence."""
    owners = {sanitize_uid(uid): i for i, batch in enumerate(batches) for uid in batch}
    winners = {}
    for i, spec in enumerate(batch_specs):
        for j, group in enumerate(_validate_groups(spec)):
            uid = _uid(group)
            owner = owners.get(uid)
            if i and owner != i and is_arch_uid_fn(uid):
                continue
            if uid not in winners or (owner == i and winners[uid][0] != i):
                winners[uid] = (i, j, group)
    groups = [group for _, _, group in sorted(winners.values())]
    return dict(batch_specs[0], groups=groups)


def _require_coverage(groups, required_canon):
    missing = sorted(required_canon - set(map(_uid, groups)))
    if missing:
        raise ValueError(f"Missing assigned uids: {missing}")


def author_anime_parallel(observation, binding, images, *, model, usage, runner, base_prompt_fn,
                          compact_anchors_fn, grounded_context_fn, is_arch_uid_fn, batches=None) -> dict:
    if batches is None:
        batches = partition_object_batches(binding, is_arch_uid_fn=is_arch_uid_fn)

    def author_batch(index, log):
        assigned_canon = {sanitize_uid(raw) for raw in batches[index]}
        subset = _subset(binding, assigned_canon, include_shell=index == 0)
        if index == 0:
            prompt = base_prompt_fn(observation, binding if len(batches) == 1 else subset)
        else:
            prompt = _worker_batch_prompt(observation, subset, compact_anchors_fn, grounded_context_fn)
        others = [{k: obj.get(k) for k in ("uid", "anchor_xyz", "span_xyz")}
                  for obj in binding["objects"] if _uid(obj) not in assigned_canon]
        if others:
            prompt += f"\nObjects authored separately — keep clear and do NOT emit these uids: {_json(others)}"
        for attempt in range(2):
            raw = agent.request(prompt, images, model=model, usage=log, runner=runner)
            try:
                spec = agent.extract_json(raw)
                groups = _validate_groups(spec, strict_parts=True)
                if index:
                    spec["groups"] = [g for g in groups
                                      if (uid := _uid(g)) in assigned_canon or not is_arch_uid_fn(uid)]
                _require_coverage(spec["groups"], assigned_canon)
                return spec
            except ValueError as exc:
                if attempt:
                    raise
                prompt += (f"\nInvalid response. {exc}. Return strict JSON with complete groups "
                           f"for {sorted(batches[index])}.")

    specs = _parallel_map(author_batch, len(batches), binding["style"], usage)
    merged = merge_batch_specs(specs, batches, is_arch_uid_fn)
    _require_coverage(merged["groups"], {_uid(o) for o in binding["objects"]})
    return merged
