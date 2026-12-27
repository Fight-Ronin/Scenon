"""Group-level Stage 3 repairs and concurrent authoring of related objects."""
import ast
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import re

import numpy as np

from ..core.json_io import write
from ..core.placement import _center_of_mass, _surface
from ..creation.construct import FAMILIES, get_pack
from ..creation.observe import Capture
from . import agent
from .bind import _is_arch_uid, sanitize_uid
from .frame import verified_views
from .looks import OUTDOOR_FLOOR_MATERIAL_RULE, STYLE_GUIDANCE
from .seating import _iter_relations, _uid, resolve_endpoint, seat_shallow_floor_dips, valid_raw_uid

_GROUP_FORMAT = f"""Each group has uid, at, yaw, collider, shadow, pattern (0..3) and nonempty parts.
Use degrees for yaw and part rot. Each part has op, color "#rrggbb", family from {json.dumps(sorted(FAMILIES))}
and local geometry. Use box(at,size,r bevel 0..1), loft(at,size,profile [fraction,scaleA,scaleB] rows),
rod(a,b,r), ball(at,radii) or pipe(path,r)."""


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


def _part_family(part):
    family = str(part.get("family", "matte")).lower()
    return family if family in FAMILIES else "matte"


def resolve_part_material(part, style, raw_uid, canon_uid) -> tuple[str, str, str | None]:
    """Return the compile family, saved family and material ID used by both."""
    family = _part_family(part)
    pack = get_pack(style)
    if pack is None:
        return family, family, None

    explicit = sanitize_material_id(part.get("material_id"), family, style, canon_uid)
    canon_key = explicit if explicit is not None else pack.resolve(None, family, canon_uid)
    saved_family, saved_material_id = family, None
    if canon_key is None:
        # Both exporters treat a scalar matte graphic as unlit.
        if family == "matte" and raw_uid != canon_uid and pack.resolve(None, family, raw_uid) is not None:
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
        return (candidate == "matte" and saved_family == "unlit"
                and pack.resolve(None, candidate, canon_uid) is None
                and pack.resolve(None, candidate, raw_uid) is not None)

    compile_family = family
    hint = part.get("_compile_family")
    if (family == saved_family and explicit == saved_material_id
            and isinstance(hint, dict) and len(hint) == 2
            and hint.get("style") == style and isinstance(hint.get("family"), str)):
        candidate = hint["family"].lower()
        if candidate in FAMILIES and candidate != family and can_compile_as(candidate):
            compile_family = candidate
    return compile_family, saved_family, saved_material_id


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
                               if k not in ("material_id", "_compile_family"))
                compile_family, saved_family, material_id = resolve_part_material(part, style, raw_uid, canon_uid)
                if saved_family != _part_family(part):
                    cleaned["family"] = saved_family
                if material_id is not None:
                    cleaned["material_id"] = material_id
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


_NUM = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_XYZ = rf"\[{_NUM}, {_NUM}, {_NUM}\]"
_ERROR_PATTERNS = (
    r"Floating floor-mounted object (?P<compiler>[A-Za-z][A-Za-z0-9_]*) has min_y=-?\d+\.\d{3} m "
    rf"\(> -?\d+\.\d{{2}} m\)\. Seat its base flush on y={_NUM}\.",
    r"Group (?P<a>.+?) has no parts",
    r"Invalid part in (?P<compiler>[A-Za-z][A-Za-z0-9_]*)(?:: [^\n]+)?",
    r"Invalid group (?P<compiler>[A-Za-z][A-Za-z0-9_]*): [^\n]+",
    r"Unsupported anime part op (?:\x27[^\x27\n]*\x27|\"[^\"\n]*\") in (?P<compiler>[A-Za-z][A-Za-z0-9_]*)",
    r"invalid, nested or repeated group (?P<a>.+?)",
    r"Missing required fixed bound object ID\(s\): (?P<list>\[.*?\])\. Emit each using its exact uid\.",
    r"(?P<a>.+?) -> (?P<b>.+?) support (?:no projected contact|gap=-?\d+(?:\.\d+)? m), stable=(?:True|False)\. "
    r"Center base under child on actual top and clear upper overhangs\.",
    rf"Locked collision (?P<a>.+?) / (?P<b>.+?) \([^)\n]+\), XYZ overlap bounds {_XYZ} m\. "
    r"Separate the objects before locking\.",
    rf"(?P<a>.+?)(?::\d+)? / (?P<b>.+?)(?::\d+)? overlap {_NUM} L, XYZ bounds {_XYZ} m\. Pull flush and seal corners\.",
    r"(?P<a>.+?) top_y=-?\d+(?:\.\d+)? m\. Use only a flat slab at y=0\. "
    r"Move raised parts into their owning groups and ground furniture bases\.",
    r"(?P<a>.+?) tabletop rectangular occupancy \d+(?:\.\d+)?% < 95%\. "
    r"Replace steps with one continuous rectangular top and cloth\. Rotate the group with yaw\.",
    r"(?P<a>.+?) must be a flat collider=true fitted carpet\. Recess Floor to -0\.01 m, "
    r"use one woven slab \[-0\.01, 0\] m inside walls and seat furniture at y=0\.",
    r"(?P<a>.+?) intersects (?P<b>.+?)\. Trim to wall faces and keep legs above the finished surface\.",
)


def extract_failing_uids(error_text: str, spec: dict, binding: dict) -> list[str]:
    """Require attribution for every diagnostic, preserving spec then binding order."""
    raw_to_canon = {g["uid"]: _uid(g) for g in [*spec.get("groups", []), *binding.get("objects", [])]
                    if isinstance(g, dict) and valid_raw_uid(g.get("uid"))}
    known_canon = dict.fromkeys(raw_to_canon.values())
    failing = set()
    for line in filter(None, map(str.strip, error_text.splitlines())):
        for pattern in _ERROR_PATTERNS:
            if match := re.fullmatch(pattern, line):
                break
        else:
            # Older diagnostics may contain the exact raw group label without a detail suffix.
            prefix, _, raw = line.partition("Invalid part in ")
            if not prefix and ":" not in raw and raw in raw_to_canon:
                failing.add(raw_to_canon[raw])
                continue
            return []
        if match.lastgroup == "compiler":
            uid = match["compiler"]
            if uid not in known_canon:
                return []
            if line.startswith(("Invalid group ", "Invalid part in ")):
                rest = line[match.start("compiler"):]
                if any(raw != uid and (rest == raw or rest.startswith(raw + ":")) for raw in raw_to_canon):
                    return []
            failing.add(uid)
            continue
        if match.lastgroup == "list":
            try:
                tokens = ast.literal_eval(match["list"])
            except (SyntaxError, ValueError):
                return []
            if not isinstance(tokens, list) or not tokens:
                return []
        else:
            tokens = match.groups()
        for token in tokens:
            if not isinstance(token, str):
                return []
            if token in known_canon:
                failing.add(token)
            elif token in raw_to_canon:
                failing.add(raw_to_canon[token])
            else:
                return []
    return [uid for uid in known_canon if uid in failing]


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


def repair_request(prompt, observation, binding, spec, raw_text, error, *, surgical_state, is_world, textured,
                   compact_anchors_fn, scene=None):
    """Pair the next prompt with its merge base and scope, or None for full replacement."""
    if not is_world and isinstance(spec, dict) and isinstance(spec.get("groups"), list) and spec["groups"]:
        failing = extract_failing_uids(error, spec, binding)
        try:
            safe_scope = _duplicates(spec["groups"]).issubset(failing)
        except ValueError:
            safe_scope = False
        if failing and safe_scope:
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


def partition_object_batches(binding: dict, *, first_batch_size: int = 3, batch_size: int = 5,
                             max_batches: int = 5, is_arch_uid_fn=None) -> list[list[str]]:
    """Cluster by canonical ID, reserving shell components first, and return raw binding IDs."""
    if any(type(n) is not int or n < 1 for n in (first_batch_size, batch_size, max_batches)):
        raise ValueError("Batch sizes and max_batches must be positive integers")
    is_arch = is_arch_uid_fn or _is_arch_uid
    raw_by_uid = {_uid(obj): obj["uid"] for obj in binding["objects"]}
    raw_to_canon = {raw: uid for uid, raw in raw_by_uid.items()}
    neighbors = {uid: set() for uid in raw_by_uid}
    if len(neighbors) != len(binding["objects"]):
        raise ValueError("Duplicate binding uids")
    for rel in _iter_relations(binding):
        if rel["kind"] not in ("support", "attach", "contact"):
            continue
        a, b = (resolve_endpoint(rel[k], raw_to_canon, neighbors) for k in ("parent", "child"))
        if a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)

    batches, remaining = [[]], []
    seen = set()
    order = {uid: i for i, uid in enumerate(raw_by_uid)}
    for uid in raw_by_uid:
        if uid in seen:
            continue
        pending, cluster = [uid], []
        seen.add(uid)
        while pending:
            node = pending.pop()
            cluster.append(node)
            for other in neighbors[node] - seen:
                seen.add(other)
                pending.append(other)
        cluster.sort(key=order.get)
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
Style guidance: {guidance}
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
    logs = [[] if usage is not None else None for _ in batches]

    def author_batch(index):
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
            raw = agent.request(prompt, images, model=model, usage=logs[index], runner=runner)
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

    try:
        with ThreadPoolExecutor(max_workers=len(batches)) as pool:
            specs = list(pool.map(author_batch, range(len(batches))))
    finally:
        if usage is not None:
            for log in logs:
                usage.extend(log)
    merged = merge_batch_specs(specs, batches, is_arch_uid_fn)
    _require_coverage(merged["groups"], {_uid(o) for o in binding["objects"]})
    return merged
