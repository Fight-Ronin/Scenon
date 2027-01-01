"""Conservative vertical seating of connected Creation groups in world space."""
from collections import defaultdict
from copy import deepcopy
import re

import numpy as np

from ..core.placement import _surface, check as check_relations
from ..core.sweep import wall_panels
from .bind import (_dependent_closure, _is_arch_uid, _is_finite_num, _is_finite_vec3,
                   _valid_contact_normal, sanitize_uid)
from .geometry import collision_diagnostics

TOL = 1e-5  # Allow for float32 mesh coordinates at the shallow-dip thresholds.
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


def valid_raw_uid(raw) -> bool:
    return isinstance(raw, str) and bool(_ALNUM_RE.search(raw))


def resolve_endpoint(token, raw_to_canon, known_canon):
    """A truncated canonical ID may lose a trailing underscore if sanitized twice."""
    return token if token in known_canon else raw_to_canon.get(token)


def _uid(group):
    raw = group.get("uid") if isinstance(group, dict) else None
    if not valid_raw_uid(raw):
        raise ValueError("Expected a nonempty string uid")
    return sanitize_uid(raw)


def _iter_relations(binding):
    relations = binding.get("relations")
    if isinstance(relations, list):
        for r in relations:
            if isinstance(r, dict) and all(isinstance(r.get(k), str) for k in ("kind", "parent", "child")):
                yield r


def _world_geometry(instances):
    meshes, bounds = {}, dict.fromkeys(instances)
    for uid, inst in instances.items():
        try:
            mesh = inst.world_mesh()
            box = np.asarray(mesh.bounds, dtype=float)
            if (box.shape == (2, 3) and np.isfinite(box).all() and len(mesh.faces)
                    and np.isfinite(mesh.vertices).all()):
                meshes[uid], bounds[uid] = mesh, box
        except Exception:
            continue
    return meshes, bounds


def _overlap_xz(a, b):
    return (a[0, 0] < b[1, 0] and a[1, 0] > b[0, 0]
            and a[0, 2] < b[1, 2] and a[1, 2] > b[0, 2])


def _components(neighbors):
    seen = set()
    for root in neighbors:
        if root in seen:
            continue
        comp, pending = {root}, [root]
        while pending:
            new = neighbors[pending.pop()] - comp
            comp.update(new)
            pending.extend(new)
        seen.update(comp)
        yield comp


def _penetration(a, b):
    return (np.minimum(a[1], b[1]) - np.maximum(a[0], b[0])).min()


def validate_object_support(scene, binding, uid):
    """An attachment frame alone cannot establish vertical load-bearing contact."""
    parents = {edge["parent"] for edge in _iter_relations(binding)
               if edge["child"] == uid and edge["kind"] in ("support", "attach")}
    if not parents or uid in parents or not parents <= scene.instances.keys():
        raise ValueError(f"Object mount {uid} requires a support or attach relation to a valid parent")
    edges = [dict(kind="support", parent=parent, child=uid) for parent in sorted(parents)]
    if not check_relations(scene, edges)["passed"]:
        raise ValueError(f"Floating or unstable object {uid} lacks vertical support from {sorted(parents)}")


def validate_surface_mount(scene, binding, uid, mount, observation):
    """Require contact with every named parent or with a compiled structural surface."""
    mesh = scene.instances[uid].world_mesh()
    limit = .05 + TOL
    down = [0, -1, 0]

    def touches(parent, axis):
        gap, _, _, count = _surface(parent, mesh, axis)
        return count > 0 and gap is not None and abs(gap) <= limit

    # A new attach edge has no previous rigid frame. Check that the parent
    # actually meets the child, from above for hanging fixtures.
    parents = {e["parent"] for e in _iter_relations(binding) if e["kind"] == "attach" and e["child"] == uid}
    if parents:
        axes = [down] if mount == "ceiling" else ([1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1])
        for parent in sorted(parents):
            if parent == uid or parent not in scene.instances:
                raise ValueError(f"Invalid attachment parent {parent} for {uid}")
            support = scene.instances[parent].world_mesh()
            if not any(touches(support, axis) for axis in axes):
                raise ValueError(f"Floating {mount} mount {uid} lacks contact with attachment parent {parent}")
        return

    indoor = observation.get("has_ceiling") is not False
    for key, instance in scene.instances.items():
        if key == uid or not _is_arch_uid(key):
            continue
        if mount == "wall":
            for panel, axis in wall_panels(instance.world_mesh()):
                if touches(panel, axis) or touches(panel, -axis):
                    return
        elif indoor and key.lower().startswith(("ceiling", "roof")) and touches(instance.world_mesh(), down):
            return

    raise ValueError(f"Floating {mount} mount {uid} requires surface contact or a valid attachment")


def _within_support_gap(support, shifted):
    gap, _, _, _ = _surface(support, shifted, [0, 1, 0])
    return gap is not None and gap <= .008


def _penetration_pairs(a_uid, a_mesh, b_uid, b_mesh):
    diag = collision_diagnostics({a_uid: a_mesh, b_uid: b_mesh})
    return {tuple(c["component_ids"]) for pair in diag["intersection_details"]
            for c in pair["components"] if c["classification"] != "boundary"}


def _clear_of_colliders(shifted, meshes, bounds, solids, floor_uid, slab_top):
    moving = solids & shifted.keys()
    for v in solids - moving - {floor_uid}:
        other = bounds[v]
        if other is None:
            return False
        for u in moving:
            # This also excludes any fitted carpet cleared by the lift.
            if _penetration(shifted[u].bounds, other) < 0.:
                continue
            # Reject any newly penetrating component pair or any ground-slab penetration.
            after = _penetration_pairs(u, shifted[u], v, meshes[v])
            if after and (other[1, 1] <= slab_top
                          or not after.issubset(_penetration_pairs(u, meshes[u], v, meshes[v]))):
                return False
    return True


def _overlap_top(face, foot):
    """Clip a support face to one projected child triangle, interpolating Y."""
    polygon = list(face)
    for i, origin in enumerate(foot):
        dx, _, dz = foot[i-1] - origin
        normal = np.array([-dz, 0., dx])
        side = (foot[i-2] - origin) @ normal
        if side == 0:
            return None
        if side < 0:
            normal = -normal
        clipped = []
        prev = polygon[-1]
        a = (prev - origin) @ normal
        for point in polygon:
            b = (point - origin) @ normal
            if (a < 0) != (b < 0):
                clipped.append(prev + (point - prev) * (a / (a - b)))
            if b >= 0:
                clipped.append(point)
            prev, a = point, b
        if len(clipped) < 3:
            return None
        polygon = clipped
    # Exclude point/edge-only contacts, including duplicate clip vertices.
    x, z = (np.asarray(polygon) - polygon[0])[:, [0, 2]].T
    if abs(x @ np.roll(z, 1) - z @ np.roll(x, 1)) <= 1e-12:
        return None
    return float(max(p[1] for p in polygon))


def _support_heights(mesh, load):
    """Local upward surfaces under the bottom band, excluding voids between feet."""
    box = load.bounds
    base = box[0, 1]
    low, high = base + 1e-4 + TOL, base + .02 + TOL
    triangles = mesh.triangles[mesh.face_normals[:, 1] > .7]
    lo, hi = triangles.min(axis=1), triangles.max(axis=1)
    nearby = (lo[:, 1] <= high) & (hi[:, 1] > low)
    for axis in (0, 2):
        nearby &= (lo[:, axis] < box[1, axis]) & (hi[:, axis] > box[0, axis])
    if not nearby.any():
        return []
    feet = load.triangles[(load.triangles[:, :, 1].min(axis=1) <= high)
                          & (load.face_normals[:, 1] != 0)]
    foot_lo, foot_hi = feet.min(axis=1), feet.max(axis=1)
    heights = set()
    for i in np.flatnonzero(nearby):
        flat = lo[i, 1] == hi[i, 1]
        if flat and hi[i, 1] in heights:
            continue
        overlap = ((foot_hi[:, ::2] > lo[i, ::2]) & (foot_lo[:, ::2] < hi[i, ::2])).all(axis=1)
        for j in np.flatnonzero(overlap):
            height = _overlap_top(triangles[i], feet[j])
            if height is not None and low < height <= high:
                heights.add(height)
                if flat:
                    break
    return sorted(heights)


def _support_shift(parent, child, comp, supports, meshes, bounds, ceiling_bot):
    heights = _support_heights(meshes[parent], meshes[child])
    if not heights:
        return None
    before = collision_diagnostics({parent: meshes[parent], child: meshes[child]})
    if not before["confirmed_penetrations"]:
        return None
    highest = max(bounds[u][1, 1] for u in comp)
    for top in heights:
        dy = top - float(bounds[child][0, 1]) + .0005
        if ceiling_bot is not None and highest + dy > ceiling_bot - .005:
            break
        shifted = {u: meshes[u].copy().apply_translation([0., dy, 0.]) for u in comp}
        if _penetration_pairs(parent, meshes[parent], child, shifted[child]):
            continue
        if all(v in meshes and _within_support_gap(shifted.get(v, meshes[v]), shifted[u])
               for u in comp for v in supports[u]):
            return dy, shifted
    return None


def seat_shallow_floor_dips(spec: dict, scene, observation: dict, binding: dict) -> tuple[dict, dict[str, float]]:
    """Seat whole assemblies on the floor, then seat loads on local support faces."""
    instances = getattr(scene, "instances", None)
    if not isinstance(spec, dict) or not isinstance(spec.get("groups"), list) or not isinstance(instances, dict):
        return spec, {}
    solids = {u for u, inst in instances.items() if getattr(inst, "collision", False)}
    floor_uid = next((u for u in instances if isinstance(u, str) and u.lower() in ("floor", "floorslab")
                      and u in solids), None)
    if floor_uid is None:
        return spec, {}
    try:
        groups = {_uid(g): g for g in spec["groups"]}
    except ValueError:
        return spec, {}
    if len(groups) != len(spec["groups"]):
        return spec, {}

    meshes, bounds = _world_geometry(instances)
    floor = bounds[floor_uid]
    if floor is None or abs(floor[1, 1]) > .04:
        return spec, {}
    floor_top = float(floor[1, 1])
    ceilings = [b for u, b in bounds.items() if isinstance(u, str) and u.lower() == "ceiling"]
    if any(b is None for b in ceilings):
        return spec, {}
    ceiling_bot = min((b[0, 1] for b in ceilings), default=None)
    if ceiling_bot is None and observation.get("has_ceiling") is True:
        ceiling_bot = observation.get("ceiling_y")
        try:
            if not _is_finite_num(ceiling_bot):
                return spec, {}
        except OverflowError:
            return spec, {}

    slab_top = max(floor_top, 0.) + .04
    ground_slabs = {u for u, b in bounds.items() if u in solids and not _is_arch_uid(u)
                    and b is not None and b[1, 1] <= slab_top and b[0, 1] >= floor_top - .04}
    carpets = {u: float(bounds[u][1, 1]) for u in ground_slabs if floor_top < -.002
               and bounds[u][0, 1] >= floor_top - .005 and abs(bounds[u][1, 1]) <= .003}
    surfaces = {floor_uid, *carpets}
    raw_to_canon = {g["uid"]: _uid(g) for g in binding.get("objects", [])
                    if isinstance(g, dict) and isinstance(g.get("uid"), str) and g["uid"].strip()}
    raw_to_canon.update({g["uid"]: u for u, g in groups.items()})
    neighbors = {u: set() for u in instances}
    anchored = ground_slabs | {floor_uid}
    unresolved = set()
    supports, contacts, rigid = defaultdict(set), [], []
    for edge in _iter_relations(binding):
        endpoints = edge["parent"], edge["child"]
        a, b = (resolve_endpoint(token, raw_to_canon, instances) for token in endpoints)
        if edge["kind"] == "attach" and any(_is_arch_uid(t) or _is_arch_uid(sanitize_uid(t)) for t in endpoints):
            anchored.update(u for u in (a, b) if u in instances)
            continue
        vertical_contact = edge["kind"] == "contact" and (
            not _valid_contact_normal(edge) or abs(edge["normal"][1]) > .1)
        if a not in instances or b not in instances:
            if edge["kind"] in ("support", "attach") or vertical_contact:
                unresolved.update(u for u in (a, b) if u in instances)
            continue
        if edge["kind"] == "support":
            supports[b].add(a)
            if a in surfaces:
                continue
            if a in ground_slabs:
                # A raised or sunken pad needs geometry repair before moving its load.
                anchored.add(b)
                continue
        if edge["kind"] in ("attach", "support"):
            rigid.append(dict(kind=edge["kind"], parent=a, child=b))
            neighbors.setdefault(a, set()).add(b)
            neighbors.setdefault(b, set()).add(a)
        elif vertical_contact:
            contacts.append((a, b))

    def movable(comp):
        if comp & unresolved:
            return False
        if any(_is_arch_uid(u) or u in anchored or u not in meshes or u not in groups
               or not _is_finite_vec3(groups[u].get("at", [0., 0., 0.])) for u in comp):
            return False
        return not any((a in comp) != (b in comp) for a, b in contacts)

    def target_y(u):
        declared = supports[u]
        if mats := declared & carpets.keys():
            return max(carpets[v] for v in mats)
        if floor_uid in declared:
            return floor_top
        return max([floor_top] + [top for v, top in carpets.items() if _overlap_xz(bounds[u], bounds[v])])

    candidates = []
    for comp in _components(neighbors):
        if not movable(comp):
            continue
        targets = {u: target_y(u) for u in comp}
        highest = max(bounds[u][1, 1] for u in comp)
        if highest <= min(targets.values()) + .04:
            continue
        # The deepest base determines both eligibility and the common displacement.
        depth = max((targets[u] - float(bounds[u][0, 1]) for u in comp & solids
                     if _overlap_xz(bounds[u], floor)), default=0.)
        if not 1e-4 + TOL < depth <= .12 + TOL:
            continue
        dy = depth + .0005
        if ceiling_bot is not None and highest + dy > ceiling_bot - .005:
            continue
        shifted = {u: meshes[u].copy().apply_translation([0., dy, 0.]) for u in comp}
        if all(_within_support_gap(meshes[v], shifted[u]) for u in comp for v in supports[u] & surfaces):
            candidates.append((dy, shifted))

    lifts = {}

    def apply_lift(dy, shifted):
        for u, mesh in shifted.items():
            lifts[u] = lifts.get(u, 0.) + dy
            meshes[u], bounds[u] = mesh, mesh.bounds

    # Another assembly can move an obstruction away. Recheck deferred lifts
    # against the updated meshes and bounds until no more components can move.
    while candidates:
        deferred = []
        for dy, shifted in candidates:
            if not _clear_of_colliders(shifted, meshes, bounds, solids, floor_uid, slab_top):
                deferred.append((dy, shifted))
                continue
            apply_lift(dy, shifted)
        if len(deferred) == len(candidates):
            break
        candidates = deferred

    # Follow supports only downstream and attachments both ways. An alternate
    # path back to the parent pins the load. Other parents stay stationary.
    pending = []
    for edge in rigid:
        parent, child = edge["parent"], edge["child"]
        if edge["kind"] != "support" or not {parent, child} <= solids or parent not in meshes:
            continue
        comp = _dependent_closure(child, rigid)
        if parent in comp or not movable(comp):
            continue
        pending.append((parent, child, comp))

    # Break ties between competing lifts independently of binding order.
    pending.sort(key=lambda item: item[:2])
    # A successful lift retires its edge. Recompute deferred shifts because
    # overlapping assemblies may have moved either endpoint in this pass.
    while pending:
        deferred = []
        for parent, child, comp in pending:
            move = _support_shift(parent, child, comp, supports, meshes, bounds, ceiling_bot)
            if move and _clear_of_colliders(move[1], meshes, bounds, solids, floor_uid, slab_top):
                apply_lift(*move)
            else:
                deferred.append((parent, child, comp))
        if len(deferred) == len(pending):
            break
        pending = deferred

    if not lifts:
        return spec, {}
    result = deepcopy(spec)
    for uid, group in zip(groups, result["groups"]):
        if uid in lifts:
            x, y, z = group.get("at", [0., 0., 0.])
            group["at"] = [x, y + lifts[uid], z]
    return result, {u: lifts[u] for u in groups if u in lifts}
