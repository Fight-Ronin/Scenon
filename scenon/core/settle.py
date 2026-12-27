"""Bounded placement repairs using support lifts and horizontal separation."""
from copy import deepcopy
from itertools import combinations, pairwise

import numpy as np
from scipy.cluster.hierarchy import DisjointSet
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .collision import MIN_OVERLAP, overlap
from .placement import _boxes, _obstacles, _surface, groups, inspect
from .sweep import (
    _resting_lifts, _resting_loads, _snap_lift, _sweep_intervals, _top_gap,
    leaves_floor, vertical_crossing, wall_contacts, wall_panels,
)
from .tolerances import EPS, LIFT_TOL, MAX_SEAT, SEAT_CLEARANCE, SWEEP_TOL


def _seat(scene, owner, hits, edges, offsets, limit):
    """Plan shallow lifts and carry movable loads before testing each stack."""
    meshes = _obstacles(scene)
    bounds = {k: m.bounds for k, m in meshes.items()}
    max_seat = min(limit, MAX_SEAT)
    lifts = {}
    for a, b in hits:
        # Collision pairs already have positive XZ overlap. Put the higher base first.
        if bounds[a][0, 1] < bounds[b][0, 1]:
            a, b = b, a
        if a not in owner or owner[a] == owner.get(b):
            continue
        if _top_gap(bounds[b], bounds[a]) is None:
            continue
        # A raised rim can extend above the support under the load.
        base, load = meshes[b], meshes[a]
        spans = _sweep_intervals(base, load, -max_seat, 0., support_only=True)
        height = load.extents[1]
        local = min((lo for lo, _ in spans
                     if -max_seat <= lo <= SWEEP_TOL and -lo + EPS < height), default=None)
        if local is None:
            continue
        # Preserve flush contact already carried by a support lift in this pass.
        if (local >= -SWEEP_TOL and b in owner and offsets[owner[b]] > 0
                and abs(offsets[owner[a]] - offsets[owner[b]]) <= SWEEP_TOL):
            continue
        dy = _snap_lift(SEAT_CLEARANCE - local, max_seat)
        lifts[owner[a]] = max(lifts.get(owner[a], 0.), dy)
    return _plan_lifts(meshes, owner, edges, offsets, limit, lifts, inferred=True)


def _plan_lifts(meshes, owner, edges, offsets, limit, lifts, *, inferred=False):
    """Propagate upward corrections and reject infeasible stacks as a unit."""
    if not lifts:
        return [], set()
    max_seat = min(limit, MAX_SEAT)
    movable = set(range(len(offsets)))

    def blocked(i, dy, inferred):
        return (i not in movable or offsets[i] + dy > limit + LIFT_TOL
                or (inferred and dy > max_seat + LIFT_TOL))

    # Include fixed attachment links even if an intermediate part has no collision mesh.
    attached = {e[k] for e in edges if e["kind"] == "attach" for k in ("parent", "child")}
    fixed = (meshes.keys() | attached) - owner.keys()
    component = owner | {uid: i for i, uid in enumerate(sorted(fixed), len(offsets))}
    members = [[] for _ in range(len(offsets) + len(fixed))]
    for uid in meshes:
        members[component[uid]].append(uid)
    supported = [set() for _ in members]
    for edge in edges:
        p, q = component.get(edge["parent"]), component.get(edge["child"])
        if p is None or q is None or p == q:
            continue
        if edge["kind"] == "support":
            supported[p].add(q)
        elif edge["kind"] == "attach":
            # Anchored assemblies lack a shared movable owner. Trace both ways.
            supported[p].add(q)
            supported[q].add(p)

    # Bound propagation even for cyclic support declarations. Join only
    # active dependencies so a blocked stack cannot veto a separate repair.
    stacks = DisjointSet(lifts)
    infeasible = {p for p, dy in lifts.items() if blocked(p, dy, inferred)}
    pending = set(lifts)
    for _ in range(len(members)):
        if not pending:
            break
        changed = set()
        for p in pending:
            required = {q: lifts[p] for q in supported[p]}
            for a in members[p]:
                for b, dy in _resting_lifts(meshes, a, meshes, lifts[p]):
                    q = component[b]
                    if q != p:
                        dy = _snap_lift(dy, max_seat)
                        required[q] = max(required.get(q, 0.), dy)
            for q, req in required.items():
                stacks.add(q)
                stacks.merge(p, q)
                if blocked(q, req, q not in supported[p]):
                    infeasible.add(q)
                # Keep tracing hypothetical lifts past the cap so all higher
                # loads join the frozen stack, even if they were flush.
                if req > lifts.get(q, 0.):
                    lifts[q] = req
                    changed.add(q)
        pending = changed
    plans, frozen = [], set()
    for stack in stacks.subsets():
        if stack & infeasible:
            # Horizontal separation must not push a stranded load off its support.
            frozen.update(stack & movable)
        else:
            plans.append({i: _snap_lift(offsets[i] + lifts[i], limit) for i in stack})
    return plans, frozen


def _separate(scene, meshes, owner, boxes, limit, report, frozen, initial=None, floor_bounds=None):
    """Minimum total horizontal displacement for local separating planes.

    Signed motion uses two non-negative variables per axis. Only existing
    conflicts may have slack. Nearby separated pairs constrain the available
    room, so a chain can move together without pushing through its neighbour.
    """
    bounds = {k: m.bounds for k, m in meshes.items()}
    contacts = set(report["collisions"])
    n_groups = len(set(owner.values()))
    n = 4 * n_groups
    costs = [1.] * n
    matrix, rhs = [], []
    panels = {}

    def wall_contact(item, fixed):
        if fixed not in panels:
            panels[fixed] = list(wall_panels(meshes[fixed]))
        found = False
        for normal, distance in wall_contacts(meshes[item], panels[fixed], floor_bounds):
            # Even a sub-physics-tolerance hit can be a raw collision when
            # other panels surround the item. Clear the actual face by 2 mm.
            if distance + SEAT_CLEARANCE > limit:
                continue
            j = len(rhs)
            x, _, z = normal
            for i, coefficient in enumerate((-x, x, -z, z)):
                matrix.append((j, owner[item]*4 + i, coefficient))
            matrix.append((j, len(costs), -1))
            costs.append(10.)
            rhs.append(-float(distance + SEAT_CLEARANCE))
            found = True
        return found

    def plane(a, b, obstacle, weight):
        # Lower or upper side on X or Z, preserving the closest separation.
        lo, hi = bounds[a]
        low, high = obstacle
        if min(hi[1], high[1]) - max(lo[1], low[1]) <= MIN_OVERLAP:
            return
        distances = (high[0]-lo[0], hi[0]-low[0], high[2]-lo[2], hi[2]-low[2])
        side = int(np.argmin(distances))
        distance = distances[side]
        if distance > limit * ((a in owner) + (b in owner)) + 1e-6 or distance < -2*limit:
            return
        j = len(rhs)
        for key, sign in ((a, 1), (b, -1)):
            if key in owner:
                matrix.extend([(j, owner[key]*4 + side, -sign),
                               (j, owner[key]*4 + (side ^ 1), sign)])
        if not weight:
            # Interlocking bounds with separated surfaces must not close further.
            distance = min(distance, 0.)
        if distance > MIN_OVERLAP:
            matrix.append((j, len(costs), -1))
            costs.append(weight)
            distance += .002
        rhs.append(-float(distance))

    for b, a in combinations(bounds, 2):
        if owner.get(a) != owner.get(b):
            hit = (a, b) in contacts
            if hit and (a in owner) != (b in owner):
                item, fixed = (a, b) if a in owner else (b, a)
                if wall_contact(item, fixed):
                    continue
            plane(a, b, bounds[b], 10. if hit else 0.)
    for k in sorted(owner.keys() & bounds.keys()):
        span = overlap(bounds[k], boxes)
        nearby = boxes[(span[:, 1] > MIN_OVERLAP) & (span[:, [0, 2]] > -limit).all(1)]
        if len(nearby):
            obstacle = nearby[:, 0].min(0), nearby[:, 1].max(0)
            plane(k, None, obstacle, 100. if k in report["blocked"] else 0.)

    if len(costs) == n:
        return
    rows, cols, vals = zip(*matrix)
    constraints = coo_matrix((vals, (rows, cols)), shape=(len(rhs), len(costs)))
    max_dx = [0.0] * n_groups
    min_dx = [0.0] * n_groups
    max_dz = [0.0] * n_groups
    min_dz = [0.0] * n_groups
    if initial is not None:
        for k, idx in owner.items():
            if k in initial:
                dx = float(scene.instances[k].transform[0, 3] - initial[k][0])
                dz = float(scene.instances[k].transform[2, 3] - initial[k][2])
                max_dx[idx] = max(max_dx[idx], dx)
                min_dx[idx] = min(min_dx[idx], dx)
                max_dz[idx] = max(max_dz[idx], dz)
                min_dz[idx] = min(min_dz[idx], dz)
    movement = []
    for idx in range(n_groups):
        if idx in frozen:
            movement.extend([(0, 0)] * 4)
        else:
            movement.extend([
                (0, max(0.0, limit - max_dx[idx])),
                (0, max(0.0, limit + min_dx[idx])),
                (0, max(0.0, limit - max_dz[idx])),
                (0, max(0.0, limit + min_dz[idx])),
            ])
    result = linprog(costs, A_ub=constraints, b_ub=rhs,
                     bounds=movement + [(0, None)]*(len(costs)-n))
    if result.success:
        for k, index in owner.items():
            xp, xm, zp, zm = result.x[4*index:4*index+4]
            scene.instances[k].transform[:3, 3] += [xp-xm, 0., zp-zm]


def _failures(report):
    pairs = {("overlap", a, b) for a, b in report["collisions"]}
    route = {("blocked", key, i) for key, ids in report["blocked"].items() for i in ids}
    links = {(r["kind"], r["parent"], r["child"]) for r in report["relations"] if not r["passed"]}
    return pairs | route | links


def _corner_nudges(scene, owner, free, hits, edges, limit, frozen):
    """Plan tiny multi-normal shifts for L-corner collisions with declared support/contact edges."""
    if not hits or not edges:
        return []
    meshes = _obstacles(scene)
    by_pair = {}
    supported_children = {}
    for edge in edges:
        kind = edge.get("kind")
        if kind not in ("support", "contact"):
            continue
        key = (edge["parent"], edge["child"])
        by_pair.setdefault(key, []).append(edge)
        if kind == "support":
            supported_children.setdefault(edge["parent"], set()).add(edge["child"])

    max_step = min(limit, 0.008)
    nudges = {}
    for a, b in hits:
        for parent, child in ((a, b), (b, a)):
            if child not in owner or owner.get(parent) == owner[child]:
                continue
            idx = owner[child]
            if idx in frozen or idx in nudges:
                continue
            pair_edges = by_pair.get((parent, child))
            if not pair_edges or not any(e["kind"] == "contact" for e in pair_edges):
                continue
            if parent not in meshes or child not in meshes:
                continue
            members = set(free[idx])
            # Never nudge a group that supports an external (e.g. locked) load.
            if any((supported_children.get(m, set()) - members) for m in members):
                continue
            if any(next(_resting_loads(meshes, m, meshes.keys() - members, dy=0.005), None) is not None
                   for m in members if m in meshes):
                continue
            normals = []
            delta = np.zeros(3, dtype=float)
            for edge in pair_edges:
                raw_n = [0.0, 1.0, 0.0] if edge["kind"] == "support" else edge.get("normal")
                if raw_n is None:
                    continue
                n = np.asarray(raw_n, dtype=float)
                if n.shape != (3,) or not np.isfinite(n).all():
                    continue
                nlen = float(np.linalg.norm(n))
                if nlen <= 1e-8:
                    continue
                u = n / nlen
                if any(float(np.dot(u, prev)) > 0.99 for prev in normals):
                    continue
                gap, _, _, _ = _surface(meshes[parent], meshes[child], u)
                if gap is None or gap < -min(limit, 0.02) or gap > SEAT_CLEARANCE:
                    continue
                normals.append(u)
                step = min(max_step, max(0.0, SEAT_CLEARANCE - gap))
                delta += step * u
            if np.any(np.abs(delta) > 1e-6) and np.all(np.abs(delta) <= limit + LIFT_TOL):
                idx = owner[child]
                if idx not in nudges:
                    nudges[idx] = delta
    return [{idx: delta} for idx, delta in nudges.items()]


def settle(scene, movable, edges=(), clearance=(), *, limit=.12, floor_bounds=None, vertical_bounds=None):
    """Return a copy and audit. Only accept strict improvements, never new failures.

    The bound is per world axis. Keep rigid components together and anchored
    if any member is fixed. Large gaps and infeasible constraints remain visible.
    """
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("expected a positive movement limit")
    movable, edges, boxes = set(movable), list(edges), _boxes(clearance)
    before = inspect(scene, movable, edges, boxes)
    rigid = groups(scene, [e for e in edges if e["kind"] == "attach"], movable)
    free = [part for part in rigid if movable.issuperset(part)]
    owner = {k: i for i, part in enumerate(free) for k in part}
    current, report = deepcopy(scene), before
    failures = _failures(before)

    def accept(candidate):
        nonlocal current, report, failures
        if floor_bounds is not None or vertical_bounds is not None:
            for k in owner:
                shift = candidate.instances[k].transform[:3, 3] - scene.instances[k].transform[:3, 3]
                if shift.any():
                    bounds = scene.instances[k].world_mesh().bounds
                    if floor_bounds is not None and leaves_floor(bounds, bounds + shift, floor_bounds):
                        return False
                    if vertical_bounds is not None and vertical_crossing(bounds, bounds + shift, vertical_bounds):
                        return False
        test = inspect(candidate, movable, edges, boxes, reference=scene)
        remaining = _failures(test)
        if remaining < failures:
            current, report, failures = candidate, test, remaining
            return True
        return False

    horizontal = DisjointSet(range(len(free)))

    # Batch independent corrections, splitting conflicts instead of dropping all.
    def rest(stacks):
        if not stacks:
            return
        trial = deepcopy(current)
        for stack in stacks:
            for i, dy in stack.items():
                for k in free[i]:
                    trial.instances[k].transform[1, 3] = scene.instances[k].transform[1, 3] + dy
        if accept(trial):
            # A carried load must follow its support during horizontal separation.
            for stack in stacks:
                for i, j in pairwise(stack):
                    horizontal.merge(i, j)
        elif len(stacks) > 1:
            mid = len(stacks)//2
            rest(stacks[:mid])
            rest(stacks[mid:])

    def offsets():
        return [current.instances[k].transform[1, 3] - scene.instances[k].transform[1, 3]
                for k, *_ in free]

    def corrections():
        for r in report["relations"]:
            if (r["kind"] == "support" and not r["passed"] and r["child"] in owner
                    and r["stable"] and abs(r["gap_m"]) <= limit):
                yield owner[r["child"]], -r["gap_m"]

    # Drop floating objects first, then plan lifts against the updated scene.
    rest([{i: dy} for i, dy in corrections() if dy < 0])
    # Under an overhang the parent's bounds surround the child. Exact deck
    # contact can then register as a triangle collision. Retry rejected drops
    # just outside the 1e-8 m contact tolerance, with the same acceptance gate.
    rest([{i: dy + 2e-8} for i, dy in corrections() if dy < -2e-8])
    lifts = {}
    for i, dy in corrections():
        if dy > 0:
            lifts[i] = max(lifts.get(i, 0.), dy)
    frozen = set()
    if lifts:
        plans, support_frozen = _plan_lifts(_obstacles(current), owner, edges, offsets(), limit, lifts)
        frozen |= support_frozen
        rest(plans)
    if owner and report["collisions"]:
        plans, seat_frozen = _seat(current, owner, report["collisions"], edges, offsets(), limit)
        frozen |= seat_frozen
        rest(plans)
    if owner and report["collisions"] and edges:
        def apply_corner_nudges(items):
            if not items:
                return
            trial = deepcopy(current)
            ok = True
            for item in items:
                for i, vec in item.items():
                    for k in free[i]:
                        nxt = trial.instances[k].transform[:3, 3] + vec
                        if np.any(np.abs(nxt - scene.instances[k].transform[:3, 3]) > limit + LIFT_TOL):
                            ok = False
                            break
                        trial.instances[k].transform[:3, 3] = nxt
                    if not ok:
                        break
            if ok and accept(trial):
                return
            if len(items) > 1:
                mid = len(items) // 2
                apply_corner_nudges(items[:mid])
                apply_corner_nudges(items[mid:])

        apply_corner_nudges(_corner_nudges(current, owner, free, report["collisions"], edges, limit, frozen))
    if owner and (report["collisions"] or report["blocked"]):
        trial = deepcopy(current)
        # A stack may already be seated, including on a later settle() call.
        meshes = _obstacles(current)
        contacts = set(report["collisions"])
        movable_meshes = owner.keys() & meshes.keys()
        for base in meshes:
            candidates = meshes if base in owner else movable_meshes
            for load in _resting_loads(meshes, base, candidates, dy=.005):
                if base not in owner:
                    # Don't resolve a rim collision by sliding the load off a fixed deck.
                    if (base, load) in contacts or (load, base) in contacts:
                        frozen.add(owner[load])
                elif load in owner:
                    horizontal.merge(owner[base], owner[load])
                else:
                    frozen.add(owner[base])
        group = {i: j for j, stack in enumerate(horizontal.subsets()) for i in stack}
        xz_owner = {k: group[i] for k, i in owner.items()}
        initial = {k: scene.instances[k].transform[:3, 3] for k in xz_owner}
        _separate(trial, meshes, xz_owner, boxes, limit, report, {group[i] for i in frozen},
                  initial=initial, floor_bounds=floor_bounds)
        accept(trial)
    delta = {k: current.instances[k].transform[:3, 3] - scene.instances[k].transform[:3, 3]
             for k in sorted(owner)}
    return current, dict(before=before, after=report,
                         shifts={k: v.tolist() for k, v in delta.items() if np.any(v)})
