"""Settling targets, floor detection and free-orbit camera clearance."""
from collections import deque
from itertools import combinations
import math
import re

import numpy as np
import trimesh as tm

from ..core.collision import intersects
from ..core.layout import _obstacles, _resting_loads, check as check_relations, settle as settle_layout
from ..core.scene import Scene
from .bind import _dependent_closure, _is_arch_uid
from .canopy import (
    _component_bounds, _overhead_bounds, _overhead_components, _projected_areas,
    _projected_floor_tops, _projected_overlap_area, _union_polygon_area,
)

PLAYER_HEIGHT = 1.65
PLAYER_RADIUS = 0.18


def _settle_targets(scene: Scene, movable: list[str], locked_set: set[str], relations: list[dict],
                    *, permission) -> set[str]:
    """Expand permitted offenders through declared dependents and flush, undeclared loads."""
    targets = {dep for uid in movable for dep in _dependent_closure(uid, relations)} - locked_set
    # Each newly discovered load may itself carry further loads.
    meshes = _obstacles(scene)
    pending = deque(targets & meshes.keys())
    while pending:
        parent = pending.popleft()
        candidates = meshes.keys() - targets - locked_set
        for uid in _resting_loads(meshes, parent, candidates):
            ok, _ = permission({"op": "move", "uid": uid}, locked_set, relations)
            if not ok:
                continue
            added = _dependent_closure(uid, relations) - targets
            if added.isdisjoint(locked_set):
                targets.update(added)
                pending.extend(added & meshes.keys())
    return targets


def _rigid_attachment(scene: Scene, reference: Scene, edge: dict) -> bool:
    if not check_relations(scene, [edge], reference)["passed"]:
        return False
    # Creation bakes yaw into the vertices, so the relative poses alone can match.
    parent, child = edge["parent"], edge["child"]
    delta = scene.instances[parent].mesh_transform @ np.linalg.inv(reference.instances[parent].mesh_transform)
    for uid in (parent, child):
        expected = reference.instances[uid].world_mesh().apply_transform(delta)
        actual = scene.instances[uid].world_mesh()
        if (expected.vertices.shape != actual.vertices.shape
                or not np.allclose(expected.bounds, actual.bounds, atol=1e-4, rtol=0)
                or not np.allclose(expected.vertices, actual.vertices, atol=1e-4, rtol=0)):
            return False
    return True


def _floor_geometry(scene: Scene, *, include_visuals: bool = False, named=False):
    """Separate compiled floor slabs from obstacles for walking and camera placement."""
    floors, floor_candidates, other_meshes = [], [], []
    for uid, inst in scene.instances.items():
        if not inst.collision and not include_visuals:
            continue
        mesh = inst.world_mesh()
        lo, hi = mesh.bounds
        span_x, span_z = float(hi[0] - lo[0]), float(hi[2] - lo[2])
        if not inst.collision or lo[1] > 0.05 or span_x < 1.0 or span_z < 1.0:
            other_meshes.append((uid, mesh))
            continue
        # Only single-level legacy slabs can use the bounding-box top.
        ys = mesh.triangles[:, :, 1]
        upward = mesh.face_normals[:, 1] > .7
        if hi[1] <= .16 and (ys[upward] >= hi[1] - 1e-6).all():
            floor_candidates.append((span_x * span_z, float(hi[1]), uid, mesh, None))
            continue
        # Rank horizontal levels by area so finely tessellated trim cannot lift the floor.
        slab = upward & (np.ptp(ys, axis=1) <= 1e-6) & (ys[:, 0] >= -.05) & (ys[:, 0] <= .16 + 1e-6)
        levels, ids = np.unique(ys[slab, 0].round(6), return_inverse=True)
        areas = np.bincount(ids, weights=mesh.area_faces[slab])
        area = areas.max(initial=0.)
        if area < 1.0 or np.any(np.ptp(mesh.triangles[slab, :, ::2], axis=(0, 1)) < 1.0):
            other_meshes.append((uid, mesh))
            continue
        top = float(levels[areas.argmax()])
        floor_candidates.append((area, top, uid, mesh, _walk_floor_faces(mesh, top)))
    # Anchor floor_y to the largest slab so a low platform or rug cannot elevate it.
    floor_y = max(floor_candidates, key=lambda row: row[0])[1] if floor_candidates else 0.0
    for _, top, uid, mesh, slab in floor_candidates:
        if abs(top - floor_y) <= 0.04:
            if slab is not None and mesh.bounds[1, 1] > (limit := floor_y + .04):
                raised = mesh.triangles[:, :, 1].max(1) > limit
                mesh, trim = mesh.submesh([slab & ~raised, raised], repair=False)
                other_meshes.append((uid, trim))
            floors.append((uid, mesh) if named else mesh)
        else:
            other_meshes.append((uid, mesh))
    return floors, floor_y, other_meshes


def _walk_floor_faces(mesh, floor_y):
    """Only upward faces at walk height can support the player or furniture."""
    return (mesh.face_normals[:, 1] > .5) & (np.abs(mesh.triangles[:, :, 1] - floor_y) <= .04).all(1)


def _ray_triangle_hits(origin, end, tris):
    """Two-sided Möller–Trumbore intersections in units of the unnormalized segment."""
    direction = np.subtract(end, origin, dtype=float)
    a, b, c = tris.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    p = np.cross(direction, ac)
    det = np.einsum("ij,ij->i", ab, p)
    valid = np.abs(det) > 1e-12
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
    offset = origin - a
    q = np.cross(offset, ab)
    u = np.einsum("ij,ij->i", offset, p) * inv
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", ac, q) * inv
    return t[valid & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)]


def _sightline_clear(eye, at, all_tris, t_min=0.01, t_max=0.999):
    """Check for obstructions in the open interval (t_min, t_max) from eye to target."""
    t = _ray_triangle_hits(eye, at, all_tris)
    return not np.any((t > t_min) & (t < t_max))


def _select_free_orbit_views(scene: Scene, observation: dict) -> tuple[list[dict], bool]:
    """Return the selected views and whether they came from an opposing pair."""
    floors, floor_y, obstacles = _floor_geometry(scene, include_visuals=True)
    if not floors:
        raise ValueError("No compiled floor slabs for free-orbit cameras")
    visible = [mesh.triangles for _, mesh in obstacles]
    all_visible_tris = np.concatenate(visible) if visible else np.empty((0, 3, 3))
    lo = np.min([mesh.bounds[0, ::2] for mesh in floors], axis=0)
    hi = np.max([mesh.bounds[1, ::2] for mesh in floors], axis=0)
    center = (lo + hi) / 2
    objects = [mesh.bounds.mean(axis=0)[::2] for uid, mesh in obstacles if not _is_arch_uid(uid)]
    target = np.mean(objects, axis=0) if objects else center

    ceiling = observation.get("ceiling_y")
    if (type(ceiling) not in (int, float) or not math.isfinite(ceiling)
            or ceiling <= floor_y + 0.6):
        ceiling = floor_y + 2.6
    tops = _projected_floor_tops(floors, floor_y)
    floor_area = None

    # A room-spanning canopy limits the camera even below the panel threshold.
    overhead_min_y = floor_y + PLAYER_HEIGHT
    local_panels = []
    for uid, mesh in obstacles:
        named_roof = re.fullmatch(r"(ceiling|roof)(_?\d+)?", uid, re.I)
        for lower, upper, slab_tris in _overhead_components(mesh, floor_y):
            left, right = lower[::2], upper[::2]
            bounds_overlap = np.minimum(hi, right) - np.maximum(lo, left)
            if not len(slab_tris) or np.any(bounds_overlap <= 0):
                continue
            if floor_area is None:
                floor_area = _union_polygon_area(tops)
            covered = _projected_overlap_area(slab_tris, tops, floor_area=floor_area)
            if covered <= 1e-6:  # Ignore edge contact over gaps, even for local panels.
                continue
            if named_roof or covered >= (0.5 - 1e-4) * floor_area:
                ceiling = min(ceiling, float(lower[1]))
            elif lower[1] > overhead_min_y:
                if np.all(bounds_overlap >= 1.0):
                    ceiling = min(ceiling, float(lower[1]))
                else:
                    local_panels.append((left, right, lower[1]))

    max_eye_y = floor_y + 2.2
    eye_heights = []
    for view in observation.get("key_views") or ():
        eye = view.get("eye") if isinstance(view, dict) else None
        if not isinstance(eye, (list, tuple)) or len(eye) < 2:
            continue
        y = eye[1]
        if type(y) in (int, float) and math.isfinite(y) and floor_y + 1.1 < y < ceiling - 0.18:
            eye_heights.append(y)
    if eye_heights:
        median_eye_y = float(np.median(eye_heights))
        if median_eye_y > max_eye_y:
            max_eye_y = min(median_eye_y, ceiling - 0.35)
    default_at = [float(target[0]), min(floor_y + 0.75, ceiling - 0.31), float(target[1])]
    height = min(max(floor_y + 1.65, ceiling - 0.45), max_eye_y, ceiling - 0.18)
    if not np.isfinite([*lo, *hi, *default_at, height]).all():
        raise ValueError("Non-finite free-orbit camera geometry")

    def containing_meshes(at, *, architecture_only=False):
        target_box = tm.creation.box([0.001] * 3).apply_translation(at)
        for uid, mesh in obstacles:
            if architecture_only and not _is_arch_uid(uid):
                continue
            lower, upper = mesh.bounds
            if np.all((lower < at) & (at < upper)) and intersects(target_box, mesh):
                yield mesh

    # The object centroid can land inside a solid divider. Aim at its top surface in that case.
    enclosing_mesh = None
    for mesh in containing_meshes(default_at):
        hits = _ray_triangle_hits(default_at, [default_at[0], height, default_at[2]], mesh.triangles)
        above = hits[(hits > 0) & (hits < 1)]
        if above.size:
            default_at[1] += float(above.min()) * (height - default_at[1])
            enclosing_mesh = None
            break
        enclosing_mesh = mesh

    # Prefer a visible tabletop, but keep the original target if it gives better views.
    x, start_y, z = default_at
    top_heights = []
    limit_y = min(height - 0.15, overhead_min_y, ceiling - 0.31)
    if limit_y > start_y:
        for uid, mesh in obstacles:
            lower, upper = mesh.bounds
            if (_is_arch_uid(uid) or upper[1] <= start_y or lower[1] > limit_y
                    or np.any(target < lower[::2]) or np.any(target > upper[::2])):
                continue
            upward = mesh.triangles[mesh.face_normals[:, 1] > 0.5]
            hits = _ray_triangle_hits(default_at, [x, limit_y, z], upward)
            top_hits = hits[(hits > 0) & (hits <= 1)]
            top_heights.extend((start_y + top_hits * (limit_y - start_y)).tolist())

    candidate_targets = []
    for y in sorted(top_heights, reverse=True):
        if candidate_targets and candidate_targets[-1][1] - y <= 0.01:
            continue
        raised_at = [x, y, z]
        if not any(containing_meshes(raised_at, architecture_only=True)):
            candidate_targets.append(raised_at)
    candidate_targets.append(default_at)

    edges = np.roll(tops, -1, axis=1) - tops

    def supported(x, z):
        sides = edges[:, :, 0] * (z - tops[:, :, 1]) - edges[:, :, 1] * (x - tops[:, :, 0])
        low, high = sides.min(axis=1), sides.max(axis=1)
        return np.any(((low >= 0) & (high > 0)) | ((high <= 0) & (low < 0)))

    def clears_panels(x, y, z, at):
        # Clip the eye-to-target segment to each smaller panel's XZ footprint.
        # Entry at t=0 means the eye itself is directly under the panel.
        origin = np.array([x, z])
        direction = target - origin
        for left, right, underside in local_panels:
            if y <= underside - 0.15:
                continue
            a, b = (left - origin) / direction, (right - origin) / direction
            entry = max(0, np.minimum(a, b).max())
            exit_t = min(1, np.maximum(a, b).min())
            if entry <= exit_t and y + entry * (at[1] - y) > underside - 0.15:
                return False
        return True

    def corner_view(corner, y, nearby, t_max, clearance, at):
        for x, z in np.linspace(corner, target, 21, endpoint=False):
            eye = [float(x), float(y), float(z)]
            if math.dist(eye, at) < 0.8 or min(abs(x - at[0]), abs(z - at[2])) < 1e-6:
                break
            if not supported(x, z) or not clears_panels(x, y, z, at):
                continue
            # A floor-to-roof support has no reachable top. Aim at its surface
            # along the same ray, keeping the rest of the sightline test intact.
            aim = at
            if at is default_at and enclosing_mesh is not None:
                hits = _ray_triangle_hits(at, eye, enclosing_mesh.triangles)
                exits = hits[(hits > 0) & (hits < 1)]
                if not exits.size:
                    continue
                aim = (at + exits.min() * np.subtract(eye, at)).tolist()
                if math.dist(eye, aim) < 0.8:
                    break
            if not _sightline_clear(eye, aim, all_visible_tris, t_min=0.001, t_max=t_max):
                continue
            # Relaxation near the target may graze furniture, but must not look through walls.
            if t_max < 0.999 and any(
                not _sightline_clear(eye, aim, mesh.triangles, t_min=0.001, t_max=0.999)
                for uid, mesh in obstacles if _is_arch_uid(uid)
            ):
                continue
            # A roof joined to a wall can sit below the eye even when the view misses its edge.
            vertical = _ray_triangle_hits([x, min(default_at[1], at[1]), z], eye, all_visible_tris)
            if np.any((vertical > 0) & (vertical <= 1)):
                continue
            # Test triangles and solid containment, even for non-colliding visual meshes.
            camera = tm.creation.box([2 * clearance] * 3).apply_translation(eye)
            if not any(intersects(camera, mesh) for mesh in nearby):
                return {"eye": eye, "at": aim, "up": [0, 1, 0], "fov": 60}
        return None

    # Near-axis views can look along a divider that passes close to the target.
    insets = (0.18, 0.10, 0.26, 0.05, (0.49, 0.18), (0.18, 0.49))

    def corner_pairs(at, heights, clearance, t_max):
        for y in heights:
            nearby = [mesh for _, mesh in obstacles
                      if mesh.bounds[0, 1] - clearance <= y <= mesh.bounds[1, 1] + clearance]
            for inset in insets:
                for diagonal in ([1, 1], [1, -1]):
                    offset = (0.5 - np.asarray(inset)) * (hi - lo) * diagonal
                    yield [corner_view(corner, y, nearby, t_max, clearance, at)
                           for corner in (center - offset, center + offset)]

    def bearing_pair(at, candidates):
        # Different heights on the same XZ ray count as one direction.
        bearings = [(math.atan2(v["eye"][2] - at[2], v["eye"][0] - at[0]), v) for v in candidates]
        pair = []
        widest = 0.0
        for (a, first), (b, second) in combinations(bearings, 2):
            angle = abs(math.remainder(a - b, math.tau))
            if angle >= math.pi / 4 - 1e-9 and angle > widest:
                widest = angle
                pair = [first, second]
        return pair

    def collect_views(at, heights, clearance, t_max):
        singles = []
        for views in corner_pairs(at, heights, clearance, t_max):
            if all(views):
                return views, singles
            singles.extend(view for view in views if view is not None)
        return [], singles

    def _search_views_for_target(at):
        best = None

        def consider(views, strict_ok, opposing, tier):
            nonlocal best
            min_eye_y = min(view["eye"][1] for view in views)
            rank = (bool(views), len(views), strict_ok, tier, opposing, min_eye_y)
            if best is None or rank > best[0]:
                best = rank, views, opposing

        lower_y = max(floor_y + 0.4, at[1])
        for tier, clearance in ((2, 0.18), (1, 0.08), (0, 0.03)):
            upper_y = ceiling - max(0.15, clearance + 0.02)
            if lower_y >= upper_y:
                continue
            highest = min(height, upper_y - 0.01)
            if highest <= lower_y:
                # The usual ceiling padding can consume an otherwise valid tier.
                heights = [0.5 * (lower_y + upper_y)]
            else:
                lowest = min(highest, max(floor_y + 1.1, lower_y + 0.01))
                heights = np.linspace(highest, lowest, 1 + math.ceil((highest - lowest) / 0.15))
            # Even the midpoint can round to an endpoint when the bounds are adjacent floats.
            heights = [y for y in heights if lower_y < y < upper_y]
            if not heights:
                continue
            strict_opposing, strict = collect_views(at, heights, clearance, 0.999)
            pair = strict_opposing or bearing_pair(at, strict)
            if pair:
                consider(pair, True, bool(strict_opposing), tier)
                break

            # A tighter tier can still offer an unobstructed pair.
            relaxed_opposing, relaxed = collect_views(at, heights, clearance, 0.90)
            pair = relaxed_opposing or bearing_pair(at, strict + relaxed)
            if pair:
                consider(pair, False, bool(relaxed_opposing), tier)
            elif strict or relaxed:
                single = max(strict or relaxed, key=lambda v: math.dist(v["eye"], at))
                consider([single], bool(strict), False, tier)
        return best

    candidates = (_search_views_for_target(at) for at in candidate_targets)
    best = max(filter(None, candidates), key=lambda result: result[0], default=None)
    return best[1:] if best is not None else ([], False)
