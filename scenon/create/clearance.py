"""Settling targets, floor detection and free-orbit camera clearance."""
from collections import deque
from itertools import combinations
import math
import re

import numpy as np
import trimesh as tm

from ..core.collision import intersects
from ..core.layout import _obstacles, _resting_loads, settle as settle_layout
from ..core.scene import Scene
from ..core.walk_surfaces import excluded_surface
from .bind import _dependent_closure, _is_arch_uid
from .canopy import (
    _component_bounds, _overhead_bounds, _overhead_components, _projected_areas,
    _projected_floor_tops, _projected_overlap_area, _union_polygon_area,
)
from .elevation import HeightField, MIN_NORMAL_Y, _is_walkable_surface_uid, walk_masks
from .walk_snap import PLAYER_HEIGHT as PLAYER_HEIGHT, PLAYER_RADIUS as PLAYER_RADIUS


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
    # Creation bakes yaw around a bounds center. The authored transforms
    # retain the true group pivots, including for asymmetric parts.
    parent, child = edge["parent"], edge["child"]
    delta = scene.instances[parent].transform @ np.linalg.inv(reference.instances[parent].transform)
    basis = delta[:3, :3]
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-6) or np.linalg.det(basis) <= 0:
        return False
    for uid in (parent, child):
        if not np.allclose(delta @ reference.instances[uid].transform,
                           scene.instances[uid].transform, atol=1e-5, rtol=0):
            return False
        expected = reference.instances[uid].world_mesh().apply_transform(delta)
        actual = scene.instances[uid].world_mesh()
        if (expected.vertices.shape != actual.vertices.shape
                or not np.allclose(expected.bounds, actual.bounds, atol=1e-4, rtol=0)
                or not np.allclose(expected.vertices, actual.vertices, atol=1e-4, rtol=0)):
            return False
    return True


def _legacy_slab(mesh):
    """Rank near-zero levels by area so finely tessellated trim cannot lift a slab."""
    lo, hi = mesh.bounds
    span_x, span_z = (hi-lo)[::2]
    if lo[1] > .05 or min(span_x, span_z) < 1.:
        return None
    ys = mesh.triangles[:, :, 1]
    up = mesh.face_normals[:, 1] >= MIN_NORMAL_Y
    if hi[1] <= .16 and up.any() and (ys[up] >= hi[1]-1e-6).all():
        return span_x*span_z, float(hi[1]), None
    slab = up & (np.ptp(ys, axis=1) <= 1e-6) & (ys[:, 0] >= -.05) & (ys[:, 0] <= .16+1e-6)
    levels, ids = np.unique(ys[slab, 0].round(6), return_inverse=True)
    areas = np.bincount(ids, weights=mesh.area_faces[slab])
    area = areas.max(initial=0.)
    if area < 1. or np.any(np.ptp(mesh.triangles[slab, :, ::2], axis=(0, 1)) < 1.):
        return None
    top = float(levels[areas.argmax()])
    return area, top, _walk_floor_faces(mesh, top)


def _floor_geometry(scene: Scene, *, include_visuals: bool = False, named=False):
    """Keep legacy slab extraction unless a named surface adds walkable levels."""
    floors, candidates, others = [], [], []
    explicit = {}
    for uid, inst in scene.instances.items():
        if not inst.collision and not include_visuals:
            continue
        mesh = inst.world_mesh()
        if not inst.collision or excluded_surface(uid):
            others.append((uid, mesh))
            continue
        legacy = _legacy_slab(mesh)
        tops = mesh.triangles[mesh.face_normals[:, 1] >= MIN_NORMAL_Y] if _is_walkable_surface_uid(uid) else None
        if legacy:
            area, top, slab = legacy
        elif tops is not None and len(tops):
            area, top, slab = 0., float(tops[:, :, 1].min()), None
        else:
            others.append((uid, mesh))
            continue
        if tops is not None and len(tops):
            explicit[uid] = mesh
        candidates.append((area, top, uid, mesh, slab))

    # Anchor to the largest slab so a low platform or rug cannot elevate it.
    floor_y = max(candidates, key=lambda row: row[0])[1] if candidates else 0.
    # Classify together before choosing the legacy flat-slab path. A curb
    # must remain trim even if its lower floor belongs to a different UID.
    surfaces = list(explicit.values())
    masks = walk_masks(surfaces) if surfaces else []
    if masks and len(surfaces) == len(candidates) and not any(mask.any() for mask in masks):
        # Treat a scene with no accepted treads like a wholly steep surface.
        return [], floor_y, [*others, *explicit.items()]
    elevated = any(
        np.any(abs(mesh.triangles[mask, :, 1] - floor_y) > .04)
        for mesh, mask in zip(surfaces, masks))
    for _, top, uid, mesh, slab in candidates:
        if elevated and uid in explicit:
            floors.append((uid, mesh))  # Retain risers and cliffs for local clipping.
        elif abs(top-floor_y) <= .04:
            if slab is not None and mesh.bounds[1, 1] > (limit := floor_y + .04):
                raised = mesh.triangles[:, :, 1].max(1) > limit
                mesh, trim = mesh.submesh([slab & ~raised, raised], repair=False)
                others.append((uid, trim))
            floors.append((uid, mesh))
        else:
            others.append((uid, mesh))
    return (floors if named else [mesh for _, mesh in floors]), floor_y, others


def _height_field(floors, floor_y, *, placement_uids=()):
    if floors:
        masks = walk_masks(floors)
        heights = [mesh.triangles[mask, :, 1] for mesh, mask in zip(floors, masks)]
        # Preserve small grades on named surfaces without promoting an
        # anonymous sill or mat extracted by the legacy slab heuristic.
        named = [y for uid, y in zip(placement_uids, heights) if len(y) and _is_walkable_surface_uid(uid)]
        # A single level can still carry non-walkable walls or ridges.
        # Keep its full shell for local clipping and solid containment.
        if ((named and np.ptp(np.vstack(named)) > 1e-6)
                or any(mesh.bounds[1, 1] > floor_y + .04 for mesh in floors)
                or any(np.any(y < floor_y - .04) for y in heights)):
            return HeightField.from_floors(floors, masks)


def _walk_floor_faces(mesh, floor_y):
    """Only upward faces at walk height can support the player or furniture."""
    return (mesh.face_normals[:, 1] >= MIN_NORMAL_Y) & (np.abs(mesh.triangles[:, :, 1] - floor_y) <= .04).all(1)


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
    field = _height_field(floors, floor_y)
    architecture = [m for uid, m in obstacles if _is_arch_uid(uid)] + (floors if field else [])
    visible = [mesh.triangles for _, mesh in obstacles]
    if field:
        visible.extend(mesh.triangles for mesh in floors)
    all_visible_tris = np.concatenate(visible) if visible else np.empty((0, 3, 3))
    lo = np.min([mesh.bounds[0, ::2] for mesh in floors], axis=0)
    hi = np.max([mesh.bounds[1, ::2] for mesh in floors], axis=0)
    center = (lo + hi) / 2
    objects = [mesh.bounds.mean(axis=0)[::2] for uid, mesh in obstacles if not _is_arch_uid(uid)]
    target = np.mean(objects, axis=0) if objects else center

    if field:
        field.reference = float(field.triangles[:, :, 1].max())
        floor_y = field.at(target, float(np.median(field.triangles[:, :, 1])))
    ceiling = observation.get("ceiling_y")
    if (type(ceiling) not in (int, float) or not math.isfinite(ceiling)
            or ceiling <= floor_y + 0.6):
        ceiling = floor_y + 2.6
    tops = field.xz if field else _projected_floor_tops(floors, floor_y)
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

    outdoor = observation.get("has_ceiling") is False
    frame_boxes = [(lo, hi)]
    tall_bounds = None
    if outdoor:
        obs_bounds = [mesh.bounds for _, mesh in obstacles if len(mesh.vertices) and np.isfinite(mesh.bounds).all()]
        if obs_bounds:
            sub_lo = np.min([b[0, ::2] for b in obs_bounds], axis=0)
            sub_hi = np.max([b[1, ::2] for b in obs_bounds], axis=0)
            sub_top = max(float(b[1, 1]) for b in obs_bounds)
            # Raise outdoor aim height only for tall subjects (> 3m) so their top fits inside a 60-deg vertical FOV.
            if sub_top - floor_y > 3.0:
                default_at[1] = min(max(default_at[1], floor_y + 0.40 * (sub_top - floor_y)),
                                    height - 0.15, ceiling - 0.31)
                tall_bounds = (sub_lo, sub_hi, sub_top)
            span = np.maximum(sub_hi - sub_lo, 0.0)
            # Keep tall subjects inside a 60-degree vertical FOV and place inset=0.18 corners outside the cluster.
            height_pad = min(max(0.0, (sub_top - height) / 0.32), 7.5)
            margin = max(3.0, 0.25 * float(np.max(span)), height_pad)
            half_box = (0.5 * span + margin) / 0.64
            sub_center = (sub_lo + sub_hi) / 2
            tight_lo = np.maximum(lo, sub_center - half_box)
            tight_hi = np.minimum(hi, sub_center + half_box)
            if np.all(tight_hi - tight_lo >= 1.6) and (
                np.any(tight_lo > lo + 0.25) or np.any(tight_hi < hi - 0.25)
            ):
                frame_boxes = [(tight_lo, tight_hi), (lo, hi)]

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

    def corner_view(corner, level, nearby, t_max, clearance, at, *, check_fov=True):
        for x, z in np.linspace(corner, target, 21, endpoint=False):
            base = field.at([x, z], floor_y) if field else floor_y
            y = level + (base-floor_y)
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
            if check_fov and tall_bounds is not None:
                s_lo, s_hi, s_top = tall_bounds
                fwd = np.subtract(aim, eye, dtype=float)
                fwd_norm = float(np.linalg.norm(fwd))
                if fwd_norm > 1e-9:
                    fwd /= fwd_norm
                    right = np.cross(fwd, [0.0, 1.0, 0.0])
                    r_norm = float(np.linalg.norm(right))
                    if r_norm > 1e-9:
                        cam_up = np.cross(right / r_norm, fwd)
                        tan_half = math.tan(math.radians(30.0)) - 1e-4
                        top_corners = (
                            (float(s_lo[0]), s_top, float(s_lo[1])),
                            (float(s_lo[0]), s_top, float(s_hi[1])),
                            (float(s_hi[0]), s_top, float(s_lo[1])),
                            (float(s_hi[0]), s_top, float(s_hi[1])),
                        )
                        if any((depth := float(np.dot(np.subtract(p, eye), fwd))) <= 1e-6
                               or float(np.dot(np.subtract(p, eye), cam_up)) >= depth * tan_half
                               for p in top_corners):
                            continue
            if not _sightline_clear(eye, aim, all_visible_tris, t_min=0.001, t_max=t_max):
                continue
            # Relaxation near the target may graze furniture, but must not look through walls.
            if t_max < 0.999 and any(
                not _sightline_clear(eye, aim, mesh.triangles, t_min=0.001, t_max=0.999)
                for mesh in architecture
            ):
                continue
            # A roof joined to a wall can sit below the eye even when the view misses its edge.
            start = base + .04 if field else min(default_at[1], at[1])
            vertical = _ray_triangle_hits([x, start, z], eye, all_visible_tris)
            if np.any((vertical > 0) & (vertical <= 1)):
                continue
            # Test triangles and solid containment, even for non-colliding visual meshes.
            camera = tm.creation.box([2 * clearance] * 3).apply_translation(eye)
            if any(intersects(camera, mesh) for mesh in nearby):
                continue
            if outdoor and clearance >= 0.15:
                # Reject wall-grazing outdoor overview shots where a foreground obstacle fills the side FOV.
                dx, dz = aim[0] - x, aim[2] - z
                horiz = math.hypot(dx, dz)
                probe = min(2.4, 0.40 * horiz)
                if probe > 0.35 and horiz > 1e-6:
                    ux, uz = dx / horiz, dz / horiz
                    blocked_side = False
                    for s in (-0.30, 0.30):
                        rx = ux - s * uz
                        rz = uz + s * ux
                        norm = math.hypot(rx, rz)
                        side_end = [x + probe * rx / norm, y + 0.35 * (aim[1] - y), z + probe * rz / norm]
                        if not _sightline_clear(eye, side_end, all_visible_tris, t_min=0.001, t_max=0.999):
                            blocked_side = True
                            break
                    if blocked_side:
                        continue
            return {"eye": eye, "at": aim, "up": [0, 1, 0], "fov": 60}
        return None

    # Near-axis views can look along a divider that passes close to the target.
    insets = (0.18, 0.10, 0.26, 0.05, (0.49, 0.18), (0.18, 0.49))

    def corner_pairs(at, heights, clearance, t_max):
        fov_modes = (True, False) if (tall_bounds is not None and t_max < 0.999) else (True,)
        for check_fov in fov_modes:
            for box_lo, box_hi in frame_boxes:
                box_center = (box_lo + box_hi) / 2
                for y in heights:
                    nearby = (floors if field else []) + [mesh for _, mesh in obstacles
                              if field or mesh.bounds[0, 1] - clearance <= y <= mesh.bounds[1, 1] + clearance]
                    for inset in insets:
                        for diagonal in ([1, 1], [1, -1]):
                            offset = (0.5 - np.asarray(inset)) * (box_hi - box_lo) * diagonal
                            yield [corner_view(corner, y, nearby, t_max, clearance, at, check_fov=check_fov)
                                   for corner in (box_center - offset, box_center + offset)]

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
            if all(views) and bearing_pair(at, views):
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
