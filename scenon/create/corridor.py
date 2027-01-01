"""Walkable grids, capsule route planning and corridor diagnostics."""
from collections import deque
from functools import cache
import heapq
from itertools import pairwise
import math

import numpy as np
from scipy import ndimage

from ..core.scene import Scene
from .bind import _is_arch_uid, _is_finite_num
# Re-export the Stage 2 operation here. clearance already depends on bind.
from .bind import snap_walk_task_to_free as snap_walk_task_to_free
from .clearance import PLAYER_HEIGHT, PLAYER_RADIUS
from .elevation import HeightField, MAX_GRADIENT, MAX_STEP_HEIGHT, WalkPoint
from .walk_search import _astar_grid, _layer_edges, layer_components
from .sweep import _clip_triangle_polygon as _clip_triangle_polygon, _swept_hit
from .local_clearance import LocalObstacles
from .floor_grid import (
    _point_to_segment_dist2 as _point_to_segment_dist2,
    _rasterize_obstacle_triangles as _rasterize_obstacle_triangles,
    _placement_triangles as _placement_triangles,
    _block_slice_interiors as _block_slice_interiors,
    _floor_grid as _floor_grid,
)


MAX_SNAP = .45


def _supported_run(a, b, boundary, obstacles=(), *, radius=PLAYER_RADIUS, start_y=None, end_y=None):
    # One endpoint is certified. Entering a hole or solid requires crossing
    # its boundary, including vertical faces that project to line segments.
    # Local rims are swept against each continuous height interval in clear_run.
    local_rim = isinstance(obstacles, LocalObstacles) and obstacles.field.needs_local_rim
    if not boundary or (not local_rim and _swept_hit(a, b, np.asarray(boundary), PLAYER_RADIUS)):
        return False
    if isinstance(obstacles, LocalObstacles):
        return obstacles.clear_run(a, b, radius, start_y=start_y, end_y=end_y)
    if isinstance(obstacles, dict):
        obstacles = obstacles.values()
    low, high = np.minimum(a, b) - radius, np.maximum(a, b) + radius
    for tris in obstacles:
        near = ((tris.max(1) >= low) & (tris.min(1) <= high)).all(1)
        if near.any():
            edges = tris[near][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 2)
            if _swept_hit(a, b, edges, radius):
                return False
    return True


def _build_walk_grid(scene: Scene, observation: dict, *, boundary=None, strict=False,
                     extra_margin: float = 0.12, allow_tight_fallback: bool = True, adaptive=False, anchors=()):
    """Build floor-supported and triangle-exact capsule-clearance occupancy grid over compiled colliders."""
    adaptive_margin = PLAYER_RADIUS + extra_margin + .002 if adaptive else None
    xs, zs, floor_y, supported, obs_by_uid, grid_diag, _ = _floor_grid(
        scene, observation, boundary, strict, adaptive_margin=adaptive_margin, anchors=anchors)

    margin = PLAYER_RADIUS + extra_margin + grid_diag
    free = supported & ~obs_by_uid.blocked(xs, zs, margin)
    if not np.any(free) and allow_tight_fallback and not strict and extra_margin > 0.04:
        margin = PLAYER_RADIUS + 0.04 + grid_diag
        free = supported & ~obs_by_uid.blocked(xs, zs, margin)
    return xs, zs, floor_y, supported, free, obs_by_uid, margin


def open_floor_spots(scene: Scene, observation: dict, walk_task: dict | None = None, *,
                     max_spots: int = 6, min_clearance: float = 0.35) -> list[dict]:
    """Find separated centers of clear disks on the actual floor, reserving the walk route."""
    if max_spots <= 0 or not scene.instances:
        return []
    # Empty groups have no mesh bounds. Omit them from both floor and route queries.
    populated = {uid: obj for uid, obj in scene.instances.items() if any(len(p.mesh.faces) for p in obj.parts.values())}
    if len(populated) != len(scene.instances):
        scene = Scene(instances=populated)
    grid = _floor_grid(scene, observation, None, True, placement=True)
    if grid is None:
        return []
    xs, zs, floor_y, supported, obstacles, half_diag, edge_dist2 = grid
    field = obstacles.field if isinstance(obstacles, LocalObstacles) else None
    if not supported.any():
        return []
    rx, rz = xs.round(2), zs.round(2)
    X, Z = rx[:, None], rz[None, :]
    clearance = np.sqrt(edge_dist2) - .15
    clearance[~supported] = 0
    if obstacles:
        # Each blocked sample lies within half a diagonal of occupied space.
        # Use the EDT as an upper bound, then refine contenders at their rounded centers.
        blocked = obstacles.blocked(xs, zs, half_diag)
        clearance[blocked] = 0
        if blocked.any():
            distances = ndimage.distance_transform_edt(~blocked, sampling=(xs[1] - xs[0], zs[1] - zs[0]))
            shift = np.hypot(X - xs[:, None], Z - zs[None, :])
            if isinstance(obstacles, LocalObstacles):
                np.minimum(clearance, distances - half_diag - shift, out=clearance)
            else:
                np.minimum(clearance, distances + half_diag + shift, out=clearance)
        if not isinstance(obstacles, LocalObstacles):
            tris = np.vstack(list(obstacles.values()))
            starts = tris.reshape(-1, 2)
            ends = np.roll(tris, 1, axis=1).reshape(-1, 2)
    if isinstance(walk_task, dict):
        start, end = walk_task.get("start_xz"), walk_task.get("end_xz")
        if all(isinstance(p, (list, tuple)) and len(p) == 2 and all(map(_is_finite_num, p)) for p in (start, end)):
            try:
                route, _ = _walk_waypoints(scene, start, end, observation, strict=True)
            except ValueError:
                route = []
            for a, b in pairwise([start, *route, end]):
                distance = np.sqrt(_point_to_segment_dist2(X, Z, *a, *b))
                np.minimum(clearance, distance - (PLAYER_RADIUS + .20), out=clearance)

    if field:
        limits = field.placement_limits(rx, rz, clearance)
    spots = []
    while len(spots) < max_spots:
        i, j = np.unravel_index(clearance.argmax(), clearance.shape)
        r = math.floor(clearance[i, j] * 100) / 100.
        if r <= 0 or r < min_clearance:
            break
        x, z = float(rx[i]), float(rz[j])
        if field:
            limit = field.placement_radius((x, z), r, limits)
            if limit < r:
                clearance[i, j] = limit
                continue
        elif obstacles:
            # Outside the projections, the nearest triangle point lies on an edge.
            # Its distance also bounds every other candidate, including ties.
            d2 = _point_to_segment_dist2(x, z, *starts.T, *ends.T)
            k = d2.argmin()
            exact = math.sqrt(d2[k])
            if exact < clearance[i, j]:
                limit = np.sqrt(_point_to_segment_dist2(X, Z, *starts[k], *ends[k]))
                np.minimum(clearance, limit, out=clearance)
                clearance[i, j] = exact
                continue
        spots.append({"at_xz": [x, z], "clear_radius_m": r})
        local_y = field.at((x, z)) if field else floor_y
        if field or abs(local_y) > .04:
            spots[-1]["y"] = round(float(local_y), 3)
        clearance[(X - x)**2 + (Z - z)**2 <= max(.85, .90 * r)**2] = 0
    return spots


def _certified_path(grid, start, end, clear, *, graph=None):
    """Retry invalid grid shortcuts, testing parallel crossings on demand."""
    xs, zs, heights, _, free, _, _ = grid
    checked, suspect = {}, set()

    def certify(a, b):
        edge = (a, b)
        if edge not in checked:
            checked[edge] = clear(a, b)
        return checked[edge]

    def bands(a, b):
        return {(k, min(i, j)) for k, (i, j) in enumerate(zip(a[:2], b[:2])) if i != j}

    def allowed(a, b):
        return not suspect or suspect.isdisjoint(bands(a, b)) or certify(a, b)

    for _ in range(24):
        path = _astar_grid(free, start, end, heights, xs, zs, edge_allowed=allowed, graph=graph)
        if not path:
            return None
        # A sub-cell slot can invalidate hundreds of adjacent grid edges.
        # Check that row/column during the next search to avoid chasing it.
        failed = [bands(a, b) for a, b in pairwise(path) if not certify(a, b)]
        if not failed:
            return path
        suspect.update(*failed)
    return None


def _swept_centers(points, radius):
    """Reserve each straight run and both snap connectors without skipping corners."""
    centers = [points[0]]
    for point in points[1:]:
        length = math.dist(centers[-1], point)
        if length > 1e-12:  # Snapped points can differ only by round-off.
            count = math.ceil(length / radius)
            centers.extend(np.linspace(centers[-1], point, count + 1)[1:])
    return centers


def _walk_grids(scene, observation, strict, anchors):
    """Try uniform margins first, then sample narrow openings and exact anchors."""
    def attempt(extra, *, adaptive=False):
        boundary = []
        grid = _build_walk_grid(scene, observation, boundary=boundary, strict=strict, anchors=anchors,
                                extra_margin=extra, adaptive=adaptive, allow_tight_fallback=False)
        # The legacy XZ-only path cannot enforce an explicit spawn height.
        continuous = strict or adaptive or isinstance(grid[5], LocalObstacles) or observation.get("start_y") is not None
        return (grid, boundary), continuous

    any_free = False
    for extra in (.12, .08):
        (grid, boundary), continuous = attempt(extra)
        any_free |= bool(grid[4].any())
        yield (grid, boundary), continuous
    yield attempt(.12, adaptive=True)
    if not strict and not any_free:
        yield attempt(.04)


def _nearest_cells(xs, zs, free, start, end, heights=None, levels=(None, None), *, graph=None,
                   requested_start_y=None):
    i, j, *layers = np.nonzero(free)
    nearest = []
    for (x, z), y in zip((start, end), levels):
        distances = np.hypot(xs[i] - x, zs[j] - z)
        if not nearest and requested_start_y is not None:
            # A sloping connector may not widen the requested spawn band.
            candidates = np.broadcast_to(heights, free.shape)[i, j, *layers]
            distances[abs(candidates-requested_start_y) > MAX_STEP_HEIGHT + 1e-6] = np.inf
        if layers and y is not None:
            # Snap in XZ only among elevations reachable by a short connector.
            dy = abs(heights[i, j, layers[0]]-y)
            distances[dy > MAX_STEP_HEIGHT + MAX_GRADIENT*distances + 1e-6] = np.inf
        elif layers and nearest and len(nearest[0][0]) == 3:
            # Layer indices are local to each column. Choose the closest
            # reachable column and let A* resolve ties between its storeys.
            labels = layer_components(free, heights, xs, zs, graph=graph)
            start_cell = nearest[0][0]
            distances[labels[i, j, layers[0]] != labels[start_cell]] = np.inf
        k = distances.argmin()
        cell = (int(i[k]), int(j[k]))
        if layers and y is not None:
            cell += (int(layers[0][k]),)
        nearest.append((cell, distances[k]))
    return nearest


def _legacy_path(grid, boundary, start, end):
    xs, zs, y, _, free, obstacles, _ = grid
    if not free.any():
        return None
    snapped = []
    for point, ((i, j), _) in zip((start, end), _nearest_cells(xs, zs, free, start, end)):
        rounded = [round(float(xs[i]), 3), round(float(zs[j]), 3)]
        if math.dist(point, rounded) > MAX_SNAP or not _supported_run(point, rounded, boundary):
            return None
        snapped.append((i, j))
    path = _astar_grid(free, *snapped, y if isinstance(obstacles, LocalObstacles) else None, xs, zs)
    return path if path and len(path) >= 2 else None


def _strict_plan(scene, start, end, observation, *, planner):
    for data, _ in _walk_grids(scene, observation, True, (start, end)):
        try:
            return planner(scene, start, end, observation, strict=True, grid_data=data), data
        except ValueError as exc:
            last_error = exc
    raise last_error


def check_walk_corridor(scene: Scene, start_xz: list[float], end_xz: list[float], observation: dict, *,
                        strict=False) -> dict:
    """Check the full capsule route and identify blockers on failure."""
    c_rad = PLAYER_RADIUS + 0.08

    def clearance_boxes(points):
        boxes = []
        field = obstacles.field if isinstance(obstacles, LocalObstacles) else None
        y = None if field else floor_y
        for x, z in points:
            if field:
                # Consecutive centers are at most one capsule radius apart.
                y = field.at((x, z), field.minimum, reference=y)
            boxes.append([[float(x) - c_rad, y + 0.05, float(z) - c_rad],
                          [float(x) + c_rad, y + PLAYER_HEIGHT, float(z) + c_rad]])
        return boxes

    for (grid, boundary), continuous in _walk_grids(scene, observation, strict, (start_xz, end_xz)):
        xs, zs, floor_y, _, free, obstacles, _ = grid
        if continuous:
            try:
                player, routes = _plan_walk_route(scene, start_xz, end_xz, observation,
                                                  strict=True, grid_data=(grid, boundary))
            except ValueError:
                continue
            points = [player["feet"][::2], player["at"][::2], *(r["to"] for r in routes)]
        else:
            path = _legacy_path(grid, boundary, start_xz, end_xz)
            if not path:
                continue
            steps = np.diff(path, axis=0)
            turns = np.any(steps[1:] != steps[:-1], axis=1)
            vertices = np.asarray(path)[np.r_[True, turns, True]]
            points = [(xs[i], zs[j]) for i, j in vertices]
        centers = _swept_centers([start_xz, *points, end_xz], c_rad)
        return dict(reachable=True, route_issue=None, blocking_uids=[], clearance_boxes=clearance_boxes(centers))

    issue, blockers = _diagnose_corridor_failure(grid, start_xz, end_xz, c_rad, end_y=observation.get("end_y"))
    n_boxes = max(2, math.ceil(math.dist(start_xz, end_xz) / (1.5 * c_rad)) + 1)
    boxes = clearance_boxes(np.linspace(start_xz, end_xz, n_boxes)) if free.any() else []
    return dict(reachable=False, route_issue=issue, blocking_uids=blockers, clearance_boxes=boxes)


def _diagnose_corridor_failure(grid, start, end, radius, *, end_y=None):
    xs, zs, heights, supported, free, obstacles, margin = grid
    local = isinstance(obstacles, LocalObstacles)
    arch = {u: t for u, t in obstacles.items() if _is_arch_uid(u) or (local and u in obstacles.ground)}

    def furniture(mask):
        return {u for u in obstacles if u not in arch
                and (obstacles.blocked(xs, zs, margin, [u]) & mask).any()}

    if not free.any():
        return "no_free_walkable_floor", sorted(furniture(supported)) if supported.any() else []
    # A* disallows cutting corners and jumping between floors.
    labels = obstacles.components(free, xs, zs) if local else ndimage.label(free)[0]
    if free.ndim == 3:
        levels = obstacles.field.at(start), obstacles.field.at(end, reference=end_y)
        nearest = _nearest_cells(xs, zs, free, start, end, heights, levels)
    else:
        nearest = _nearest_cells(xs, zs, free, start, end)
    a, b = (labels[cell] for cell, _ in nearest)
    hits, issues = _segment_hits(obstacles, start, end, radius), []
    for name, point, (_, dist) in zip(("start", "end"), (start, end), nearest):
        i, j = np.abs(xs - point[0]).argmin(), np.abs(zs - point[1]).argmin()
        hits.update(uid for uid, mask in obstacles.interiors.items() if mask[i, j])
        if dist > MAX_SNAP:
            issues.append(f"{name} snap {dist:.3f} m exceeds {MAX_SNAP} m")
            hits.update(_segment_hits(obstacles, point, point, margin))
    if a != b:
        free_arch = supported.copy()
        if arch:
            free_arch &= ~obstacles.blocked(xs, zs, margin, arch)
        bridge, pinch = _furniture_bridge(labels, a, b, free_arch, obstacles.surface_y if local else None)
        if pinch is not None:
            hits.update(furniture(bridge))
            x, z = xs[pinch[0]], zs[pinch[1]]
        else:
            left, right = labels == a, labels == b
            if free.ndim == 3:
                left, right = left.any(-1), right.any(-1)
            gap, indices = ndimage.distance_transform_edt(~left, (xs[1] - xs[0], zs[1] - zs[0]), return_indices=True)
            i, j = np.unravel_index(np.where(right, gap, np.inf).argmin(), gap.shape)
            p, q = indices[:, i, j]
            hits.update(_segment_hits(arch, (xs[p], zs[q]), (xs[i], zs[j]), margin))
            x, z = (xs[p] + xs[i]) / 2, (zs[q] + zs[j]) / 2
        issues.append(f"disconnected components, pinch near ({x:.2f}, {z:.2f})")
    blockers = sorted(hits - arch.keys())
    detail = f" (obstacles: {', '.join(blockers or sorted(hits))})" if hits else ""
    return "; ".join(issues or ["unsupported snap connector or degenerate route"]) + detail, blockers


def _furniture_bridge(labels, a, b, free_arch, heights=None):
    """Multi-source Dijkstra. Entry cost depends only on the cell, so first discovery is optimal."""
    nx, nz = labels.shape[:2]
    layers = list(np.ndindex(labels.shape[2:]))
    parent = dict.fromkeys(zip(*np.nonzero(labels == a)))
    queue = [(0, cell) for cell in parent]  # Already in row-major heap order.
    bridge, run = np.zeros_like(free_arch), []
    while queue:
        cost, cell = heapq.heappop(queue)
        if labels[cell] == b:
            while (cell := parent[cell]) is not None and labels[cell] != a:
                if labels[cell]:
                    run.clear()  # Backtracking leaves the first blocked run from a.
                else:
                    bridge[cell] = True
                    run.append(cell)
            break
        i, j = cell[:2]
        for x, z in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if not (0 <= x < nx and 0 <= z < nz):
                continue
            for layer in layers:
                dest = (x, z, *layer)
                if not free_arch[dest] or dest in parent:
                    continue
                if heights is not None and abs(heights[dest]-heights[cell]) > MAX_STEP_HEIGHT+1e-6:
                    continue
                parent[dest] = cell
                heapq.heappush(queue, (cost + int(labels[dest] == 0), dest))
    return bridge, run[len(run) // 2] if run else None


def _segment_hits(obs_by_uid, start, end, c_rad):
    """Find projected colliders within capsule clearance of a segment or endpoint."""
    n_samples = max(4, math.ceil(math.dist(start, end) / (0.5 * c_rad)) + 1)
    samples = np.linspace(start, end, n_samples)
    if isinstance(obs_by_uid, LocalObstacles):
        levels = np.array([obs_by_uid.field.at(p) for p in samples])
        return {u for u in obs_by_uid if obs_by_uid.occupancy(samples, levels, c_rad, [u]).any()}
    sx, sz = samples.T[:, :, None]
    s_lo, s_hi = samples.min(axis=0) - c_rad, samples.max(axis=0) + c_rad
    c2 = c_rad * c_rad
    blockers = set()
    for uid, tris in obs_by_uid.items():
        sub = tris[((tris.max(1) >= s_lo) & (tris.min(1) <= s_hi)).all(1)]
        if not len(sub):
            continue
        vertices = sub.transpose(1, 2, 0)
        (ax, az), (bx, bz), (cx, cz) = vertices
        s1 = (bx - ax) * (sz - az) - (bz - az) * (sx - ax)
        s2 = (cx - bx) * (sz - bz) - (cz - bz) * (sx - bx)
        s3 = (ax - cx) * (sz - cz) - (az - cz) * (sx - cx)
        inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        # Vertical faces project to lines. Only their finite edges count.
        area = (bx - ax) * (cz - az) - (bz - az) * (cx - ax)
        if np.any(inside & (area != 0)) or any(
            np.any(_point_to_segment_dist2(sx, sz, *vertices[i-1], *vertices[i]) <= c2) for i in range(3)
        ):
            blockers.add(uid)
    return blockers


def _align_ramp_turns(points, boundary, obstacles, radius):
    """Prefer a straight climb followed by a turn on the upper landing."""
    field = obstacles.field
    for i in range(1, len(points)-1):
        low, high = sorted((points[i-1], points[i+1]), key=field.at)
        turn = points[i]
        if field.at(turn) - field.at(low) < PLAYER_HEIGHT:
            continue
        # A long diagonal ascent can drift sideways under gravity. Use the
        # uphill normal projection of the face contributing the most rise.
        _, heights, ids = field.run(low, turn, with_faces=True)
        rises = heights[1::2] - heights[::2]
        k = rises.argmax()
        if not np.isfinite(rises[k]) or rises[k] <= 1e-6:
            continue
        a, b, c = field.triangles[ids[k]]
        uphill = -np.cross(b-a, c-a)[::2]
        uphill /= np.linalg.norm(uphill)
        # Put the capsule beyond the lip before changing direction. Keep
        # the original certified bend unless both new legs are also clear.
        distance = np.subtract(turn, low) @ uphill + radius
        bend = np.round(low + distance*uphill, 3).tolist()
        bend = WalkPoint(bend, field.at(bend, reference=high.y))
        legs = ((points[i-1], bend), (bend, points[i+1]))
        if (distance > 0 and abs(field.at(bend)-field.at(high)) <= .04
                and all(math.dist(p, q) >= .05 and _supported_run(p, q, boundary, obstacles, radius=radius)
                        for p, q in legs)):
            points[i] = bend


def _walk_waypoints(scene: Scene, start_xz: list[float], end_xz: list[float], observation: dict, *,
                    strict=False, grid_data=None):
    """Snap endpoints, find a connected path and smooth it on the clearance grid."""
    if grid_data is None and strict:
        return _strict_plan(scene, start_xz, end_xz, observation, planner=_walk_waypoints)[0]
    if grid_data is None:
        grid = None
        for data, continuous in _walk_grids(scene, observation, False, (start_xz, end_xz)):
            if continuous:
                try:
                    return _walk_waypoints(scene, start_xz, end_xz, observation, strict=True, grid_data=data)
                except ValueError:
                    continue
            # Only a uniform grid can be used for the legacy substitute walk.
            grid, boundary = data
            if _legacy_path(grid, boundary, start_xz, end_xz):
                break
        if grid is None:
            raise ValueError("Unreachable walk task")
    else:
        grid, boundary = grid_data
    xs, zs, floor_y, supported, free, obstacles, margin = grid
    field = obstacles.field if isinstance(obstacles, LocalObstacles) else None
    strict = strict or field is not None
    nx, nz = free.shape[:2]
    if not np.any(free):
        free = supported.copy()
        for mask in obstacles.interiors.values():
            free &= ~mask
        if strict or not np.any(free):
            raise ValueError("No supported walkable floor")

    requested_start_y = observation.get("start_y")
    start_y = field.at(start_xz, reference=requested_start_y) if field else floor_y
    if requested_start_y is not None and not abs(start_y-requested_start_y) <= MAX_STEP_HEIGHT + 1e-6:
        raise ValueError("Unreachable walk task at requested start_y")
    end_y = observation.get("end_y")
    if end_y is not None:
        target = field.at(end_xz, reference=end_y) if field else floor_y
        if not math.isfinite(target) or abs(target-end_y) > .001:
            raise ValueError("Unreachable walk task at requested end_y")
        end_y = target
    graph = _layer_edges(free, floor_y, xs, zs, diagonal=True) if free.ndim == 3 else None
    (s_cell, ds), (e_cell, de) = _nearest_cells(
        xs, zs, free, start_xz, end_xz, floor_y, (start_y, end_y), graph=graph,
        requested_start_y=requested_start_y)
    if not math.isfinite(ds+de) or (graph is not None and de > MAX_SNAP + .001):
        raise ValueError("Unreachable walk task")
    sweep = min(PLAYER_RADIUS + .12, margin - .001)

    @cache
    def rounded(cell):
        i, j = cell[:2]
        point = [round(float(xs[i]), 3), round(float(zs[j]), 3)]
        return WalkPoint(point, field.at(point, reference=floor_y[cell])) if field else point

    def clear(a, b):
        return _supported_run(rounded(a), rounded(b), boundary, obstacles, radius=sweep)

    if field:
        cell_path = _certified_path(grid, s_cell, e_cell, clear, graph=graph)
    else:
        cell_path = _astar_grid(free, s_cell, e_cell)
    if not cell_path or len(cell_path) < 2:
        if strict:
            raise ValueError("Unreachable walk task")
        # Pick the farthest reachable free cell from s_cell so walk_m is strictly positive and collision-free.
        q = deque([s_cell])
        parent_map = {s_cell: None}
        while q:
            cur = q.popleft()
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ni, nj = cur[0] + di, cur[1] + dj
                if 0 <= ni < nx and 0 <= nj < nz and free[ni, nj] and (ni, nj) not in parent_map:
                    parent_map[(ni, nj)] = cur
                    q.append((ni, nj))
        cell_path = [max(parent_map, key=lambda cell: math.dist(s_cell, cell))]
        while parent_map[cell_path[-1]] is not None:
            cell_path.append(parent_map[cell_path[-1]])
        cell_path.reverse()

    # The retry grid has nonuniform spacing. Test visibility in metres,
    # allowing for rounding to the nearest millimetre at each endpoint.
    level_path = free.ndim == 3 and np.ptp([floor_y[c] for c in cell_path]) <= 1e-6

    def has_step(p, q, profile):
        return np.any(abs(np.diff(np.r_[p.y, profile, q.y])[::2]) > 1e-6)

    @cache
    def continuous_path():
        return all(not has_step(p, q, field.run(p, q)[1]) for p, q in pairwise(map(rounded, cell_path)))

    def _clear_segment(a, b):
        if strict:
            if free.ndim == 3:
                # Preserve level traversals and continuous climbs. Cutting
                # across the side of a ramp can add a dip or an abrupt lip.
                p, q = rounded(a), rounded(b)
                profile = field.run(p, q)[1]
                if not np.isfinite(profile).all() or (level_path and np.any(abs(profile-p.y) > 1e-6)):
                    return False
                if has_step(p, q, profile) and continuous_path():
                    return False
            return clear(a, b)
        steps = max(2, int(math.ceil(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 2)))
        for t in np.linspace(0.0, 1.0, steps + 1):
            ci = int(round(a[0] + (b[0] - a[0]) * t))
            cj = int(round(a[1] + (b[1] - a[1]) * t))
            if not free[ci, cj]:
                return False
        return True

    waypoints = [cell_path[0]]
    idx = 0
    while idx < len(cell_path) - 1:
        far = len(cell_path) - 1
        while far > idx + 1 and not _clear_segment(cell_path[idx], cell_path[far]):
            far -= 1
        waypoints.append(cell_path[far])
        idx = far

    pts_xz = [rounded(cell) for cell in waypoints]
    if len(pts_xz) < 2 or math.hypot(pts_xz[1][0] - pts_xz[0][0], pts_xz[1][1] - pts_xz[0][1]) < 0.05:
        if strict:
            raise ValueError("No collision-free walkable span found on scene floor")
        # Degenerate single-cell path: search an actually free neighbor direction on the occupancy grid.
        ci, cj = waypoints[0]
        best_cell = None
        best_dist = 0.0
        for di in (-3, -2, -1, 0, 1, 2, 3):
            for dj in (-3, -2, -1, 0, 1, 2, 3):
                ni, nj = ci + di, cj + dj
                if (di or dj) and 0 <= ni < nx and 0 <= nj < nz and _clear_segment((ci, cj), (ni, nj)):
                    d = math.hypot(float(xs[ni] - xs[ci]), float(zs[nj] - zs[cj]))
                    if d > best_dist:
                        best_dist, best_cell = d, (ni, nj)
        if best_cell is None:
            raise ValueError("No collision-free walkable span found on scene floor")
        pts_xz = [pts_xz[0], [round(float(xs[best_cell[0]]), 3), round(float(zs[best_cell[1]]), 3)]]
    if strict:
        if field and free.ndim == 3:
            _align_ramp_turns(pts_xz, boundary, obstacles, sweep)
        for requested, point, level in ((start_xz, pts_xz[0], start_y), (end_xz, pts_xz[-1], end_y)):
            if math.dist(requested, point) > MAX_SNAP:
                raise ValueError("Walk endpoint exceeds 0.45 m displacement")
            if not _supported_run(point, requested, boundary, obstacles, end_y=level):
                raise ValueError("Unsupported walk snap connector")
        if any(math.dist(a, b) < .05 or not _supported_run(a, b, boundary, obstacles, radius=sweep)
               for a, b in pairwise(pts_xz)):
            raise ValueError("Unsupported walk segment")
    return pts_xz, field or floor_y


def _plan_walk_route(scene: Scene, start_xz: list[float], end_xz: list[float],
                     observation: dict, *, strict=False, grid_data=None) -> tuple[dict, list[dict]]:
    """Plan a full-collision, unshrunk capsule path over the compiled scene's real walkable floor."""
    if grid_data is None and strict:
        return _strict_plan(scene, start_xz, end_xz, observation, planner=_plan_walk_route)[0]
    pts_xz, floor_y = _walk_waypoints(scene, start_xz, end_xz, observation, strict=strict, grid_data=grid_data)
    p0, p1 = pts_xz[0], pts_xz[1]
    field = floor_y if isinstance(floor_y, HeightField) else None
    y0, y1 = (field.at(p0), field.at(p1)) if field else (float(floor_y), float(floor_y))
    player = {
        "feet": [p0[0], round(y0 + 0.035, 3), p0[1]],
        "at": [p1[0], round(y1 + 1.50, 3), p1[1]],
        "height": PLAYER_HEIGHT,
        "radius": PLAYER_RADIUS,
        "walk_m": round(math.dist(p0, p1), 3),
    }
    routes = [
        {"id": f"task-{k}", "from": list(start), "to": list(end)}
        for k, (start, end) in enumerate(pairwise(pts_xz[1:]), 1) if math.dist(start, end) >= 0.05
    ]
    if field:
        player.update(min_walk_y=round(field.minimum - 2.0, 3), spawn_end_y=round(y1, 3))
        for route, (start, end) in zip(routes, pairwise(pts_xz[1:])):
            route.update(from_y=round(start.y, 3), to_y=round(end.y, 3))
    if strict:
        spawn = player["feet"][::2]
        direction = np.subtract(p1, p0)
        finish = routes[-1]["to"] if routes else spawn + direction * (player["walk_m"]/np.linalg.norm(direction))
        if max(math.dist(spawn, start_xz), math.dist(finish, end_xz)) > MAX_SNAP:
            raise ValueError("Delivered endpoint exceeds 0.45 m displacement")
    return player, routes
