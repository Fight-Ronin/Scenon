"""Walkable grids, capsule route planning and corridor diagnostics."""
from collections import deque
import heapq
from itertools import pairwise
import math

import numpy as np
from scipy import ndimage

from ..core.scene import Scene
from .bind import _is_arch_uid
from .canopy import _projected_areas, _union_measure
from .clearance import PLAYER_HEIGHT, PLAYER_RADIUS, _floor_geometry, _walk_floor_faces


def _clip_triangle_polygon(tri_a, tri_b):
    """Exact 2D intersection polygon of two XZ triangles via Sutherland-Hodgman."""
    b0, b1, b2 = tri_b[0], tri_b[1], tri_b[2]
    cross = (b1[0] - b0[0]) * (b2[1] - b0[1]) - (b1[1] - b0[1]) * (b2[0] - b0[0])
    if abs(cross) <= 1e-12:
        return None
    clip = (b0, b1, b2) if cross > 0 else (b0, b2, b1)
    poly = [(float(p[0]), float(p[1])) for p in tri_a]
    for i in range(3):
        p1, p2 = clip[i], clip[(i + 1) % 3]
        ex, ey = float(p2[0] - p1[0]), float(p2[1] - p1[1])
        p1x, p1y = float(p1[0]), float(p1[1])
        out = []
        if not poly:
            return None
        sx, sy = poly[-1]
        s_in = ex * (sy - p1y) - ey * (sx - p1x) >= -1e-12
        for vx, vy in poly:
            v_in = ex * (vy - p1y) - ey * (vx - p1x) >= -1e-12
            if v_in != s_in:
                dx, dy = vx - sx, vy - sy
                denom = ex * dy - ey * dx
                if abs(denom) > 1e-15:
                    t = (ey * (sx - p1x) - ex * (sy - p1y)) / denom
                    out.append((sx + t * dx, sy + t * dy))
            if v_in:
                out.append((vx, vy))
            sx, sy, s_in = vx, vy, v_in
        poly = out
    if len(poly) < 3:
        return None
    x0, y0 = poly[0]
    area2 = sum((poly[i][0] - x0) * (poly[i + 1][1] - y0) - (poly[i][1] - y0) * (poly[i + 1][0] - x0)
                for i in range(1, len(poly) - 1))
    return poly if 0.5 * abs(area2) > 1e-9 else None


def _point_to_segment_dist2(px, pz, ax, az, bx, bz):
    """Squared 2D distance from points (px, pz) to segment(s) (a -> b), supporting scalar or array inputs."""
    abx, abz = bx - ax, bz - az
    denom = abx * abx + abz * abz
    safe_denom = np.where(denom > 1e-12, denom, 1.0)
    t = np.where(denom > 1e-12, np.clip(((px - ax) * abx + (pz - az) * abz) / safe_denom, 0.0, 1.0), 0.0)
    dx = px - (ax + t * abx)
    dz = pz - (az + t * abz)
    return dx * dx + dz * dz


def _rasterize_obstacle_triangles(xs: np.ndarray, zs: np.ndarray, tris_xz: np.ndarray,
                                  clearance: float) -> np.ndarray:
    """Mark grid cells within `clearance` horizontally of any 2D obstacle triangle."""
    nx, nz = len(xs), len(zs)
    blocked = np.zeros((nx, nz), dtype=bool)
    if not len(tris_xz):
        return blocked
    c2 = clearance * clearance
    for tri in tris_xz:
        x0, x1 = float(tri[:, 0].min()) - clearance, float(tri[:, 0].max()) + clearance
        z0, z1 = float(tri[:, 1].min()) - clearance, float(tri[:, 1].max()) + clearance
        i0 = int(np.searchsorted(xs, x0, side="left"))
        i1 = int(np.searchsorted(xs, x1, side="right"))
        j0 = int(np.searchsorted(zs, z0, side="left"))
        j1 = int(np.searchsorted(zs, z1, side="right"))
        if i0 >= i1 or j0 >= j1:
            continue
        sub_x, sub_z = np.meshgrid(xs[i0:i1], zs[j0:j1], indexing="ij")
        ax, az = float(tri[0, 0]), float(tri[0, 1])
        bx, bz = float(tri[1, 0]), float(tri[1, 1])
        cx, cz = float(tri[2, 0]), float(tri[2, 1])
        # Inside 2D triangle test (handles both CW and CCW winding) plus edge clearance.
        s1 = (bx - ax) * (sub_z - az) - (bz - az) * (sub_x - ax)
        s2 = (cx - bx) * (sub_z - bz) - (cz - bz) * (sub_x - bx)
        s3 = (ax - cx) * (sub_z - cz) - (az - cz) * (sub_x - cx)
        inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        near = (
            inside
            | (_point_to_segment_dist2(sub_x, sub_z, ax, az, bx, bz) <= c2)
            | (_point_to_segment_dist2(sub_x, sub_z, bx, bz, cx, cz) <= c2)
            | (_point_to_segment_dist2(sub_x, sub_z, cx, cz, ax, az) <= c2)
        )
        blocked[i0:i1, j0:j1] |= near
    return blocked


MAX_SNAP = .45


def _supported_run(a, b, boundary, obstacles=()):
    # One endpoint is a certified cell. Distance to the union boundary is
    # 1-Lipschitz, so the half-step allowance covers the entire connector.
    length = math.dist(a, b)
    steps = max(1, math.ceil(length / .02))
    points = np.linspace(a, b, steps + 1)
    if not boundary:
        return False
    (ax, az), (bx, bz) = np.asarray(boundary).transpose(1, 2, 0)
    d2 = _point_to_segment_dist2(points[:, :1], points[:, 1:], ax, az, bx, bz)
    radius = PLAYER_RADIUS + length/(2*steps)
    if np.any(d2 < radius**2):
        return False
    # The certified endpoint is outside every projected triangle. Entering
    # one requires crossing an edge, including degenerate vertical wall faces.
    for tris in obstacles:
        near = ((tris.max(1) >= points.min(0)-radius) & (tris.min(1) <= points.max(0)+radius)).all(1)
        sub = tris[near]
        for i in range(3):
            dist = _point_to_segment_dist2(points[:, :1], points[:, 1:], *sub[:, i-1].T, *sub[:, i].T)
            if np.any(dist <= radius**2):
                return False
    return True


def _build_walk_grid(scene: Scene, observation: dict, *, boundary=None, strict=False,
                     extra_margin: float = 0.12, allow_tight_fallback: bool = True):
    """Build floor-supported and triangle-exact capsule-clearance occupancy grid over compiled colliders."""
    floors, floor_y, non_floor_meshes = _floor_geometry(scene)
    floor_boxes = [mesh.bounds for mesh in floors]
    if not floor_boxes:
        x_lo, x_hi, z_lo, z_hi = observation["floor_bounds"]
        floor_boxes.append((np.array([x_lo, -0.2, z_lo]), np.array([x_hi, 0.0, z_hi])))
    gx_lo, _, gz_lo = np.min([b[0] for b in floor_boxes], axis=0)
    gx_hi, _, gz_hi = np.max([b[1] for b in floor_boxes], axis=0)

    # Ignore flat trim within the floor slab tolerance.
    obs_by_uid = {}
    for uid, mesh in non_floor_meshes:
        tris = mesh.triangles
        if not len(tris):
            continue
        heights = tris[:, :, 1]
        band = (heights.max(1) >= floor_y + .04) & (heights.min(1) <= floor_y + PLAYER_HEIGHT + .08)
        if band.any():
            obs_by_uid[uid] = tris[band][:, :, [0, 2]]
    obstacle_tris = np.vstack(list(obs_by_uid.values())) if obs_by_uid else []

    step = 0.08
    nx = max(4, min(180, int(math.ceil((gx_hi - gx_lo) / step)) + 1))
    nz = max(4, min(180, int(math.ceil((gz_hi - gz_lo) / step)) + 1))
    xs = np.linspace(gx_lo, gx_hi, nx)
    zs = np.linspace(gz_lo, gz_hi, nz)
    X, Z = np.meshgrid(xs, zs, indexing="ij")

    grid_diag = 0.5 * math.hypot(float(xs[1] - xs[0]), float(zs[1] - zs[0]))
    edges = [] if boundary is None else boundary
    tops = [mesh.triangles[_walk_floor_faces(mesh, floor_y), :, ::2] for mesh in floors]
    if not floors and not strict:
        corners = np.array([[gx_lo, gz_lo], [gx_lo, gz_hi], [gx_hi, gz_hi], [gx_hi, gz_lo]])
        tops.append(corners[[[0, 1, 2], [0, 2, 3]]])
    triangles = np.vstack(tops) if tops else np.empty((0, 3, 2))
    triangles = triangles[_projected_areas(triangles) > 0]
    supported = _rasterize_obstacle_triangles(xs, zs, triangles, 0.)
    _union_measure(triangles, boundary=edges)
    # Erode the union, never individual triangles or slabs. The half-cell
    # diagonal also protects diagonal A* steps and rounded waypoint centers.
    for (ax, az), (bx, bz) in edges:
        supported &= _point_to_segment_dist2(X, Z, ax, az, bx, bz) >= (PLAYER_RADIUS + grid_diag + .001)**2

    margin = PLAYER_RADIUS + extra_margin + grid_diag
    blocked = _rasterize_obstacle_triangles(xs, zs, obstacle_tris, margin)
    free = supported & ~blocked
    if not np.any(free) and allow_tight_fallback and not strict and extra_margin > 0.04:
        margin = PLAYER_RADIUS + 0.04 + grid_diag
        blocked = _rasterize_obstacle_triangles(xs, zs, obstacle_tris, margin)
        free = supported & ~blocked
    return xs, zs, floor_y, supported, free, obs_by_uid, margin


def _astar_grid(free: np.ndarray, start: tuple[int, int], goal: tuple[int, int]):
    nx, nz = free.shape
    pq = [(0.0, start)]
    came = {}
    g_score = {start: 0.0}
    while pq:
        _, cur = heapq.heappop(pq)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return list(reversed(path))
        ci, cj = cur
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ni, nj = ci + di, cj + dj
                if not (0 <= ni < nx and 0 <= nj < nz) or not free[ni, nj]:
                    continue
                if di != 0 and dj != 0 and not (free[ci + di, cj] and free[ci, cj + dj]):
                    continue
                ng = g_score[cur] + math.hypot(di, dj)
                if ng < g_score.get((ni, nj), math.inf):
                    came[(ni, nj)] = cur
                    g_score[(ni, nj)] = ng
                    h = math.hypot(goal[0] - ni, goal[1] - nj)
                    heapq.heappush(pq, (ng + h, (ni, nj)))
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


def _walk_grids(scene, observation, strict):
    """Share comfort margins and the legacy empty-room fallback across all planners."""
    any_free = False
    for extra in (.12, .08, .04):
        if extra == .04 and (strict or any_free):
            break
        boundary = []
        grid = _build_walk_grid(scene, observation, boundary=boundary, strict=strict,
                                extra_margin=extra, allow_tight_fallback=False)
        any_free |= bool(grid[4].any())
        yield grid, boundary


def _nearest_cells(xs, zs, free, start, end):
    i, j = np.nonzero(free)
    nearest = []
    for x, z in (start, end):
        distances = np.hypot(xs[i] - x, zs[j] - z)
        k = distances.argmin()
        nearest.append(((int(i[k]), int(j[k])), distances[k]))
    return nearest


def _legacy_path(grid, boundary, start, end):
    xs, zs, _, _, free, _, _ = grid
    if not free.any():
        return None
    snapped = []
    for point, ((i, j), _) in zip((start, end), _nearest_cells(xs, zs, free, start, end)):
        rounded = [round(float(xs[i]), 3), round(float(zs[j]), 3)]
        if math.dist(point, rounded) > MAX_SNAP or not _supported_run(point, rounded, boundary):
            return None
        snapped.append((i, j))
    path = _astar_grid(free, *snapped)
    return path if path and len(path) >= 2 else None


def _strict_plan(scene, start, end, observation, *, planner):
    for data in _walk_grids(scene, observation, True):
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
        return [
            [[float(x) - c_rad, floor_y + 0.05, float(z) - c_rad],
             [float(x) + c_rad, floor_y + PLAYER_HEIGHT, float(z) + c_rad]]
            for x, z in points
        ]

    for grid, boundary in _walk_grids(scene, observation, strict):
        xs, zs, floor_y, _, free, _, _ = grid
        if strict:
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

    issue, blockers = _diagnose_corridor_failure(grid, start_xz, end_xz, c_rad)
    n_boxes = max(2, math.ceil(math.dist(start_xz, end_xz) / (1.5 * c_rad)) + 1)
    boxes = clearance_boxes(np.linspace(start_xz, end_xz, n_boxes)) if free.any() else []
    return dict(reachable=False, route_issue=issue, blocking_uids=blockers, clearance_boxes=boxes)


def _diagnose_corridor_failure(grid, start, end, radius):
    xs, zs, _, supported, free, obstacles, margin = grid
    arch = {u: t for u, t in obstacles.items() if _is_arch_uid(u)}

    def furniture(mask):
        return {u for u, t in obstacles.items() if u not in arch
                and (_rasterize_obstacle_triangles(xs, zs, t, margin) & mask).any()}

    if not free.any():
        return "no_free_walkable_floor", sorted(furniture(supported)) if supported.any() else []
    labels, _ = ndimage.label(free)  # A* disallows cutting corners.
    nearest = _nearest_cells(xs, zs, free, start, end)
    a, b = (labels[cell] for cell, _ in nearest)
    hits, issues = _segment_hits(obstacles, start, end, radius), []
    for name, point, (_, dist) in zip(("start", "end"), (start, end), nearest):
        if dist > MAX_SNAP:
            issues.append(f"{name} snap {dist:.3f} m exceeds {MAX_SNAP} m")
            hits.update(_segment_hits(obstacles, point, point, margin))
    if a != b:
        free_arch = supported.copy()
        if arch:
            free_arch &= ~_rasterize_obstacle_triangles(xs, zs, np.vstack(list(arch.values())), margin)
        bridge, pinch = _furniture_bridge(labels, a, b, free_arch)
        if pinch is not None:
            hits.update(furniture(bridge))
            x, z = xs[pinch[0]], zs[pinch[1]]
        else:
            gap, indices = ndimage.distance_transform_edt(labels != a, (xs[1] - xs[0], zs[1] - zs[0]), return_indices=True)
            i, j = np.unravel_index(np.where(labels == b, gap, np.inf).argmin(), labels.shape)
            p, q = indices[:, i, j]
            hits.update(_segment_hits(arch, (xs[p], zs[q]), (xs[i], zs[j]), margin))
            x, z = (xs[p] + xs[i]) / 2, (zs[q] + zs[j]) / 2
        issues.append(f"disconnected components, pinch near ({x:.2f}, {z:.2f})")
    blockers = sorted(hits - arch.keys())
    detail = f" (obstacles: {', '.join(blockers or sorted(hits))})" if hits else ""
    return "; ".join(issues or ["unsupported snap connector or degenerate route"]) + detail, blockers


def _furniture_bridge(labels, a, b, free_arch):
    """Multi-source Dijkstra. Entry cost depends only on the cell, so first discovery is optimal."""
    nx, nz = labels.shape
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
        i, j = cell
        for x, z in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if 0 <= x < nx and 0 <= z < nz and free_arch[x, z] and (x, z) not in parent:
                parent[x, z] = cell
                heapq.heappush(queue, (cost + int(labels[x, z] == 0), (x, z)))
    return bridge, run[len(run) // 2] if run else None


def _segment_hits(obs_by_uid, start, end, c_rad):
    """Find projected colliders within capsule clearance of a segment or endpoint."""
    n_samples = max(4, math.ceil(math.dist(start, end) / (0.5 * c_rad)) + 1)
    samples = np.linspace(start, end, n_samples)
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


def _walk_waypoints(scene: Scene, start_xz: list[float], end_xz: list[float], observation: dict, *,
                    strict=False, grid_data=None):
    """Snap endpoints, find a connected path and smooth it on the clearance grid."""
    if grid_data is None and strict:
        return _strict_plan(scene, start_xz, end_xz, observation, planner=_walk_waypoints)[0]
    if grid_data is None:
        for grid, boundary in _walk_grids(scene, observation, False):
            if _legacy_path(grid, boundary, start_xz, end_xz):
                break
    else:
        grid, boundary = grid_data
    xs, zs, floor_y, supported, free, obstacles, _ = grid
    nx, nz = free.shape
    if not np.any(free):
        if strict or not np.any(supported):
            raise ValueError("No supported walkable floor")
        free = supported

    (s_cell, _), (e_cell, _) = _nearest_cells(xs, zs, free, start_xz, end_xz)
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

    # Line-of-sight smoothing on free grid to produce minimal clean straight segments.
    def _clear_segment(a, b):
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

    pts_xz = [[round(float(xs[i]), 3), round(float(zs[j]), 3)] for i, j in waypoints]
    if len(pts_xz) < 2 or math.hypot(pts_xz[1][0] - pts_xz[0][0], pts_xz[1][1] - pts_xz[0][1]) < 0.05:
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
        if best_cell is None or strict:
            raise ValueError("No collision-free walkable span found on scene floor")
        pts_xz = [pts_xz[0], [round(float(xs[best_cell[0]]), 3), round(float(zs[best_cell[1]]), 3)]]
    if strict:
        for requested, point in ((start_xz, pts_xz[0]), (end_xz, pts_xz[-1])):
            if math.dist(requested, point) > MAX_SNAP:
                raise ValueError("Walk endpoint exceeds 0.45 m displacement")
            if not _supported_run(requested, point, boundary, obstacles.values()):
                raise ValueError("Unsupported walk snap connector")
        if any(math.dist(a, b) < .05 or not _supported_run(a, b, boundary) for a, b in pairwise(pts_xz)):
            raise ValueError("Unsupported walk segment")
    return pts_xz, floor_y


def _plan_walk_route(scene: Scene, start_xz: list[float], end_xz: list[float],
                     observation: dict, *, strict=False, grid_data=None) -> tuple[dict, list[dict]]:
    """Plan a full-collision, unshrunk capsule path over the compiled scene's real walkable floor."""
    if grid_data is None and strict:
        return _strict_plan(scene, start_xz, end_xz, observation, planner=_plan_walk_route)[0]
    pts_xz, floor_y = _walk_waypoints(scene, start_xz, end_xz, observation, strict=strict, grid_data=grid_data)
    p0, p1 = pts_xz[0], pts_xz[1]
    player = {
        "feet": [p0[0], round(float(floor_y) + 0.035, 3), p0[1]],
        "at": [p1[0], round(float(floor_y) + 1.50, 3), p1[1]],
        "height": PLAYER_HEIGHT,
        "radius": PLAYER_RADIUS,
        "walk_m": round(math.dist(p0, p1), 3),
    }
    routes = [
        {"id": f"task-{k}", "from": start, "to": end}
        for k, (start, end) in enumerate(pairwise(pts_xz[1:]), 1) if math.dist(start, end) >= 0.05
    ]
    if strict:
        spawn = player["feet"][::2]
        direction = np.subtract(p1, p0)
        finish = routes[-1]["to"] if routes else spawn + direction * (player["walk_m"]/np.linalg.norm(direction))
        if max(math.dist(spawn, start_xz), math.dist(finish, end_xz)) > MAX_SNAP:
            raise ValueError("Delivered endpoint exceeds 0.45 m displacement")
    return player, routes
