"""Grid search for single-level and stacked walkable terrain."""
import heapq
import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .elevation import MAX_GRADIENT, MAX_STEP_HEIGHT, MAX_WALK_SLOPE_DEG


def _layer_edges(free, heights, xs, zs, *, diagonal, certify=True):
    """Screen local layer transitions before continuous route certification."""
    nx, nz, _ = free.shape
    xs = np.arange(nx)*.08 if xs is None else xs
    zs = np.arange(nz)*.08 if zs is None else zs
    gradient = math.tan(math.radians(MAX_WALK_SLOPE_DEG))
    ids = np.arange(free.size).reshape(free.shape)
    sources, targets, costs = [], [], []

    def edges(a, b, distance, corners=None):
        rise = heights[b][..., None, :] - heights[a][..., :, None]
        # A grade and a lip can share an edge. Only the continuous sweep
        # can separate them, so keep the tighter bound for bare rasters.
        grade = distance*gradient
        limit = MAX_STEP_HEIGHT + grade if certify else np.maximum(MAX_STEP_HEIGHT, grade + 1e-5)
        valid = free[a][..., :, None] & free[b][..., None, :] & (abs(rise) <= limit[..., None, None]+1e-6)
        if corners is not None:
            # Boolean matrix products require a *single* intermediate layer
            # connecting both ends, independently on each side of the diagonal.
            for first, second in corners:
                valid &= first @ second
        i, j, k, l = np.nonzero(valid)
        sources.append(ids[a][i, j, k])
        targets.append(ids[b][i, j, l])
        costs.append(np.hypot(np.broadcast_to(distance, valid.shape[:2])[i, j], rise[i, j, k, l]))
        return valid

    dx, dz = np.diff(xs)[:, None], np.diff(zs)[None, :]
    x = edges(np.s_[:-1, :], np.s_[1:, :], dx)
    z = edges(np.s_[:, :-1], np.s_[:, 1:], dz)
    if diagonal:
        length = np.hypot(dx, dz)
        edges(np.s_[:-1, :-1], np.s_[1:, 1:], length, (
            (x[:, :-1], z[1:]), (z[:-1], x[:, 1:])))
        reverse = z.swapaxes(-2, -1)
        edges(np.s_[:-1, 1:], np.s_[1:, :-1], length, (
            (x[:, 1:], reverse[1:]), (reverse[:-1], x[:, :-1])))
    graph = coo_matrix((np.concatenate(costs), (np.concatenate(sources), np.concatenate(targets))),
                       shape=(free.size, free.size))
    return (graph + graph.T).tocsr()


def layer_components(free, heights, xs, zs, *, graph=None):
    if graph is None:
        graph = _layer_edges(free, heights, xs, zs, diagonal=False)
    _, labels = connected_components(graph, directed=False)
    return np.where(free, labels.reshape(free.shape)+1, 0)


def _astar_layers(free, start, goal, heights, xs, zs, edge_allowed, graph):
    """A two-index goal accepts every layer at that column."""
    if len(start) == 2:
        start = (*start, 0)
    if not free[start]:
        return None
    if graph is None:
        graph = _layer_edges(free, heights, xs, zs, diagonal=True, certify=edge_allowed is not None)
    _, nz, layers = free.shape
    xs = np.arange(free.shape[0])*.08 if xs is None else xs
    zs = np.arange(nz)*.08 if zs is None else zs
    heuristic = np.hypot(xs[:, None]-xs[goal[0]], zs[None, :]-zs[goal[1]])
    queue = [(0., 0., start)]
    costs, parent = {start: 0.}, {}
    while queue:
        _, cost, current = heapq.heappop(queue)
        if cost > costs[current]:
            continue
        if current[:len(goal)] == goal:
            path = [current]
            while current in parent:
                current = parent[current]
                path.append(current)
            return path[::-1]
        i, j, k = current
        index = (i*nz+j)*layers+k
        for offset in range(graph.indptr[index], graph.indptr[index+1]):
            column, layer = divmod(int(graph.indices[offset]), layers)
            dest = (*divmod(column, nz), layer)
            distance = cost + graph.data[offset]
            if distance >= costs.get(dest, math.inf) or (edge_allowed and not edge_allowed(current, dest)):
                continue
            costs[dest], parent[dest] = distance, current
            heapq.heappush(queue, (distance+heuristic[dest[:2]], distance, dest))
    return None


def _astar_grid(free: np.ndarray, start: tuple, goal: tuple,
                surface_y=None, xs=None, zs=None, *, edge_allowed=None, graph=None):
    if free.ndim == 3:
        return _astar_layers(free, start, goal, surface_y, xs, zs, edge_allowed, graph)

    if surface_y is not None and edge_allowed is None:
        # A bare height raster may be supplied without source face normals.
        # A grade continuing unchanged across a node is not a discrete step.
        gradient2 = np.zeros_like(surface_y, dtype=float)
        for axis, coordinates in enumerate((xs, zs)):
            spacing = .08 if coordinates is None else np.diff(coordinates)[:, None]
            grades = np.diff(np.moveaxis(surface_y, axis, 0), axis=0) / spacing
            if len(grades) >= 2:
                continuous = np.isclose(grades[:-1], grades[1:])
                interior = np.where(continuous, grades[:-1]**2, 0.)
                np.moveaxis(gradient2, axis, 0)[:] += np.pad(interior, ((1, 1), (0, 0)), mode="edge")
        free = free & (gradient2 <= MAX_GRADIENT**2)
        if not free[start] or not free[goal]:
            return None

    def compatible(a, b):
        dx = xs[a[0]] - xs[b[0]] if xs is not None else .08*(a[0]-b[0])
        dz = zs[a[1]] - zs[b[1]] if zs is not None else .08*(a[1]-b[1])
        grade = math.hypot(dx, dz)*MAX_GRADIENT
        # A certified edge may contain both a grade and a discrete lip.
        # clear_run checks the two independently before accepting the path.
        limit = MAX_STEP_HEIGHT + grade if edge_allowed else max(MAX_STEP_HEIGHT, grade)
        return abs(surface_y[a]-surface_y[b]) <= limit + 1e-6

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
                if surface_y is not None:
                    dest = (ni, nj)
                    if not compatible(cur, dest):
                        continue
                    if di and dj and any(not compatible(cur, n) or not compatible(n, dest)
                                         for n in ((ci, nj), (ni, cj))):
                        continue
                ng = g_score[cur] + math.hypot(di, dj)
                if ng < g_score.get((ni, nj), math.inf):
                    if edge_allowed and not edge_allowed(cur, (ni, nj)):
                        continue
                    came[(ni, nj)] = cur
                    g_score[(ni, nj)] = ng
                    h = math.hypot(goal[0] - ni, goal[1] - nj)
                    heapq.heappush(pq, (ng + h, (ni, nj)))
    return None
