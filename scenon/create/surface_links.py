"""Connect walk triangles across shared edges, including split landing rims."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def face_links(triangles, max_step):
    """Yield neighbouring faces and the maximum rise across their shared interval."""
    for i, j, rise in _edge_links(triangles, max_step):
        yield i//3, j//3, rise


def _edge_candidates(xz, tol):
    """Sweep expanded edge boxes along X, pruning disjoint Z intervals."""
    left, low = (xz.min(axis=1) - tol).T
    right, high = (xz.max(axis=1) + tol).T
    order = np.argsort(left, kind="stable")
    stops = np.searchsorted(left[order], right[order], side="right")
    # Batch the narrow phase without materializing all pairs in a dense mesh.
    indices, neighbours = [], []
    count = 0
    for k, i in enumerate(order):
        # Only later starts through the end of this interval can overlap.
        active = order[k+1:stops[k]]
        matches = active[(low[active] <= high[i]) & (high[active] >= low[i])]
        if len(matches):
            indices.append(i)
            neighbours.append(matches)
            count += len(matches)
        if count >= 32768 or (count and k == len(order)-1):
            yield np.repeat(indices, list(map(len, neighbours))), np.concatenate(neighbours)
            indices, neighbours = [], []
            count = 0


def _edge_links(triangles, max_step):
    """Match opposite rims over a positive length, including partial seams."""
    tol = 1e-3
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3).astype(float, copy=False)
    start, end = edges.transpose(1, 0, 2)
    delta = end-start
    lengths = np.linalg.norm(delta[:, ::2], axis=1)
    unit = delta[:, ::2] / np.maximum(lengths[:, None], 1e-9)
    for i, j in _edge_candidates(edges[:, :, ::2], tol):
        # Project onto the longer rim, with its midpoint as the local origin.
        swap = lengths[j] > lengths[i]
        i, j = np.where(swap, j, i), np.where(swap, i, j)
        ux, uz = unit[i].T
        vx, vz = unit[j].T
        cosine = ux*vx + uz*vz
        dx, dy, dz = ((start[j]-start[i]) + .5*(delta[j]-delta[i])).T
        a, b = .5*lengths[i], .5*lengths[j]
        # Maximum endpoint distance to the other line is the midpoint
        # distance plus the perpendicular projection of the half-edge.
        sine = abs(ux*vz - uz*vx)
        aligned = (abs(dx*uz-dz*ux) + b*sine <= tol) & (abs(dx*vz-dz*vx) + a*sine <= tol)
        # Upward neighbours traverse their common interval in opposite directions.
        mid = dx*ux + dz*uz
        lo, hi = np.maximum(-a, mid+b*cosine), np.minimum(a, mid-b*cosine)
        valid = aligned & (cosine < 0) & (hi-lo > 1e-7)
        i, j = i[valid], j[valid]
        # Height difference is affine on the common interval.
        grade_i = delta[i, 1] / lengths[i]
        grade_j = delta[j, 1] / (lengths[j]*cosine[valid])
        offset = dy[valid] - mid[valid]*grade_j
        slope = grade_j-grade_i
        rise = np.maximum(abs(offset + lo[valid]*slope), abs(offset + hi[valid]*slope))
        legal = rise <= max_step+1e-6
        yield from zip(i[legal], j[legal], rise[legal])


def face_components(count, links):
    pairs = np.asarray(list(links), dtype=int).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(pairs), bool), pairs.T), shape=(count, count))
    return connected_components(graph, directed=False)[1]


def surface_layers(triangles, max_step):
    """Return geometric connectivity labels and seam snaps."""
    edges = triangles[:, [[0, 1], [1, 2], [2, 0]], ::2].reshape(-1, 2, 2)
    links, snaps = [], {}
    for i, j, rise in _edge_links(triangles, max_step):
        pair = i//3, j//3
        links.append(pair)
        if rise > 1e-6:
            continue
        if np.array_equal(edges[i], edges[j, ::-1]):
            continue
        # A short rim's float32 endpoint can miss the interior of a long
        # rim by an ulp. Weld only the matched seam, never unrelated gaps.
        for (a, b), ends in ((edges[i], edges[j]), (edges[j], edges[i])):
            delta = b-a
            for p in ends:
                t = (p-a) @ delta / (delta @ delta)
                if 0 < t < 1:
                    q = a + t*delta
                    tol = max(1e-6, np.spacing(np.float32(abs(p).max())) * 2)
                    if 1e-12 < np.linalg.norm(q-p) <= tol:
                        snaps[tuple(p)] = q
    return face_components(len(triangles), links), snaps
