"""Reduce the runtime surface of Blender's independently closed voxel parts."""
import numpy as np
import trimesh as tm

from scenon.style.voxel import _greedy
from .primitives import _bounds


def _rectangles(mesh):
    """Recognize complete, outward-oriented rectangles regardless of triangle order."""
    if not len(mesh.faces) or len(mesh.faces) % 2:
        return None
    tri = mesh.triangles
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    if (not np.all((lo == hi).sum(axis=1) == 1)
            or not np.all((tri == lo[:, None]) | (tri == hi[:, None])) or not mesh.is_volume):
        return None
    order = np.lexsort(np.column_stack([lo, hi]).T)
    a, b = order[::2], order[1::2]
    if not (np.array_equal(lo[a], lo[b]) and np.array_equal(hi[a], hi[b])):
        return None
    # Each pair must agree on orientation and share a diagonal.
    side = np.sign(mesh.face_normals.sum(axis=1)).astype(int)
    hits = (tri == hi[:, None]).sum(axis=1)
    if (not np.array_equal(side[a], side[b]) or
            not np.all(hits[a] + hits[b]
                       == np.where(lo[a] == hi[a], 6, 3))):
        return None
    return lo[a], hi[a], side[a]


def _contacts(lo, hi, side, owner):
    # Blender transforms submeshes through float32 origins. Match contact
    # planes within one float32 extent epsilon; never round output vertices.
    corners = np.vstack([lo, hi])
    eps = np.ptp(corners, axis=0) * np.finfo(np.float32).eps
    # Don't join a small component across a real gap on an unusually large model.
    steps = hi - lo
    smallest = np.where(steps > 0, steps, np.inf).min(axis=0)
    eps = np.minimum(eps, smallest * 1e-5)
    code = np.empty_like(corners, dtype=np.int64)
    for axis, x in enumerate(corners.T):
        order = np.argsort(x)
        code[order, axis] = np.cumsum(np.r_[True, np.diff(x[order]) > eps[axis]])
    key = np.hstack(np.split(code, 2))
    order = np.lexsort(key.T)
    start = np.flatnonzero(np.r_[True, np.any(np.diff(key[order], axis=0), axis=1)])
    pairs = start[np.diff(np.r_[start, len(order)]) == 2]
    a, b = order[pairs], order[pairs+1]
    ok = ((side[a] != side[b]) & (owner[a] != owner[b])
          & np.all(np.abs(lo[a] - lo[b]) <= eps, axis=1)
          & np.all(np.abs(hi[a] - hi[b]) <= eps, axis=1)
          & np.all((lo[a] == hi[a]) == (lo[b] == hi[b]), axis=1))
    keep = np.ones(len(lo), bool)
    keep[a[ok]] = keep[b[ok]] = False
    return keep


def _surface(lo, hi, side):
    # Index exact coordinates independently per part. A rectangle spanning
    # multiple grid intervals (e.g. an artist-added box) stays intact.
    axes = [np.unique(x) for x in np.vstack([lo, hi]).T]
    a, b = [np.column_stack([np.searchsorted(grid, x) for grid, x in zip(axes, values.T)])
            for values in (lo, hi)]
    quads = []
    for axis in range(3):
        for sign in (-1, 1):
            u, v = (axis+sign) % 3, (axis-sign) % 3
            ids = np.flatnonzero((side == sign) & (lo[:, axis] == hi[:, axis]))
            if not len(ids):
                continue
            start, end = lo[ids].copy(), hi[ids].copy()
            unit = np.flatnonzero(((b[ids]-a[ids]).sum(axis=1) == 2))
            if len(unit):
                x = a[ids[unit]]
                if len(np.unique(x, axis=0)) != len(x):
                    return None
                first, w, h = _greedy(x[:, axis], x[:, u], x[:, v], side[ids[unit]])
                end[unit[first],u] = axes[u][x[first,u]+w]
                end[unit[first],v] = axes[v][x[first,v]+h]
                use = np.ones(len(ids), bool)
                use[unit] = False
                use[unit[first]] = True
                start, end = start[use], end[use]
            q = np.repeat(start[:, None], 4, axis=1)
            q[:,1:3,u], q[:,2:,v] = end[:,u,None], end[:,v,None]
            quads.append(q)
    vertices = np.vstack(quads).reshape(-1,3)
    faces = np.arange(len(vertices)).reshape(-1,4)[:,[0,1,2,0,2,3]].reshape(-1,3)
    return tm.Trimesh(vertices, faces, process=False)


def optimize(parts):
    """Cull internal contacts then merge exposed cells without crossing material boundaries."""
    rects = {i: rect for i, (_, m, _) in enumerate(parts) if (rect := _rectangles(m)) is not None}
    if not rects:
        return parts
    counts = [len(rect[0]) for rect in rects.values()]
    keep = _contacts(*(np.concatenate(column) for column in zip(*rects.values())),
                     np.repeat(list(rects), counts))
    visible = dict(zip(rects, np.split(keep, np.cumsum(counts)[:-1])))
    out = []
    for i, (name, mesh, color) in enumerate(parts):
        if i in visible:
            if not visible[i].any():
                continue
            reduced = _surface(*(a[visible[i]] for a in rects[i]))
            if reduced is None:
                return parts
            if len(reduced.faces) < len(mesh.faces):
                mesh = reduced
        out.append((name, mesh, color))

    return out if out and np.array_equal(_bounds(parts), _bounds(out)) else parts
