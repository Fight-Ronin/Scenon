"""Localize signed optical-depth errors in world space using calibrated views."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from scenon.core.scene import load_geometry
from .verify import render, validated_views


def _sample(view, i, mesh, owners, names, groups, tolerance):
    pose, k, depth = view.cam_to_world, view.K, view.depth
    predicted, face = render(view, mesh.vertices, mesh.faces)
    valid = depth > 0
    delta = predicted - depth
    missing = valid & (delta > tolerance)
    excess = valid & (delta < -tolerance)
    uid = np.where(face >= 0, owners[face], -1)
    totals = {}
    for key, mask in (("pixels", valid), ("missing", missing), ("excess", excess)):
        # Bin zero represents rays with no GLB intersection.
        counts = np.bincount(uid[mask] + 1, minlength=len(names) + 1)
        totals[key] = int(counts.sum())
        if key == "pixels":
            totals["unmatched"] = int(counts[0])
        for j in np.flatnonzero(counts[1:]):
            g = groups[names[j]]
            n = int(counts[j + 1])
            g[key] += n
            g["views"].setdefault(view.name, dict(pixels=0, missing=0, excess=0))[key] = n
    y, x = np.nonzero(missing | excess)
    z = np.minimum(depth[y, x], predicted[y, x])
    rays = (np.c_[x, y] - k[:2, 2]) / k.diagonal()[:2]
    xyz = np.c_[rays * z[:, None], z] @ pose[:3, :3].T + pose[:3, 3]
    samples = np.c_[xyz, x, y, np.full(len(x), i), uid[y, x], delta[y, x]]
    return totals, samples


def _consensus(points, cell, centers, views, eyes, kind, tolerance, voxel):
    # Each camera gets at most one vote per cell. A second frame from the
    # same optical center cannot establish independent support.
    n = len(centers)
    support = np.zeros(n, int)
    conflicts = np.zeros(n, int)
    baseline = np.zeros(n, bool)
    seen = []
    for i, v in enumerate(views):
        hit = np.zeros(n, bool)
        hit[cell[points[:, 5] == i]] = True
        support += hit
        for j, other in enumerate(seen):
            if np.linalg.norm(eyes[i] - eyes[j]) >= voxel:
                baseline |= hit & other
        seen.append(hit)
        # A nearer measured surface occludes this cell and abstains. Free
        # space contradicts a missing surface. A matching measurement
        # contradicts an excess surface. Masked observations always abstain.
        q = (centers - eyes[i]) @ v.cam_to_world[:3, :3]
        idx = np.flatnonzero(~hit & (q[:, 2] > .01))
        uv = np.rint(q[idx, :2] / q[idx, 2:] * v.K.diagonal()[:2] + v.K[:2, 2])
        inside = ((uv >= 0) & (uv < v.depth.shape[::-1])).all(axis=1)
        x, y = uv[inside].astype(int).T
        idx = idx[inside]
        d = v.depth[y, x]
        gap = d - q[idx, 2]
        against = gap > tolerance if kind == "missing" else np.abs(gap) <= tolerance
        conflicts[idx] += (d > 0) & against
    return baseline & (support > conflicts), support, conflicts


def _counts(points, names):
    ids, counts = np.unique(points[:, 6].astype(int), return_counts=True)
    return dict(pixels=len(points), unmatched=int(counts[ids == -1].sum()),
                owners={names[j]: int(n) for j, n in zip(ids, counts) if j >= 0})


def _clusters(points, views, eyes, names, kind, tolerance, voxel):
    if not len(points):
        return
    coords = np.floor(points[:, :3] / voxel).astype(np.int64)
    cells, cell, count = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    cell = cell.ravel()
    centers = np.column_stack([np.bincount(cell, weights=a) / count for a in points[:, :3].T])
    keep, support, conflicts = _consensus(points, cell, centers, views, eyes, kind, tolerance, voxel)
    if keep.sum() < 2:
        return
    # Sparse 26-neighborhood, independent of the total world extent.
    a, b = cKDTree(cells[keep]).query_pairs(1, p=np.inf, output_type="ndarray").T
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(keep.sum(), keep.sum()))
    _, labels = connected_components(graph, directed=False)
    component = np.full(len(cells), -1)
    component[keep] = labels
    sizes = np.bincount(labels)
    votes = np.bincount(labels, weights=support[keep])
    dissent = np.bincount(labels, weights=conflicts[keep])
    ids = component[cell]
    order = np.argsort(ids, kind="stable")
    for ix in np.split(order, np.flatnonzero(np.diff(ids[order])) + 1):
        label = ids[ix[0]]
        if label < 0 or sizes[label] < 2:
            continue
        p = points[ix]
        lo, hi = p[:, :3].min(0), p[:, :3].max(0)
        cameras = np.unique(p[:, 5].astype(int))
        detail = {}
        for i in cameras:
            part = p[p[:, 5] == i]
            xy = part[:, 3:5].astype(int)
            bbox = np.r_[xy.min(0), xy.max(0) + 1].tolist()
            detail[views[i].name] = dict(bbox=bbox, **_counts(part, names))
        delta = p[np.isfinite(p[:, 7]), 7]
        yield dict(kind=kind, bounds=[lo.tolist(), hi.tolist()],
                   scale="large" if max(hi - lo) >= 2 else "local",
                   voxels=int(sizes[label]), views=detail, baseline_m=float(pdist(eyes[cameras]).max()),
                   support_votes=int(votes[label]), conflict_votes=int(dissent[label]),
                   median_delta_m=float(np.median(delta)) if len(delta) else None,
                   **_counts(p, names))


def detect(path, views, *, tolerance=.09, voxel=.06):
    """Compare a GLB with observed Z. All distances are in world metres.

    Raw per-view and per-group counts precede filtering. Missing points lie
    on observations, so their rendered owners are *background*, or absent.
    Excess points lie on the rendered owners. Delta is rendered minus observed
    Z, excluding unmatched rays from its median. Boxes use exclusive upper
    pixel bounds and exact supporting point extrema in 3D.

    Keep connected components of at least two cells with two-camera support
    per cell, a baseline of at least one voxel and more support than opposing
    votes. A 2 m span flags broad structures for separate review.
    """
    if not all(np.isfinite(v) and v > 0 for v in (tolerance, voxel)):
        raise ValueError("expected positive tolerance and voxel size")
    views = list(validated_views(views))
    mesh, owners, table, names = load_geometry(path)
    groups = {uid: dict(bounds=table[uid]["bounds"], pixels=0, missing=0, excess=0, views={})
              for uid in names}
    rows, samples = {}, []
    for i, view in enumerate(views):
        rows[view.name], data = _sample(view, i, mesh, owners, names, groups, tolerance)
        samples.append(data)
    eyes = np.array([v.cam_to_world[:3, 3] for v in views])
    points = np.concatenate(samples)
    clusters = []
    for kind, mask in (("missing", points[:, 7] > 0), ("excess", points[:, 7] < 0)):
        clusters.extend(_clusters(points[mask], views, eyes, names, kind, tolerance, voxel))
    clusters.sort(key=lambda c: -c["pixels"])
    for i, cluster in enumerate(clusters, 1):
        cluster["id"] = f"r{i:04d}"
    return dict(tolerance=float(tolerance), voxel=float(voxel), groups=groups, views=rows,
                clusters=clusters)
