"""Constrained, metric low-poly simplification and flat face painting."""
from __future__ import annotations

from threading import Lock

import numpy as np
from scipy.spatial import cKDTree
from trimesh.triangles import closest_point

from .color import linear_rgb_to_oklab, oklab_to_linear_rgb


# fast_simplification uses a process-global working mesh.
_SIMPLIFIER_LOCK = Lock()


def _normals(tri):
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return cross / np.maximum(length[:, None], 1e-20), length > 1e-14


def _outside(source, other, limit):
    """Find samples without a point on the other surface within the metric tolerance.

    Accept a nearby vertex immediately. For large, sparse faces check closest points
    on triangles, progressively widening the search on just the unresolved samples.
    Limiting the candidate set can only reject an otherwise acceptable reduction.
    """
    samples = np.concatenate((source.reshape(-1, 3), source.mean(axis=1),
                              ((source + np.roll(source, 1, axis=1)) * 0.5).reshape(-1, 3)))
    dist, _ = cKDTree(other.reshape(-1, 3)).query(samples, distance_upper_bound=limit)
    remaining = samples[~np.isfinite(dist)]
    if not len(remaining):
        return remaining

    tree = cKDTree(other.mean(axis=1))
    for count in (4, 32, 256):
        k = min(count, len(other))
        chunk = max(1, 65536 // k)
        rejected = []
        for start in range(0, len(remaining), chunk):
            pts = remaining[start:start + chunk]
            index = tree.query(pts, k=k)[1].reshape(-1)
            near = closest_point(other[index], np.repeat(pts, k, axis=0)).reshape(-1, k, 3)
            distance = np.linalg.norm(near - pts[:, None], axis=2)
            rejected.append(pts[~(distance <= limit).any(axis=1)])
        remaining = np.concatenate(rejected)
        if not len(remaining) or k == len(other):
            return remaining
    # A long triangle can contain a sample even if its centroid is far away.
    # Resolve isolated ambiguous points by intersecting their tolerance boxes.
    remaining = np.unique(remaining, axis=0)
    if len(remaining) <= 64:
        lower, upper = other.min(axis=1) - limit, other.max(axis=1) + limit
        def outside(point):
            candidates = other[((lower <= point) & (point <= upper)).all(axis=1)]
            if not len(candidates):
                return True
            near = closest_point(candidates, np.broadcast_to(point, (len(candidates), 3)))
            return np.linalg.norm(near - point, axis=1).min() > limit

        remaining = remaining[[outside(p) for p in remaining]]
    return remaining


def _violations(source, candidate, limit):
    return np.concatenate((_outside(source, candidate, limit), _outside(candidate, source, limit)))


def within_deviation(vertices, faces, candidate_vertices, candidate_faces, max_deviation_m):
    """Test vertices, edge midpoints and face centroids in both directions, in meters."""
    src, dst = np.asarray(vertices)[faces], np.asarray(candidate_vertices)[candidate_faces]
    return bool(len(src) and len(dst) and not len(_violations(src, dst, max_deviation_m)))


def _decimate(points, faces, target, limit):
    try:
        from fast_simplification import simplify
    except ImportError as exc:
        raise ImportError("Install scenon[world] to simplify low-poly meshes") from exc

    src = points[faces]
    locked = np.zeros(len(faces), dtype=bool)
    # The QEM solver has absolute error thresholds. Millimeters keep fine
    # features from being consumed in the first pass on meter-scale scans.
    for _ in range(4):
        budget = target - int(locked.sum())
        if budget <= 0:
            break
        with _SIMPLIFIER_LOCK:
            verts, idx = simplify(points * 1000.0, faces[~locked], target_count=budget, preserve_border=True)
        if not len(idx) or not np.isfinite(verts).all():
            break
        reduced = verts[idx] / 1000.0
        reduced = reduced[_normals(reduced)[1]]
        reduced = np.concatenate((reduced, src[locked]))
        if not len(reduced) or len(reduced) >= len(src):
            break
        violations = _violations(src, reduced, limit)
        if not len(violations):
            return reduced
        # Excise a one-ring neighborhood around each failed sample. Border
        # preservation pins the seam when we simplify the remaining triangles.
        nearest = cKDTree(points).query(violations)[1]
        locked |= np.isin(faces, nearest).any(axis=1)
    return src


def _project_colors(source, colors, triangles, normals):
    """Blend nearby source face samples in OKLab, excluding back-facing layers."""
    src_normals, _ = _normals(source)
    tree = cKDTree(source.mean(axis=1))
    k = min(12, len(source))
    centers = triangles.mean(axis=1)
    distances, ids = tree.query(centers, k=k)
    ids = ids.reshape(-1, k)
    distances = distances.reshape(-1, k)
    align = np.einsum("ijk,ik->ij", src_normals[ids], normals)
    weight = np.maximum(align, 0.0) ** 4 / np.maximum(distances, 1e-8) ** 2
    # An isolated flipped triangle has no compatible neighbor. Use its closest
    # source sample instead of introducing black or a non-finite color.
    weight[weight.sum(axis=1) == 0, 0] = 1.0
    weight /= weight.sum(axis=1, keepdims=True)
    lab = np.einsum("ij,ijk->ik", weight, linear_rgb_to_oklab(colors)[ids])
    return oklab_to_linear_rgb(lab)


def lowpoly(vertices, faces, face_colors, *, target, max_deviation_m):
    """Simplify one primitive in scaled local space and split every output corner."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    colors = np.asarray(face_colors, dtype=np.float32)
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all()
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or np.any(faces < 0) or np.any(faces >= len(vertices))
            or colors.shape != faces.shape or not np.isfinite(colors).all()
            or target < 1 or not 0 < max_deviation_m < np.inf):
        raise ValueError("Invalid low-poly mesh or reduction parameters")
    # Weld exact matches within this material only. Thin opposing surfaces
    # must not fuse, and the source UVs have already been sampled per face.
    points, inverse = np.unique(vertices, axis=0, return_inverse=True)
    indices = inverse.reshape(-1)[faces].astype(np.int32)
    valid = _normals(points[indices])[1]
    if not valid.any():
        raise ValueError("No nondegenerate triangles")
    indices, colors = indices[valid], colors[valid]
    source = points[indices]
    triangles = source if target >= len(source) else _decimate(points, indices, target, max_deviation_m)
    normals, _ = _normals(triangles)
    if len(triangles) != len(source):
        colors = _project_colors(source, colors, triangles, normals)

    rgba = np.ones((len(triangles), 4), dtype=np.float32)
    rgba[:, :3] = np.clip(colors, 0, 1)
    positions = triangles.reshape(-1, 3).astype(np.float32)
    return (positions, np.arange(len(positions), dtype=np.int32).reshape(-1, 3),
            np.repeat(normals.astype(np.float32), 3, axis=0), np.repeat(rgba, 3, axis=0))
