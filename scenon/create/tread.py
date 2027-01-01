"""Disk opening of a polygonal tread in the horizontal plane."""
import numpy as np
from scipy.spatial import cKDTree

from .sweep import _point_to_segment_dist2


def _cross(u, v):
    return u[..., 0]*v[..., 1] - u[..., 1]*v[..., 0]


def _perp(v):
    return v[..., ::-1] * [-1, 1]


def strip_faces(triangles, edges, width):
    """Separate through-going narrow strips at a flush side attachment.

    One drop-off of a barrier can disappear against a landing. Continue
    its width only along the uninterrupted opposite rim, and only across
    faces wholly in the strip. A break in that rim ends the strip.
    """
    # GLB rounds both ends of each rim independently. Allow several
    # float32 spacings for the projected depths of two such edges.
    scale = np.float32(np.max(np.abs(triangles)))
    tol = max(1e-4, 8 * float(np.spacing(scale)))
    a, b = edges.transpose(1, 0, 2)
    lengths = np.linalg.norm(b-a, axis=1)
    axes = (b-a)/lengths[:, None]
    strip = np.zeros(len(triangles), bool)
    for origin, axis, length in zip(a, axes, lengths):
        normal = _perp(axis)
        across = (edges-origin) @ normal
        along = (edges-origin) @ axis
        parallel = np.ptp(across, axis=1) <= tol
        depth = across.mean(1)
        opposite = (parallel & (depth > tol) & (depth < width-tol)
                    & (along[:, 0] > along[:, 1]) & (along[:, 0] > tol) & (along[:, 1] < length-tol))
        if not opposite.any():
            continue
        lo, hi = 0., length
        aligned = along[parallel & (abs(depth) <= tol) & (along[:, 1] > along[:, 0])]
        for start, end in sorted(aligned.tolist(), reverse=True):
            if end >= lo-tol:
                lo = min(lo, start)
        for start, end in sorted(aligned.tolist()):
            if start <= hi+tol:
                hi = max(hi, end)
        s = (triangles-origin) @ axis
        d = (triangles-origin) @ normal
        strip |= ((s >= lo-tol) & (s <= hi+tol) & (d >= -tol) & (d <= depth[opposite].min()+tol)).all(1)
    return strip


def _vertices(lines, centers, radius):
    """Intersections of offset segments and radius arcs around rim endpoints."""
    a, b = lines.transpose(1, 0, 2)
    delta = b-a
    yield a
    yield b
    for k, (p, u) in enumerate(zip(a, delta)):
        # Segment / segment. Collinear overlaps already supplied their ends.
        v = delta[:k]
        det = _cross(u, v)
        gap = a[:k]-p
        t = _cross(gap, v)
        s = _cross(gap, u)
        hit = ((det != 0) & (t*(t-det) <= 0) & (s*(s-det) <= 0))
        yield p + (t[hit]/det[hit])[:, None]*u

        # Segment / circle, measured along the supporting line.
        length = np.linalg.norm(u)
        axis = u/length
        offset = centers-p
        h2 = radius**2 - _cross(offset, axis)**2
        along = (offset[h2 >= 0] @ axis)[:, None] + np.sqrt(h2[h2 >= 0, None])*[-1, 1]
        yield p + along[(along >= 0) & (along <= length), None]*axis

    i, j = cKDTree(centers).query_pairs(2*radius, output_type="ndarray").T
    v = centers[j]-centers[i]
    d2 = (v*v).sum(1)
    h = np.sqrt(np.maximum(0., radius**2/d2 - .25))
    mid = (centers[i]+centers[j])/2
    yield mid + h[:, None]*_perp(v)
    yield mid - h[:, None]*_perp(v)


def _distances(points, edges):
    return _point_to_segment_dist2(*points.T[:, :, None], *edges.transpose(1, 2, 0).reshape(4, -1))


def _inside(points, rim, tol):
    """Use winding so a ray cannot leak through a roundoff gap at a split."""
    a, b = rim.transpose(1, 0, 2)
    u, v = a-points[:, None], b-points[:, None]
    turn = np.arctan2(_cross(u, v), (u*v).sum(2)).sum(1)
    return (turn > np.pi) | (_distances(points, rim).min(1) <= tol**2)


def _offset(edges, radius):
    a, b = edges.transpose(1, 0, 2)
    normals = _perp(b-a)/np.linalg.norm(b-a, axis=1)[:, None]
    return edges + radius*normals[:, None]


def _touching(triangles, centers, radius):
    """A disk meets a face if its center lies inside or reaches an edge."""
    ends = np.roll(triangles, -1, axis=1)
    side = _cross(ends-triangles, centers[:, None, None]-triangles)
    inside = (side <= 0).all(2)  # Upward faces wind clockwise in XZ.
    edges = np.stack((triangles, ends), axis=2).reshape(-1, 2, 2)
    near = _distances(centers, edges).reshape(-1, len(triangles), 3).min(2)
    return (inside | (near <= radius**2)).any(0)


def opened_faces(triangles, rim, exposed, radius, tol):
    """Intersect each triangle with the dilation of the eroded cap.

    Equivalently the radius-expanded triangle must meet the core. Both
    boundaries consist of segments and circular arcs. A nonempty intersection
    contains a boundary crossing, a vertex of the enclosed region, or the
    entire expanded triangle. Check candidates against the original finite
    edges so neither holes nor reentrant corners can lend support.
    """
    lines = _offset(exposed, radius)
    if rim is not exposed:
        lines = np.vstack((lines, rim))  # The core ends at a protected seam.
    clearance = (radius-tol/2)**2
    batch = max(1, 65536 // len(lines))
    accepted = np.empty(len(triangles), bool)
    for i in range(0, len(triangles), batch):
        faces = triangles[i:i+batch]
        accepted[i:i+batch] = _distances(faces.mean(1), exposed).min(1) >= clearance

    # Batch the remaining rim faces to bound the offset arrangement. The
    # upward faces and union outline have opposite winding, so left offsets
    # expand the former and erode the latter.
    pending = np.flatnonzero(~accepted)
    for i in range(0, len(pending), 32):
        ids = pending[i:i+32]
        faces = triangles[ids]
        sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 2)
        offsets = np.vstack((lines, _offset(sides, radius)))
        centers = np.unique(np.vstack((exposed.reshape(-1, 2), faces.reshape(-1, 2))), axis=0)
        candidates = np.unique(np.vstack(list(_vertices(offsets, centers, radius))), axis=0)
        for j in range(0, len(candidates), batch):
            points = candidates[j:j+batch]
            clear = points[_distances(points, exposed).min(1) >= clearance]
            core = clear[_inside(clear, rim, tol)]
            if len(core):
                accepted[ids] |= _touching(faces, core, radius+tol)
    return accepted
