"""Vertical contact intervals, resting loads and room boundary checks."""
import numpy as np
import trimesh

from .collision import components, intersects, overlap
from .tolerances import EPS, LIFT_TOL, MAX_SEAT, SEAT_CLEARANCE, SWEEP_TOL


def _top_gap(parent, child):
    """Signed gap when the parent covers the child's center and at least half its footprint."""
    p_lo, p_hi = parent
    q_lo, q_hi = child
    gap = q_lo[1] - p_hi[1]
    if p_lo[1] + EPS >= q_lo[1]:
        return None
    if not all(p_lo[k] <= (q_lo[k] + q_hi[k]) / 2 <= p_hi[k] for k in (0, 2)):
        return None
    dx, dz = (min(p_hi[k], q_hi[k]) - max(p_lo[k], q_lo[k]) for k in (0, 2))
    area = (q_hi[0] - q_lo[0]) * (q_hi[2] - q_lo[2])
    return gap if dx * dz >= .5 * area else None


def _vertical_interval(p, q, n, m):
    """Intersect the allowed Y translations on every triangle separating axis."""
    # Both XZ projections are segments. Include in-plane edge normals for
    # coplanar faces, whose edge cross products all point out of the plane.
    e = np.roll(p, -1, axis=0) - p
    f = np.roll(q, -1, axis=0) - q
    axes = np.vstack((np.eye(3), n, m, np.cross(e[:, None], f).reshape(-1, 3),
                      np.cross(n, e), np.cross(m, f)))
    # Project from a shared origin and scale the tolerance for non-unit axes.
    a, b = (p - p[0]) @ axes.T, (q - p[0]) @ axes.T
    tol = SWEEP_TOL * np.linalg.norm(axes, axis=1)
    low = b.min(0) - a.max(0)
    high = b.max(0) - a.min(0)
    y = axes[:, 1]
    fixed = np.abs(y) <= tol
    if np.any(fixed & ((low > tol) | (high < -tol))):
        return None
    left, right = low[~fixed] / y[~fixed], high[~fixed] / y[~fixed]
    lo, hi = np.minimum(left, right).max(), np.maximum(left, right).min()
    return (lo, hi) if lo <= hi + SWEEP_TOL else None


def _clip_xz(poly, triangle):
    """Clip in XZ against three counterclockwise edges, interpolating Y too."""
    for i, end in enumerate(triangle):
        start = triangle[i-1]
        dx, _, dz = end - start

        def side(v):
            return dx*(v[2] - start[2]) - dz*(v[0] - start[0])

        clipped = []
        prev = poly[-1]
        d0 = side(prev)
        for v in poly:
            d1 = side(v)
            if (d0 < 0) != (d1 < 0):
                clipped.append(prev + (v - prev) * (d0 / (d0 - d1)))
            if d1 >= 0:
                clipped.append(v)
            prev, d0 = v, d1
        if not clipped:
            return []
        poly = clipped
    return poly


def _triangle_interval(p, q, *, support_only=False):
    """Range of y_q - y_p at common XZ points, requiring area for support."""
    # The Y component of each normal is the negative signed XZ double area.
    # Clip against the larger projection. The subject can even be vertical.
    n = np.cross(p[1] - p[0], p[2] - p[0])
    m = np.cross(q[1] - q[0], q[2] - q[0])
    if n[1] == m[1] == 0:
        return _vertical_interval(p, q, n, m)
    swapped = abs(n[1]) > abs(m[1])
    if swapped:
        p, q, m = q, p, n
    poly = _clip_xz(p, q if m[1] < 0 else q[::-1])
    if not poly:
        return None
    if support_only:
        # Measure clipped area about a local origin to reject edge-only contact.
        x, z = (poly - poly[0])[:, ::2].T
        area = .5 * abs(x[:-1] @ z[1:] - z[:-1] @ x[1:])
        if area <= 1e-10:
            return None
    # Solve the clip plane equation for the vertical displacement. It is
    # affine over the clipped polygon, so its extrema occur at vertices.
    gaps = (q[0] - poly) @ m / m[1]
    if swapped:
        gaps = -gaps
    return gaps.min(), gaps.max()


def _sweep_intervals(parent, child, start, stop, *, support_only=False):
    """Yield triangle contact intervals intersecting [start, stop]."""
    p, q = np.asarray(parent.triangles), np.asarray(child.triangles)
    if support_only:
        # A rising underside moves away from objects beneath it.
        p = p[parent.face_normals[:, 1] > .1]
        q = q[child.face_normals[:, 1] < -.1]
    lo, hi = p.min(1), p.max(1)
    lo[:, 1] += start - SWEEP_TOL
    hi[:, 1] += stop + SWEEP_TOL
    low, high = q.min(1), q.max(1)
    # Bound the size of the pairwise AABB mask on detailed meshes.
    batch = max(1, 65536 // max(1, len(q)))
    for first in range(0, len(p), batch):
        left = lo[first:first+batch, None]
        right = hi[first:first+batch, None]
        pairs = ((left <= high) & (right >= low)).all(2)
        for i, j in zip(*np.nonzero(pairs)):
            span = _triangle_interval(p[first+i], q[j], support_only=support_only)
            if span and span[0] <= stop + SWEEP_TOL and span[1] >= start - SWEEP_TOL:
                yield span


def _lift_intersects(parent, child, dy):
    """Whether the upward sweep touches the load at any point in [0, dy]."""
    if next(_sweep_intervals(parent, child, 0., dy), None) is not None:
        return True
    # A solid can start wholly enclosed without any surface crossings.
    return bool((overlap(parent.bounds, child.bounds[None]) > 0).all()
                and intersects(parent, child))


def _resting_lifts(meshes, parent, candidates, dy):
    """Yield loads reached by the moving mesh and their required lifts."""
    base = meshes[parent]
    sweep = dy + SEAT_CLEARANCE
    for uid in candidates:
        load = meshes[uid]
        gap = _top_gap(base.bounds, load.bounds)
        if gap is None or gap > sweep:
            continue
        if abs(gap) <= SWEEP_TOL:
            # Flush bounds alone do not imply contact with the deck.
            spans = _sweep_intervals(base, load, 0., 0., support_only=True)
            if next(spans, None) is not None:
                yield uid, sweep - gap
                continue
        elif gap < 0 and intersects(base, load):
            # Rewind to the first shallow seat. A high rim can hide the deck.
            spans = _sweep_intervals(base, load, max(gap, -MAX_SEAT), 0., support_only=True)
            height = load.extents[1]
            local = min((lo for lo, _ in spans
                         if -MAX_SEAT <= lo <= sweep and -lo + EPS < height), default=0.)
            if local < -SWEEP_TOL:
                yield uid, sweep - local
                continue
        # Preserve the gap of a separated or recessed load.
        spans = _sweep_intervals(base, load, 0., sweep, support_only=True)
        if next(spans, None) is not None:
            yield uid, dy


def _resting_loads(meshes, parent, candidates, dy=None):
    """Find loads reached by a lift, using the full seating range if unknown."""
    for uid, _ in _resting_lifts(meshes, parent, candidates, MAX_SEAT if dy is None else dy):
        yield uid


def _snap_lift(dy, cap):
    # Adding clearance to a penetration can round an exact lift above the cap.
    return cap if cap < dy <= cap + LIFT_TOL else dy


def wall_panels(mesh: trimesh.Trimesh):
    """Yield upright slab components and their horizontal face axes, including yawed walls."""
    if mesh.extents[1] < 1:
        return
    for part in components(mesh):
        if part.extents[1] < 1:
            continue
        normal = part.face_normals[part.area_faces.argmax()]
        if abs(normal[1]) > 1e-5:
            continue
        axis = np.array([normal[0], 0., normal[2]])
        thickness = np.ptp(part.vertices @ axis)
        if thickness <= .25 * part.extents[1]:
            yield part, axis


def interior_plane(panel, axis, inside, floor_bounds=None):
    """Orient the near face toward a known point on the occupied side."""
    # A partition may have occupied space on both sides. Use the room center
    # only to disambiguate an object whose center is embedded in the slab.
    projection = panel.vertices @ axis
    if floor_bounds is not None and projection.min() <= inside @ axis <= projection.max():
        inside = inside.copy()
        inside[::2] = np.reshape(floor_bounds, (2, 2)).mean(1)
    if (inside - panel.bounds.mean(0)) @ axis < 0:
        axis = -axis
    return axis, (panel.vertices @ axis).max()


def wall_contacts(mesh, panels, floor_bounds=None):
    """Use the same local separation normals for physics and author repairs."""
    for panel, axis in panels:
        if intersects(mesh, panel):
            normal, offset = interior_plane(panel, axis, mesh.bounds.mean(0), floor_bounds)
            yield normal, offset - (mesh.vertices @ normal).min()


def leaves_floor(old, new, floor_bounds):
    """Forbid new or deeper overhangs beyond the observed XZ envelope."""
    lo, hi = np.reshape(floor_bounds, (2, 2)).T
    if old is not None:
        lo, hi = np.minimum(lo, old[0, ::2]), np.maximum(hi, old[1, ::2])
    return np.any(new[0, ::2] < lo - 1e-6) or np.any(new[1, ::2] > hi + 1e-6)


def vertical_crossing(old, new, vertical_bounds):
    """Allow flush contact and improvements to existing overhangs."""
    floor, ceiling = vertical_bounds
    if old is not None:
        floor = None if floor is None else min(floor - .02, old[0, 1])
        ceiling = None if ceiling is None else max(ceiling + .02, old[1, 1])
    if floor is not None and new[0, 1] < floor - 1e-6:
        return "floor"
    if ceiling is not None and new[1, 1] > ceiling + 1e-6:
        return "ceiling"
