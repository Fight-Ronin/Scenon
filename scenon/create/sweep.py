"""Shared clipping and exact XZ capsule sweep primitives."""
import numpy as np


def _point_to_segment_dist2(px, pz, ax, az, bx, bz):
    """Squared 2D distance from points (px, pz) to segment(s) (a -> b), supporting scalar or array inputs."""
    abx, abz = bx - ax, bz - az
    denom = abx * abx + abz * abz
    safe_denom = np.where(denom > 1e-12, denom, 1.0)
    t = np.where(denom > 1e-12, np.clip(((px - ax) * abx + (pz - az) * abz) / safe_denom, 0.0, 1.0), 0.0)
    dx = px - (ax + t * abx)
    dz = pz - (az + t * abz)
    return dx * dx + dz * dz


def _clip_height(tris, level, sign):
    """Clip batches of triangles to a horizontal half-space before projection."""
    return _clip_halfspace(tris, sign * (tris[:, :, 1] - level))


def _clip_halfspace(tris, distances):
    """Retain full 3D positions on the nonnegative side of an affine plane."""
    inside = distances >= 0
    counts = inside.sum(1)
    result = [tris[counts == 3]]
    for count in (1, 2):
        rows = np.flatnonzero(counts == count)
        if not len(rows):
            continue
        # Rotate each face so A is the lone vertex on one side of the plane.
        i = (inside[rows] == (count == 1)).argmax(1)
        a, b, c = (tris[rows, (i + k) % 3] for k in range(3))

        da, db, dc = (distances[rows, (i + k) % 3] for k in range(3))

        def cut(v, dv):
            return a + (v - a) * (da / (da - dv))[:, None]

        ab, ac = cut(b, db), cut(c, dc)
        if count == 1:
            result.append(np.stack((a, ab, ac), axis=1))
        else:
            result.extend((np.stack((ab, b, c), axis=1), np.stack((ab, c, ac), axis=1)))
    return np.concatenate(result)


def _swept_hit(a, b, edges, radius):
    """A segment pair either crosses or realizes its minimum at an endpoint."""
    (x, z), (u, v) = a, b
    (ax, az), (bx, bz) = edges.transpose(1, 2, 0)
    dx, dz = u - x, v - z
    ex, ez = bx - ax, bz - az
    side_a = dx * (az - z) - dz * (ax - x)
    side_b = dx * (bz - z) - dz * (bx - x)
    side_x = ex * (z - az) - ez * (x - ax)
    side_u = ex * (v - az) - ez * (u - ax)
    if np.any((side_a * side_b < 0) & (side_x * side_u < 0)):
        return True
    return any(np.any(_point_to_segment_dist2(*args) <= radius**2) for args in (
        (x, z, ax, az, bx, bz), (u, v, ax, az, bx, bz),
        (ax, az, x, z, u, v), (bx, bz, x, z, u, v)))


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
