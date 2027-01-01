"""Projected polygon unions, overlap and overhead slab components."""
from fractions import Fraction
from itertools import pairwise
import math

import numpy as np
import trimesh as tm


def _component_bounds(vertices, faces):
    edges = tm.geometry.faces_to_edges(faces)
    labels = tm.graph.connected_component_labels(edges, node_count=len(vertices))
    lower = np.full((labels.max() + 1, 3), np.inf)
    upper = np.full_like(lower, -np.inf)
    np.minimum.at(lower, labels, vertices)
    np.maximum.at(upper, labels, vertices)
    return labels, lower, upper


def _projected_floor_tops(floors, floor_y):
    """Project only upward horizontal faces, even when a thin slab's underside is within 4 cm."""
    tops = []
    for mesh in floors:
        near_floor = np.all(np.abs(mesh.triangles[:, :, 1] - floor_y) <= 0.04, axis=1)
        up_faces = near_floor & (mesh.face_normals[:, 1] > 0.5)
        tops.append(mesh.triangles[up_faces if up_faces.any() else near_floor, :, ::2])
    return np.vstack(tops)


def _projected_areas(triangles_xz):
    """Unsigned XZ area of each triangle, independent of winding."""
    a, b, c = triangles_xz.transpose(1, 0, 2)
    ab, ac = b - a, c - a
    return 0.5 * np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0])


_XZ_EPS = 1e-9
_ROUNDOFF = 16 * np.finfo(float).eps
_CANCELLATION_RATIO = 1e-5  # Retain roughly ten significant digits in float64 differences.


def _side(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _exact_points(points):
    def exact(value):
        return value if isinstance(value, Fraction) else Fraction(float(value))

    return [(exact(x), exact(z)) for x, z in points]


def _contour_area2(poly):
    """Signed double area, preserving the exact vertices returned by clipping."""
    if len(poly) == 3:
        a, b, c = poly
        area2 = _side(a, b, c)
        # Re-evaluate nearly cancelling products, even if the float determinant is zero.
        if abs(area2) < _CANCELLATION_RATIO * abs((b[0] - a[0]) * (c[1] - a[1])):
            area2 = _side(*_exact_points(poly))
        return float(area2)

    # All vertices of a convex contour lie on one side of each supporting line.
    points = _exact_points(poly)
    area2 = 0
    for a, b in pairwise(points + points[:1]):
        sides = [_side(a, b, p) for p in points]
        if min(sides) < 0 < max(sides):
            raise ValueError("Expected a convex XZ polygon")
        area2 += sides[0]
    return float(area2)


def _union_polygon_area(polys) -> float:
    """Union of convex XZ contours in either winding. Concave inputs must be triangulated first."""
    return _union_measure(polys)[0]


def _union_measure(polys, *, boundary=None, boundary_limit=None) -> tuple[float, bool]:
    """Integrate exposed edges and flag near-coincidences unsafe for inclusion-exclusion."""
    contours = []
    areas = []
    # Later polygons can cover part of a tread without contributing a rim
    # of their own. Keep the source cutoff even if some clips degenerate.
    boundary_edges = 0
    for index, poly in enumerate(polys):
        if len(poly) < 3:
            continue
        points = np.asarray(poly, dtype=float)
        area2 = _contour_area2(points if isinstance(poly, np.ndarray) else poly)
        if area2 != 0:
            contours.append(points if area2 > 0 else points[::-1])
            areas.append(abs(area2))
            if boundary is not None and (boundary_limit is None or index < boundary_limit):
                boundary_edges += len(points)
    if len(contours) <= 1:
        if boundary_edges:
            boundary.extend(zip(contours[0], np.roll(contours[0], -1, axis=0)))
        return 0.5 * math.fsum(areas), False

    # Work in a unit-sized frame so distance tolerances scale with the geometry.
    starts = np.vstack(contours)
    scale = np.ptp(starts, axis=0).max()
    counts = np.array([len(p) for p in contours])
    first = counts.cumsum() - counts
    ends = np.roll(starts, -1, axis=0)
    ends[first + counts - 1] = starts[first]
    xmin, zmin = np.minimum.reduceat(starts, first).T.copy()
    xmax, zmax = np.maximum.reduceat(starts, first).T.copy()
    left, bottom = (np.minimum(starts, ends) - _XZ_EPS * scale).T
    right, top = (np.maximum(starts, ends) + _XZ_EPS * scale).T

    # Counterclockwise edges define inward unit normals n.p >= offset.
    direction = (ends - starts) / scale
    lengths = np.linalg.norm(direction, axis=1)
    ux, uz = (direction / np.where(lengths > 0, lengths, 1.)[:, None]).T
    nx, nz = -uz, ux
    centered = (starts - starts.mean(axis=0)) / scale
    offset = nx * centered[:, 0] + nz * centered[:, 1]
    owners = np.repeat(np.arange(len(counts)), counts)
    # Start with local areas, then undo each hidden edge's -offset * length.
    area2 = math.fsum(areas) / scale ** 2
    ambiguous = False
    batch = max(1, 65536 // len(starts))  # Bound temporary arrays even on dense floors.
    for start in range(0, len(starts), batch):
        block = slice(start, start + batch)
        near = ((xmin <= right[block, None]) & (xmax >= left[block, None])
                & (zmin <= top[block, None]) & (zmax >= bottom[block, None]))
        near[np.arange(len(near)), owners[block]] = False
        segment, polygon = np.nonzero(near)
        segment += start
        # Expand each segment/polygon pair to its contiguous group of half-planes.
        sizes = counts[polygon]
        groups = sizes.cumsum() - sizes
        i = np.repeat(segment, sizes)
        j = np.arange(len(i)) + np.repeat(first[polygon] - groups, sizes)
        # Evaluate both endpoints relative to the clipping edge. A small
        # angle and a single small gap do not establish a shared boundary.
        def gaps(points):
            return (nx[j] * (starts[j, 0] - points[i, 0])
                    + nz[j] * (starts[j, 1] - points[i, 1])) / scale

        g0, g1 = gaps(starts), gaps(ends)
        parallel = abs(nx[j] * ux[i] + nz[j] * uz[i]) <= _XZ_EPS
        tol = _ROUNDOFF * np.maximum(lengths[i], lengths[j])
        coincident = parallel & (abs(g0) <= tol) & (abs(g1) <= tol)
        ambiguous |= bool(np.any(parallel & ~coincident & (np.minimum(abs(g0), abs(g1)) <= _XZ_EPS)))
        crossing = (g0 > 0) != (g1 > 0)
        t = lengths[i] * np.divide(g0, g0 - g1, out=np.zeros_like(g0), where=crossing)
        # Shared internal edges disappear on both sides. For coincident
        # boundaries facing the same way, only the first polygon contributes.
        same = (nx[j] * nx[i] + nz[j] * nz[i] > 0) & (owners[j] > owners[i])
        outside = np.where(coincident, same, (g0 > 0) & (g1 > 0))
        lo = np.maximum.reduceat(np.where(outside, lengths[i], np.where(~coincident & (g0 > 0), t, 0.)), groups)
        hi = np.minimum.reduceat(np.where(~coincident & (g1 > 0), t, lengths[i]), groups)
        # Sweep interval endpoints per segment. The active count returns to zero
        # between segments, so only distances inside the union undo edge area.
        valid = hi > lo
        ids = np.tile(segment[valid], 2)
        positions = np.concatenate((lo[valid], hi[valid]))
        order = np.lexsort((positions, ids))
        active = np.where(order < len(order) // 2, 1, -1).cumsum()
        hidden = np.diff(positions[order]) * (active[:-1] > 0)
        area2 += np.sum(offset[ids[order[:-1]]] * hidden)
        if start < boundary_edges:
            # Complement the very same hidden intervals for capsule support.
            cursor = np.zeros(len(near))
            for k, a, b in sorted(zip(segment[valid], lo[valid], hi[valid])):
                if k >= boundary_edges:
                    break
                if a > cursor[k-start]:
                    direction = np.array([ux[k], uz[k]]) * scale
                    boundary.append((starts[k]+direction*cursor[k-start], starts[k]+direction*a))
                cursor[k-start] = max(b, cursor[k-start])
            for k in np.flatnonzero((cursor < lengths[block])[:boundary_edges-start]) + start:
                boundary.append((starts[k]+np.array([ux[k], uz[k]])*scale*cursor[k-start], ends[k]))
    area = float(area2 * 0.5 * scale * scale)
    lower = 0.5 * max(areas)
    return max(area, lower), ambiguous or area < lower - _ROUNDOFF * scale ** 2


def _clip_pair(subject, clip):
    """Sutherland–Hodgman on exact input floats, reserved for ill-conditioned intersections."""
    poly, edges = _exact_points(subject), _exact_points(clip)
    winding = _side(*edges)
    if not winding or not _side(*poly):
        return []
    if winding < 0:
        edges.reverse()
    for a, b in pairwise(edges + edges[:1]):
        if not poly:
            break
        previous, poly = poly, []
        p = previous[-1]
        d = _side(a, b, p)
        for q in previous:
            e = _side(a, b, q)
            if d * e < 0:
                t = d / (d - e)
                poly.append(tuple(x + t * (y - x) for x, y in zip(p, q)))
            if e >= 0:
                poly.append(q)
            p, d = q, e
    return poly


def _clipped_overlap_area(tris_a, tris_b):
    """Union the local intersections so duplicate and overlapping faces count once."""
    if len(tris_a) > len(tris_b):
        tris_a, tris_b = tris_b, tris_a
    low, high = tris_b.min(axis=1), tris_b.max(axis=1)
    pieces = []
    for tri in tris_a:
        hits = (high > tri.min(axis=0)) & (low < tri.max(axis=0))
        for other in tris_b[hits.all(axis=1)]:
            poly = _clip_pair(tri, other)
            if len(poly) >= 3:
                pieces.append(poly)
    return _union_polygon_area(pieces)


def _projected_overlap_area(tris_a, tris_b, *, floor_area=None) -> float:
    """Intersect triangle unions, clipping locally when subtraction would lose precision."""

    def nearby(tris, other):
        low, high = other.min(axis=(0, 1)), other.max(axis=(0, 1))
        margin = _XZ_EPS * (high - low).max()
        mask = (tris.max(axis=1) >= low - margin) & (tris.min(axis=1) <= high + margin)
        return tris[mask.all(axis=1)]

    if not len(tris_a) or not len(tris_b):
        return 0.0
    tris_a, tris_b = np.asarray(tris_a, dtype=float), np.asarray(tris_b, dtype=float)
    tris_a, near = nearby(tris_a, tris_b), nearby(tris_b, tris_a)
    if not len(tris_a) or not len(near):
        return 0.0
    # Inclusion-exclusion must use the same subset in both floor terms.
    if floor_area is None or len(near) < len(tris_b):
        floor_area = _union_polygon_area(near)
    area_a = _union_polygon_area(tris_a)
    limit = min(area_a, floor_area)
    if limit == 0:
        return 0.0
    both = np.vstack((tris_a, near))
    # Budget for cancellation of boundary contributions as well as of the
    # two union areas, using the squared span as their common scale.
    uncertainty = _CANCELLATION_RATIO * np.ptp(both, axis=(0, 1)).max() ** 2
    if limit > uncertainty:
        combined, ambiguous = _union_measure(both)
        overlap = area_a + floor_area - combined
        if not ambiguous and uncertainty < overlap <= limit + _ROUNDOFF * combined:
            return min(overlap, limit)
    return min(_clipped_overlap_area(tris_a, near), limit)


def _overhead_components(mesh, floor_y):
    """Yield bounds and projected underside XZ triangles for elevated and supported slabs."""
    min_y = floor_y + 0.6
    if mesh.bounds[1, 1] <= min_y:
        return
    # GLB exports can give each triangle its own vertices. Weld positions for connectivity only.
    keys = np.round(mesh.vertices / 1e-5).astype(np.int64)
    _, indices, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    unique_verts = mesh.vertices[indices]
    faces = inverse.reshape(-1)[mesh.faces]
    labels, lower, upper = _component_bounds(unique_verts, faces)
    components = labels[faces[:, 0]]
    tris_xz = mesh.triangles[:, :, ::2]
    normal_y = mesh.face_normals[:, 1]
    down = normal_y < -0.5
    up = normal_y > 0.5
    elevated = lower[:, 1] > min_y
    if elevated.any():
        # Count only one side of a slab. Open meshes may have just a top face.
        for i in np.flatnonzero(elevated):
            comp_mask = components == i
            down_mask = comp_mask & down
            slab = tris_xz[down_mask] if down_mask.any() else tris_xz[comp_mask & up]
            yield lower[i], upper[i], slab
    if elevated.all():
        return

    # Isolate each underside without connecting it through a wall or pillar.
    supported = ~elevated[components] & down & (mesh.triangles[:, :, 1].min(axis=1) > min_y)
    if supported.any():
        indices, inverse = np.unique(faces[supported], return_inverse=True)
        underside_faces = inverse.reshape(-1, 3)
        labels, lower, upper = _component_bounds(unique_verts[indices], underside_faces)
        sub_comp = labels[underside_faces[:, 0]]
        sub_tris = tris_xz[supported]
        for i in range(len(lower)):
            yield lower[i], upper[i], sub_tris[sub_comp == i]


def _overhead_bounds(mesh, floor_y):
    for lower, upper, _ in _overhead_components(mesh, floor_y):
        yield lower, upper
