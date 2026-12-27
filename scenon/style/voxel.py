"""Sparse metric surface voxels, per-instance material ownership and corner AO."""
from __future__ import annotations

import numpy as np

from .color import linear_rgb_to_oklab


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _distance2(points, triangles):
    """Squared distance to a triangle, including its edges and point degeneracies."""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    size = _dot(normal, normal)
    inside = size > 0
    edge_distance = np.full(len(points), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge, local = end - start, points - start
        inside &= _dot(np.cross(edge, local), normal) >= 0
        t = np.clip(_dot(edge, local) / np.maximum(_dot(edge, edge), 1e-30), 0, 1)
        d = local - t[:, None] * edge
        np.minimum(edge_distance, _dot(d, d), out=edge_distance)
    return np.where(inside, _dot(normal, points - a)**2 / np.maximum(size, 1e-30), edge_distance)


def _cover(triangles, upper):
    """Rasterize the surface in bounded batches, without a dense volume.

    A radius of half the face diagonal captures lattice edge midpoints
    without thickening the entire surface to a full cube diagonal. Retain
    sub-pitch slivers near a grid corner via their centroid cells.
    """
    first = np.minimum(np.floor(triangles.min(axis=1)).astype(np.int64), upper)
    last = np.maximum(first, np.ceil(triangles.max(axis=1)).astype(np.int64) - 1)
    span = last - first + 1
    cumulative = span.prod(axis=1).cumsum()
    if np.sum(span.prod(axis=1), dtype=np.float64) > 64_000_000:
        raise ValueError("Voxel raster exceeds the candidate budget. Increase the voxel size.")
    # Limit temporary triangle gathers even for a single large slanted triangle.
    for start in range(0, cumulative[-1], 100_000):
        serial = np.arange(start, min(start + 100_000, cumulative[-1]))
        ids = np.searchsorted(cumulative, serial, side="right")
        offset = serial - np.where(ids > 0, cumulative[ids - 1], 0)
        x, y, _ = span[ids].T
        cells = first[ids] + np.column_stack((offset % x, offset // x % y, offset // (x*y)))
        distance = _distance2(cells + 0.5, triangles[ids])
        keep = distance <= 0.5 + 1e-10
        # In any triangle's first batch include its centroid cell, even when
        # the three corners occupy only a tiny part of that cell.
        fallback = ids[(offset == 0) & ~keep]
        if len(fallback):
            centers = np.floor(triangles[fallback].mean(axis=1)).astype(np.int64)
            centers = np.clip(centers, first[fallback], last[fallback])
            yield centers, fallback, _distance2(centers + 0.5, triangles[fallback])
        yield cells[keep], ids[keep], distance[keep]


def _palette(colors, owners):
    """Cluster in OKLab but retain the exact linear RGB of uniform materials."""
    bins = np.rint(linear_rgb_to_oklab(colors) * (16, 22, 22)).astype(np.int32)
    _, ids = np.unique(np.column_stack((owners, bins)), axis=0, return_inverse=True)
    ids = ids.ravel()
    count = np.bincount(ids)
    rgb = np.stack([np.bincount(ids, channel) / count for channel in colors.T], axis=1)
    return ids, rgb


def _occupied(sorted_cells, probes):
    idx = np.searchsorted(sorted_cells, probes)
    return sorted_cells[np.minimum(idx, len(sorted_cells) - 1)] == probes


def _corner_ao(cells, exterior, u, v):
    """Compute four discrete brightness levels in the air layer above a face."""
    sides = [_occupied(cells, exterior + delta) for delta in (-u, u, -v, v)]
    values = []
    for i, j in ((0, 0), (1, 0), (1, 1), (0, 1)):
        a, b = sides[i], sides[2 + j]
        diagonal = _occupied(cells, exterior + (2*i - 1)*u + (2*j - 1)*v)
        values.append(np.where(a & b, 0, 3 - a - b - diagonal))
    return np.column_stack(values)


def _greedy(plane, u, v, keys):
    """Partition one signed orientation into maximal equal-material/AO rectangles."""
    order = np.lexsort((u, v, plane))
    remaining = {(int(plane[i]), int(v[i]), int(u[i])): int(keys[i]) for i in order}
    result = []
    for i in order:
        z, y, x = int(plane[i]), int(v[i]), int(u[i])
        key = remaining.pop((z, y, x), None)
        if key is None:
            continue
        width = height = 1
        while remaining.get((z, y, x + width)) == key:
            del remaining[z, y, x + width]
            width += 1
        while remaining.get((z, y + height, x)) == key and all(
                remaining.get((z, y + height, x + dx)) == key for dx in range(1, width)):
            for dx in range(width):
                del remaining[z, y + height, x + dx]
            height += 1
        result.append((i, width, height))
    return np.asarray(result, dtype=np.int64).T


def _triangulate(ao):
    # A fixed diagonal biases interpolation when opposing corners disagree.
    flip = ao[:, 0] + ao[:, 2] > ao[:, 1] + ao[:, 3]
    corners = np.where(flip[:, None], [0, 1, 3, 1, 2, 3], [0, 1, 2, 0, 2, 3])
    return (corners + 4 * np.arange(len(ao))[:, None]).reshape(-1, 3).astype(np.int32)


def _mesh(cells, xyz, shifts, owners, colors, bake_ao):
    palette_index, palette = _palette(colors, owners)
    for axis in range(3):
        for sign in (-1, 1):
            # Cyclic tangents are right handed. Reverse for the opposite face.
            u, v = (axis + sign) % 3, (axis - sign) % 3
            exterior = cells + sign * shifts[axis]
            visible = ~_occupied(cells, exterior)
            if not visible.any():
                continue
            here = xyz[visible]
            paint = palette_index[visible]
            ao = (_corner_ao(cells, exterior[visible], shifts[u], shifts[v]) if bake_ao
                  else np.full((len(here), 4), 3, dtype=np.int32))
            # Palette bins include ownership. Equal corner patterns on adjacent
            # quads share edge values, so merging cannot erase an AO transition.
            keys = paint * 256 + ao @ [1, 4, 16, 64]
            idx, width, height = _greedy(here[:, axis], here[:, u], here[:, v], keys)
            pos = np.repeat(here[idx, None, :], 4, axis=1)
            pos[:, :, axis] += int(sign > 0)
            pos[:, 1:3, u] += width[:, None]
            pos[:, 2:, v] += height[:, None]
            normals = np.zeros((len(idx), 3), dtype=np.float32)
            normals[:, axis] = sign
            yield owners[visible][idx], pos, normals, palette[paint[idx]], ao[idx]


def _select_cells(triangles, upper, shifts, owner, count):
    """Assign one source triangle to each occupied cell, across all bindings."""
    hits = [(xyz @ shifts, ids, distance) for xyz, ids, distance in _cover(triangles, upper)]
    keys, ids, distance = (np.concatenate(column) for column in zip(*hits))
    # Closest surface owns each cell. Primitive and face order break exact ties.
    order = np.lexsort((ids, distance, keys))
    cells, first = np.unique(keys[order], return_index=True)
    selected = ids[order[first]]
    if count == 1:
        return cells, selected

    # A narrow trim sharing cells with a large face should remain visible when
    # possible. Reserve one exposed cell for each binding, rare bindings first.
    exterior = np.zeros(len(cells), dtype=bool)
    for shift in shifts:
        exterior |= ~_occupied(cells, cells + shift) | ~_occupied(cells, cells - shift)
    reserved = np.zeros(len(cells), dtype=bool)
    candidates = np.searchsorted(cells, keys)
    sources = owner[ids]
    groups = np.lexsort((distance, sources))
    offsets = np.searchsorted(sources[groups], np.arange(count + 1))
    for i in np.argsort(np.diff(offsets), kind="stable"):
        choices = groups[offsets[i]:offsets[i+1]]
        indices = candidates[choices]
        choices = choices[exterior[indices] & ~reserved[indices]]
        if len(choices):
            matching = choices[owner[selected[candidates[choices]]] == i]
            chosen = matching[0] if len(matching) else choices[0]
            cell = candidates[chosen]
            selected[cell] = ids[chosen]
            reserved[cell] = True
    return cells, selected


def voxelize_group(parts, *, origin, pitch, bake_ao):
    """Voxelize all eligible primitives of one node in scaled local meters.

    Input triples contain positions, triangle indices and one linear RGB per
    triangle. Output tuples contain positions, indices, flat normals and linear
    RGBA per primitive, in input order. Alpha carries corner ambient brightness.
    A completely hidden primitive with no exposed cell returns None.
    """
    origin = np.asarray(origin, dtype=np.float64)
    if not np.isfinite(pitch) or pitch <= 0 or origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("A finite origin and positive voxel pitch are required")
    if not parts:
        return []
    triangles, owner, colors = [], [], []
    for i, (vertices, faces, rgb) in enumerate(parts):
        vertices = np.asarray(vertices, dtype=np.float64)
        faces = np.asarray(faces)
        rgb = np.asarray(rgb, dtype=np.float32)
        if (vertices.ndim != 2 or vertices.shape[1] != 3 or faces.ndim != 2
                or not len(faces) or faces.dtype.kind not in "iu" or faces.shape[1] != 3 or rgb.shape != faces.shape
                or not np.isfinite(vertices).all() or not np.isfinite(rgb).all()
                or np.min(faces) < 0 or np.max(faces) >= len(vertices)):
            raise ValueError("Expected finite triangle geometry and one RGB per triangle")
        triangles.append((vertices[faces] - origin) / pitch)
        owner.append(np.full(len(faces), i, dtype=np.int32))
        colors.append(np.clip(rgb, 0, 1))
    triangles = np.concatenate(triangles)
    owner = np.concatenate(owner)
    colors = np.concatenate(colors)
    if np.abs(triangles).max() > 1_000_000:
        raise ValueError("Voxel coordinates exceed the supported grid range")
    # The two-cell border keeps packed integer neighbor offsets from wrapping.
    lower = np.floor(triangles.min(axis=(0, 1))).astype(np.int64)
    upper = np.maximum(lower, np.ceil(triangles.max(axis=(0, 1))).astype(np.int64) - 1)
    shape = upper - lower + 5
    if np.any(shape > 1_000_000):
        raise ValueError("Voxel grid extent is too large")
    shifts = np.array([shape[1]*shape[2], shape[2], 1], dtype=np.int64)
    cells, selected = _select_cells(triangles, upper, shifts, owner, len(parts))
    bias = lower - 2
    xyz = np.column_stack(np.unravel_index(cells - bias @ shifts, shape)) + bias
    patches = _mesh(cells, xyz, shifts, owner[selected], colors[selected], bake_ao)
    owners, positions, normals, palette, ao = (np.concatenate(column) for column in zip(*patches))
    result = []
    for i in range(len(parts)):
        keep = owners == i
        p, n, rgb, levels = positions[keep], normals[keep], palette[keep], ao[keep]
        if not len(p):
            # There is no exposed voxel to own. The caller keeps the original
            # internal primitive instead of adding synthetic or overlapping faces.
            result.append(None)
            continue
        rgba = np.empty((len(p), 4, 4), dtype=np.float32)
        rgba[:, :, :3] = rgb[:, None, :]
        rgba[:, :, 3] = levels / 3
        result.append(((origin + p.reshape(-1, 3)*pitch).astype(np.float32),
                       _triangulate(levels), np.repeat(n.astype(np.float32), 4, axis=0),
                       rgba.reshape(-1, 4)))
    return result


def voxelize(vertices, faces, face_colors, *, origin, pitch, bake_ao):
    """Single-primitive convenience wrapper."""
    return voxelize_group([(vertices, faces, face_colors)], origin=origin, pitch=pitch, bake_ao=bake_ao)[0]
