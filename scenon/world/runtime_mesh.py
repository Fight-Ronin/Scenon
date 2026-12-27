"""Render-only reductions for imported furniture. Authoring and collision remain independent."""
import numpy as np
import trimesh as tm

from scenon.style.lowpoly import _SIMPLIFIER_LOCK, within_deviation


def _reduce(mesh):
    # Simplify only connected, closed single-material components. Open edges
    # can border a different paint or part and must not be moved independently.
    if not 12 < len(mesh.faces) <= 4096 or not mesh.is_volume or mesh.body_count != 1:
        return mesh
    from fast_simplification import simplify

    lo, hi = mesh.bounds
    limit = min(.0035, .09 * mesh.extents.min())
    for ratio in (.4, .6, .8):
        with _SIMPLIFIER_LOCK:
            v, f = simplify(np.array(mesh.vertices) * 1000, np.array(mesh.faces),
                            target_count=int(len(mesh.faces) * ratio))
        if not len(f) or len(f) >= len(mesh.faces) or not np.isfinite(v).all():
            continue
        # Preserve all six support planes, including the feet and attachment heights.
        vmin, span = v.min(axis=0), np.ptp(v, axis=0)
        if np.any(span <= 0):
            continue
        unit = (v - vmin) / span
        v = np.where(unit == 1, hi, lo + unit * (hi - lo))
        reduced = tm.Trimesh(v, f, process=False)
        if (not reduced.is_volume or reduced.body_count != 1 or reduced.euler_number != mesh.euler_number
                or abs(reduced.volume - mesh.volume) > .06 * mesh.volume
                or np.any(tm.triangles.area(v[f].astype('f4').astype(float)) <= 0)):
            continue
        if within_deviation(mesh.vertices, mesh.faces, v, f, limit):
            return reduced
    return mesh


def _exterior(parts):
    # A triangle strictly behind every outward face plane of a closed solid
    # is entirely inside its convex kernel. Never infer visibility from cameras.
    low, high = np.array([m.bounds for _, m, _ in parts]).transpose(1, 0, 2)
    masks = [np.ones(len(m.faces), bool) for _, m, _ in parts]
    for i, (_, m, _) in enumerate(parts):
        if len(m.faces) > 4096 or not m.is_volume or m.body_count != 1:
            continue
        margin = max(1e-6, np.abs(m.bounds).max() * 1e-6)
        normals = m.face_normals
        planes = (normals * m.triangles[:, 0]).sum(1) - margin
        for j in np.flatnonzero(((low < high[i]) & (high > low[i])).all(axis=1)):
            if i == j:
                continue
            other = parts[j][1]
            v = other.vertices
            inside = ((v > low[i] + margin) & (v < high[i] - margin)).all(1)
            if not inside[other.faces].all(1).any() or inside.sum() * len(planes) > 1_000_000:
                continue
            inside[inside] = ((v[inside] @ normals.T) < planes).all(1)
            masks[j][inside[other.faces].all(1)] = False
    return [(name, m if mask.all() else m.submesh([mask], append=True, repair=False), color)
            for (name, m, color), mask in zip(parts, masks) if mask.any()]


def optimize(parts, voxel):
    """Keep only reductions that preserve the asset envelope exactly."""
    from .primitives import _bounds
    if voxel:
        from .voxel_opt import optimize as voxel_surface
        result = voxel_surface(parts)
    else:
        result = [(name, _reduce(mesh), color) for name, mesh, color in parts]
        if len(result) <= 512:
            result = _exterior(result)
    if (not result or sum(len(m.faces) for _, m, _ in result) >= sum(len(m.faces) for _, m, _ in parts)
            or not np.array_equal(_bounds(result), _bounds(parts))):
        return parts
    return result
