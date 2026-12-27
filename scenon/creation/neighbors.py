"""Discover local contacts from the visible meshes of static translation edits."""
from itertools import combinations
import numpy as np

from scenon.core.layout import _surface


def _uncertain_on_error(func):
    def wrap(*args):
        import manifold3d as md
        try:
            return func(*args)
        except md.ManifoldError:
            return None
    return wrap



@_uncertain_on_error
def _solid(mesh):
    # GLB seams and disconnected decorative parts are common in authored assets.
    import manifold3d as md

    mesh = mesh.copy()
    mesh.merge_vertices(merge_norm=True, merge_tex=True)
    shape = md.Manifold(md.Mesh64(vert_properties=np.array(mesh.vertices),
                                  tri_verts=np.array(mesh.faces, dtype=np.uint64)))
    if shape.status() != md.Error.NoError or shape.is_empty():
        return None
    parts = shape.decompose()
    if any(p.volume() <= 0 for p in parts):
        return None
    union = md.Manifold.batch_boolean(parts, md.OpType.Add)
    return union if union.status() == md.Error.NoError and union.volume() > 0 else None


@_uncertain_on_error
def _measure(a, b, meshes, solids):
    import manifold3d as md

    x, y = solids[a], solids[b]
    if x is None or y is None:
        return None
    overlap = x ^ y
    if overlap.status() != md.Error.NoError:
        return None
    volume = max(0., overlap.volume())
    gap = 0. if volume > 0 else x.min_gap(y, .02)
    support = None
    if gap <= .009:
        bottom, top = sorted([a, b], key=lambda k: meshes[k].bounds[0, 1])
        z, p01, stable, count = _surface(meshes[bottom], meshes[top], [0, 1, 0])
        if stable and count >= 3 and z <= .009 and p01 >= -.008:
            support = bottom
    return dict(gap_capped_m=gap, overlap_m3=volume, area_m2=overlap.surface_area(),
                support=support)


def inspect(before, after):
    """Check relative translations, including undeclared pairs and carried objects.

    Same visible geometry and rigid orientations are required. Gaps are capped
    at 2 cm. A pre-existing overlap is not by itself a reason to reject.
    """
    if before.instances.keys() != after.instances.keys():
        raise ValueError("expected the same objects")
    ids = sorted(before.instances)
    delta = {}
    meshes = {}
    for k in ids:
        old, new = before.instances[k], after.instances[k]
        diff = new.mesh_transform - old.mesh_transform
        if not np.isfinite(diff).all() or np.max(abs(diff[:, :3])) > 1e-7:
            raise ValueError("expected translations only")
        delta[k] = diff[:3, 3]
        meshes[k] = old.world_mesh()
    bounds = {k: m.bounds for k, m in meshes.items()}
    pairs = []
    for a, b in combinations(ids, 2):
        relative = delta[b] - delta[a]
        if np.max(abs(relative)) < 1e-8:
            continue
        lo, hi = bounds[a]
        if any(np.all(lo - .009 <= other[1]) and np.all(other[0] <= hi + .009)
               for other in (bounds[b], bounds[b] + relative)):
            pairs.append((a, b))
    near = sorted({k for pair in pairs for k in pair})
    solids = {k: _solid(meshes[k]) for k in near}
    moved = {k: meshes[k].copy().apply_translation(delta[k]) for k in near}
    translated = {k: solids[k].translate(delta[k]) if solids[k] is not None else None for k in near}
    rows = []
    for a, b in pairs:
        old = _measure(a, b, meshes, solids)
        new = _measure(a, b, moved, translated)
        reasons = []
        if old is None or new is None:
            reasons.append("unverified solid")
        else:
            # A thin intersecting slab has two large faces. Allow about 4 mm
            # of incremental embedment, capped at 1% of the smaller solid.
            allowance = min(.002 * new["area_m2"], .01 * min(solids[k].volume() for k in (a, b)))
            if new["overlap_m3"] - old["overlap_m3"] > max(allowance, 1e-12):
                reasons.append("increased overlap")
            if old["support"] and new["support"] != old["support"]:
                reasons.append("lost support")
            if old["gap_capped_m"] <= .002 and new["gap_capped_m"] > .009:
                reasons.append("lost contact")
        rows.append(dict(pair=[a, b], before=old, after=new, reasons=reasons))
    return dict(passed=not any(r["reasons"] for r in rows), rows=rows)
