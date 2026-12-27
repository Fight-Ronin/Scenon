"""Pairwise mesh checks in world coordinates, shared by both scene formats."""
import numpy as np
import trimesh as tm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MIN_OVERLAP = 1e-5


def components(mesh):
    """Reconnect GLB chart seams without filling holes or repairing invalid solids."""
    surface = tm.Trimesh(mesh.vertices.copy(), mesh.faces.copy(), process=False)
    surface.merge_vertices(merge_tex=True, merge_norm=True)
    adjacency = surface.face_adjacency
    # Trimesh omits edges with more than two incident faces. Keep the original
    # indexed connectivity there, even when both shells share a whole cap.
    counts = np.bincount(surface.edges_unique_inverse)
    if np.any(counts > 2):
        links = [adjacency, mesh.face_adjacency]
        indexed = np.bincount(mesh.edges_unique_inverse)[mesh.edges_unique_inverse]
        seams = np.flatnonzero(counts[surface.edges_unique_inverse] == 4)
        ids = surface.edges_unique_inverse[seams]
        for group in seams[ids.argsort()].reshape(-1, 4):
            # Indexed pairs are already in mesh.face_adjacency. Their
            # neighbours can independently be split across UV charts.
            group = group[indexed[group] != 2]
            if not len(group):
                continue
            pairs = _seam_pairs(surface, group)
            if pairs:
                links.append(pairs)
        adjacency = np.vstack(links)
    return surface.split(only_watertight=False, repair=False, adjacency=adjacency)


def _seam_pairs(surface, group):
    """Recover unmatched convex rims at a shared edge."""
    edges = surface.edges[group]
    forward = edges[:, 0] < edges[:, 1]
    if forward.sum() * 2 != len(group):
        return
    left, right = (surface.edges_face[group[mask]] for mask in (forward, ~forward))
    start, end = edges[forward][0]
    axis = surface.vertices[end] - surface.vertices[start]
    a, b = surface.face_normals[left], surface.face_normals[right]
    # Around an oriented edge, pair each face with its convex neighbour.
    # Opposite cap normals coincide back-to-back and must never be joined.
    bend = np.cross(a[:, None], b[None, :]) @ axis
    valid = bend > 1e-10 * np.linalg.norm(axis)
    if not valid.any():  # Coincident triangulation diagonals within the caps.
        valid = a @ b.T > 1 - 1e-10
    if (valid.sum(0) == 1).all() and (valid.sum(1) == 1).all():
        return list(zip(left, right[valid.argmax(1)]))


def overlap(bounds, boxes):
    """Signed overlap per axis between one world box and a batch of boxes."""
    lo, hi = bounds
    return np.minimum(hi, boxes[:, 1]) - np.maximum(lo, boxes[:, 0])


def collisions(meshes, movable=None):
    """Exact intersections with positive box overlap involving at least one target."""
    keys = list(meshes)
    bounds = np.array([meshes[k].bounds for k in keys])
    hits = []
    for i, a in enumerate(keys):
        span = overlap(bounds[i], bounds[:i])
        for j in np.flatnonzero((span > MIN_OVERLAP).all(axis=1)):
            b = keys[j]
            if movable is None or a in movable or b in movable:
                if intersects(meshes[a], meshes[b]):
                    hits.append((a, b))
    return hits


def _enclosed(inner, outer):
    """With no crossing faces, test one point per connected surface by winding number."""
    tri = inner.triangles
    _, ids = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    edges = ids.reshape(-1, 3)
    graph = coo_matrix((np.ones(ids.size, bool), (ids.ravel(), np.roll(edges, 1, axis=1).ravel())))
    _, groups = connected_components(graph, directed=False)
    _, samples = np.unique(groups[edges[:, 0]], return_index=True)
    lo, hi = outer.bounds
    for point in tri[samples].mean(axis=1):
        if np.any(point <= lo) or np.any(point >= hi):
            continue
        v = outer.triangles - point
        v /= np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-15)
        x, y, z = v.transpose(1, 0, 2)
        numer = (x * np.cross(y, z)).sum(1)
        denom = 1 + (x*y + y*z + z*x).sum(1)
        if abs(np.arctan2(numer, denom).sum()) > np.pi:
            return True
    return False


def intersects(a, b):
    """Triangle pair SAT with in-plane edge normals for coplanar candidates."""
    small, big = sorted((a,b),key=lambda m:len(m.faces))
    lo, hi = big.bounds
    t = small.triangles
    t = t[((t.max(1)>=lo)&(t.min(1)<=hi)).all(1)]
    u = big.triangles
    hi,lo = u.max(1),u.min(1)
    candidates = []
    for i,(p,q) in enumerate(zip(t.min(1),t.max(1))):
        ids = np.flatnonzero(((hi>=p)&(lo<=q)).all(1))
        for k in ids:
            candidates.append((i,k))
            if len(candidates) == 8192:
                if _surface_hit(t, u, candidates):
                    return True
                candidates.clear()
    if candidates and _surface_hit(t, u, candidates):
        return True
    return _enclosed(a, b) or _enclosed(b, a)


def _surface_hit(t, u, candidates):
    i,j = np.array(candidates).T
    p,q = t[i],u[j]
    e,d = np.roll(p,1,1)-p,np.roll(q,1,1)-q
    n,m = np.cross(e[:,0],e[:,1]),np.cross(d[:,0],d[:,1])
    axes = [n,m]
    axes.extend(np.cross(x,y) for x in e.transpose(1,0,2) for y in d.transpose(1,0,2))
    axes.extend(np.cross(n,x) for x in e.transpose(1,0,2))
    axes.extend(np.cross(m,x) for x in d.transpose(1,0,2))
    hit = np.ones(len(p),bool)
    for axis in axes:
        s,t = (np.einsum('ijk,ik->ij',v,axis) for v in (p,q))
        tol = np.linalg.norm(axis,axis=1)*1e-8
        hit &= (s.min(1)<=t.max(1)+tol)&(t.min(1)<=s.max(1)+tol)
    return bool(hit.any())
