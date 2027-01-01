"""Cached polygon topology and primitive mesh builders."""
from functools import lru_cache

import numpy as np
import trimesh as tm

from ..core.terrain import terrain


def _terrain(at, size, heights):
    mesh = terrain(at, size, heights)
    mesh.visual = tm.visual.TextureVisuals(uv=mesh.vertices[:, ::2])
    return mesh


@lru_cache(maxsize=128)
def _topology(n, layers):
    # Rings wind clockwise from the top. Profile may return down the inside
    # of a vessel, with both end caps inside their respective convex rings.
    faces = []
    for i in range(n):
        j = (i + 1) % n
        for k in range(layers - 1):
            a, b = k*n+i, k*n+j
            faces.extend(((a, a+n, b+n), (a, b+n, b)))
        a = n*(layers - 1)
        faces.extend(((a+n, i, j), (a+n+1, a+j, a+i)))
    return np.array(faces)


@lru_cache(maxsize=64)
def _ring(radius):
    if radius == 1:
        a = np.arange(24)*np.pi/12
        return np.column_stack((np.cos(a), np.sin(a)))
    a = np.linspace(0, np.pi/2, 4)
    q = 1-radius + radius*np.column_stack((np.cos(a), np.sin(a)))
    x, z = q.T
    return np.concatenate([q, np.c_[-z,x], -q, np.c_[z,-x]])


def _loft(center, dims, profile, radius, axis, shift):
    # Each (height, width, depth) section is relative to the local box.
    # shift is a lateral displacement from bottom to top, e.g. splayed legs.
    x, y, z = center
    w, h, d = dims
    r = _ring(radius)
    p = np.asarray(profile)
    t = p[:, 0, None] - .5
    a = p[:, 1, None] * r[:, 0] * .5
    b = p[:, 2, None] * r[:, 1] * .5
    v = np.empty((len(p),len(r),3))
    if axis == 'z':
        v[:,:,0], v[:,:,1], v[:,:,2] = x+w*a, y-h*b, z+d*t
    elif axis == 'x':
        v[:,:,0], v[:,:,1], v[:,:,2] = x+w*t, y-h*a, z+d*b
    else:
        v[:,:,0], v[:,:,1], v[:,:,2] = x+w*a+shift[0]*t, y+h*t, z+d*b+shift[1]*t
    verts = np.vstack((v.reshape(-1,3), v[0].mean(0), v[-1].mean(0)))
    return tm.Trimesh(verts, _topology(len(r),len(p)).copy(), process=False)


def _vec(v, positive=False):
    a = np.array(v, float)
    if a.shape != (3,) or not np.isfinite(a).all() or (positive and min(a) <= 0):
        raise ValueError(f"invalid vector {v}")
    return a


def _unit(v):
    length = np.linalg.norm(v)
    if length < 1e-10:
        raise ValueError("coincident or reversing segments")
    return v / length


def _tube(path, r, n, corners):
    """Sweep a polygon perpendicular to the tangent, transporting its frame."""
    q = np.array([_vec(p) for p in path])
    if len(q) < 2 or n < 3 or r <= 0 or corners < 0:
        raise ValueError("invalid sweep")
    spine = [q[0]]
    for a, b, c in zip(q, q[1:], q[2:]):
        if corners == 0:
            spine.append(b)
            continue
        u, v = a-b, c-b
        h = min(corners, .49*np.linalg.norm(u), .49*np.linalg.norm(v))
        spine.extend(b+h*(_unit(u)*(1-t)**2+_unit(v)*t*t) for t in np.linspace(0, 1, 6))
    spine.append(q[-1])
    dirs = [_unit(s) for s in np.diff(spine, axis=0)]
    x = np.eye(3)[np.argmin(abs(dirs[0]))]
    t = np.arange(n)[:, None]*(2*np.pi/n)
    rings, faces = [], []
    for k, p in enumerate(spine):
        z = _unit(dirs[max(0, k-1)] + dirs[min(k, len(dirs)-1)])
        y = _unit(np.cross(z, x))
        x = np.cross(y, z)
        rings.append(p+r*(np.cos(t)*x+np.sin(t)*y))
        if k:
            for j in range(n):
                a, b = (k-1)*n+j, (k-1)*n+(j+1)%n
                faces.extend(((a,b,b+n), (a,b+n,a+n)))
    last = n*(len(rings)-1)
    for j in range(1, n-1):
        faces.extend(((0,j+1,j), (last,last+j,last+j+1)))
    return tm.Trimesh(np.vstack(rings), faces, process=False)
