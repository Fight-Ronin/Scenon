"""Texture projection, chart validation and tangent frames for Creation meshes."""
import numpy as np
import trimesh as tm


def _planar(mesh, basis, wood, origin):
    """Project each face in the part frame, using physical distances after scaling."""
    vertices = (mesh.vertices - origin) @ basis
    faces = mesh.faces
    axis = np.abs(mesh.face_normals @ basis).argmax(1)
    axes = np.array([[2, 1], [0, 2], [0, 1]])[axis]
    if wood:
        spans = np.ptp(vertices, axis=0)[axes]
        swap = spans[:, 1] > spans[:, 0]
        axes[swap] = axes[swap, ::-1]
    uv = np.take_along_axis(vertices[faces], axes[:, None, :], axis=2)
    uv[:, :, 1] *= np.where(axes[:, 1:] == 1, -1, 1)
    return uv


def _arc_uv(mesh, uv, curve, basis, grain):
    """Unroll the side strip by distance around and along the swept rings."""
    kind, n = curve
    v, f = mesh.vertices, mesh.faces
    if kind == "sphere":
        local = (v-mesh.bounds.mean(0)) @ basis
        radii = np.abs(local).max(0)
        unit = local / radii
        angles = np.arctan2(unit[:, 2], unit[:, 0])[f]
        poles = np.abs(unit[f, 1]) > .999999
        hi = np.where(poles, -np.inf, angles).max(axis=1)
        lo = np.where(poles, np.inf, angles).min(axis=1)
        angles = np.where(((hi-lo > np.pi)[:, None]) & (angles < 0), angles+2*np.pi, angles)
        angles[poles] = np.broadcast_to((np.where(poles, 0, angles).sum(1)/2)[:, None], f.shape)[poles]
        # Integrate elliptical arcs on a fixed grid, including the longitude seam.
        def arc(angle, a, b):
            grid = np.linspace(-np.pi, 3*np.pi, 1025)
            length = np.hypot(np.diff(a*np.cos(grid)), np.diff(b*np.sin(grid)))
            return np.interp(angle, grid, np.r_[0, length.cumsum()])
        uv[:, :, 0] = arc(angles, radii[0], radii[2])
        uv[:, :, 1] = -arc(np.arcsin(unit[f, 1].clip(-1, 1)), radii[[0, 2]].mean(), radii[1])
        return
    if kind == "cylinder":
        # Trimesh cylinders have cap centres interleaved with the two rims.
        idx = np.stack((f[::4, 0], f[3::4, 0]))
    else:
        idx = np.arange(len(v)//n*n).reshape(-1, n)
    rings = v[idx]
    lookup = np.full(len(v), -1, int)
    lookup[idx] = np.arange(idx.size).reshape(idx.shape)
    layer, col = divmod(lookup[f], n)
    side = (layer.min(1) >= 0) & (np.ptp(layer, axis=1) == 1)
    layer, col = layer[side], col[side]
    col[(np.ptp(col, axis=1)[:, None] == n-1) & (col == 0)] = n
    widths = np.linalg.norm(np.roll(rings, -1, axis=1)-rings, axis=2)
    u = np.pad(widths.mean(0).cumsum(), (1, 0))
    lengths = np.linalg.norm(np.diff(rings, axis=0), axis=2)
    t = np.r_[0, lengths.mean(1).cumsum()]
    if grain and t[-1] > np.ptp(rings, axis=1).max():
        uv[side] = np.stack((t[layer], u[col]), axis=2)
    else:
        uv[side] = np.stack((u[col], -t[layer]), axis=2)


def _tangents(points, normal, uv, *, allow_fallback=False, max_degenerate_ratio=0.01):
    """Accept flat corners or matching triangle batches for positions and UVs, with flat normals."""
    pts = np.asarray(points, float)
    nrm = np.asarray(normal, float)
    uvs = np.asarray(uv, float)
    # Primitive builders also pass triangle batches with flat per-corner normals.
    if pts.ndim == 3 and pts.shape[1:] == (3, 3) and uvs.shape == (len(pts), 3, 2):
        pts, uvs = pts.reshape(-1, 3), uvs.reshape(-1, 2)
    if (pts.ndim != 2 or pts.shape[1] != 3 or nrm.shape != pts.shape
            or uvs.ndim != 2 or uvs.shape != (len(pts), 2)
            or not len(pts) or len(pts) % 3
            or not (np.isfinite(pts).all() and np.isfinite(nrm).all() and np.isfinite(uvs).all())):
        raise ValueError("Invalid triangle attributes for tangent frame")
    tri = pts.reshape(-1, 3, 3)
    ab, ac = tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
    if np.any(np.linalg.norm(np.cross(ab, ac), axis=1) <= 1e-12) or np.any(np.linalg.norm(nrm, axis=1) <= 1e-6):
        raise ValueError("Collapsed geometry or zero normal in tangent frame")
    chart = uvs.reshape(-1, 3, 2)
    (u, v), (s, t) = (chart[:, i].T-chart[:, 0].T for i in (1, 2))
    det = u*t-v*s
    uv_deg = np.abs(det) <= 1e-12
    if np.any(uv_deg):
        if not allow_fallback or not np.any(~uv_deg) or float(np.mean(uv_deg)) > max_degenerate_ratio:
            raise ValueError("Degenerate normal UV triangle")
    safe_det = np.where(~uv_deg, det, 1.0)
    tangent = ((ab*t[:, None]-ac*v[:, None])/safe_det[:, None]).repeat(3, axis=0)
    bitangent = ((ac*u[:, None]-ab*s[:, None])/safe_det[:, None]).repeat(3, axis=0)
    tangent -= nrm*(tangent*nrm).sum(1, keepdims=True)
    t_len = np.linalg.norm(tangent, axis=1, keepdims=True)
    uv_deg_v = uv_deg.repeat(3)
    frame_bad = (t_len[:, 0] <= 1e-12) & ~uv_deg_v
    tangent = np.divide(tangent, t_len, out=np.zeros_like(tangent), where=t_len > 1e-12)
    w = np.sign((np.cross(nrm, tangent)*bitangent).sum(1))
    frame_bad |= (np.abs(w) != 1) & ~uv_deg_v
    if np.any(frame_bad):
        raise ValueError("Collapsed tangent frame")
    if np.any(uv_deg_v):
        bn = tm.unitize(nrm[uv_deg_v])
        ref = np.where(np.abs(bn[:, :1]) < .9, [1., 0., 0.], [0., 1., 0.])
        tangent[uv_deg_v] = tm.unitize(np.cross(ref, bn))
        w[uv_deg_v] = 1.0
    return np.column_stack((tangent, w))


def _check_uv_chart_budget(uv, max_degenerate_ratio=0.01):
    uvs = np.asarray(uv, float)
    if uvs.ndim != 2 or uvs.shape[1] != 2 or not len(uvs) or len(uvs) % 3 or not np.isfinite(uvs).all():
        raise ValueError("Invalid UV chart")
    chart = uvs.reshape(-1, 3, 2)
    (u, v), (s, t) = (chart[:, i].T-chart[:, 0].T for i in (1, 2))
    deg = np.abs(u*t-v*s) <= 1e-12
    if not np.any(~deg) or float(np.mean(deg)) > max_degenerate_ratio:
        raise ValueError("Degenerate UV chart exceeds seam budget")
