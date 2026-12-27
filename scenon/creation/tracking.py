"""Track independent static point labels across calibrated RGB-D fit views."""
import numpy as np


def _depth(view, x, y):
    z = view.depth[y, x]
    valid = np.isfinite(z) & (z > 0)
    if view.mask is not None:
        valid = valid & np.asarray(view.mask[y, x], bool)
    return np.where(valid, z, 0.)


def _patch(rgb, x, y):
    """Center RGB and eight local contrast samples, with replicated borders."""
    h, w = rgb.shape[:2]
    dx, dy = np.mgrid[-1:2, -1:2].reshape(2, 9)
    patch = rgb[np.clip(y[:, None]+dy, 0, h-1),
                np.clip(x[:, None]+dx, 0, w-1)].astype(float)
    center = patch[:, 4]
    return center, patch-center[:, None]


def _match(view, rgb, point, reference, radius):
    pose, k = view.cam_to_world, view.K
    p = (point-pose[:3, 3]) @ pose[:3, :3]
    h, w = view.depth.shape
    outside = dict(state="outside", uv=None)
    if p[2] <= 0:
        return outside
    uv = (k @ p)[:2] / p[2]
    if not (0 <= uv[0] < w and 0 <= uv[1] < h):
        return outside
    u, v = np.minimum(np.rint(uv).astype(int), [w-1, h-1])
    z = float(_depth(view, u, v))
    row = dict(state="unknown", uv=uv.tolist())
    if not z:
        return row
    # A neighboring lookalike cannot override a blocked or empty line of sight.
    row["delta_m"] = float(z-p[2])
    if abs(row["delta_m"]) > radius:
        return dict(row, state="occluded" if z < p[2] else "conflict")

    f = k.diagonal()[:2]
    r = int(np.clip(np.ceil(radius*f.max()/p[2]), 1, 8))
    y, x = np.mgrid[max(0, v-r):min(h, v+r+1), max(0, u-r):min(w, u+r+1)]
    z = _depth(view, x, y)
    # Bound lateral and axial error together in camera space.
    xy = (np.stack([x, y], -1)-k[:2, 2]) / f * z[..., None]
    distance = np.sqrt(((xy-p[:2])**2).sum(axis=-1)+(z-p[2])**2)
    valid = (z > 0) & (distance <= radius)
    if not valid.any():
        return row
    x, y, distance = x[valid], y[valid], distance[valid]
    color, contrast = _patch(rgb, x, y)
    appearance = (np.abs(color-reference[0]).max(axis=1)
                  + .5*np.abs(contrast-reference[1]).mean(axis=(1, 2)))
    cost = appearance/60 + distance/radius
    cost[appearance > 60] = np.inf
    i = int(cost.argmin())
    if not np.isfinite(cost[i]):
        return dict(row, state="conflict")
    return dict(row, state="support", uv=[int(x[i]), int(y[i])],
                error_m=float(distance[i]), cost=float(cost[i]))


def _select(cameras, rows, point, source):
    rays = {}
    for name, row in rows.items():
        if row["state"] == "support":
            ray = point-cameras[name].cam_to_world[:3, 3]
            rays[name] = ray/np.linalg.norm(ray)
    best = [source]
    while len(best) < 4:
        angles = {n: np.arccos(min(1., max(abs(r @ rays[b]) for b in best)))
                  for n, r in rays.items() if n not in best}
        eligible = [n for n, a in angles.items() if a >= np.deg2rad(2)]
        if not eligible:
            break
        best.append(max(eligible, key=lambda n: angles[n]/(1+rows[n]["cost"])))
    return best


def track(views, images, seeds):
    """Return JSON-safe evidence keyed by seed uid. Pixels are (u,v), Z in metres.

    Each fit view searches independently from the seed, without temporal drift.
    Confirmation requires support at >=2 degrees of parallax. It describes local
    consistency only. Conflicts elsewhere remain visible in the per-view rows.
    """
    cameras = {}
    for v in views:
        rgb = images[v.name]
        if v.name in cameras or rgb.shape != (*v.depth.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("expected unique views and matching RGB uint8 images")
        if not np.isfinite(v.K).all() or not np.isfinite(v.cam_to_world).all():
            raise ValueError("expected finite calibration")
        if v.mask is not None and v.mask.shape != v.depth.shape:
            raise ValueError("mask must match depth")
        cameras[v.name] = v
    results = {}
    for seed in seeds:
        uid, name = seed["uid"], seed["view"]
        radius = float(seed.get("radius", .06))
        if uid in results or not np.isfinite(radius) or radius <= 0:
            raise ValueError("expected unique seeds and positive metric radius")
        view = cameras[name]
        pose, k = view.cam_to_world, view.K
        uv = np.asarray(seed["uv"], float)
        size = view.depth.shape[::-1]
        if uv.shape != (2,) or not ((uv >= 0) & (uv < size)).all():
            raise ValueError("seed outside image")
        x, y = np.minimum(np.rint(uv).astype(int), np.subtract(size, 1))
        z = float(_depth(view, x, y))
        rows = {n: dict(state="unknown", uv=None) for n in cameras}
        rows[name]["uv"] = uv.tolist()
        results[uid] = dict(point=None, views=rows, best=[name], confirmed=False)
        if not z:
            continue
        point = pose[:3, :3] @ (np.linalg.solve(k, [*uv, 1])*z) + pose[:3, 3]
        if not np.isfinite(point).all():
            raise ValueError("nonfinite seed point")
        reference = _patch(images[name], np.array([x]), np.array([y]))
        rows[name].update(state="support", cost=0., error_m=0., delta_m=0.)
        for n, v in cameras.items():
            if n != name:
                rows[n] = _match(v, images[n], point, reference, radius)
        best = _select(cameras, rows, point, name)
        results[uid].update(point=point.tolist(), best=best, confirmed=len(best) > 1)
    return results
