"""Check surface anchors against observed depth and editable GLB group IDs."""

import numpy as np

from scenon.core.scene import load_geometry
from .verify import render, validated_views


def _row(item, available):
    groups, action = item["groups"], item["action"]
    if action not in ("keep", "simplify", "merge", "replace", "defer"):
        raise ValueError("unknown anchor action")
    if not isinstance(groups, list) or not all(isinstance(g, str) and g.strip() for g in groups):
        raise ValueError("expected a list of group IDs")
    point, radius = item["point"], float(item["radius"])
    if point is not None:
        point = np.asarray(point, float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("expected a finite world point")
        point = point.tolist()
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("expected nonnegative radius")
    return dict(action=action, groups=groups, missing_groups=sorted(set(groups) - available),
                point=point, radius=radius, views={}, visible=0, matched=0)


def _sample(view, row, predicted, owner, names, tolerance):
    if row["point"] is None:
        return dict(state="insufficient")
    pose, k = view.cam_to_world, view.K
    q = (row["point"] - pose[:3, 3]) @ pose[:3, :3]
    z = float(q[2])
    if z < .01:
        return dict(state="outside")
    focal = k.diagonal()[:2]
    uv = q[:2] / z * focal + k[:2, 2]
    x, y = map(int, np.rint(uv))
    h, w = view.depth.shape
    if not (0 <= x < w and 0 <= y < h):
        return dict(state="outside")
    d = float(view.depth[y, x])
    info = dict(pixel=[x, y], anchor_m=z, observed_m=d or None)
    if d <= 0 or d > z + tolerance:
        return dict(state="insufficient", **info)
    if d < z - tolerance:
        return dict(state="occluded", **info)
    if row["action"] == "defer":
        return dict(state="deferred", **info)
    if not row["groups"] or row["missing_groups"]:
        return dict(state="missing_group", **info)

    # Search a disk in the anchor's camera-facing plane. Always include its
    # nearest pixel, even if the disk is smaller than the sampled pixel pitch.
    rx, ry = map(int, np.ceil(row["radius"] * focal / z))
    box = np.s_[max(0, y-ry):min(h, y+ry+1), max(0, x-rx):min(w, x+rx+1)]
    yy, xx = np.ogrid[box]
    dist = np.hypot((xx-uv[0])/focal[0], (yy-uv[1])/focal[1]) * z
    local = (dist <= row["radius"]) | ((xx == x) & (yy == y))
    obs, pred = view.depth[box], predicted[box]
    valid = local & (obs > 0) & (abs(obs-z) <= tolerance)
    valid &= (abs(pred-z) <= tolerance) & (abs(pred-obs) <= tolerance)
    hit = valid & np.isin(owner[box], [names.index(g) for g in row["groups"]])
    if not hit.any():
        i = owner[y, x]
        return dict(state="missed", center_group=names[i] if i >= 0 else None,
                    center_m=float(predicted[y, x]) if i >= 0 else None, **info)
    j, i = np.unravel_index(np.argmin(np.where(hit, dist, np.inf)), hit.shape)
    return dict(state="matched", group=names[owner[box][j, i]],
                sample=[int(xx[0, i]), int(yy[j, 0])], sample_m=float(obs[j, i]),
                rendered_m=float(pred[j, i]), **info)


def audit(path, views, items, *, tolerance=.10):
    """Count views with local evidence for each declared surface anchor.

    Radius controls lateral search in metres. Optical Z must agree within
    tolerance at the center for visibility and on a single ray for a match.
    All listed groups must exist. Any one may witness the anchor. A match
    verifies local geometry and ownership only, not the identity of a part
    within a merged group or the correctness of an unobserved surface.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected positive tolerance")
    mesh, owners, table, names = load_geometry(path)
    rows = {}
    for item in items:
        uid = item["uid"]
        if not isinstance(uid, str) or not uid.strip() or uid in rows:
            raise ValueError("expected unique nonempty anchor IDs")
        rows[uid] = _row(item, table.keys())
    for view in validated_views(views):
        predicted, face = render(view, mesh.vertices, mesh.faces)
        owner = np.where(face >= 0, owners[face], -1)
        for row in rows.values():
            sample = _sample(view, row, predicted, owner, names, tolerance)
            row["views"][view.name] = sample
            row["visible"] += sample["state"] in ("matched", "missed", "missing_group", "deferred")
            row["matched"] += sample["state"] == "matched"
    for row in rows.values():
        row["missed"] = row["visible"] - row["matched"]
        row["status"] = ("deferred" if row["action"] == "defer" else
                         "missing_group" if not row["groups"] or row["missing_groups"] else
                         "unobserved" if not row["visible"] else
                         "missed" if not row["matched"] else
                         "partial" if row["missed"] else "matched")
    return rows
