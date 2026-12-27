"""Verify bounded local edits. All coordinates and tolerances are in metres."""
import re

import numpy as np

from ..world import _bounds


_EPS = 2e-5  # Same precision as Blender round-trip matching.


def _vector(value, low, high):
    if not (isinstance(value, list) and len(value) == 3 and
            all(type(x) in (int, float) and low <= x <= high for x in value)):
        raise ValueError(f"Expected three finite coordinates in [{low}, {high}]")
    return value


def _decode(parts, ops):
    scale = np.ones((len(parts), 3))
    anchor = np.full_like(scale, .5)
    colors = {}
    if not isinstance(ops, list) or not ops:
        raise ValueError("No edits supplied")
    for op in ops:
        if (not isinstance(op, dict) or set(op) - {"ids", "scale", "anchor", "color"}
                or not isinstance(op.get("ids"), list) or not op["ids"]
                or not ("scale" in op or "color" in op) or ("anchor" in op and "scale" not in op)):
            raise ValueError("Invalid edit operation")
        if "color" in op and not (isinstance(op["color"], str) and re.fullmatch("#[0-9a-fA-F]{6}", op["color"])):
            raise ValueError("Invalid paint")
        for i in op["ids"]:
            if type(i) is not int or not 0 <= i < len(parts) or i in colors:
                raise ValueError("Invalid or repeated part ID")
            scale[i] = _vector(op.get("scale", [1]*3), .25, 4)
            anchor[i] = _vector(op.get("anchor", [.5]*3), 0, 1)
            colors[i] = op.get("color", parts[i][2])
    return scale, anchor, colors


def apply(parts, ops):
    """Execute verified operations on copies, in original part order."""
    scale, anchor, colors = _decode(parts, ops)
    result = []
    for i, (label, mesh, color) in enumerate(parts):
        copy = mesh.copy()
        if np.any(scale[i] != 1):
            pivot = mesh.bounds[0] + anchor[i] * mesh.extents
            # Writing the delta avoids round-off on pinned vertices.
            copy.vertices = mesh.vertices + (mesh.vertices - pivot) * (scale[i] - 1)
        result.append((label, copy, colors.get(i, color)))
    return result


def _depths(boxes, i):
    # Per-axis signed separation, positive for overlap. The smallest axis
    # gives the distance needed to separate the boxes by translation.
    lo, hi = boxes[:, 0], boxes[:, 1]
    return np.minimum(hi - lo[i], hi[i] - lo)


def _repair(boxes, scale, anchor):
    """Pin exterior/support faces, then back off only axes involved in violations."""
    repairs = []
    lo, hi = boxes[:, 0], boxes[:, 1]
    lower, upper = lo.min(0), hi.max(0)
    active = np.flatnonzero((scale != 1).any(axis=1))
    for i in active:
        old = _depths(boxes, i)
        contacts = old.min(1) >= -_EPS
        contacts[i] = False
        bottom = ((lo[i] - lower <= _EPS) |
                  (np.abs(hi[contacts] - lo[i]) <= _EPS).any(axis=0))
        top = ((upper - hi[i] <= _EPS) |
               (np.abs(lo[contacts] - hi[i]) <= _EPS).any(axis=0))
        changed = (scale[i] != 1) & ((bottom & (anchor[i] != 0)) |
                                    (top & (anchor[i] != 1)))
        if changed.any():
            repairs.append(f"Part {i}: pinned exterior or joint faces")
            anchor[i, bottom] = 0
            anchor[i, top] = 1
            scale[i, bottom & top] = 1

    pins = lo + anchor * (hi - lo)
    # A positive contact gap, or a large new intrusion, disqualifies
    # that axis. Existing intersections are common in stylized assets.
    for attempt in range(7):
        new = boxes + (boxes - pins[:, None]) * (scale[:, None] - 1)
        reject = (new[:, 0] < lower) | (new[:, 1] > upper)
        for i in active:
            before, after = _depths(boxes, i), _depths(new, i)
            a, b = before.min(axis=1), after.min(axis=1)
            lost = (a >= -_EPS) & (b < -_EPS)
            # Newly intersecting pairs have effectively zero depth budget.
            budget = np.clip(a * .15, _EPS, .004)
            buried = b > np.maximum(0, a) + budget
            for j in np.flatnonzero(lost | buried):
                if i == j:
                    continue
                axis = after[j].argmin() if lost[j] else before[j].argmin()
                reject[i, axis] = reject[j, axis] = True
        if not reject.any():
            return repairs
        if attempt == 6:
            raise ValueError("Could not preserve the original bounds and contacts")
        for i in np.flatnonzero((reject & (scale != 1)).any(axis=1)):
            message = f"Part {i}: reduced scale to protect fit or contacts"
            if message not in repairs:
                repairs.append(message)
        scale[reject] = 1 + (scale[reject] - 1) * (.5 if attempt < 5 else 0)
    raise AssertionError("Unreachable")


def verify(parts, ops):
    """Return disjoint operations and a repair log, or abstain on unsafe/no-op edits.

    Pairwise checks use axis-aligned part bounds as a conservative contact
    proxy. They do not establish exact triangle clearance or mechanical support.
    """
    scale, anchor, colors = _decode(parts, ops)
    for i in colors:
        mesh = parts[i][1]
        if (not len(mesh.faces) or not len(mesh.vertices) or not np.isfinite(mesh.vertices).all()
                or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices)
                or np.any(mesh.area_faces <= 0)):
            raise ValueError(f"Part {i}: degenerate input")
    boxes = np.asarray([mesh.bounds for _, mesh, _ in parts])
    if boxes.shape != (len(parts), 2, 3) or not np.isfinite(boxes).all():
        raise ValueError("Invalid source bounds")
    wanted_shape = np.any(scale != 1)
    repairs = _repair(boxes, scale, anchor)
    groups, mesh_ids, paint_ids = {}, [], []
    for i, color in colors.items():
        paint = color if color.lower() != parts[i][2].lower() else None
        resize = np.any(np.abs((boxes[i] - boxes[i, 0]) * (scale[i] - 1)) > _EPS)
        if not (paint or resize):
            continue
        key = (paint, tuple(scale[i]) if resize else (), tuple(anchor[i]) if resize else ())
        change = groups.setdefault(key, {"ids": []})
        change["ids"].append(i)
        if paint:
            paint_ids.append(i)
            change["color"] = paint
        if resize:
            mesh_ids.append(i)
            change.update(scale=scale[i].tolist(), anchor=anchor[i].tolist())
    if not groups:
        raise ValueError("No effective edits fit the original bounds and contacts")
    if wanted_shape and not mesh_ids:
        repairs.append("Geometry held at source. Paint only.")
    ops = list(groups.values())
    result = apply(parts, ops)
    if not np.allclose(_bounds(result), _bounds(parts), rtol=0, atol=1e-10):
        raise ValueError("Asset envelope changed")
    # Verify the emitted ops independently: unchanged or sub-tolerance
    # transforms may have been dropped during grouping.
    actual = np.asarray([mesh.bounds for _, mesh, _ in result])
    for i in mesh_ids:
        before = _depths(boxes, i).min(axis=1)
        after = _depths(actual, i).min(axis=1)
        before[i] = after[i] = 0
        if (np.any((before >= -_EPS) & (after < -_EPS))
                or np.any(after > np.maximum(0, before) + np.clip(before * .15, _EPS, .004))):
            raise ValueError(f"Part {i}: contact violation after repair")
        mesh = result[i][1]
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all() or np.any(mesh.area_faces <= 0):
            raise ValueError(f"Part {i}: degenerate geometry")
    return dict(ops=ops, repairs=repairs, mesh_ids=mesh_ids, paint_ids=paint_ids)
