"""Normalize unambiguous parent-space cuts in inferred slab and insert pairs."""
from collections import Counter
import numpy as np
from trimesh.transformations import euler_matrix


def align_inserts(doc):
    """Move a single through-cut only when it fits between two matching rims.

    The two solids must already share their instance frame. Artist meshes,
    repeated prototypes and independent movable objects are never adjusted.
    """
    room = doc["room"]
    counts = Counter(n["asset"] for n in room["instances"])
    fixed = {}
    for node in room["instances"]:
        key = node["asset"]
        if counts[key] != 1 or node["id"] in doc["items"] or "blender" in room["assets"][key]:
            continue
        frame = (*node.get("at", [0, 0, 0]), node.get("yaw", 0))
        fixed.setdefault(frame, []).extend((key, p) for p in room["assets"][key]["parts"]
                                          if len(p.get("cut", [])) == 1 and "repeat" not in p)
    changes = []
    for group in fixed.values():
        for key, part in group:
            cut = part["cut"][0]
            if (part["op"] != "box" or any(part.get("rot", [])) or "at" not in part
                    or cut["op"] != "extrude" or "repeat" in cut or "cut" in cut):
                continue
            matches = []
            for other, insert in group:
                hole = insert["cut"][0]
                if (other == key or insert["op"] != "extrude" or hole["op"] != "extrude"
                        or any(hole.get("rot", [])) or "repeat" in hole or "cut" in hole
                        or insert.get("rot") != cut.get("rot")):
                    continue
                delta = _offset(part, cut, insert, hole)
                if delta is not None:
                    matches.append((other, delta))
            if len(matches) == 1:
                other, delta = matches[0]
                cut["at"] = (np.array(cut.get("at", [0,0,0])) + delta).round(9).tolist()
                changes.append(dict(host=key, insert=other, offset=delta.round(9).tolist()))
    return changes


def _offset(host, cut, insert, hole):
    import manifold3d as md

    basis = euler_matrix(*np.radians(cut.get("rot", [0,0,0])))[:3,:3]
    normal = basis[:,2]
    axis = np.argmax(abs(normal))
    if abs(normal[axis]) < 1 - 1e-9:
        return
    plane = basis[:,:2]
    center = np.array(host["at"])
    offset = center @ plane
    half = np.array(host["size"]) / 2
    start = np.array(cut.get("at",[0,0,0]))
    origin = np.array(insert.get("at",[0,0,0]))
    # Keep the cut's depth interval intact, and require a real intersection.
    depth = start @ normal
    at = (origin-center) @ normal
    if not (depth < -half[axis] and depth+cut["depth"] > half[axis]
            and at < half[axis] and at+insert["depth"] > -half[axis]):
        return
    pts = np.asarray(cut["points"]) + (start-origin) @ plane
    if (len(pts) < 3 or not np.isfinite(pts).all() or
            len(pts) != len(insert["points"]) or len(pts) != len(hole["points"])):
        return
    if np.any(np.abs((pts @ plane.T + origin-center))[:,np.arange(3)!=axis]
              >= half[np.arange(3)!=axis]):
        return
    inner = np.asarray(hole["points"]) + np.asarray(hole.get("at",[0,0,0]))[:2]
    outer = np.asarray(insert["points"])
    if not np.isfinite(inner).all() or not np.isfinite(outer).all():
        return
    ring, large, small = [md.CrossSection([p]) for p in (pts, outer, inner)]
    if not 0 < small.area() < ring.area() < large.area() < 1.25*small.area():
        return
    if (ring-large).area() > 1e-8 or (small-ring).area() > 1e-8:
        return
    # The current position would expose a hole beyond the outer rim.
    if (md.CrossSection([pts+offset])-large).area() > .05*ring.area():
        return -plane @ offset
