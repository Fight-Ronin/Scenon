"""Solid evidence shared by procedural authoring and Genshin refinement."""
from itertools import combinations
import re

import numpy as np

from ..core.collision import components as _components, intersects
from ..core.layout import check
from ..core.styles import WORLD_STYLE_MAP
from ..core.sweep import interior_plane, wall_panels
from ..creation.neighbors import _solid
from .bind import _is_arch_uid, _is_floor_uid, sanitize_uid
from .canopy import _projected_floor_tops, _projected_overlap_area
from .elevation import _is_walkable_surface_uid
from .clearance import _floor_geometry, _ray_triangle_hits, _rigid_attachment, _union_polygon_area

SEAM_M = 5e-4


def room_heights(scene, observation, *, require_ceiling_slab=False):
    """Use the walk surface and the main ceiling underside, ignoring narrow soffits."""
    slabs, top, _ = _floor_geometry(scene)
    floor = top if slabs else (0. if observation.get("floor_bounds") is not None else None)
    if require_ceiling_slab:
        if slabs:
            footprint = _projected_floor_tops(slabs, top)
        elif floor is not None:
            x0, x1, z0, z1 = observation["floor_bounds"]
            footprint = np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]])[[[0, 1, 2], [0, 2, 3]]]
        else:
            return [None, None]
    ceilings = []
    for uid, inst in scene.instances.items():
        if _is_arch_uid(uid) and uid.lower().startswith("ceiling"):
            mesh = inst.world_mesh()
            down = mesh.face_normals[:, 1] < -.9999
            if down.any():
                levels, ids = np.unique(mesh.triangles_center[down, 1].round(5), return_inverse=True)
                areas = np.bincount(ids, weights=mesh.area_faces[down])
                main = areas.argmax()
                if require_ceiling_slab:
                    underside = mesh.triangles[down, :, ::2][ids == main]
                    if areas[main] < 1. or _projected_overlap_area(underside, footprint) <= 0:
                        continue
                ceilings.append(float(levels[main]))
    if require_ceiling_slab and not ceilings:
        return [floor, None]
    height = observation.get("ceiling_y")
    if (observation.get("has_ceiling") is not False and type(height) in (float, int)
            and np.isfinite(height) and height > (floor or 0)):
        ceilings.append(height)
    return [floor, min(ceilings, default=None)]


def compiled_floor_bounds(scene):
    """Use the walk slabs when no observed XZ envelope is available for a restoration."""
    floors, _, _ = _floor_geometry(scene)
    if floors:
        points = np.vstack([mesh.bounds[:, ::2] for mesh in floors])
        return np.column_stack((points.min(0), points.max(0))).ravel()


def crosses_wall(old, new, panel, axis, floor_bounds, anchor=None):
    """Clip the moving box against the finite panel in wall-local coordinates."""
    tangent = [-axis[2], 0., axis[0]]
    axes = np.column_stack((axis, tangent, [0., 1., 0.]))
    wall = panel.vertices @ axes
    lo, hi = wall.min(0), wall.max(0)

    def gaps(mesh):
        points = mesh.vertices @ axes
        # Rows are the two opposing faces. Columns are normal, tangent and vertical.
        return np.array([points.min(0) - hi, lo - points.max(0)])

    end = gaps(new)
    if old is None:
        # A restoration has no trajectory. Test its final footprint against the
        # inward face, using the observed side for two-sided partitions.
        if end[:, 1:].max() >= -1e-6:
            return False
        if anchor is None and floor_bounds is not None:
            anchor = np.reshape(floor_bounds, (2, 2)).mean(1) @ axis[::2]
        elif anchor is not None:
            anchor = np.asarray(anchor) @ axis
        if anchor is None or lo[0] <= anchor <= hi[0]:
            return end[:, 0].max() < -1e-6
        return end[0 if anchor > hi[0] else 1, 0] < -1e-6

    start = gaps(old)
    if start.max() < -1e-6:
        # Allow repairs to withdraw from an existing penetration on the same side.
        normal, _ = interior_plane(panel, axis, old.bounds.mean(0), floor_bounds)
        side = 0 if normal @ axis > 0 else 1
        if end[side, 0] >= start[side, 0] - 1e-6:
            return False
    # Each projected min/max moves linearly, even when an upsert changes size.
    # Intersect the six half-space time intervals with the duration of the move.
    enter, leave = 0., 1.
    for a, b in zip(start.flat, end.flat):
        if min(a, b) >= -1e-6:
            return False
        if a > 0:
            enter = max(enter, a / (a - b))
        elif b > 0:
            leave = min(leave, a / (a - b))
    return enter <= leave


def enclosure(uid):
    """Scope the authoring check and label evidence. Never a collision exemption."""
    return _is_arch_uid(uid) or bool(re.search("window|curtain|fireplace", uid, re.I))


def _contains_eye(mesh, eye):
    lo, hi = mesh.bounds
    if not ((lo < eye).all() and (eye < hi).all()):
        return False
    try:
        return mesh.contains([eye])[0]
    except ModuleNotFoundError as exc:
        if exc.name != "rtree":
            raise
    # Without trimesh's optional spatial index, count distinct crossings of
    # an oblique line. Interior points have odd parity in both directions.
    hits = _ray_triangle_hits(eye, eye + [1., .371, .529], mesh.triangles)
    hits = np.unique(hits.round(10))
    return (not np.any(hits == 0) and np.count_nonzero(hits > 0) % 2 == 1
            and np.count_nonzero(hits < 0) % 2 == 1)


def camera_eye_errors(scene, observation):
    """Report calibrated key views inside solid obstacles in world coordinates."""
    eyes = []
    for idx, view in enumerate(observation.get("key_views") or []):
        if not isinstance(view, dict):
            continue
        try:
            eye = np.asarray(view.get("eye"))
        except (TypeError, ValueError, OverflowError):
            continue
        if eye.shape == (3,) and eye.dtype.kind in "iuf" and np.isfinite(eye).all():
            eyes.append((idx, eye))
    if not eyes:
        return
    for uid, inst in scene.instances.items():
        if (not inst.collision or _is_floor_uid(uid)
                or re.fullmatch(r"ceiling(?:_?slab)?\d*(?:_\d+)*", uid, re.I)):
            continue
        mesh = inst.world_mesh()
        if mesh.is_empty or not len(mesh.faces):
            continue
        lo, hi = mesh.bounds
        nearby = [(idx, eye) for idx, eye in eyes if (lo < eye).all() and (eye < hi).all()]
        if not nearby:
            continue
        # A shared face counts as a crossing for each solid. Weld chart seams
        # only when the original indexed mesh is open.
        parts = mesh.split(only_watertight=False, repair=False) if mesh.is_watertight else _components(mesh)
        solids = [part for part in parts if part.is_watertight]
        for idx, eye in nearby:
            if any(_contains_eye(solid, eye) for solid in solids):
                yield (f"{uid} encloses calibrated camera eye {idx}; "
                       "pull wall or obstacle back to keep camera sightlines clear.")


def _overlap(a, b):
    return np.minimum(a.bounds[1], b.bounds[1]) - np.maximum(a.bounds[0], b.bounds[0])


def _measure(a, b, span):
    if not a.is_volume or not b.is_volume:
        return None, "Open, inconsistently wound or non-positive component"
    if span.min() == 0:
        return 0., "Intersecting surfaces separated by a common bounding plane"
    if all(np.isclose(m.volume, np.prod(m.extents), rtol=1e-10, atol=0) and m.is_convex for m in (a, b)):
        return float(np.prod(span)), "Closed axis-aligned boxes"
    try:
        import manifold3d as md
    except ImportError:
        return None, "Solid intersection backend unavailable"
    try:
        x, y = _solid(a), _solid(b)
        if x is not None and y is not None:
            solid = x ^ y
            volume = solid.volume()
            if solid.status() == md.Error.NoError and np.isfinite(volume) and volume >= 0:
                return volume, "Manifold64 solid intersection"
    except md.ManifoldError:
        pass
    return None, "Invalid solid intersection"


def _classify(a, b, volume, reason):
    if volume is None:
        return "unresolved", reason
    if not volume:
        return "boundary", reason
    # Even a sub-millimetre shell can be fully embedded close to a surface.
    if volume >= min(a.volume, b.volume) * (1 - 1e-10):
        return "penetration", reason + " (contained solid)"

    # A support plane must separate *all* vertices after translation, even
    # for a concave shell. Failure to find such a witness stays blocking.
    normals = np.unique(np.vstack((a.face_normals, b.face_normals)), axis=0)
    normals = normals[np.linalg.norm(normals, axis=1) > .999999]
    origin = a.bounds.mean(0)
    left, right = a.vertices - origin, b.vertices - origin
    for start in range(0, len(normals), 64):
        axes = normals[start:start + 64].T
        x, y = left @ axes, right @ axes
        distance = np.minimum(x.max(0) - y.min(0), y.max(0) - x.min(0)).min()
        # Round only floating-point noise at the inclusive 0.500 mm limit.
        if round(float(distance), 14) <= SEAM_M:
            return "boundary", reason + f" (separating plane at {distance:.12g} m)"
    return "penetration", reason


def collision_diagnostics(meshes, attachments=()):
    """Classify every raw pair, retaining a single hard failure per blocking pair."""
    exempt = set(attachments)
    out = dict(raw_intersections=[], collisions=[],
               architectural_contacts=[], confirmed_penetrations=[], prop_collisions=[],
               attachment_exemptions=[], unresolved_intersections=[],
               intersection_details=[])
    components = {}
    for pair in combinations(sorted(meshes), 2):
        a, b = pair
        # Preserve positive overlaps even below the physics broad-phase cutoff.
        depth = _overlap(meshes[a], meshes[b]).min()
        if depth < 0 or not intersects(meshes[a], meshes[b]):
            continue
        if depth > 0:
            out["raw_intersections"].append(list(pair))
        for uid in pair:
            if uid not in components:
                components[uid] = _components(meshes[uid])
        evidence = []
        for i, left in enumerate(components[a]):
            for j, right in enumerate(components[b]):
                span = _overlap(left, right)
                if span.min() < 0 or not intersects(left, right):
                    continue
                volume, reason = _measure(left, right, span)
                kind, reason = _classify(left, right, volume, reason)
                evidence.append(dict(component_ids=[f"{a}:{i}", f"{b}:{j}"], signed_overlap_m=span.tolist(),
                                     volume_m3=volume, classification=kind, evidence=reason))
        if not evidence:
            evidence.append(dict(component_ids=[], signed_overlap_m=_overlap(meshes[a], meshes[b]).tolist(),
                                 volume_m3=None, classification="unresolved", evidence="Raw hit not localized"))
        kinds = {e["classification"] for e in evidence}
        detail = dict(pair=list(pair), components=evidence, exemption_reason=None)
        out["intersection_details"].append(detail)
        if depth > 0 and pair in exempt:
            out["attachment_exemptions"].append(list(pair))
            detail["exemption_reason"] = "Validated direct rigid attachment"
            continue
        if kinds == {"boundary"}:
            if any(map(enclosure, pair)):
                out["architectural_contacts"].append(list(pair))
            continue
        # A common separating plane is outside the raw intersection predicate.
        # Open components at that plane cannot certify a solid seam either.
        if depth == 0:
            continue
        out["collisions"].append(list(pair))
        if "penetration" in kinds:
            out["confirmed_penetrations"].append(list(pair))
        if "unresolved" in kinds:
            out["unresolved_intersections"].append(list(pair))
        if not any(map(enclosure, pair)):
            out["prop_collisions"].append(list(pair))
    return out


def _rectangular_table(uid, obj):
    text = " ".join(str(obj.get(k, "")) for k in ("name", "label", "notes", "description"))
    name = re.sub("[^a-z]", "", uid.lower())
    if not ("table" in name or "desk" in name):
        return False
    if re.search(r"\b(round|circular|oval)\b", text, re.I) or name.startswith(("round", "oval", "circular")):
        return False
    return "diningtable" in name or bool(re.search(r"\b(rectangular|long)\b", text, re.I))


def _tabletop_occupancy(mesh):
    """Measure the broad horizontal deck, ignoring overhanging legs, trim and bevels."""
    import cv2

    tri = mesh.triangles
    mask = (mesh.face_normals[:, 1] > .9999) & (tri[:, :, 1].mean(1) >= mesh.bounds.mean(0)[1])
    if not mask.any():
        return 0.
    heights = tri[mask, :, 1].mean(1).round(3)
    # Pick the dominant plane by area, not face count. Include the adjacent
    # cloth layer so narrower decorative strips cannot stand in for the top.
    levels, ids = np.unique(heights, return_inverse=True)
    y = levels[np.bincount(ids, weights=mesh.area_faces[mask]).argmax()]
    faces = tri[mask][abs(heights-y) <= .035, :, ::2]
    points = np.ascontiguousarray(faces.reshape(-1, 2), dtype=np.float32)
    width, depth = cv2.minAreaRect(points)[1]
    return _union_polygon_area(faces) / (width * depth) if width * depth else 0.


def _carpet_errors(scene, objects):
    floors = [obj for uid, obj in scene.instances.items() if uid.lower() in ("floor", "floorslab") and obj.collision]
    for uid, obj in objects.items():
        name = f"{uid} {obj.get('label', '')}"
        notes = str(obj.get("notes", ""))
        if (_is_arch_uid(uid) or not re.search("carpet", name, re.I)
                or re.search(r"area[ _-]?(rug|carpet)|runner", name, re.I)):
            continue
        if uid not in scene.instances:
            yield f"Emit the bound carpet with exact uid {uid}."
            continue
        instance = scene.instances[uid]
        carpet = instance.world_mesh()
        floor = max((f.world_mesh() for f in floors), key=lambda m: np.prod(m.extents[::2]), default=None)
        fitted = re.search(r"wall[ -]?to[ -]?wall|fitted|throughout", name + " " + notes, re.I)
        if not fitted and (floor is None or np.any(carpet.extents[::2] < .75 * floor.extents[::2])):
            continue
        lo, hi = carpet.bounds[:, 1]
        tops = carpet.triangles[carpet.face_normals[:, 1] > .9999, :, 1]
        if (not instance.collision or floor is None or abs(hi) > SEAM_M or lo >= 0 or lo < -.04
                or abs(lo - floor.bounds[1, 1]) > SEAM_M or not len(tops) or np.ptp(tops) > SEAM_M):
            yield (f"{uid} must be a flat collider=true fitted carpet. Recess Floor to -0.01 m, "
                   "use one woven slab [-0.01, 0] m inside walls and seat furniture at y=0.")
        for other, item in scene.instances.items():
            if other == uid:
                continue
            mesh = item.world_mesh()
            if _overlap(carpet, mesh).min() > 0 and collision_diagnostics({uid: carpet, other: mesh})["collisions"]:
                yield f"{uid} intersects {other}. Trim to wall faces and keep legs above the finished surface."


def _alcove_errors(scene, objects):
    """Find narrow open joints at the ends of rectangular wall returns beside recessed furniture."""
    recesses = [scene.instances[uid].world_mesh() for uid, obj in objects.items()
                if uid in scene.instances and re.search("alcove|recessed", str(obj.get("notes", "")) +
                                                        str(obj.get("label", "")) + uid, re.I)]
    if not recesses:
        return
    panels = [p for uid, inst in scene.instances.items() if _is_arch_uid(uid)
              for p, _ in wall_panels(inst.world_mesh())
              if p.is_volume and np.isclose(p.volume, np.prod(p.extents), rtol=1e-6, atol=0)]
    for a in panels:
        if not any((_overlap(a, obj) >= -.05).all() for obj in recesses):
            continue
        axis = 0 if a.extents[0] > a.extents[2] else 2
        for b in panels:
            span = _overlap(a, b)
            if span[1] < 1 or span[2-axis] < -SEAM_M or not SEAM_M < -span[axis] <= .2:
                continue
            lo = np.maximum(a.bounds[0], b.bounds[0])
            hi = np.minimum(a.bounds[1], b.bounds[1])
            mid = (lo + hi) / 2
            if any((p.bounds[0] <= mid + SEAM_M).all() and (p.bounds[1] >= mid - SEAM_M).all() for p in panels):
                continue
            yield (f"Open alcove return near {mid.round(3).tolist()} m. Close the {-span[axis]:.4f} m "
                   "vertical slit flush against the adjoining wall.")


def _draft_attachments(scene, edges):
    return {tuple(sorted((e["parent"], e["child"]))) for e in edges
            if e["kind"] == "attach" and _rigid_attachment(scene, scene, e)}


def validate_locked_collisions(scene, binding, locked):
    """Give the author the blocking pairs that refinement cannot move."""
    meshes = {uid: scene.instances[uid].world_mesh() for uid in locked}
    edges = [e for e in binding.get("relations", []) if {e["parent"], e["child"]} <= locked]
    diagnostics = collision_diagnostics(meshes, _draft_attachments(scene, edges))
    errors = []
    for detail in diagnostics["intersection_details"]:
        if detail["pair"] not in diagnostics["collisions"]:
            continue
        hits = [c for c in detail["components"] if c["classification"] != "boundary"]
        worst = max(hits, key=lambda c: min(c["signed_overlap_m"]))
        span = np.round(worst["signed_overlap_m"], 5).tolist()
        errors.append(f'Locked collision {" / ".join(detail["pair"])} ({worst["classification"]}), '
                      f'XYZ overlap bounds {span} m. Separate the objects before locking.')
    if errors:
        raise ValueError("\n".join(errors))


def validate_genshin_geometry(scene, binding):
    """Reject malformed locked recipes before publishing Stage 3 or resolving heroes."""
    objects = {o["uid"]: o for o in binding["objects"]}
    errors, shell = list(_carpet_errors(scene, objects)), {}
    errors.extend(_alcove_errors(scene, objects))
    for uid, instance in scene.instances.items():
        if enclosure(uid):
            shell[uid] = instance.world_mesh()
        if uid.lower() in ("floor", "floorslab") and instance.collision:
            floor = shell[uid]
            top = floor.bounds[1, 1]
            upward = floor.triangles[floor.face_normals[:, 1] > .9999, :, 1]
            if (abs(top) > .040001 or not len(upward) or np.ptp(upward) > .001
                    or abs(upward.max() - top) > .001):
                errors.append(f"{uid} top_y={top:.4f} m. Use only a flat slab at y=0. Move raised parts "
                              "into their owning groups and ground furniture bases.")
        if _rectangular_table(uid, objects.get(uid, {})):
            ratio = _tabletop_occupancy(instance.world_mesh())
            if ratio < .95:
                errors.append(f"{uid} tabletop rectangular occupancy {ratio:.1%} < 95%. Replace steps with "
                              "one continuous rectangular top and cloth. Rotate the group with yaw.")
    edges = [e for e in binding.get("relations", []) if {e["parent"], e["child"]} <= scene.instances.keys()]
    for row in check(scene, [e for e in edges if e["kind"] == "support"])["rows"]:
        if not row["passed"]:
            gap = row["gap_m"]
            distance = "no projected contact" if gap is None else f"gap={gap:.4f} m"
            errors.append(f'{row["parent"]} -> {row["child"]} support {distance}, stable={row["stable"]}. '
                          "Center base under child on actual top and clear upper overhangs.")
    diagnostics = collision_diagnostics(shell, _draft_attachments(scene, edges))
    for detail in diagnostics["intersection_details"]:
        if detail["exemption_reason"]:
            continue
        # The repair prompt prioritizes large structural defects. Refinement
        # still counts every confirmed penetration, including smaller ones.
        hits = [c for c in detail["components"] if c["classification"] == "penetration"
                and (c["volume_m3"] > .0005 or min(c["signed_overlap_m"]) > .02)]
        if hits:
            worst = max(hits, key=lambda c: c["volume_m3"])
            errors.append(f'{" / ".join(worst["component_ids"])} overlap {1000*worst["volume_m3"]:.5g} L, '
                          f'XYZ bounds {np.round(worst["signed_overlap_m"], 4).tolist()} m. Pull flush and seal corners.')
    if errors:
        raise ValueError("\n".join(errors))


def validate_strict_geometry(scene, binding, observation=None):
    """Apply structural and locked-object checks, optionally including camera eyes."""
    # Match author.fixed_uids without importing the authoring layer back into geometry.
    roles = {obj["uid"]: obj.get("role") for obj in binding["objects"]}
    canonical = {sanitize_uid(uid): role for uid, role in roles.items()}
    if binding.get("style") in WORLD_STYLE_MAP:
        canonical, roles = roles, canonical
    locked = {uid for uid in scene.instances
              if (role := canonical.get(uid, roles.get(uid))) in {"locked", "static"}
              or (role != "editable" and (_is_arch_uid(uid) or _is_walkable_surface_uid(uid)))}
    errors = []
    try:
        validate_genshin_geometry(scene, binding)
    except ValueError as exc:
        errors.append(str(exc))
    try:
        validate_locked_collisions(scene, binding, locked)
    except ValueError as exc:
        errors.append(str(exc))
    if observation is not None:
        errors.extend(camera_eye_errors(scene, observation))
    if errors:
        raise ValueError("\n".join(errors))
