"""Deterministic Y-up foliage, swept wood and carved stone in local coordinates."""
import hashlib
import json

import numpy as np
import trimesh as tm


MAX_BRANCH_POINTS = 64
MAX_BRANCH_STATIONS = 128
MAX_BRANCH_TRIANGLES = 4092  # 128 rings of 16 sides, including both fans.
MAX_SCENE_BRANCH_TRIANGLES = 250_000


def check_path(path, op):
    if not isinstance(path, (list, tuple, np.ndarray)) or len(path) < 2:
        raise ValueError("path needs at least two points")
    if op == "branch" and len(path) > MAX_BRANCH_POINTS:
        raise ValueError("branch path exceeds 64 points")


def _branch_triangles(stations, n):
    triangles = 2 * stations * n - 4
    if triangles > MAX_BRANCH_TRIANGLES:
        raise ValueError("branch triangle budget exceeded")
    return triangles


def check_branch_budget(groups, instances=None):
    """Reserve all projected branch faces before compiling any group."""
    remaining = MAX_SCENE_BRANCH_TRIANGLES
    if instances is not None:
        # Native assets are built once but may be instantiated many times.
        assets = groups
        groups = (assets.get(row.get("asset")) for row in instances if isinstance(row, dict))
    elif isinstance(groups, dict):
        groups = groups.values()
    for group in groups:
        parts = group.get("parts") if isinstance(group, dict) else None
        for part in parts if isinstance(parts, list) else ():
            if not isinstance(part, dict) or str(part.get("op")).lower() != "branch":
                continue
            try:
                remaining -= _projected_faces(part)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"Invalid part in {group.get('uid', 'asset')}: {exc}") from exc
            if remaining < 0:
                raise ValueError("scene branch triangle budget exceeded")


def _projected_faces(part):
    path = part.get("path")
    check_path(path, "branch")
    n = _integer(part.get("n", 10), "n")
    if not 6 <= n <= 16:
        raise ValueError("invalid branch n")
    r0 = _number(part.get("r0", part.get("r", .08)), "r0")
    r1 = _number(part.get("r1", max(.01, r0*.35)), "r1")
    # Two-point sway changes positions but always uses nine stations.
    stations = 9 if len(path) == 2 else len(_spine(path, None, 0, max(1e-4, .25 * min(r0, r1))))
    return _branch_triangles(stations, n)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not np.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _coordinates(values, name):
    # Preserve individual types until validation, even in mixed bool/float lists.
    raw = np.asarray(values, dtype=object)
    return np.array([_number(v, name) for v in raw.flat]).reshape(raw.shape)


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _rng(seed):
    seed = _integer(seed, "seed")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    return np.random.default_rng(seed)


def _tufts(density):
    density = _integer(density, "density")
    if not 1 <= density <= 3:
        raise ValueError("density must be in [1, 3]")
    return (9, 15, 23)[density - 1]


def native_instances(part):
    """Validate the World-only field restrictions and reserve one instance per solid."""
    fields = {
        "canopy": {"size", "density"},
        "branch": {"path", "r0", "r1", "r", "flare", "n", "gnarl"},
        "rock": {"size", "crispness"},
    }
    op = part["op"]
    unknown = part.keys() - {"op", "color", "rot", "at", "seed"} - fields[op]
    if unknown:
        raise ValueError(f"unexpected fields for {op}: {sorted(unknown)}")
    if "rot" in part:
        rot = _coordinates(part["rot"], "rot")
        if rot.shape != (3,) or np.any(abs(rot) > 360):
            raise ValueError("rot must have three angles in [-360, 360]")
    # The shared part builder validates the selected radius. Check a shadowed alias too.
    if "r" in part and _number(part["r"], "r") <= 0:
        raise ValueError("r must be positive")
    return _tufts(part.get("density", 2)) if op == "canopy" else 1


def part_seed(part, uid, op, points):
    """Derive a stable seed from the local geometry before placement."""
    if "seed" not in part:
        key = json.dumps([uid, op, np.round(points, 6).tolist()]).encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:4], "big") & 0x7fffffff
    seed = part["seed"]
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return seed


def _solid(vertices, faces):
    mesh = tm.Trimesh(vertices, faces, process=False)
    if (not np.isfinite(vertices).all() or not np.all(mesh.area_faces > 1e-10)
            or not mesh.is_volume):
        raise ValueError("degenerate organic geometry")
    mesh.metadata["organic"] = True
    return mesh


def check_precision(mesh):
    """Reject triangles that collapse at the position precision used by GLB."""
    with np.errstate(over="ignore", invalid="ignore"):
        a, b, c = mesh.triangles.astype(np.float32).transpose(1, 0, 2)
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    if not np.all(np.isfinite(areas) & (areas > 0)):
        raise ValueError("degenerate organic triangles after float32 transform")


def safe_normals(mesh, corner_normals):
    """Keep smooth shading where possible and repair steep corners independently."""
    check_precision(mesh)
    return _repair_normals(mesh.face_normals.repeat(3, axis=0), corner_normals)


def finalize_normals(points_f32, normals_corners):
    """Validate the serialized triangles and orient normals in their final frame."""
    with np.errstate(over="ignore", invalid="ignore"):
        points = np.asarray(points_f32, np.float32).astype(float)
        a, b, c = points.reshape(-1, 3, 3).transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        area = np.linalg.norm(cross, axis=1)
    if not np.all(np.isfinite(area) & (area > 1e-12)):
        raise ValueError("degenerate organic triangles after float32 export")
    face = (cross / area[:, None]).repeat(3, axis=0)
    return _repair_normals(face, normals_corners).astype(np.float32)


def _repair_normals(face, corner_normals):
    normal = np.array(corner_normals, dtype=float, copy=True)
    if normal.shape != face.shape:
        raise ValueError("expected one normal per face corner")
    normal[~np.isfinite(normal).all(1)] = 0
    normal = tm.unitize(normal)
    dot = (normal * face).sum(1)
    bad = dot <= .2
    normal[bad] = tm.unitize(normal[bad] + face[bad] * (.25 - dot[bad, None]))
    # Leave headroom for float32 rounding and GLB writer renormalization.
    fallback = ~((normal.astype(np.float32) * face).sum(1) > .200001)
    normal[fallback] = face[fallback]
    if not np.all((normal * face).sum(1) > .2):
        raise ValueError("invalid transformed face normals")
    return normal


def _bounds(center, size):
    center, size = _coordinates(center, "center"), _coordinates(size, "size")
    if center.shape != (3,) or size.shape != (3,) or np.any(size <= 0):
        raise ValueError("expected finite center and positive size")
    return center, size


def _fit(vertices, faces, center, size):
    unit = (vertices - vertices.min(0)) / np.ptp(vertices, axis=0)
    return _solid(center + (unit - .5) * size, faces)


def _dome_normals(mesh, center, size):
    # Blend at each corner, then share the angle-weighted result so each lobe
    # retains closed topology until the exporter splits the UV charts.
    idx = mesh.faces.ravel()
    face = mesh.face_normals.repeat(3, axis=0)
    angles = mesh.face_angles.reshape(-1, 1)

    def smooth(corners):
        total = np.zeros_like(mesh.vertices)
        np.add.at(total, idx, corners * angles)
        return tm.unitize(total)

    surface = smooth(face)[idx]
    origin = center - [0, .12 * size[1], 0]
    dome = tm.unitize((mesh.vertices - origin) / (.5 * size))[idx]
    align = (dome * face).sum(1, keepdims=True).clip(0, 1)
    weight = .62 * align
    normal = smooth(tm.unitize(surface * (1 - weight) + dome * weight))
    # On stretched tufts, steer the shared normal toward steep incident faces
    # until it clears every tangent plane.
    for _ in range(32):
        dot = (normal[idx] * face).sum(1)
        bad = dot <= .2
        if not bad.any():
            return normal
        correction = np.zeros_like(normal)
        np.add.at(correction, idx[bad], face[bad] * (.22 - dot[bad, None]))
        count = np.bincount(idx[bad], minlength=len(normal))
        normal = tm.unitize(normal + correction / np.maximum(1, count[:, None]))
    raise ValueError("canopy too thin for smooth normals")


def canopy(center, size, *, density=2, seed=0):
    """A billowing core with overlapping tufts along a broad skirt and rising crown."""
    center, size = _bounds(center, size)
    rng = _rng(seed)
    count = _tufts(density)
    sphere = tm.creation.icosphere(subdivisions=1)
    # Stagger the spiral, keeping the lower skirt wide and the apex tucked in.
    i = np.arange(count - 1)
    a = rng.uniform(0, 2*np.pi) + i * 2.399963 + rng.uniform(-.18, .18, len(i))
    h = np.linspace(-.46, .98, len(i)) + rng.uniform(-.08, .08, len(i))
    spread = .64 * np.sqrt(1 - h.clip(0, 1)**2)
    centers = np.vstack(([0, 0, 0], np.c_[spread*np.cos(a), .65*h, spread*np.sin(a)]))
    radii = rng.uniform(.39, .54, (count, 3))
    radii[0] = [.79, .76, .79]
    radii[1:, 1] *= .87 + .14*h
    x, y, z = sphere.vertices.T
    p, q, s = rng.uniform(0, 2*np.pi, (3, count, 1))
    ripple = .14*np.sin(4*x + 2*z + p)*np.cos(3*y - z + q) + .045*np.sin(5*z - 3*y + s)
    # Extend the midsection on long axes instead of pulling the tips into
    # needles whose opposing faces cannot share an outward normal.
    stretch = .35 * np.maximum(0, size/size.min() - 3)
    tuft = sphere.vertices * (1 + ripple[..., None]) + np.sign(sphere.vertices)*stretch
    lobes = centers[:, None]*(1 + stretch) + radii[:, None]*tuft
    faces = sphere.faces + np.arange(count)[:, None, None] * len(x)
    mesh = _fit(lobes.reshape(-1, 3), faces.reshape(-1, 3), center, size)
    mesh.vertex_normals = _dome_normals(mesh, center, size)
    mesh.metadata["custom_normals"] = True
    return mesh


def _spine(path, rng, gnarl, minimum=0):
    check_path(path, "branch")
    if any(not isinstance(p, (list, tuple, np.ndarray)) or len(p) != 3 for p in path):
        raise ValueError("expected 3D branch points")
    points = _coordinates(path, "path")
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("branch needs at least two finite 3D points")
    delta = np.diff(points, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    if np.any(lengths < 1e-9):
        raise ValueError("coincident branch stations")
    dirs = delta / lengths[:, None]
    if len(points) == 2:
        t = np.linspace(0, 1, 9)[:, None]
        side = tm.unitize(np.cross(dirs[0], rng.normal(size=3)))
        sway = .18 * gnarl * lengths[0] * np.sin(np.pi*t)**2
        return points[0] + t*delta[0] + sway*side

    spine = [points[0]]
    step = lengths.sum() / 10

    def reserve(steps):
        if len(spine) + steps > MAX_BRANCH_STATIONS:
            raise ValueError("branch exceeds 128 expanded stations")

    def line(end):
        steps = int(np.ceil(np.linalg.norm(end - spine[-1]) / step))
        reserve(steps)
        spine.extend(np.linspace(spine[-1], end, steps + 1)[1:])

    for i, p in enumerate(points[1:-1]):
        u, v = dirs[i:i+2]
        if np.dot(u, v) < -.9999:
            raise ValueError("reversing branch segments")
        reach = .45 * min(lengths[i:i+2])
        line(p - reach*u)
        # Avoid oversampling small elbows into gaps narrower than two minimum rims.
        steps = 3 if reach < 5 * minimum else 5
        reserve(steps)
        spine.extend(p + reach * (t*t*v - (1-t)**2*u) for t in np.linspace(0, 1, steps+1)[1:])
    line(points[-1])
    return np.asarray(spine)


def _frames(spine, straight):
    dirs = tm.unitize(np.diff(spine, axis=0))
    axes = np.vstack((dirs[0], tm.unitize(dirs[:-1] + dirs[1:]), dirs[-1]))
    if straight:
        axes[0] = axes[-1] = tm.unitize(spine[-1] - spine[0])
    previous = axes[0]
    x = tm.unitize(np.cross(previous, np.eye(3)[np.argmin(abs(previous))]))
    for z in axes:
        # Minimal rotation taking the previous tangent to z.
        x = x - (previous + z) * np.dot(x, z) / (1 + np.dot(previous, z))
        yield x, np.cross(z, x)
        previous = z


def _segment_distance(a, b, c, d):
    """Pairwise distances between corresponding finite segments AB and CD."""
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)

    def endpoint(delta, direction):
        t = (dot(delta, direction) / dot(direction, direction)).clip(0, 1)
        residual = delta - t[:, None] * direction
        return dot(residual, residual)

    u, v, w = b - a, d - c, c - a
    # The boundary minima include parallel, overlapping and skew projections.
    squared = np.minimum.reduce([endpoint(w, u), endpoint(d - a, u),
                                 endpoint(-w, v), endpoint(b - c, v)])
    # An interior minimum is the common perpendicular of the supporting lines.
    normal = np.cross(u, v)
    denom = dot(normal, normal)
    s = dot(np.cross(w, v), normal)
    t = dot(np.cross(w, u), normal)
    inside = (s > 0) & (s < denom) & (t > 0) & (t < denom)
    height = dot(w[inside], normal[inside])
    squared[inside] = np.minimum(squared[inside], height**2 / denom[inside])
    return np.sqrt(squared)


def _clear_folds(spine, distance, radius, minimum):
    """Constrain both end rings of each non-adjacent pair of swept segments."""
    if radius.min() < minimum:
        raise ValueError("self-intersecting branch path")
    widest = radius.max(1)
    span = np.maximum(widest[:-1], widest[1:])
    scale = np.ones(len(spine))
    # Sweep the longest axis. Pairs outside these expanded AABBs cannot
    # violate the .85 * gap clearance, even at their widest end rings.
    pad = span[:, None] / .85
    lo = np.minimum(spine[:-1], spine[1:]) - pad
    hi = np.maximum(spine[:-1], spine[1:]) + pad
    axis = np.ptp(spine, axis=0).argmax()
    order = np.argsort(lo[:, axis])
    starts = lo[order, axis]
    for pos, index in enumerate(order):
        candidates = order[pos+1:starts.searchsorted(hi[index, axis], side="right")]
        overlap = ((lo[candidates] <= hi[index]) & (hi[candidates] >= lo[index])).all(1)
        other = candidates[overlap & (abs(candidates - index) >= 2)]
        if not len(other):
            continue
        i, j = np.minimum(index, other), np.maximum(index, other)
        gap = _segment_distance(spine[i], spine[i+1], spine[j], spine[j+1])
        arc = distance[j] - distance[i+1]
        # Straight runs have equal gaps up to cumulative length roundoff.
        folded = arc > gap + 8 * np.finfo(float).eps * distance[j]
        limit = .85 * gap
        tight = folded & (span[i] + span[j] > limit)
        if not tight.any():
            continue
        i, j, limit = i[tight], j[tight], limit[tight]
        if np.any(limit < 2 * minimum):
            raise ValueError("self-intersecting branch path")
        # Share the remaining clearance in proportion to radius above the floor.
        factor = (limit - 2 * minimum) / (span[i] + span[j] - 2 * minimum)
        for ring in (i, i+1, j, j+1):
            np.minimum.at(scale, ring, factor)
    if np.all(scale == 1):
        return
    # Ease the narrowing into neighboring rings without relaxing any limit.
    for i in np.flatnonzero(scale < 1):
        t = np.minimum(1, abs(distance - distance[i]) / (2 * widest[i]))
        scale = np.minimum(scale, scale[i] + (1 - scale[i]) * t*t*(3 - 2*t))
    radius[:] = minimum + (radius - minimum) * scale[:, None]


def branch(path, r0, r1, *, flare=.25, n=10, gnarl=.10, seed=0, triangle_budget=None):
    """Sweep tapered rings with a fluted root and a transported bark frame."""
    r0, r1 = _number(r0, "r0"), _number(r1, "r1")
    flare, gnarl = _number(flare, "flare"), _number(gnarl, "gnarl")
    n = _integer(n, "n")
    if min(r0, r1) <= 0 or not 6 <= n <= 16 or not 0 <= flare <= .6 or not 0 <= gnarl <= .3:
        raise ValueError("invalid branch radius, flare, n or gnarl")
    rng = _rng(seed)
    minimum = max(1e-4, .25 * min(r0, r1))
    spine = _spine(path, rng, gnarl, minimum)
    projected = _branch_triangles(len(spine), n)
    if triangle_budget is not None and projected > triangle_budget:
        raise ValueError("scene branch triangle budget exceeded")
    x, y = np.asarray(list(_frames(spine, len(path) == 2))).transpose(1, 0, 2)
    steps = np.linalg.norm(np.diff(spine, axis=0), axis=1)
    distance = np.r_[0, steps.cumsum()]
    t = distance[:, None] / distance[-1]
    a = np.arange(n) * (2*np.pi/n)
    phase, p, q = rng.uniform(0, 2*np.pi, 3)
    base = r0 * (1 - t**.85) + r1 * t**.85
    buttress = 1 + flare*np.maximum(0, 1-4*t)**2 * (.65 + .35*np.cos(5*a + phase))
    bark = 1 + gnarl * (.6*np.sin(3*a + 4*t + p) + .4*np.cos(2*a - 5*t + q))
    radial = x[:, None]*np.cos(a)[:, None] + y[:, None]*np.sin(a)[:, None]
    radius = base * buttress * bark
    axes = np.cross(x, y)
    # Keep the inner edge advancing through tight elbows. The local bend
    # radius is the chord length divided by the change in unit tangent.
    bend = np.linalg.norm(np.diff(axes, axis=0), axis=1)
    limit = .9 * steps / np.maximum(bend, 1e-12)
    clearance = np.minimum(limit[1:], limit[:-1])
    radius[1:-1] *= np.minimum(1, clearance / radius[1:-1].max(1))[:, None]
    _clear_folds(spine, distance, radius, minimum)

    # Pick a common fan origin visible from every edge of both fluted rims.
    # Ease only the rim variation if deep grooves would invert a cap triangle.
    for _ in range(8):
        rims = radial[[0, -1]] * radius[[0, -1], :, None]
        j = np.arange(n)[:, None]
        fan = rims[:, (j + np.arange(1, n)) % n] - rims[:, :, None]
        area = np.cross(fan[:, :, :-1], fan[:, :, 1:]) * axes[[0, -1], None, None]
        valid = np.flatnonzero(np.all(area.sum(3) > 0, axis=(0, 2)))
        if len(valid):
            break
        ends = radius[[0, -1]]
        radius[[0, -1]] = .75*ends + .25*ends.mean(1, keepdims=True)
    else:
        raise ValueError("invalid branch cap")
    rings = spine[:, None] + np.roll(radial * radius[..., None], -valid[0], axis=1)
    last = (len(spine) - 1)*n
    i = np.arange(last)
    j = i - i % n + (i + 1) % n
    k = np.arange(1, n-1)
    faces = np.vstack((np.c_[i, j, j+n], np.c_[i, j+n, i+n],
                       np.c_[0*k, k+1, k], last + np.c_[0*k, k, k+1]))
    return _solid(rings.reshape(-1, 3), faces)


def rock(center, size, *, crispness=.55, seed=0):
    """Carve a softly asymmetric stone along rays, preserving sphere topology."""
    center, size = _bounds(center, size)
    crispness = _number(crispness, "crispness")
    if not 0 <= crispness <= 1:
        raise ValueError("crispness must be in [0, 1]")
    rng = _rng(seed)
    sphere = tm.creation.icosphere(subdivisions=2)
    rays = sphere.vertices
    x, y, z = rays.T
    p, q = rng.uniform(0, 2*np.pi, 2)
    radius = 1 + .095*np.sin(2*x + 3*y + p)*np.cos(2*z + q) + .055*np.sin(3*z - y + p)
    cuts = tm.unitize(rng.normal(size=(6 + round(6*crispness), 3)))
    bevel = .19 - .175*crispness
    for normal in cuts:
        limit = rng.uniform(.83, .97) - .16*crispness
        hit = limit / np.maximum(.01, rays @ normal)
        # Polynomial smooth minimum rounds the edge of each cut.
        radius = np.minimum(radius, hit) - np.maximum(bevel - abs(radius-hit), 0)**2 / (4*bevel)
    # A rounded transition to a level contact patch avoids a single-point foot.
    # Leave the polar fan coplanar even when a deep cut crosses the foot.
    depth = min(.72, np.min((-y * radius)[y < -.94]) - .045)
    bottom = depth / np.maximum(.01, -y)
    radius = np.minimum(radius, bottom) - np.maximum(.045 - abs(radius-bottom), 0)**2 / .18
    return _fit(rays * radius[:, None], sphere.faces, center, size)
