"""Expand declarative solid parts in metres, right-handed Y up.

The local part (including its cuts) rotates about fixed X, Y, Z in order,
then translates by at. Instance i orbits this placement by i*turn degrees
about parent Y, then translates by i*step in parent coordinates.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import trimesh

from ..core.terrain import check_precision, terrain, validate_origin, validate_part

_FIELDS = {
    "box": {"size"},
    "terrain": {"size", "heights"},
    "rod": {"a", "b", "radius", "segments"},
    "revolve": {"profile", "segments"},
    "loft": {"rings", "segments"},
    "extrude": {"points", "depth"},
}
_COMMON = {"op", "color", "name", "at", "rot", "repeat", "cut"}
_ZERO = [0, 0, 0]
_MAX_COORD = 100_000
_MAX_ITEMS = 512


def _number(x, field, *, positive=False):
    if type(x) not in (int, float) or not -_MAX_COORD <= x <= _MAX_COORD:
        raise ValueError(f"{field} must be a finite number within ±{_MAX_COORD}")
    if positive and x <= 0:
        raise ValueError(f"{field} must be positive")
    return float(x)


def _count(x, field, low=1):
    if type(x) is not int or not low <= x <= _MAX_ITEMS:
        raise ValueError(f"{field} must be an integer in [{low}, {_MAX_ITEMS}]")
    return x


def _rows(x, field, low):
    if not isinstance(x, list) or not low <= len(x) <= _MAX_ITEMS:
        raise ValueError(f"{field} must be an array with {low} to {_MAX_ITEMS} items")
    return x


def _vector(x, field, n=3):
    if not isinstance(x, list) or len(x) != n:
        raise ValueError(f"{field} must contain {n} numbers")
    return np.array([_number(v, field) for v in x])


def _section(p, field):
    """Normalize winding before Manifold's positive-fill operation."""
    from manifold3d import CrossSection

    points = np.array([_vector(row, field, 2) for row in _rows(p.get(field), field, 3)])
    if np.array_equal(points[0], points[-1]):
        points = points[:-1]
    if field == "profile" and (points[:, 0] < 0).any():
        raise ValueError("profile radii must be nonnegative")
    if len(points) < 3 or len(np.unique(points, axis=0)) != len(points):
        raise ValueError(f"{field} requires distinct polygon vertices")
    x, y = (points - points[0]).T
    area = (x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2
    contour = CrossSection(points if area > 0 else points[::-1].copy())
    # Reject paths whose overlaps or crossings would get silently filled.
    if (contour.num_contour() != 1 or area == 0
            or not np.isclose(contour.area(), abs(area), rtol=1e-6, atol=1e-14)):
        raise ValueError(f"{field} must be a simple polygon with nonzero area")
    return contour


def _loft(p, segments):
    """Join signed-power ellipses in the supplied order, including any return wall."""
    theta = np.arange(segments) * (2 * np.pi / segments)
    c, s = np.cos(theta), np.sin(theta)
    # Round off the trigonometric residue before applying a fractional power.
    c[np.abs(c) < 1e-14] = 0
    s[np.abs(s) < 1e-14] = 0
    rings = []
    for row in _rows(p.get("rings"), "rings", 2):
        if not isinstance(row, list) or not 3 <= len(row) <= 7:
            raise ValueError("expected ring [rx, rz, y, offsetX?, offsetZ?, exponent?, backLift?]")
        rx, rz, y, dx, dz, power, lift = _vector(row + [0, 0, 1, 0][len(row)-3:], "ring", 7)
        if min(rx, rz, power) <= 0:
            raise ValueError("ring radii and exponent must be positive")
        rings.append(np.column_stack((
            dx + rx * np.sign(c) * np.abs(c)**power,
            y + lift * (0.5 + 0.5 * s)**2,
            dz + rz * np.sign(s) * np.abs(s)**power,
        )))

    # Increasing theta winds toward -Y. The bottom fan follows that order.
    vertices = np.vstack([*rings, rings[0].mean(axis=0), rings[-1].mean(axis=0)])
    n = segments
    last = (len(rings) - 1) * n
    i = np.arange(last)
    j = i - i % n + (i + 1) % n
    faces = np.vstack((
        np.column_stack((i, i + n, j)),
        np.column_stack((j, i + n, j + n)),
        np.column_stack((np.full(n, last + n), i[:n], j[:n])),
        np.column_stack((np.full(n, last + n + 1), last + j[:n], last + i[:n])),
    ))
    mesh = trimesh.Trimesh(vertices, faces, process=False)
    # A collapsed loft has no center of mass. Reject it before querying volume.
    if np.any(mesh.area_faces <= 0):
        raise ValueError("degenerate loft triangles")
    with np.errstate(invalid="ignore", divide="ignore"):
        if mesh.volume < 0:
            mesh.invert()
    return mesh


def _primitive(p):
    op = p["op"]
    if op == "terrain":
        return terrain(_ZERO, p.get("size"), p.get("heights"))
    if op == "box":
        size = _vector(p.get("size"), "size")
        if np.any(size <= 0):
            raise ValueError("size must be positive on all axes")
        return trimesh.creation.box(extents=size)
    n = _count(p.get("segments", 32), "segments", 3)
    if op == "rod":
        a, b = (_vector(p.get(key), key) for key in ("a", "b"))
        length = np.linalg.norm(b - a)
        if length == 0:
            raise ValueError("rod endpoints must differ")
        radius = _number(p.get("radius"), "radius", positive=True)
        # Tessellate at unit scale so trimesh's area threshold preserves thin end caps.
        rod = trimesh.creation.cylinder(radius=1, height=1, sections=n)
        transform = trimesh.geometry.align_vectors([0, 0, 1], (b - a) / length)
        transform[:3, 3] = (a + b) / 2
        return rod.apply_scale([radius, radius, length]).apply_transform(transform)
    if op == "loft":
        return _loft(p, n)
    if op == "extrude":
        depth = _number(p.get("depth"), "depth", positive=True)
        solid = _section(p, "points").extrude(depth)
    else:
        solid = _section(p, "profile").revolve(n)
    data = solid.to_mesh64()
    mesh = trimesh.Trimesh(data.vert_properties, data.tri_verts, process=False)
    if op == "revolve":
        # Manifold returns a Z-up solid. Map +Z to +Y without reflection.
        mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return mesh


def _validate(mesh):
    if (mesh.is_empty or not np.all(np.abs(mesh.vertices) <= _MAX_COORD)
            or not mesh.is_volume or np.any(mesh.area_faces <= 0)):
        raise ValueError("expected a bounded, nondegenerate, watertight outward solid")


@dataclass
class _Budget:
    instances: int = 4096
    faces: int = 2_000_000


def _part_transforms(p):
    """Compute the same bounded orbit and offset for validation and expansion."""
    repeat = p.get("repeat", {"count": 1})
    if not isinstance(repeat, dict) or repeat.keys() - {"count", "turn", "step"}:
        raise ValueError("repeat expects count and optional turn, step")
    count = _count(repeat.get("count"), "count")
    turn = _number(repeat.get("turn", 0), "turn")
    step = _vector(repeat.get("step", _ZERO), "step")
    is_terrain = p["op"] == "terrain"
    if is_terrain:
        origin, *_ = validate_part(p, world=True)
        rot = p.get("rot", _ZERO)
    else:
        origin = _vector(p.get("at", _ZERO), "at")
        rot = _vector(p.get("rot", _ZERO), "rot")
    placement = trimesh.transformations.euler_matrix(*np.deg2rad(rot), axes="sxyz")
    placement[:3, 3] = origin
    transforms = []
    for i in range(count):
        angle = i * turn
        orbit = trimesh.transformations.rotation_matrix(np.deg2rad(angle), [0, 1, 0])
        if is_terrain and angle % 90 == 0:
            # An exact quarter turn must preserve origins on the inclusive bounds.
            orbit = orbit.round()
        transform = orbit @ placement
        transform[:3, 3] += i * step
        if is_terrain:
            validate_origin(transform[:3, 3].tolist())
        transforms.append(transform)
    return transforms


def _expand(p, index, budget, depth=0):
    if not isinstance(p, dict) or not isinstance(p.get("op"), str) or p["op"] not in _FIELDS:
        raise ValueError("unknown or missing geometry op")
    unknown = p.keys() - _COMMON - _FIELDS[p["op"]]
    if unknown:
        raise ValueError(f"unexpected fields {sorted(unknown)}")
    name = p.get("name", f"part_{index + 1:03d}")
    if not isinstance(name, str) or not name.strip() or len(name) > 128 or not name.isprintable():
        raise ValueError("name must be a nonempty printable string of at most 128 characters")
    default_color = "#b8afa2" if p["op"] == "terrain" else None
    color = p.get("color", "#000000" if depth else default_color)
    if not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        raise ValueError("color must be #rrggbb")
    transforms = _part_transforms(p)
    count = len(transforms)
    cuts = _rows(p.get("cut", []), "cut", 0)
    budget.instances -= count
    if depth > 4 or budget.instances < 0:
        raise ValueError("cut nesting or instance budget exceeded")

    mesh = _primitive(p)
    _validate(mesh)
    if cuts:
        cutters = [m for j, cut in enumerate(cuts)
                   for _, m, _ in _expand(cut, j, budget, depth + 1)]
        mesh = trimesh.boolean.difference([mesh, *cutters], engine="manifold")
        _validate(mesh)

    budget.faces -= count * len(mesh.faces)
    if budget.faces < 0:
        raise ValueError("triangle budget exceeded")
    for i, transform in enumerate(transforms):
        instance = mesh.copy().apply_transform(transform)
        _validate(instance)
        if instance.metadata.get("terrain"):
            check_precision(instance.triangles)
        yield (name if count == 1 else f"{name}_{i + 1:03d}", instance, color.lower())


def expand(parts: list[dict]) -> list[tuple[str, trimesh.Trimesh, str]]:
    """Return independent, named solids in declaration order. Cuts stay local."""
    budget = _Budget()
    output = []
    for index, part in enumerate(_rows(parts, "parts", 1)):
        try:
            output.extend(_expand(part, index, budget))
        except ValueError as exc:
            raise ValueError(f"parts[{index}] {exc}") from exc
    return output
