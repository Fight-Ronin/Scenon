"""Local Y-up replacement solids. Fit after tessellation, including stepped solids."""
from itertools import product

import numpy as np
import trimesh as tm

from .interchange import _closed_blocks


SHAPES = ("box", "rounded", "arch", "taper", "cylinder_x", "cylinder_y", "cylinder_z")


def _primitive(shape):
    if shape == "box":
        return tm.creation.box()
    if shape.startswith("cylinder_"):
        mesh = tm.creation.cylinder(radius=1., height=2., sections=12)
        # A cyclic permutation preserves the winding of the Z-axis cylinder.
        mesh.vertices = np.roll(mesh.vertices, "xyz".index(shape[-1]) + 1, axis=1)
        return mesh
    corners = np.array(list(product((-1., 1.), repeat=3)))
    if shape == "rounded":
        # Sample the octant of a ball on each corner of an inset box. Flat
        # centres leave room for joints and make a broad highlight on cushions.
        rays = np.array(list(product((0., 1.), repeat=3))[1:])
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        points = corners[:, None] * (.52 + .48 * rays)
    elif shape == "taper":
        points = corners
        points[points[:, 1] < 0] *= [.62, 1., .62]
    else:  # arch
        angles = np.linspace(0, np.pi, 9)
        crown = np.column_stack((np.cos(angles), .1 + .9 * np.sin(angles)))
        xy = np.vstack(([[-1., -1.], [1., -1.]], crown))
        points = [[x, y, z] for x, y in xy for z in (-1., 1.)]
    return tm.convex.convex_hull(np.reshape(points, (-1, 3)))


def _unit(mesh):
    return (mesh.vertices - mesh.bounds[0]) / mesh.extents


def build(shape, lo, hi, style):
    """Build an independent, closed, editable solid bounded by lo and hi."""
    if shape not in SHAPES or style not in ("LowPoly", "Voxel"):
        raise ValueError("Unsupported replacement shape or style")
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    if (lo.shape != (3,) or hi.shape != (3,) or not np.all(lo < hi)
            or not np.all(np.abs([lo, hi]) <= 1e5)):
        raise ValueError("Expected finite, ordered part bounds")
    mesh = _primitive(shape)
    if style == "Voxel" and shape != "box":
        # Use the same solid voxelizer as the DCC exporter. A bounded cell
        # count keeps detail even on narrow parts and caps the cost per part.
        cells = np.clip(np.rint((hi - lo) / .045), 7, 18)
        mesh.vertices = _unit(mesh) * cells
        mesh = _closed_blocks([("part", mesh, "#ffffff")], 1.)[0][1]
    t = _unit(mesh)
    mesh.vertices = lo * (1 - t) + hi * t
    # Both Blender and the game mesh store 32-bit positions.
    triangles = mesh.triangles.astype("f4").astype(float)
    if not mesh.is_volume or np.any(tm.triangles.area(triangles) <= 0):
        raise ValueError("Degenerate replacement geometry")
    return mesh
