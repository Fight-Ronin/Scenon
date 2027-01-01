"""Closed heightfield solids shared by Creation and native World styles."""
import numpy as np
import trimesh as tm


def _numbers(values, lengths, field):
    if (not isinstance(values, (list, tuple)) or len(values) not in lengths
            or any(isinstance(v, bool) or not isinstance(v, (float, int, np.integer, np.floating)) for v in values)):
        raise ValueError(f"invalid terrain {field}")
    try:
        result = np.asarray(values, dtype=float)
    except OverflowError as exc:
        raise ValueError(f"invalid terrain {field}") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"non-finite terrain {field}")
    return result


def validate_origin(at):
    origin = _numbers(at, (3,), "at")
    if np.any(np.abs(origin) > 1000):
        raise ValueError("terrain at must be in [-1000, 1000]")
    return origin


def validate_transform(at, rot):
    """Check an enclosing or local terrain transform before reducing Euler angles."""
    origin = validate_origin(at)
    angles = _numbers(rot, (3,), "rot")
    if np.any(np.abs(angles) > 3600):
        raise ValueError("terrain rotation must be in [-3600, 3600] degrees")
    return origin, angles


def validate_instance(instance):
    return validate_transform(instance.get("at", [0]*3), [0, instance.get("yaw", 0), 0])


def validate_part(part, *, world=False):
    """Validate the common geometry contract before a compiler changes coordinate frames."""
    allowed = {"op", "at", "rot", "size", "heights", "color"}
    allowed.update({"name", "repeat", "cut"} if world else {"family", "material_id"})
    if unknown := part.keys() - allowed:
        raise ValueError(f"unexpected terrain fields {sorted(unknown)}")
    if part.get("cut"):
        raise ValueError("Boolean cuts on terrain are unsupported")
    origin, _ = validate_transform(part.get("at", [0]*3), part.get("rot", [0]*3))
    if world and isinstance(repeat := part.get("repeat"), dict):
        validate_transform(repeat.get("step", [0]*3), [0, repeat.get("turn", 0), 0])
    return _parameters(origin, part.get("size"), part.get("heights"))


def check_precision(triangles):
    """Verify the geometry that will survive the GLB position accessor."""
    tri = np.asarray(triangles, dtype="f4").astype(float).reshape(-1, 3, 3)
    if not np.isfinite(tri).all() or np.any(tm.triangles.area(tri) <= 0):
        raise ValueError("Degenerate float32 terrain triangles")


def _parameters(origin, size, heights):
    """Rows advance along +Z, columns along +X. The bottom shares the skirt rim."""
    dims = _numbers(size, (2, 3), "size")
    sx, sz = dims[0], dims[-1]
    depth = dims[1] if len(dims) == 3 else .2
    if not (.2 <= sx <= 200 and .2 <= sz <= 200 and .05 <= depth <= 20):
        raise ValueError("terrain size or thickness out of range")
    if not isinstance(heights, (list, tuple)) or not 2 <= len(heights) <= 65:
        raise ValueError("terrain heights must have 2 to 65 rows")
    cols = len(_numbers(heights[0], range(2, 66), "heights"))
    y = np.stack([_numbers(row, (cols,), "heights") for row in heights])
    if np.abs(y).max() > 50:
        raise ValueError("terrain heights must be in [-50, 50]")

    return origin, sx, sz, depth, y


def terrain(at, size, heights):
    """Build an indexed solid with a shared skirt rim."""
    origin, sx, sz, depth, y = _parameters(validate_origin(at), size, heights)
    cols = y.shape[1]
    x, z = np.meshgrid(np.linspace(-sx/2, sx/2, cols), np.linspace(-sz/2, sz/2, len(y)))
    top = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    grid = np.arange(y.size).reshape(y.shape)
    a = grid[:-1, :-1].ravel()
    b = a + cols + 1
    faces = np.vstack((np.c_[a, a+cols, b], np.c_[a, b, a+1]))
    rim = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    base = top[rim].copy()
    base[:, 1] = y.min() - depth
    vertices = np.vstack((top, base, [0., base[0, 1], 0.])) + origin
    i = y.size + np.arange(len(rim))
    j, nxt = np.roll(i, -1), np.roll(rim, -1)
    faces = np.vstack((faces, np.c_[rim, nxt, j], np.c_[rim, j, i], np.c_[i, j, np.full_like(i, i[-1]+1)]))
    check_precision(vertices[faces])
    return tm.Trimesh(vertices, faces, process=False, metadata={"terrain": True})


def terrain_uv(points):
    """World XZ, switching to a vertical chart on skirts to keep tangents defined."""
    triangles = np.asarray(points).reshape(-1, 3, 3)
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    # A single horizontal tangent per skirt plane. Quantization makes the
    # chart identical across both triangles, including diagonal (45°) sides.
    normals = tm.unitize(normals)
    vertical = np.abs(normals[:, 1]) < 1e-4
    uv = triangles[:, :, ::2].copy()
    tangent = tm.unitize(normals[vertical][:, [2, 0]] * [1, -1]).round(8)
    uv[vertical, :, 0] = np.einsum("ijk,ik->ij", uv[vertical], tangent)
    uv[vertical, :, 1] = -triangles[vertical, :, 1]
    return uv.reshape(-1, 2)


def map_painted_terrain(mesh, points):
    """Attach metre-scale UVs to the unmerged vertex-colour export."""
    check_precision(mesh.triangles)
    check_precision(points)
    colors = mesh.visual.vertex_colors.copy()
    mesh.visual = tm.visual.TextureVisuals(uv=terrain_uv(points)*[1, -1]+[0, 1],
                                          material=tm.visual.material.PBRMaterial())
    mesh.visual.vertex_attributes["color"] = colors
