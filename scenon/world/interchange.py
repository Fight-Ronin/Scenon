"""Extract one movable item as a pair of independent, editable DCC assets."""
from pathlib import Path
import subprocess

import numpy as np
import trimesh as tm

from scenon.core.json_io import read, write
from . import world
from .validation import validate


def _material(color, surface):
    # Match the compiler's quantized linear vertex colors, but expose PBR slots.
    rgb = np.frombuffer(bytes.fromhex(color[1:]), dtype=np.uint8)
    linear = tm.visual.color.srgb_to_linear(rgb)
    mat = tm.visual.material.PBRMaterial(
        name="Paint " + color,
        baseColorFactor=np.r_[linear, 1.],
        metallicFactor=0.,
        roughnessFactor=float(surface.get("roughness", .85)),
    )
    if "emission" in surface:
        emit = bytes.fromhex(surface["emission"].lstrip("#"))
        mat.emissiveFactor = tm.visual.color.srgb_to_linear(np.frombuffer(emit, dtype=np.uint8))
    return mat


def _closed_mesh(quads, cells, shape):
    """Weld a fan at a time: edge/corner contacts are not solid connections."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Each occupied cell owns a quad for each empty or foreign neighbour.
    # Pair opposite directed half-edges. With four incident quads at a grid
    # edge, sorting by cell keeps the two diagonally touching solids apart.
    points = np.ravel_multi_index(quads.transpose(2, 0, 1), shape).ravel()
    start = np.arange(len(points))
    end = start - start % 4 + (start + 1) % 4
    lo = np.minimum(points, points[end])
    hi = np.maximum(points, points[end])
    order = np.lexsort((np.repeat(cells, 4), hi, lo))
    a, b = order[::2], order[1::2]
    links = coo_matrix((np.ones(len(a) * 2), (np.r_[a, b], np.r_[end[b], end[a]])),
                       shape=(len(points),) * 2)
    n, corners = connected_components(links, directed=False)
    vertices = np.empty((n, 3), dtype=float)
    vertices[corners] = quads.reshape(-1, 3)
    # A tunnel can reconnect the two fans at BOTH ends of a contact.
    # Triangle formats cannot store two distinct edges with the same vertex
    # indices. Give the second edge its own midpoint in both incident faces.
    u, v = corners[a], corners[b]
    doubled = np.flatnonzero((np.diff(np.minimum(u, v)) == 0)
                             & (np.diff(np.maximum(u, v)) == 0)) + 1
    faces = corners.reshape(-1, 4)[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    if len(doubled):
        midpoint = {}
        for i, pair in enumerate(doubled):
            midpoint[a[pair]] = midpoint[b[pair]] = n + i
        touched = np.unique(np.array(list(midpoint)) // 4)
        mids = (vertices[u[doubled]] + vertices[v[doubled]]) / 2
        vertices = np.vstack([vertices, mids, quads[touched].mean(axis=1)])
        fan = []
        for i, quad in enumerate(touched):
            center = n + len(doubled) + i
            for edge in range(4 * quad, 4 * quad + 4):
                left, right = corners[edge], corners[end[edge]]
                if edge in midpoint:
                    fan.append((center, left, midpoint[edge]))
                    left = midpoint[edge]
                fan.append((center, left, right))
        faces = np.vstack([np.delete(faces, np.r_[2*touched, 2*touched+1], axis=0), fan])
    return tm.Trimesh(vertices, faces, process=False)


def _closed_blocks(pieces, pitch):
    """Voxel edit companion. Close each owner's exposed *and* contact faces."""
    from .voxel import _grid

    grid, origin = _grid(pieces, pitch)
    padded = np.pad(grid, 1)
    owners, quads, cells = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            neighbor = [slice(1, -1)] * 3
            neighbor[axis] = slice(2, None) if sign == 1 else slice(None, -2)
            xyz = np.argwhere((grid > 0) & (grid != padded[tuple(neighbor)]))
            q = np.repeat(xyz[:, None, :], 4, axis=1)
            q[:, :, axis] += int(sign > 0)
            q[:, 1:3, (axis + sign) % 3] += 1
            q[:, 2:, (axis - sign) % 3] += 1
            quads.append(q)
            owners.append(grid[tuple(xyz.T)])
            cells.append(np.ravel_multi_index(xyz.T, grid.shape))
    owners, cells, quads = np.concatenate(owners), np.concatenate(cells), np.vstack(quads)
    result = []
    for i, (label, _, color) in enumerate(pieces, 1):
        ids = np.where(owners == i)[0]
        if len(ids):
            mesh = _closed_mesh(quads[ids], cells[ids], np.array(grid.shape) + 1)
            mesh.vertices = (mesh.vertices + origin) * pitch
            result.append((label, mesh, color))
    return result


def _export_glb(asset, uid, path):
    # Attach operation names before expansion so buried voxel parts don't
    # renumber all subsequent repeated elements.
    source = dict(asset, parts=[dict(p, name=p.get("name", f"{p['op']}_{i:03d}"))
                                for i, p in enumerate(asset["parts"], 1)])
    solid = path.stem == "VoxelSolid"
    pieces = world.parts(source, None, path.stem != "LowPoly",
                         voxelize=_closed_blocks if solid else world.blocks)
    lo, hi = world._bounds(pieces)
    pivot = (hi + lo) / 2
    pivot[1] = lo[1]
    scene = tm.Scene()
    scene.graph.update(frame_to=uid, matrix=np.eye(4))
    rows = []
    imported = ("LowPoly" if path.stem == "LowPoly" else "Voxel") in asset.get("blender", {})
    # Keep child names stable over repeated Blender visits. Multi-material
    # splits may require fresh prefixes if their labels collide or truncate.
    labels = {label for label, _, _ in pieces}
    keep = (imported and len(labels) == len(pieces) and not labels.intersection({uid, "world"})
            and all(len(label.encode()) <= 63 for label in labels))
    for i, (label, mesh, color) in enumerate(pieces, 1):
        name = label if keep else f"{i:04d} {label}".encode()[:63].decode(errors="ignore")
        center = mesh.bounds.mean(axis=0)
        mesh.apply_translation(-center)
        if not solid and not imported:
            mesh.merge_vertices(merge_norm=True, merge_tex=True, digits_vertex=12)
        material = _material(color, asset.get("surface", {}))
        mesh.visual = tm.visual.TextureVisuals(material=material)
        transform = tm.transformations.translation_matrix(center - pivot)
        scene.add_geometry(mesh, node_name=name, geom_name=name, parent_node_name=uid,
                           transform=transform)
        rows.append(dict(name=name, color=color, triangles=len(mesh.faces)))
    # Omit smooth normals. glTF viewers use flat face normals in their absence.
    scene.export(path, include_normals=False)
    return dict(dimensions=(hi - lo).tolist(), pivot=pivot.tolist(), parts=rows)


def export_asset(doc, uid, dest: Path, *, blender=None):
    """Write a ground-centred GLB per style and optional native Blender files.

    To recover room coordinates, first add the style pivot, then apply the
    instance yaw and translation. Voxel parts contain only exposed surfaces.
    VoxelSolid adds internal contact faces for independent editing.
    """
    validate(doc)
    if uid not in doc["items"]:
        raise ValueError("Select a movable item to export")
    node = next(n for n in doc["room"]["instances"] if n["id"] == uid)
    asset = doc["room"]["assets"][node["asset"]]
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError("Choose an empty asset folder")
    styles = {s: _export_glb(asset, uid, dest / f"{s}.glb") for s in (*world.STYLES, "VoxelSolid")}
    manifest = dict(id=uid, instance=node, units="metres", up="Y", styles=styles,
                    surface=asset.get("surface", {}))
    write(dest / "asset.json", manifest)
    if blender:
        script = Path(__file__).parent / "blender" / "blend_asset.py"
        proc = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                               "--python-exit-code", "1", "--python", script, "--", dest],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        if proc.returncode or not all((dest / f"{s}.blend").is_file() for s in styles):
            raise RuntimeError("Blender conversion failed. " + proc.stdout[-800:].decode(errors="replace"))
    return manifest


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path, help="Effective design.json")
    parser.add_argument("uid", help="Movable instance ID")
    parser.add_argument("output", type=Path, help="New or empty output directory")
    parser.add_argument("--blender", type=Path, help="Blender executable for optional native files")
    args = parser.parse_args()
    export_asset(read(args.design), args.uid, args.output, blender=args.blender)
