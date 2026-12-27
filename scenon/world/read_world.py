"""Blender helper. Export evaluated parts and editable instance poses in glTF coordinates."""
import json
from pathlib import Path
import sys

import numpy as np


# Inverse of glTF import's positive 90-degree rotation about X.
Y_UP = np.eye(4)[[0, 2, 1, 3]]
Y_UP[2, 1] = -1


def _pose(root, pivot):
    matrix = Y_UP @ np.array(root.matrix_world) @ Y_UP.T
    rot = matrix[:3, :3]
    if (not np.isfinite(matrix).all() or not np.isfinite(pivot).all()
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5, rtol=0)
            or np.linalg.det(rot) < 0 or not np.allclose(rot[:, 1], [0, 1, 0], atol=1e-5, rtol=0)):
        raise ValueError(f"{root.name}: keep instance roots upright and unscaled. Edit the child meshes instead.")
    matrix[:3, 3] -= rot @ pivot
    return matrix.tolist()


def _relative(obj, root, deps):
    # Compose parent-relative transforms to avoid losing submillimetre precision
    # by subtracting world positions, especially on translated voxel assets.
    matrix = Y_UP.copy()
    chain = []
    while obj != root:
        chain.append(obj.evaluated_get(deps))
        obj = obj.parent
    for node in reversed(chain):
        matrix = matrix @ np.array(node.matrix_parent_inverse) @ np.array(node.matrix_basis)
    return matrix


def _parts(root, objects, deps, pivot, style, output, color):
    arrays, names, colors = {}, [], []
    remaining = 500_000
    for obj in sorted(objects, key=lambda o: (o.get("part_label", o.name), o.name)):
        evaluated = obj.evaluated_get(deps)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            count = len(mesh.loop_triangles)
            remaining -= count
            if not count or remaining < 0 or len(mesh.vertices) > 2_000_000:
                raise ValueError(f"{obj.name}: missing or excessive geometry")
            xyz = np.empty((len(mesh.vertices), 3), np.float32)
            faces = np.empty((count, 3), np.int32)
            slots = np.empty(count, np.int32)
            mesh.vertices.foreach_get("co", xyz.ravel())
            mesh.loop_triangles.foreach_get("vertices", faces.ravel())
            mesh.loop_triangles.foreach_get("material_index", slots)
            matrix = _relative(obj, root, deps)
            xyz = xyz @ matrix[:3, :3].T + matrix[:3, 3] + pivot
            if not np.isfinite(xyz).all() or np.max(np.abs(xyz)) > 1e5:
                raise ValueError(f"{obj.name}: invalid vertices")
            if np.linalg.det(matrix[:3, :3]) < 0:
                faces = faces[:, ::-1]
            indices = np.unique(slots)
            if len(names) + len(indices) > 4096:
                raise ValueError(f"{root.name}: too many mesh parts")
            label = obj.get("part_label", obj.name)
            for slot in indices:
                if not 0 <= slot < len(evaluated.material_slots):
                    raise ValueError(f"{obj.name}: missing material")
                vertices, compact = np.unique(faces[slots == slot].ravel(), return_inverse=True)
                arrays[f"v{len(names)}"] = xyz[vertices]
                arrays[f"f{len(names)}"] = compact.reshape(-1, 3)
                names.append(label if len(indices) == 1 else f"{label} / {slot}")
                colors.append(color(evaluated.material_slots[slot].material))
        finally:
            evaluated.to_mesh_clear()
    if not names:
        raise ValueError(f"{root.name}: missing mesh children. Delete the entire hierarchy to remove a prop.")
    np.savez(output, style=style, names=names, colors=colors, **arrays)


def extract(path, dest):
    import bpy

    if not __package__:
        # Blender runs this file directly with its own Python interpreter.
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from scenon.world.blender.read_blend import _color

    bpy.ops.wm.open_mainfile(filepath=str(path.resolve(strict=True)), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    style = scene.get("scenon_style")
    if (scene.get("scenon_format") != "scenon.world.v1" or style not in ("LowPoly", "Voxel")
            or style != scene.name or not scene.get("scenon_id") or scene.unit_settings.scale_length != 1):
        raise ValueError("Use an exported Scenon room with its original style, identity and metric scale")
    deps = bpy.context.evaluated_depsgraph_get()
    roots = {}
    for obj in scene.objects:
        if obj.type in ("CAMERA", "LIGHT"):
            continue
        if (obj.type not in ("MESH", "EMPTY") or obj.instance_type != "NONE"
                or obj.constraints or obj.parent_type != "OBJECT"):
            raise ValueError(f"{obj.name}: use static meshes with ordinary object parenting")
        root = obj
        while root.parent:
            root = root.parent
        if obj != root and ("instance_id" in obj or not root.get("movable")):
            raise ValueError(f"{obj.name}: keep exported instance roots separate")
        objects = roots.setdefault(root, [])
        if obj.type == "MESH":
            objects.append(obj)
    if not 1 <= len(roots) <= 2048:
        raise ValueError("Expected 1–2048 instance roots")
    rows = []
    dest.mkdir(parents=True, exist_ok=True)
    for root in sorted(roots, key=lambda o: o.name):
        if (not root.get("instance_id") or not root.get("asset_key") or "movable" not in root
                or root.type != ("EMPTY" if root["movable"] else "MESH")):
            raise ValueError(f"{root.name}: duplicate an exported hierarchy or parent new parts to a movable root")
        pivot = np.array(root["scenon_pivot"], float).reshape(3)
        pose = _pose(root.evaluated_get(deps), pivot)
        filename = f"{len(rows)}.npz"
        _parts(root, roots[root], deps, pivot, style, dest / filename, _color)
        rows.append(dict(id=root["instance_id"], name=root.name, asset=root["asset_key"],
                         movable=bool(root["movable"]), transform=pose, pivot=pivot.tolist(), file=filename))
    doc = dict(style=style, scene_id=scene["scenon_id"], objects=rows)
    (dest / "scene.json").write_text(json.dumps(doc, allow_nan=False))


if __name__ == "__main__":
    try:
        extract(Path(sys.argv[-2]), Path(sys.argv[-1]))
    except Exception as exc:
        print(f"Scenon import error: {exc}", flush=True)
        raise
