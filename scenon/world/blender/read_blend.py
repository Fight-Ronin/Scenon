"""Blender background helper. Return static triangles only from one asset root."""
from pathlib import Path
import sys

import numpy as np


def _color(material):
    if material is None or not material.node_tree:
        raise ValueError("Assign a Principled BSDF material to each face")
    output = material.node_tree.get_output_node("ALL")
    links = output.inputs["Surface"].links if output else ()
    shader = links[0].from_node if links else None
    if (not shader or shader.type != "BSDF_PRINCIPLED" or any(s.is_linked for s in shader.inputs)
            or output.inputs["Displacement"].is_linked or output.inputs["Volume"].is_linked):
        raise ValueError(f"{material.name}: expected a constant Principled BSDF without textures")
    inputs = shader.inputs
    rgb = np.array(inputs["Base Color"].default_value[:3])
    if (not ((0 <= rgb) & (rgb <= 1)).all() or inputs["Alpha"].default_value < 1
            or inputs["Metallic"].default_value or inputs["Transmission Weight"].default_value
            or inputs["Emission Strength"].default_value):
        raise ValueError(f"{material.name}: use an opaque base color without metallic, transmission or emission")
    # The world compiler consumes sRGB bytes and quantizes to linear bytes.
    srgb = np.where(rgb <= .0031308, 12.92*rgb, 1.055*rgb**(1/2.4) - .055)
    return "#" + np.rint(srgb * 255).astype(np.uint8).tobytes().hex()


def extract(uid, output):
    import bpy

    scene = bpy.context.scene
    if scene.name not in ("LowPoly", "Voxel", "VoxelSolid"):
        raise ValueError("Keep the exported scene name LowPoly, Voxel or VoxelSolid")
    root = scene.objects.get(uid)
    if not root or root.type != "EMPTY" or root.parent:
        raise ValueError(f"Expected the exported top-level empty named {uid}")
    deps = bpy.context.evaluated_depsgraph_get()
    root_inverse = np.linalg.inv(np.array(root.evaluated_get(deps).matrix_world))
    arrays, labels, colors = {}, [], []
    remaining = 500_000
    for obj in sorted(root.children_recursive, key=lambda x: x.name):
        if obj.type != "MESH" or obj.name not in scene.objects:
            continue
        evaluated = obj.evaluated_get(deps)
        data = evaluated.to_mesh()
        try:
            data.calc_loop_triangles()
            remaining -= len(data.loop_triangles)
            if remaining < 0 or len(data.vertices) > 2_000_000:
                raise ValueError("Excessive triangle or vertex count")
            if not data.loop_triangles:
                raise ValueError(f"{obj.name}: expected mesh faces")
            xyz = np.empty((len(data.vertices), 3), np.float32)
            faces = np.empty((len(data.loop_triangles), 3), np.int32)
            slots = np.empty(len(faces), np.int32)
            data.vertices.foreach_get("co", xyz.ravel())
            data.loop_triangles.foreach_get("vertices", faces.ravel())
            data.loop_triangles.foreach_get("material_index", slots)
            transform = root_inverse @ np.array(evaluated.matrix_world)
            xyz = (xyz @ transform[:3, :3].T + transform[:3, 3]) * scene.unit_settings.scale_length
            # Blender Z-up to glTF Y-up. Restore winding for mirrored objects.
            xyz = xyz[:, [0, 2, 1]] * [1., 1., -1.]
            if np.linalg.det(transform[:3, :3]) < 0:
                faces = faces[:, ::-1]
            indices = np.unique(slots)
            if len(labels) + len(indices) > 4096:
                raise ValueError("Too many mesh parts")
            for slot in indices:
                if not 0 <= slot < len(evaluated.material_slots):
                    raise ValueError(f"{obj.name}: missing material")
                color = _color(evaluated.material_slots[slot].material)
                vertices, compact = np.unique(faces[slots == slot].ravel(), return_inverse=True)
                arrays[f"v{len(labels)}"] = xyz[vertices]
                arrays[f"f{len(labels)}"] = compact.reshape(-1, 3)
                labels.append(obj.name if len(indices) == 1 else f"{obj.name} / {slot}")
                colors.append(color)
        finally:
            evaluated.to_mesh_clear()
    if not labels:
        raise ValueError(f"No editable mesh children of {uid}")
    style = "LowPoly" if scene.name == "LowPoly" else "Voxel"
    np.savez(output, style=style, names=labels, colors=colors, **arrays)


if __name__ == "__main__":
    try:
        extract(sys.argv[-2], Path(sys.argv[-1]))
    except Exception as exc:
        print(f"Scenon import error: {exc}", flush=True)
        raise
