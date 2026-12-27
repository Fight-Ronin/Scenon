"""Blender helper to inspect one paired furniture item without exposing the room."""
from itertools import product
from math import cos, radians, sin
from pathlib import Path
import sys

import numpy as np


VIEWS = (("front", 0, 9), ("angle", 35, 24), ("side", 90, 11))


def isolate(path, uid, style):
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    source = bpy.context.scene
    roots = [o for o in source.objects if o.get("instance_id") == uid]
    if (source.get("scenon_style") != style or len(roots) != 1
            or roots[0].parent or not roots[0].get("movable")):
        raise ValueError("Select one matching movable instance in each style")
    root = roots[0]
    deps = bpy.context.evaluated_depsgraph_get()
    # Fresh scene and unparented snapshots omit other geometry, compositor,
    # room lights, annotations and any output paths stored in the input.
    scene = bpy.data.scenes.new("Isolated furniture")
    inverse = root.matrix_world.inverted()
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for child in root.children_recursive:
        if child.type != "MESH":
            continue
        evaluated = child.evaluated_get(deps)
        mesh = bpy.data.meshes.new_from_object(evaluated)
        mesh.transform(inverse @ evaluated.matrix_world)
        obj = bpy.data.objects.new(child.name, mesh)
        scene.collection.objects.link(obj)
        for slot, original in zip(obj.material_slots, evaluated.material_slots):
            slot.material = original.material
        xyz = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", xyz.ravel())
        low = np.minimum(low, xyz.min(axis=0))
        high = np.maximum(high, xyz.max(axis=0))
    if not np.all(np.isfinite([low, high])) or not np.all(high > low):
        raise ValueError("No valid furniture volume")
    bpy.context.window.scene = scene
    return scene, low, high


def render(folder, uid, style):
    import bpy
    from mathutils import Vector

    scene, low, high = isolate(folder / f"{style}.blend", uid, style)
    scene.world = bpy.data.worlds.new("Neutral")
    scene.world.color = (.75, .76, .74)
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x, scene.render.resolution_y = 600, 500
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.studio_light = "paint.sl"
    shading.color_type = "MATERIAL"
    shading.show_cavity = True
    shading.cavity_type = "BOTH"
    shading.cavity_ridge_factor = .7
    shading.cavity_valley_factor = .85
    shading.curvature_ridge_factor = .4
    shading.curvature_valley_factor = .45
    shading.show_specular_highlight = False
    scene.display.render_aa = "8"
    scene.display.matcap_ssao_distance = .2
    scene.display.matcap_ssao_samples = 16
    camera = bpy.data.cameras.new("Inspection")
    camera.type = "ORTHO"
    camera.sensor_fit = "HORIZONTAL"
    cam = bpy.data.objects.new("Inspection", camera)
    scene.collection.objects.link(cam)
    scene.camera = cam
    # Fit the invariant local envelope, so local repairs never change framing.
    center = Vector((low + high) / 2)
    corners = [Vector(c) - center for c in product(*zip(low, high))]
    radius = max(c.length for c in corners)
    camera.clip_start = radius * .01
    camera.clip_end = radius * 6
    for name, yaw, pitch in VIEWS:
        a, b = radians(yaw), radians(pitch)
        # glTF +Z front and +Y up become Blender -Y and +Z.
        direction = Vector((sin(a)*cos(b), -cos(a)*cos(b), sin(b)))
        rotation = (-direction).to_track_quat("-Z", "Y")
        cam.rotation_euler = rotation.to_euler()
        cam.location = center + direction * (3 * radius)
        size = np.ptp([rotation.inverted() @ c for c in corners], axis=0)
        camera.ortho_scale = max(size[0], size[1] * 600/500) * 1.08
        scene.render.filepath = str(folder / f"{style}-{name}.png")
        if "FINISHED" not in bpy.ops.render.render(write_still=True):
            raise RuntimeError("Workbench failed to render furniture")


if __name__ == "__main__":
    directory, key = sys.argv[sys.argv.index("--") + 1:]
    for variant in ("LowPoly", "Voxel"):
        render(Path(directory).resolve(), key, variant)
