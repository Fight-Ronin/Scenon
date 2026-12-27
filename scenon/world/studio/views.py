"""Blender background helper. Render unchanged room pairs at supplied glTF poses."""
import json
from math import radians
from pathlib import Path
import sys


def render(folder):
    import bpy
    from mathutils import Vector

    shots = json.loads((folder / "shots.json").read_text(encoding="utf8"))
    revision = None
    for style in ("LowPoly", "Voxel"):
        path = folder.parent / style / "Room.blend"
        if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False):
            raise RuntimeError(f"Could not open {style} room")
        scene = bpy.context.scene
        if (scene.get("scenon_style") != style or not scene.get("scenon_id")
                or revision is not None and revision != scene["scenon_id"]):
            raise ValueError("Review requires both styles from the same room revision")
        revision = scene["scenon_id"]
        scene.render.engine = "BLENDER_WORKBENCH"
        scene.render.resolution_x, scene.render.resolution_y = shots["size"]
        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.view_settings.view_transform = "Standard"
        scene.display.render_aa = "8"
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.studio_light = "paint.sl"
        shading.color_type = "MATERIAL"
        shading.show_cavity = True
        shading.cavity_type = "BOTH"
        shading.show_specular_highlight = False
        camera = bpy.data.cameras.new("Review")
        camera.sensor_fit = "VERTICAL"
        camera.clip_start = .02
        obj = bpy.data.objects.new("Review", camera)
        scene.collection.objects.link(obj)
        scene.camera = obj
        for index, (x, y, z, tx, ty, tz, fov) in enumerate(shots["poses"]):
            obj.location = (x, -z, y)
            obj.rotation_euler = (Vector((tx, -tz, ty)) - obj.location).to_track_quat("-Z", "Y").to_euler()
            camera.angle_y = radians(fov)
            scene.render.filepath = str(folder / f"{style}-{index}.png")
            if "FINISHED" not in bpy.ops.render.render(write_still=True):
                raise RuntimeError(f"Could not render {style} room")


if __name__ == "__main__":
    render(Path(sys.argv[-1]))
