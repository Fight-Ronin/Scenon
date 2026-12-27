"""Run in Blender background mode. Only import the GLBs just built by Studio."""
import json
from pathlib import Path
import sys


def convert(folder):
    import bpy

    info = json.loads((folder / "asset.json").read_text())
    for style, data in info["styles"].items():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        scene = bpy.context.scene
        scene.unit_settings.system = "METRIC"
        scene.name = style
        bpy.context.preferences.filepaths.save_version = 0
        bpy.ops.import_scene.gltf(filepath=str(folder / (style + ".glb")), import_shading="FLAT")
        root = scene.objects[info["id"]]
        if {child.name for child in root.children} != {part["name"] for part in data["parts"]}:
            raise ValueError("Blender import changed the part hierarchy")
        collection = bpy.data.collections.new(info["id"] + " " + style)
        scene.collection.children.link(collection)
        for obj in list(scene.objects):
            for old in list(obj.users_collection):
                old.objects.unlink(obj)
            collection.objects.link(obj)
        collection.asset_mark()
        scale = max(data["dimensions"])
        root.empty_display_size = .12 * scale
        bpy.ops.object.select_all(action="DESELECT")
        root.select_set(True)
        bpy.context.view_layer.objects.active = root
        for area in bpy.context.screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.shading.color_type = "MATERIAL"
                space.region_3d.view_location = (0, 0, data["dimensions"][1] * .5)
                space.region_3d.view_distance = scale * 2
        bpy.ops.wm.save_as_mainfile(filepath=str(folder / (style + ".blend")))


if __name__ == "__main__":
    convert(Path(sys.argv[-1]))
