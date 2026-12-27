"""Build one native, metre-scale Room.blend inside Blender from a compiled style."""
import json
import math
from pathlib import Path
import sys


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _load(path):
    import bpy

    if "FINISHED" not in bpy.ops.import_scene.gltf(filepath=str(path), import_shading="FLAT"):
        raise ValueError(f"Blender could not load {path.name}")


def _move(obj, collection):
    for current in list(obj.users_collection):
        current.objects.unlink(obj)
    collection.objects.link(obj)


def _surface(obj, roughness):
    """Translate constant per-face vertex colors into independent editable paints."""
    import bpy

    mesh = obj.data
    attr = mesh.color_attributes.active_color
    if not attr or attr.domain not in ("CORNER", "POINT"):
        raise ValueError(f"{obj.name}: missing surface colors")
    mesh.materials.clear()
    slots = {}
    for face in mesh.polygons:
        index = face.loop_start if attr.domain == "CORNER" else face.vertices[0]
        rgba = tuple(attr.data[index].color)
        if rgba not in slots:
            mat = bpy.data.materials.new(f"{obj.name} / {len(slots) + 1}")
            if mat.node_tree is None:
                mat.use_nodes = True
            inputs = mat.node_tree.nodes["Principled BSDF"].inputs
            inputs["Base Color"].default_value = mat.diffuse_color = rgba
            inputs["Roughness"].default_value = mat.roughness = roughness
            slots[rgba] = len(mesh.materials)
            mesh.materials.append(mat)
        face.material_index = slots[rgba]
    mesh.color_attributes.remove(attr)


def _furniture(scene, path, uid, row, collection):
    from mathutils import Matrix, Vector

    data = _read(path / (uid + ".json"))
    _load(path / (uid + ".glb"))
    root = scene.objects[uid]
    children = [obj for obj in scene.objects if obj.parent == root]
    if root.type != "EMPTY" or root.parent or len(children) != len(data["parts"]):
        raise ValueError(f"{uid}: unexpected part hierarchy")
    pivot = data["pivot"]
    # glTF (x, y, z) -> Blender (x, -z, y). Preserve the inverse for scene edits.
    axis = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
    root.matrix_world = axis @ Matrix(row["transform"]) @ Matrix.Translation(Vector(pivot)) @ axis.transposed()
    root.empty_display_size = .09
    # Blender may suffix an imported label if it matches an existing object.
    # The GLB and its parts list are emitted in the same node order.
    by_name = {child.name: child for child in children}
    if set(by_name) == {part["name"] for part in data["parts"]}:
        children = [by_name[part["name"]] for part in data["parts"]]
    for child, part in zip(children, data["parts"]):
        if child.type != "MESH" or len(child.data.polygons) != part["triangles"]:
            raise ValueError(f"{uid}: mismatched geometry for {part['name']}")
        child["part_label"] = part["name"]
        child.name = uid + " / " + part["name"]
        if child.active_material.users > 1:
            child.active_material = child.active_material.copy()
        # Emission belongs to the instance surface in the design. The editable
        # part stores its opaque base paint, matching the room reader.
        if row.get("emission"):
            nodes = child.active_material.node_tree.nodes
            shader = next(node for node in nodes if node.type == "BSDF_PRINCIPLED")
            shader.inputs["Emission Strength"].default_value = 0.
        _move(child, collection)
    return root, pivot


def _viewport(guide):
    import bpy
    from mathutils import Vector

    for area in bpy.context.screen.areas:
        if area.type != "VIEW_3D":
            continue
        space = area.spaces.active
        space.shading.color_type = "MATERIAL"
        space.overlay.show_extras = False
        space.overlay.show_floor = False
        space.overlay.show_axis_x = space.overlay.show_axis_y = False
        if guide:
            _, x, y, z, tx, ty, tz, fov = guide[0]
            eye, look = Vector((x, -z, y)), Vector((tx, -tz, ty))
            view = space.region_3d
            view.view_location = look
            view.view_rotation = (look - eye).to_track_quat("-Z", "Y")
            view.view_distance = (look - eye).length
            view.view_perspective = "PERSP"
            space.lens = 36 / (1.65 * math.tan(math.radians(fov) / 2))
            space.clip_start = .01


def convert(folder, scene_id=None):
    import bpy

    if folder.name not in ("LowPoly", "Voxel"):
        raise ValueError("Expected a LowPoly or Voxel style folder")
    source = folder.parent / "effective"
    if not source.is_dir():
        source = folder.parent
    rows = _read(folder / "manifest.json")
    parts = folder / "parts"
    items = {path.stem for path in parts.glob("*.json")}
    if not items <= rows.keys() or ((source / "items.json").exists()
                                   and items != set(_read(source / "items.json"))):
        raise ValueError("Movable items do not match the exported parts")

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    scene = bpy.context.scene
    scene.name = scene["scenon_style"] = folder.name
    scene["scenon_format"] = "scenon.world.v1"
    scene["scenon_id"] = scene_id or folder.parent.name
    scene.unit_settings.system = "METRIC"
    _load(folder / "Room.glb")
    if {obj.name for obj in scene.objects if obj.type == "MESH" and not obj.parent} != set(rows):
        raise ValueError("Room instance IDs changed on import")
    furniture = bpy.data.collections.new("Furniture")
    shell = bpy.data.collections.new("Architecture and fixtures")
    scene.collection.children.link(furniture)
    scene.collection.children.link(shell)
    for uid, row in rows.items():
        obj = scene.objects[uid]
        if uid in items:
            bpy.data.objects.remove(obj, do_unlink=True)
            obj, pivot = _furniture(scene, parts, uid, row, furniture)
            _move(obj, furniture)
        else:
            _surface(obj, row.get("roughness", .85))
            pivot = [0., 0., 0.]
            _move(obj, shell)
        obj["instance_id"] = uid
        obj["asset_key"] = row["asset"]
        obj["scenon_pivot"] = pivot
        obj["movable"] = uid in items

    bpy.context.view_layer.update()
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = None
    guide = source / "guide.json"
    _viewport(_read(guide) if guide.exists() else [])
    dest = folder / "Room.blend"
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(dest), compress=True):
        raise RuntimeError("Blender could not save Room.blend")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    convert(Path(args[0]).resolve(), *args[1:])
