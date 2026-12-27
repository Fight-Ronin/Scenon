"""Stage one compiler-produced asset, then replace only its movable root's parts."""
import bpy


def root_of(obj):
    while obj and obj.parent:
        obj = obj.parent
    if obj and obj.type == "EMPTY" and obj.get("movable") and obj.get("instance_id"):
        return obj
    return None


def _discard(objects):
    """Release only the discarded hierarchy's unreferenced local data."""
    meshes = {obj.data for obj in objects if obj.type == "MESH"}
    paints = {slot.material for obj in objects for slot in obj.material_slots if slot.material}
    for obj in objects:
        bpy.data.objects.remove(obj, do_unlink=True)
    for ids, blocks in ((meshes, bpy.data.meshes), (paints, bpy.data.materials)):
        for item in ids:
            if not item.library and not item.users:
                blocks.remove(item)


def _stage(context, source, meta, uid, root, existing):
    result = bpy.ops.import_scene.gltf(
        filepath=str(source), import_shading="FLAT", import_select_created_objects=False,
        import_scene_as_collection=False, import_scene_extras=False)
    if "FINISHED" not in result:
        raise ValueError("Could not load regenerated mesh")
    fresh = [obj for obj in context.scene.objects if obj not in existing]
    parents = [o for o in fresh if not o.parent]
    rows = meta["parts"]
    if len(parents) != 1 or parents[0].type != "EMPTY" or not rows or len(fresh) != len(rows) + 1:
        raise ValueError("Unexpected replacement hierarchy")
    donor = parents[0]
    if donor.name != uid and not donor.name.startswith(uid + "."):
        raise ValueError("Regenerated asset has a different identity")
    # The GLB writer emits parts in metadata order. Blender may append suffixes
    # to colliding object names, so recover labels from the original rows.
    parts = [obj for obj in fresh if obj != donor]
    collections = root.users_collection
    for obj, row in zip(parts, rows):
        if (obj.parent != donor or obj.type != "MESH" or not obj.active_material
                or len(obj.data.polygons) != row["triangles"]):
            raise ValueError(f"Invalid regenerated part: {row['name']}")
        if obj.active_material.users > 1:
            obj.active_material = obj.active_material.copy()
        # Keep emission on the instance rather than baking it into the paint.
        shader = next(n for n in obj.active_material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Emission Strength"].default_value = 0.
        obj["part_label"] = row["name"]
        obj.parent = root
        for collection in collections:
            if collection not in obj.users_collection:
                collection.objects.link(obj)
        for old in list(obj.users_collection):
            if old not in collections:
                old.objects.unlink(obj)
    bpy.data.objects.remove(donor, do_unlink=True)
    return parts


def apply(context, source, meta, uid):
    """Called from an undoable Object Mode operator. Preserve the world anchor."""
    active = context.active_object
    root = root_of(active)
    if context.mode != "OBJECT" or not root or root["instance_id"] != uid:
        raise ValueError("Select the original movable item in Object Mode")
    old = list(root.children_recursive)
    if any(obj.type != "MESH" or "instance_id" in obj for obj in old):
        raise ValueError("Expected only mesh parts under this item")
    if any(obj.library or obj.users_scene != (context.scene,) for obj in [root, *old]):
        raise ValueError("Make this hierarchy local to one scene before regenerating")
    selected = {obj.get("part_label", obj.name) for obj in old if obj.select_get()}
    focus = active.get("part_label", active.name) if active != root else None
    original = set(bpy.data.objects)
    try:
        parts = _stage(context, source, meta, uid, root, original)
    except Exception:
        _discard(set(bpy.data.objects) - original)
        raise

    # Both the old and new children are ground-centred relative to their root.
    # The existing root carries scene identity, pivot and any pending pose edit.
    _discard(old)
    current = root
    for obj in parts:
        label = obj["part_label"]
        obj.name = uid + " / " + label
        if label == focus:
            current = obj
    context.view_layer.update()
    for obj in parts:
        if obj["part_label"] in selected:
            obj.select_set(True)
    context.view_layer.objects.active = current
    current.select_set(True)
    return len(parts)
