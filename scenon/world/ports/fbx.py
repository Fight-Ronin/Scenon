"""Headless Blender FBX handoff. Reimport each file and compare its world geometry and palette."""
import json
from pathlib import Path
import sys

import numpy as np


def snapshot(obj):
    mesh = obj.data
    assert len(mesh.loops) == 3 * len(mesh.polygons)
    ids = np.empty(len(mesh.loops), np.int32)
    mesh.loops.foreach_get("vertex_index", ids)
    xyz = np.empty(len(mesh.vertices)*3, np.float32)
    mesh.vertices.foreach_get("co", xyz)
    matrix = np.array(obj.matrix_world)
    points = xyz.reshape(-1, 3)[ids] @ matrix[:3,:3].T + matrix[:3,3]
    color = mesh.color_attributes.active_color
    assert color, obj.name
    rgb = np.empty(len(color.data)*4, np.float32)
    color.data.foreach_get("color", rgb)
    rgb = rgb.reshape(-1,4)
    rgb = rgb[ids] if color.domain == "POINT" else rgb
    return points, np.rint(rgb[:,:3]*255).astype(int), matrix


def meshes():
    import bpy

    return {o.name: o for o in bpy.context.scene.objects if o.type == "MESH"}


def convert(source, dest):
    import bpy
    from mathutils import Matrix

    rows = json.loads((source/"manifest.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    report = dict(objects=[], max_position_error_m=0., max_color_error=0)
    for file, proxy in (("Room",False), ("Colliders",True)):
        names = {k for k,v in rows.items() if v.get("original_collision")} if proxy else set(rows)
        if not names:
            continue
        bpy.ops.wm.read_factory_settings(use_empty=True)
        path = source / ("Room.collision.glb" if proxy else "Room.glb")
        bpy.ops.import_scene.gltf(filepath=str(path), import_shading="FLAT")
        assert set(meshes()) == names, path
        source_data = {}
        paints = {}
        # Blender space X,Y,Z = glTF X,-Z,Y
        basis = Matrix(((1.,0.,0.,0.), (0.,0.,-1.,0.), (0.,1.,0.,0.), (0.,0.,0.,1.)))
        for uid,obj in meshes().items():
            row = rows[uid]
            pose = basis @ Matrix(row["transform"]) @ basis.inverted()
            if proxy:
                obj.matrix_world = pose
            assert np.allclose(np.array(obj.matrix_world),np.array(pose),atol=.00001), uid
            xyz,rgb,mat = source_data[uid] = snapshot(obj)
            if not proxy:
                assert len(xyz) == row["triangles"] * 3, uid
            assert (rgb.reshape(-1,3,3) == rgb[::3,None,:]).all(), uid
            mesh = obj.data
            mesh.materials.clear()
            slots, indices = np.unique(rgb[::3], axis=0, return_inverse=True)
            palette = []
            for slot in slots:
                key = "Paint_" + bytes(slot.astype("u1")).hex()
                if key not in paints:
                    paint = bpy.data.materials.new(key)
                    paint.diffuse_color = (*map(float,slot/255.),1.)
                    paint.use_nodes = True
                    paint.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = paint.diffuse_color
                    paints[key] = paint
                palette.append(key)
                mesh.materials.append(paints[key])
            mesh.polygons.foreach_set("material_index", indices.astype(np.int32).ravel())
            report["objects"].append(dict(uid=uid, proxy=proxy, palette=palette,
                collision=row.get("collision", True), original=row.get("original_collision",False),
                triangles=len(mesh.polygons), low=xyz.min(0).tolist(), high=xyz.max(0).tolist()))
        target = str(dest/(file+".fbx"))
        bpy.ops.export_scene.fbx(filepath=target,object_types={"MESH"}, bake_anim=False,
                                 apply_scale_options="FBX_SCALE_ALL", colors_type="LINEAR")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=target, colors_type="LINEAR", use_image_search=False)
        assert set(meshes()) == names
        for uid,obj in meshes().items():
            xyz,rgb,mat = source_data[uid]
            points,colors,pose = snapshot(obj)
            assert xyz.shape == points.shape and np.allclose(mat,pose,atol=.00001), uid
            error = abs(xyz-points).max()
            delta = int(abs(rgb-colors).max())
            assert error <= .0001 and delta <= 1, (uid,error,delta)
            report["max_position_error_m"] = max(report["max_position_error_m"],float(error))
            report["max_color_error"] = max(report["max_color_error"],delta)
            expected = np.array([tuple(bytes.fromhex(m.name.removeprefix("Paint_"))) for m in obj.data.materials])
            index = np.empty(len(obj.data.polygons),np.int32)
            obj.data.polygons.foreach_get("material_index",index)
            assert (expected[index]==rgb[::3]).all(),uid
    (dest/"checks.json").write_text(json.dumps(report,indent=2))
    print("BLENDER OK",source,len(rows),len(report["objects"])-len(rows),flush=True)


if __name__ == "__main__":
    source, out = map(lambda s: Path(s).resolve(),sys.argv[sys.argv.index("--")+1:])
    rooms = [p.parent for p in sorted(source.rglob("manifest.json")) if (p.parent/"Room.glb").is_file()]
    if not rooms:
        raise ValueError("Missing Room.glb and manifest.json")
    for room in rooms:
        convert(room, out / room.relative_to(source))
