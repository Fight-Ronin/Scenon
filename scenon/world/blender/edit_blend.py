"""Blender background helper. Only bounded, validated data operations on copies."""
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    # Blender runs this file directly with its own Python interpreter.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scenon.world.blender.read_blend import _color
from scenon.world.read_world import _relative, _parts, Y_UP


def _paint(obj, color):
    mat = obj.active_material.copy()
    _color(mat)
    rgb = np.frombuffer(bytes.fromhex(color[1:]),dtype=np.uint8)/255.
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    out = mat.node_tree.get_output_node("ALL")
    shader = out.inputs["Surface"].links[0].from_node
    shader.inputs["Base Color"].default_value = mat.diffuse_color = (*linear, 1.)
    obj.active_material = mat


def _target(path, uid):
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(path),load_ui=False,use_scripts=False)
    roots = [o for o in bpy.context.scene.objects if o.get("instance_id")==uid]
    if len(roots)!=1 or not roots[0].get("movable"):
        raise ValueError("Select one unique movable hierarchy")
    root = roots[0]
    children = sorted((o for o in root.children_recursive if o.type=="MESH"),
                      key=lambda o:(o.get("part_label",o.name),o.name))
    return root,children


def _rebuild(root, children, pivot, cat, spec, file):
    import bpy

    # Never globally unlink an artist's shared object or detach its descendants.
    for i in spec["remove"]:
        obj = children[i]
        if (obj.parent != root or obj.children or obj.library or obj.modifiers
                or len(obj.users_scene)!=1 or len(obj.users_collection)!=1
                or obj.data.shape_keys or obj.get("part_label",obj.name)!=cat[i]["name"]):
            raise ValueError(f"{obj.name}: only local static leaf parts can be replaced")
    with np.load(file,allow_pickle=False) as data:
        for k,name in enumerate(spec["added"]):
            vertices = data[f"v{k}"]
            center = (vertices.min(0)+vertices.max(0))/2
            mesh = bpy.data.meshes.new(name)
            mesh.from_pydata(((vertices-center) @ Y_UP[:3,:3]).tolist(), [], data[f"f{k}"].tolist())
            mesh.update()
            obj = bpy.data.objects.new(root.name+" / "+name,mesh)
            obj["part_label"] = name
            root.users_collection[0].objects.link(obj)
            obj.parent = root
            obj.location = (center-pivot) @ Y_UP[:3,:3]
            mesh.materials.append(children[0].active_material)
            _paint(obj,str(data["colors"][k]))
    for i in spec["remove"]:
        bpy.data.objects.remove(children[i],do_unlink=True)


def build(folder, job):
    import bpy
    from mathutils import Matrix

    for index, candidate in enumerate(job["candidates"]):
        dest = folder/("A","B")[index]
        dest.mkdir()
        for style, spec in candidate["styles"].items():
            root, children = _target(job["sources"][style],job["uid"])
            pivot = np.array(root["scenon_pivot"])
            cat = job["catalogs"][style]
            if len(children)!=len(cat):
                raise ValueError("Agent editing requires one paint slot per mesh")
            deps = bpy.context.evaluated_depsgraph_get()
            if "remove" in spec:
                _rebuild(root, children, pivot, cat, spec, folder/f"{index}-{style}.npz")
            for op in spec.get("ops",[]):
                for i in op["ids"]:
                    obj = children[i]
                    if (obj.get("part_label",obj.name)!=cat[i]["name"] or len(obj.material_slots)!=1
                            or obj.library or len(obj.users_scene)!=1 or obj.modifiers or obj.data.shape_keys):
                        raise ValueError(f"{obj.name}: needs a local static single-paint mesh")
                    if obj.data.users>1:
                        obj.data = obj.data.copy()
                    if "scale" in op:
                        # Scale in furniture axes, then return to the part's native axes.
                        trans = _relative(obj,root,deps)
                        trans[:3,3] += pivot
                        xyz = np.empty((len(obj.data.vertices),3),np.float32)
                        obj.data.vertices.foreach_get('co',xyz.ravel())
                        points = xyz @ trans[:3,:3].T + trans[:3,3]
                        pin = points.min(0)+np.ptp(points,axis=0)*op["anchor"]
                        change = np.diag([*op["scale"],1.])
                        change[:3,3] = pin*(1-np.array(op["scale"]))
                        obj.data.transform(Matrix(np.linalg.inv(trans) @ change @ trans))
                        obj.data.update()
                    if "color" in op:
                        _paint(obj,op["color"])
            bpy.context.view_layer.update()
            file = dest/(style+".blend")
            bpy.ops.wm.save_as_mainfile(filepath=str(file),compress=True,copy=True)
            root, children = _target(file,job["uid"])
            _parts(root,children,bpy.context.evaluated_depsgraph_get(),pivot,style,
                   dest/(str(["LowPoly","Voxel"].index(style))+".npz"),_color)


if __name__=="__main__":
    directory = Path(sys.argv[-1])
    build(directory,json.loads((directory/"instructions.json").read_text()))
