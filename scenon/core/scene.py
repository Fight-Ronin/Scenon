"""Editable scene shared by World and Creation. All poses are Y-up, in metres."""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np
import trimesh as tm

from .glb import accessor_layout, load_glb, save_glb, view_bounds
from .json_io import read


def _read_glb(path, *, geometry_only=False, retain_source=False):
    """Read visible nodes in GLB order, retaining their original editable root IDs."""
    # Check embedded resources and byte ranges before handing the file to Trimesh.
    doc, binary = load_glb(path)
    for i in range(len(doc.get("bufferViews", []))):
        view_bounds(doc, binary, i)
    for i in range(len(doc.get("accessors", []))):
        accessor_layout(doc, binary, i)
    source = (doc, binary) if retain_source else None
    del binary
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    # Older exporters include an explicit world node. Trimesh may rename it
    # to world_1 when creating its own base frame. Keep the actual edit IDs.
    wrapper = False
    if len(roots) == 1:
        root = doc["nodes"][roots[0]]
        wrapper = root.get("name") == "world" and "mesh" not in root
        if wrapper:
            roots = root.get("children", [])
    names = [doc["nodes"][i].get("name", "") for i in roots]
    if not all(n.strip() for n in names) or len(names) != len(set(names)):
        raise ValueError("top-level nodes need unique, explicit group IDs")
    names = set(names)
    scene = tm.load_scene(path, process=False, skip_materials=geometry_only)
    parents = scene.graph.transforms.parents
    base = scene.graph.base_frame
    if wrapper:
        children = [child for child, parent in parents.items() if parent == base]
        if len(children) == 1 and children[0] not in names:
            base = children[0]
    nodes = {}
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        if (not isinstance(mesh, tm.Trimesh) or not len(mesh.faces)
                or not np.isfinite(transform).all() or not np.isfinite(mesh.vertices).all()
                or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices)):
            raise ValueError(f"invalid geometry at {node}")
        uid = node
        while parents[uid] != base:
            uid = parents[uid]
        if uid not in names:
            raise ValueError(f"ambiguous group name {uid}")
        nodes[node] = uid, transform, mesh
    return scene, nodes, source


def merge_geometry(meshes):
    """Copy vertices and reindex faces without building a material atlas."""
    vertices, faces = tm.util.append_faces([m.vertices for m in meshes], [m.faces for m in meshes])
    # append_faces may return the original vertex array for a single part.
    if len(meshes) == 1:
        vertices = vertices.copy()
    return tm.Trimesh(vertices=vertices, faces=faces, process=False)


def load_geometry(path, groups=None):
    """Flatten selected GLB groups for visibility tests, retaining per-face ownership.

    Standalone GLBs need no manifest. Bounds and counts cover all groups, even
    when only a subset contributes triangles to the returned mesh.
    """
    _, nodes, _ = _read_glb(Path(path), geometry_only=True)
    meshes = {}
    for node, transform, mesh in nodes.values():
        world = mesh.copy().apply_transform(transform)
        if not np.isfinite(world.vertices).all() or not world.area > 0:
            raise ValueError(f"collapsed or nonfinite geometry in {node}")
        meshes.setdefault(node, []).append(world)
    chosen = sorted(meshes if groups is None else set(groups))
    if not chosen or not meshes.keys() >= set(chosen):
        raise ValueError("expected at least one group and geometry for each requested ID")
    table = {}
    for name, parts in meshes.items():
        bounds = np.array([p.bounds for p in parts])
        table[name] = dict(parts=len(parts), faces=sum(len(p.faces) for p in parts),
                           bounds=[bounds[:, 0].min(0).tolist(), bounds[:, 1].max(0).tolist()])
    merged = merge_geometry([part for name in chosen for part in meshes[name]])
    owners = np.repeat(np.arange(len(chosen)), [table[name]["faces"] for name in chosen])
    return merged, owners, table, chosen


@dataclass
class Part:
    mesh: tm.Trimesh
    material: dict


@dataclass
class Instance:
    prototype: str | None
    transform: np.ndarray
    parts: dict[str, Part]
    options: dict = field(default_factory=dict)
    original_collision: tm.Trimesh | None = None
    # Creation bakes the authored rotation into geometry around a bounds pivot.
    # Retain this offset so editing the authored pose never reapplies that rotation.
    mesh_frame: np.ndarray = field(default_factory=lambda: np.eye(4))

    @property
    def mesh_transform(self):
        return self.transform @ self.mesh_frame

    def world_mesh(self):
        """Place all parts, retaining colors but skipping atlas packing for textured meshes."""
        parts = [part.mesh for part in self.parts.values()]
        if any(mesh.visual.kind == "texture" for mesh in parts):
            mesh = merge_geometry(parts)
        else:
            mesh = tm.util.concatenate(parts)
        return mesh.apply_transform(self.mesh_transform)

    @property
    def collision(self):
        return self.options.get("collision", True)

    @collision.setter
    def collision(self, enabled):
        self.options["collision"] = enabled

    @property
    def shadow(self):
        return self.options.get("shadow", True)

    @shadow.setter
    def shadow(self, enabled):
        self.options["shadow"] = enabled


@dataclass
class Scene:
    instances: dict[str, Instance] = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    grouped: bool = False
    _textured_source: tuple | None = field(default=None, init=False, repr=False)

    @property
    def triangles(self):
        return sum(len(part.mesh.faces) for obj in self.instances.values() for part in obj.parts.values())

    def add_world(self, uid, asset, transform, mesh, surface, original_collision=None):
        if uid in self.instances:
            raise ValueError("Duplicate instance id")
        material = dict(surface)
        options = {k: material.pop(k) for k in ("collision", "shadow") if k in material}
        self.instances[uid] = Instance(asset, transform, {uid: Part(mesh, material)}, options, original_collision)

    @classmethod
    def load(cls, folder):
        """Read a World style directory or a Creation export, without loading either compiler."""
        root = Path(folder)
        grouped = (root / "world.json").is_file()
        if grouped == (root / "manifest.json").is_file():
            raise ValueError("Expected one World or Creation manifest")
        data = read(root / ("world.json" if grouped else "manifest.json"))
        model, nodes, source = _read_glb(root / ("world.glb" if grouped else "Room.glb"),
                                         retain_source=grouped and "texture_manifest" in data)
        result = cls(grouped=grouped)
        if grouped:
            objects, parts = data.pop("objects"), data.pop("parts")
            data.pop("triangles", None)
            result.settings = data
            if nodes.keys() != parts.keys():
                raise ValueError("Creation part mismatch")
            for uid, row in objects.items():
                pose = np.asarray(row.pop("transform"), dtype=float)
                offset = np.linalg.solve(pose, model.graph[uid][0])
                row["collision"] = row.pop("collider", True)
                result.instances[uid] = Instance(row.pop("prototype", None), pose, {}, row, mesh_frame=offset)
            for name, material in parts.items():
                uid, pose, mesh = nodes[name]
                if (uid not in objects or model.graph.transforms.parents[name] != uid
                        or not np.allclose(pose, model.graph[uid][0])):
                    raise ValueError(f"Unexpected Creation part placement: {name}")
                result.instances[uid].parts[name] = Part(mesh, material)
            if source is not None:
                signatures = {name: (uid, hash(mesh)) for name, (uid, _, mesh) in nodes.items()}
                result._textured_source = (*source, signatures)
        else:
            if nodes.keys() != data.keys():
                raise ValueError("World instance mismatch")
            originals = {}
            overrides = {uid for uid, row in data.items() if row.pop("original_collision", False)}
            if overrides:
                _, collision, _ = _read_glb(root / "Room.collision.glb")
                if overrides != collision.keys():
                    raise ValueError("World collision mismatch")
                originals = {uid: collision[uid][2] for uid in overrides}
            for uid, row in data.items():
                owner, pose, mesh = nodes[uid]
                if (owner != uid or not np.allclose(pose, row.pop("transform"))
                        or len(mesh.faces) != row.pop("triangles")):
                    raise ValueError(f"World geometry mismatch: {uid}")
                result.add_world(uid, row.pop("asset"), pose.copy(), mesh, row, originals.get(uid))
        return result

    def to_trimesh(self):
        model = tm.Scene()
        for uid, obj in self.instances.items():
            pose = obj.mesh_transform
            if pose.shape != (4, 4) or not np.isfinite(pose).all():
                raise ValueError("Invalid instance pose")
            if not obj.parts or (not self.grouped and set(obj.parts) != {uid}):
                raise ValueError(f"Invalid parts for {uid}")
            if self.grouped:
                model.graph.update(frame_to=uid, matrix=pose)
            for name, part in obj.parts.items():
                if self.grouped and (name in self.instances or name in model.geometry):
                    raise ValueError(f"Duplicate part id: {name}")
                model.add_geometry(part.mesh, node_name=name, geom_name=name,
                                   parent_node_name=uid if self.grouped else None,
                                   transform=None if self.grouped else pose)
        return model

    def _edited_glb(self, data):
        """Rebuild the editable hierarchy, keeping all native glTF primitives and buffers."""
        source, binary, signatures = self._textured_source
        children = {n["name"]: n for n in source["nodes"] if "mesh" in n}
        nodes, roots = [], []
        for uid, obj in self.instances.items():
            roots.append(len(nodes))
            parent = dict(name=uid, matrix=obj.mesh_transform.T.ravel().tolist(), children=[])
            nodes.append(parent)
            for name, part in obj.parts.items():
                if signatures.get(name) != (uid, hash(part.mesh)):
                    raise ValueError(f"Recompile edited textured geometry for {name}")
                parent["children"].append(len(nodes))
                nodes.append(children[name])
        if len(data["parts"]) != len(signatures):
            manifest = data["texture_manifest"]
            used = {(p["material_id"], role) for p in data["parts"].values() for role in p["uv_sets"]}
            images = {}
            for key, role in sorted(used):
                images.setdefault(key, {})[role] = manifest["images"][key][role]
            data["texture_manifest"] = dict(manifest, images=images)
        return dict(source, nodes=nodes, scene=0, scenes=[dict(nodes=roots)]), binary

    def save(self, folder):
        """Write the native geometry and manifest, keeping material nodes and collision ownership."""
        model = self.to_trimesh()
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)
        objects, parts = {}, {}
        originals = tm.Scene()
        for uid, obj in self.instances.items():
            pose = obj.transform.tolist()
            if self.grouped:
                row = dict(obj.options, prototype=obj.prototype, transform=pose)
                row["collider"] = row.pop("collision", True)
                parts.update({name: part.material for name, part in obj.parts.items()})
            else:
                part = obj.parts[uid]
                row = dict(asset=obj.prototype, transform=pose, triangles=len(part.mesh.faces),
                           **part.material, **obj.options)
                if obj.original_collision is not None:
                    originals.add_geometry(obj.original_collision, geom_name=uid, node_name=uid)
                    row["original_collision"] = True
            objects[uid] = row
        if self.grouped:
            data = dict(self.settings, objects=objects, parts=parts, triangles=self.triangles)
        else:
            data = objects
        native = self._edited_glb(data) if self._textured_source is not None else None
        text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
        if native is not None:
            save_glb(root / "world.glb", *native)
        else:
            model.export(root / ("world.glb" if self.grouped else "Room.glb"), include_normals=True)
        if originals.geometry:
            originals.export(root / "Room.collision.glb", include_normals=True)
        (root / ("world.json" if self.grouped else "manifest.json")).write_text(text + ("\n" if self.grouped else ""))
        return data
