"""Rebuild generated static meshes as embedded, decoder-checked hero GLBs."""
from base64 import b64decode
from io import BytesIO
import math

import numpy as np
from PIL import Image

from ..core import glb
from . import hero

SANITIZER_VERSION = 3
_AXES = tuple(sign + axis for sign in "+-" for axis in "XYZ")
_UNITS = ("m", "cm", "mm")
_STRIPPABLE_MATERIAL_EXTENSIONS = frozenset({
    "KHR_materials_ior", "KHR_materials_specular", "KHR_materials_clearcoat",
    "KHR_materials_sheen", "KHR_materials_emissive_strength",
    "KHR_materials_transmission", "KHR_materials_volume",
})


def _orthogonal(up, front):
    return up in _AXES and front in _AXES and up[1] != front[1]


def _check_inventory(doc):
    # Accessor alignment checks can inspect every mesh, including unreachable ones.
    meshes = doc.get("meshes", [])
    if len(meshes) > 512:
        raise ValueError("Hero exceeds mesh budget")
    total = total_attrs = 0
    for mesh in meshes:
        primitives = mesh["primitives"]
        total += len(primitives)
        if total > 1024:
            raise ValueError("Hero exceeds primitive budget")
        for prim in primitives:
            if "targets" in prim:
                raise ValueError("Unsupported hero morph targets")
            attrs = prim.get("attributes")
            if not isinstance(attrs, dict):
                raise ValueError("Invalid hero attributes")
            total_attrs += len(attrs)
            if total_attrs > 8192:
                raise ValueError("Hero exceeds attribute budget")


def _surfaces(doc):
    if len(doc["nodes"]) > 4096 or len(doc["accessors"]) > 8192:
        raise ValueError("Hero exceeds node or accessor budget")
    if doc.get("skins") or doc.get("animations"):
        raise ValueError("Expected a static hero")
    for name in doc.get("extensionsRequired", []):
        if name != "EXT_texture_webp" and name not in _STRIPPABLE_MATERIAL_EXTENSIONS:
            raise ValueError("Unsupported required GLB extension")
    if any("EXT_meshopt_compression" in v.get("extensions", {}) for v in doc["bufferViews"]):
        raise ValueError("Unsupported mesh compression")
    seen = set()

    def visit(index, parent, depth):
        if depth > hero.MAX_DEPTH:
            raise ValueError("Hero exceeds traversal depth")
        node = hero._at(doc["nodes"], index)
        if index in seen or "skin" in node:
            raise ValueError("Cycle, ambiguous parent or skinned node")
        seen.add(index)
        pose = parent @ hero._pose(node)
        if not np.isfinite(pose).all() or not np.linalg.det(pose[:3, :3]) > 0:
            raise ValueError("Invalid composed transform")
        if "mesh" in node:
            for prim in hero._at(doc["meshes"], node["mesh"])["primitives"]:
                yield prim, pose
        for child in node.get("children", []):
            yield from visit(child, pose, depth + 1)

    for root in hero._at(doc["scenes"], doc.get("scene", 0))["nodes"]:
        yield from visit(root, np.eye(4), 1)


def _normals(values, linear, triangles, cross, first):
    if values is not None and np.isfinite(values).all():
        normals = values @ np.linalg.inv(linear)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        if np.isfinite(lengths).all() and np.all(lengths > 0):
            return normals / lengths
    # Accumulate unnormalized face normals per shared vertex. Opposite faces
    # can cancel exactly, in which case use the first incident face.
    normals = np.zeros((len(first), 3))
    for column in triangles.T:
        np.add.at(normals, column, cross)
    zero = np.linalg.norm(normals, axis=1) == 0
    normals[zero] = cross[first[zero] // 3]
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def _geometry(doc, binary, prim, pose, budget):
    if (prim.get("mode", 4) != 4
            or "KHR_draco_mesh_compression" in prim.get("extensions", {})):
        raise ValueError("Expected uncompressed static triangles")
    attrs = prim["attributes"]
    if "POSITION" not in attrs:
        raise ValueError("Missing POSITION")
    count = glb.accessor_layout(doc, binary, attrs["POSITION"])[0][0]
    if "indices" in prim:
        (corners, dim), dtype, *_ = glb.accessor_layout(doc, binary, prim["indices"])
        budget.reserve_mesh(count, corners)
        if dim != 1 or dtype.kind != "u" or doc["accessors"][prim["indices"]].get("normalized"):
            raise ValueError("Invalid triangle indices")
        indices = glb.array(doc, binary, prim["indices"]).ravel()
        if indices.max() >= count:
            raise ValueError("Triangle index out of range")
    else:
        budget.reserve_mesh(count, count)
        indices = np.arange(count)
    values = {}
    for name, dims in (("POSITION", (3,)), ("TEXCOORD_0", (2,)), ("TEXCOORD_1", (2,)),
                       ("COLOR_0", (3, 4)), ("NORMAL", (3,))):
        if name not in attrs:
            continue
        size, dim = glb.accessor_layout(doc, binary, attrs[name])[0]
        if size != count or dim not in dims or doc["accessors"][attrs[name]]["type"] != f"VEC{dim}":
            raise ValueError("Invalid attribute shape " + name)
        values[name] = glb.array(doc, binary, attrs[name])
        if name != "NORMAL" and not np.isfinite(values[name]).all():
            raise ValueError("Nonfinite attribute " + name)
        if name == "COLOR_0" and (values[name].min() < 0 or values[name].max() > 1):
            raise ValueError("COLOR_0 outside [0, 1]")

    # Test the actual stored positions, including any collapse at float32 precision.
    linear = pose[:3, :3]
    points = (values["POSITION"] @ linear.T + pose[:3, 3]).astype("<f4")
    if not np.isfinite(points).all():
        raise ValueError("Invalid transformed positions")
    values["POSITION"] = points
    faces = indices.reshape(-1, 3)
    a, b, c = points[faces].astype(float).transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    keep = np.linalg.norm(cross, axis=1) > 1e-12
    if not keep.any():
        return None
    # Compact indices without merging UV seams or hard edges.
    used, first, inverse = np.unique(faces[keep].ravel(), return_index=True, return_inverse=True)
    values = {name: arr[used] for name, arr in values.items()}
    values["NORMAL"] = _normals(values.get("NORMAL"), linear, inverse.reshape(-1, 3), cross[keep], first)
    return values, inverse


def _factor(src, dst, key, width=1):
    if key not in src:
        return
    value = src[key]
    components = [value] if width == 1 else value
    if not isinstance(components, list) or len(components) != width:
        raise ValueError("Invalid material factor")
    for x in components:
        if type(x) not in (int, float) or not math.isfinite(x):
            raise ValueError("Invalid material value")
        if key != "scale" and not 0 <= x <= 1:
            raise ValueError("Material value out of range")
    dst[key] = value


def _uv_set(info, values):
    uv = info.get("texCoord", 0)
    transform = info.get("extensions", {}).get("KHR_texture_transform", {})
    if (transform.get("offset", [0, 0]) != [0, 0] or transform.get("scale", [1, 1]) != [1, 1]
            or transform.get("rotation", 0) != 0):
        raise ValueError("Unsupported texture UV transform")
    # A UV-set override alone is representable directly in core glTF.
    uv = transform.get("texCoord", uv)
    if type(uv) is not int or f"TEXCOORD_{uv}" not in values:
        raise ValueError("Unsupported texture UV selector")
    return uv


def _set_alpha(src, mat, albedo_alpha, colors):
    mode = src.get("alphaMode", "OPAQUE")
    if mode in ("BLEND", "MASK"):
        _factor(src, mat, "alphaCutoff")
        cutoff = mat.get("alphaCutoff", .5)
        # Bound effective alpha using the resized albedo and only vertices
        # retained by nondegenerate faces. All three factors are nonnegative.
        factor = mat["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1])[3]
        low, high = (a / 255 * factor for a in albedo_alpha)
        if colors is not None and colors.shape[1] == 4:
            low *= float(colors[:, 3].min())
            high *= float(colors[:, 3].max())
        if high < cutoff:
            raise ValueError("Hero material has no visible opaque/cutout surface after alpha conversion")
        if mode == "BLEND":
            mode = "OPAQUE" if low >= 250 / 255 else "MASK"
            if mode == "MASK":
                mat["alphaCutoff"] = cutoff
            else:
                mat.pop("alphaCutoff", None)
    elif mode != "OPAQUE":
        raise ValueError("Invalid alpha mode")
    mat["alphaMode"] = mode


def _primary_uv(values, indices, textured):
    if "TEXCOORD_0" not in values:
        if textured:
            # Every texture selector has already been checked and uses UV1.
            values["TEXCOORD_0"] = values["TEXCOORD_1"]
        else:
            # Split shared vertices only after smoothing normals on the original mesh.
            values = {key: data[indices] for key, data in values.items()}
            values["TEXCOORD_0"] = np.tile(np.array([[0, 0], [1, 0], [0, 1]], "<f4"),
                                           (len(indices) // 3, 1))
            indices = np.arange(len(indices), dtype="<u4")
    elif not textured:
        # Preserve authored charts, but fail here if export cannot build tangents.
        uv = values["TEXCOORD_0"].astype("<f4")[indices].reshape(-1, 3, 2).astype(float)
        (u, v), (s, t) = (uv[:, i].T - uv[:, 0].T for i in (1, 2))
        if np.any(u*t == v*s):
            raise ValueError("Degenerate solid accent UV triangle")
    return values, indices


class _Builder:
    def __init__(self, doc, binary, extras, edge):
        self.doc, self.binary, self.edge = doc, binary, edge
        self.source_budget = hero._Budget()
        self.output_budget = hero._Budget()
        self.images = {}
        self.data = bytearray()
        self.primitives = []
        self.out = dict(asset=dict(version="2.0", extras=extras), scene=0, scenes=[dict(nodes=[0])],
                        nodes=[dict(mesh=0, name="hero")], meshes=[dict(primitives=self.primitives)],
                        buffers=[{}], bufferViews=[], accessors=[], materials=[], images=[], textures=[],
                        samplers=[dict(wrapS=hero.REPEAT, wrapT=hero.REPEAT)])

    def image(self, source):
        item = hero._at(self.doc["images"], source)
        if source in self.images:
            return self.images[source]
        uri = item.get("uri", "")
        if uri.startswith("data:image/webp;base64,") and "bufferView" not in item:
            raw = b64decode(uri.split(",", 1)[1], validate=True)
        else:
            raw = glb.embedded_image(self.doc, self.binary, source)
        size = glb.webp_dimensions(raw)
        if size is not None:
            self.source_budget.reserve_image(size, len(raw))
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as src:
            if size is None:
                self.source_budget.reserve_image(src.size, len(raw))
            elif src.size != size:
                raise ValueError("Inconsistent WebP dimensions")
            image = src.convert("RGBA" if "A" in src.getbands() or "transparency" in src.info else "RGB")
            image.thumbnail((self.edge, self.edge), Image.Resampling.LANCZOS)
            alpha = image.getchannel("A").getextrema() if image.mode == "RGBA" else (255, 255)
            image.info.clear()
            png = BytesIO()
            image.save(png, "PNG")
        if len(self.data) + png.tell() > hero.MAX_HERO_BYTES:
            raise ValueError("Hero exceeds image byte budget")
        index = len(self.images)
        view = glb.append_bytes(self.out, self.data, png.getvalue())
        self.out["images"].append(dict(bufferView=view, mimeType="image/png"))
        self.out["textures"].append(dict(source=index, sampler=0))
        self.images[source] = index, image.size, png.tell(), alpha
        return self.images[source]

    def material(self, prim, values):
        if "material" in prim:
            src = hero._at(self.doc["materials"], prim["material"])
        else:
            src = dict(pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1],
                                                 roughnessFactor=1.0, metallicFactor=0.0))
        pbr = src.get("pbrMetallicRoughness", {})
        albedo_alpha = (255, 255)
        clean = {}
        mat = dict(pbrMetallicRoughness=clean)
        for key in ("metallicFactor", "roughnessFactor", "baseColorFactor"):
            _factor(pbr, clean, key, 4 if key == "baseColorFactor" else 1)
        _factor(src, mat, "emissiveFactor", 3)
        if "doubleSided" in src:
            if not isinstance(src["doubleSided"], bool):
                raise ValueError("Invalid doubleSided flag")
            mat["doubleSided"] = src["doubleSided"]
        textured = False
        for key in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture",
                    "occlusionTexture", "emissiveTexture"):
            old, new = (pbr, clean) if key in ("baseColorTexture", "metallicRoughnessTexture") else (src, mat)
            if key not in old:
                continue
            textured = True
            info = old[key]
            uv = _uv_set(info, values)
            texture = hero._at(self.doc["textures"], info["index"])
            source = texture.get("extensions", {}).get("EXT_texture_webp", texture)["source"]
            index, size, length, alpha = self.image(source)
            new[key] = slot = dict(index=index, texCoord=uv)
            if key == "normalTexture":
                _factor(info, slot, "scale")
            if key == "occlusionTexture":
                _factor(info, slot, "strength")
                if slot == clean.get("metallicRoughnessTexture"):
                    continue  # hero._decode combines identical ORM slots.
            self.output_budget.reserve_image(size, length)
            if key == "baseColorTexture":
                albedo_alpha = alpha
        _set_alpha(src, mat, albedo_alpha, values.get("COLOR_0"))
        self.out["materials"].append(mat)
        return len(self.out["materials"]) - 1, textured

    def build(self):
        _check_inventory(self.doc)
        for i, (prim, pose) in enumerate(_surfaces(self.doc)):
            if i >= 512:
                raise ValueError("Hero exceeds surface budget")
            geometry = _geometry(self.doc, self.binary, prim, pose, self.source_budget)
            if geometry is None:
                continue
            values, indices = geometry
            material, textured = self.material(prim, values)
            values, indices = _primary_uv(values, indices, textured)
            attrs = {}
            for name, data in values.items():
                attrs[name] = glb.append_array(self.out, self.data, data.astype("<f4"),
                                               f"VEC{data.shape[1]}", 5126, 34962)
            points = values["POSITION"]
            self.out["accessors"][attrs["POSITION"]].update(min=points.min(0).tolist(), max=points.max(0).tolist())
            index = glb.append_array(self.out, self.data, indices.astype("<u4"), "SCALAR", 5125, 34963)
            self.primitives.append(dict(attributes=attrs, indices=index, material=material, mode=4))
            if len(self.data) > hero.MAX_HERO_BYTES:
                raise ValueError("Hero exceeds byte budget")
        if not any("baseColorTexture" in mat["pbrMetallicRoughness"] for mat in self.out["materials"]):
            raise ValueError("Expected a textured hero with albedo")
        return glb.encode_glb(self.out, self.data)


def sanitize_generated_glb(raw: bytes, *, up: str = "+Y", front: str = "-Z", units: str = "m",
                           max_image_edge: int = 2048) -> bytes:
    """Flatten a static scene and validate the rebuilt bytes with the delivery decoder."""
    if not isinstance(raw, (bytes, bytearray)) or len(raw) > hero.MAX_HERO_BYTES:
        raise ValueError("Invalid or oversized hero GLB")
    if not _orthogonal(up, front) or units not in _UNITS:
        raise ValueError("Invalid hero axes or units")
    if type(max_image_edge) is not int or not 16 <= max_image_edge <= hero.MAX_IMAGE_EDGE:
        raise ValueError("Invalid hero texture edge")
    try:
        doc, binary = glb.load_glb(bytes(raw), max_bytes=hero.MAX_HERO_BYTES)
        old = doc["asset"].get("extras")
        if isinstance(old, dict) and _orthogonal(old.get("up", up), old.get("front")):
            up, front = old.get("up", up), old["front"]
            if old.get("units") in _UNITS:
                units = old["units"]
        extras = dict(up=up, front=front, units=units, sanitized=True)
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            result = _Builder(doc, binary, extras, max_image_edge).build()
        if len(result) > hero.MAX_HERO_BYTES:
            raise ValueError("Hero exceeds byte budget")
        hero._decode(result)
        return result
    except (KeyError, IndexError, TypeError, AttributeError, ArithmeticError, OSError,
            Image.DecompressionBombError, np.linalg.LinAlgError, RecursionError, SyntaxError) as exc:
        raise ValueError("Malformed generated hero GLB") from exc
