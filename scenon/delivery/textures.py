"""Independent pre-import reference for packaged glTF surface bindings."""
from base64 import b64decode, b64encode
from hashlib import sha256
from io import BytesIO
from zlib import compress, decompress

import numpy as np
from PIL import Image

from ..core.glb import array, load_glb, view_bounds


def _at(rows, i):
    if type(i) is not int or not 0 <= i < len(rows):
        raise ValueError(f"Invalid GLB index {i!r}")
    return rows[i]


FAMILIES = ("matte", "wood", "fabric", "metal", "ceramic", "foliage", "glass", "emissive", "leather", "unlit")
ROLES = {"orm": ("ao", "roughness", "metallic"), "mr": ("roughness", "metallic")}


def _image(doc, binary, index):
    image = _at(doc["images"], index)
    start, size = view_bounds(doc, binary, image.get("bufferView"))
    if image.get("mimeType") != "image/png" or "uri" in image:
        raise ValueError("Expected embedded PNG")
    encoded = binary[start:start+size]
    with Image.open(BytesIO(encoded), formats=["PNG"]) as im:
        pixels = dict(size=list(im.size), sha256=sha256(im.convert("RGBA").tobytes()).hexdigest())
    return image.get("name"), sha256(encoded).hexdigest(), pixels


def _declarations(name, part, material):
    key = part.get("material_id")
    family = part.get("family")
    tile = part.get("tile_m")
    extras = material.get("extras")
    if (not isinstance(extras, dict) or material.get("name") != name or family not in FAMILIES
            or "material_id" not in part or (key is not None and (not isinstance(key, str) or not key))
            or not isinstance(tile, list) or len(tile) != 2
            or any(type(x) not in (float, int) or not np.isfinite(x) or x <= 0 for x in tile)
            or any(k not in extras or extras[k] != part[k] for k in ("material_id", "family", "tile_m"))):
        raise ValueError(f"Authored material mismatch for {name}")
    declared = part.get("uv_sets")
    if not isinstance(declared, dict) or (declared and key is None):
        raise ValueError(f"Missing material ID or UV sets for {name}")
    slots = {}
    for role, uv in declared.items():
        for slot in ROLES.get(role, (role,)):
            if slot in slots or type(uv) is not int or uv not in (0, 1):
                raise ValueError("Ambiguous part UV sets")
            slots[slot] = (role, uv)
    return slots


def _geometry(doc, binary, prim):
    attrs = prim["attributes"]
    if any(k.startswith(("_TEXCOORD", "_TANGENT")) for k in attrs) or prim.get("mode", 4) != 4:
        raise ValueError("Expected standard GLB triangle attributes")
    data = {}
    for k in ("POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "TEXCOORD_1"):
        if k == "TEXCOORD_1" and k not in attrs:
            continue
        dim = 2 if k.startswith("TEX") else 4 if k == "TANGENT" else 3
        acc = _at(doc["accessors"], attrs.get(k))
        if "bufferView" not in acc or acc["componentType"] != 5126 or acc["type"] != f"VEC{dim}":
            raise ValueError("Invalid GLB attribute " + k)
        data[k] = array(doc, binary, attrs[k])
        if len(data[k]) != len(data["POSITION"]) or not np.isfinite(data[k]).all():
            raise ValueError("Invalid GLB values " + k)
    i = prim.get("indices")
    if i is None:
        idx = np.arange(len(data["POSITION"]))
    else:
        acc = _at(doc["accessors"], i)
        if (acc["componentType"] not in (5121, 5123, 5125) or acc["type"] != "SCALAR"
                or acc.get("normalized") or "byteStride" in _at(doc["bufferViews"], acc.get("bufferView"))):
            raise ValueError("Invalid GLB indices")
        idx = array(doc, binary, i).ravel()
    if not len(idx) or len(idx) % 3 or idx.max() >= len(data["POSITION"]):
        raise ValueError("Out of bounds GLB indices")
    n, t = data["NORMAL"], data["TANGENT"]
    if (not np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-4)
            or not np.allclose(np.linalg.norm(t[:, :3], axis=1), 1, atol=1e-4)
            or not np.allclose((t[:, :3]*n).sum(1), 0, atol=1e-4) or not np.all(abs(t[:, 3]) == 1)):
        raise ValueError("Invalid tangent frame")
    return data, idx


def _uv_valid_mask(data, idx, uv, *, max_degenerate: float = 0.01):
    tri = data[f"TEXCOORD_{uv}"][idx].astype(float).reshape(-1, 3, 2)
    (u, v), (s, t) = ((tri[:, i] - tri[:, 0]).T for i in (1, 2))
    det = u * t - v * s
    valid = np.abs(det) > 1e-12
    if not np.any(valid) or float(np.mean(~valid)) > max_degenerate:
        raise ValueError("UV derivative / tangent handedness mismatch")
    return u, v, s, t, det, valid


def _check_frame(data, idx, uv):
    u, v, s, t, det, valid = _uv_valid_mask(data, idx, uv)
    pos = data["POSITION"][idx].astype(float).reshape(-1, 3, 3)
    a, b = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]
    sign = np.sign(det[valid])[:, None]
    v_idx = idx.reshape(-1, 3)[valid].ravel()
    tangent = data["TANGENT"][v_idx]
    bitangent = np.cross(data["NORMAL"][v_idx], tangent[:, :3])*tangent[:, 3:]
    dv = (b[valid]*u[valid, None]-a[valid]*s[valid, None])*sign
    du = (a[valid]*t[valid, None]-b[valid]*v[valid, None])*sign
    if (np.any((dv.repeat(3, 0)*bitangent).sum(1) <= 0)
            or np.any((du.repeat(3, 0)*tangent[:, :3]).sum(1) <= 0)):
        raise ValueError("UV derivative / tangent handedness mismatch")


def validate_texture_style(manifest, style):
    """Only a declared style identifies a pack. Legacy seeds are baking inputs."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("images"), dict):
        raise ValueError("Missing authored texture manifest")
    if "style" in manifest and manifest["style"] != style:
        raise ValueError(f"Texture manifest style mismatch: authored {manifest['style']!r}, requested {style!r}")


def texture_manifest(path, config):
    manifest = config.get("texture_manifest")
    validate_texture_style(manifest, config.get("style"))
    doc, binary = load_glb(path)
    cache, rows, hashes = {}, {}, {}
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    if len(roots) == 1 and doc["nodes"][roots[0]].get("name") == "world":
        roots = doc["nodes"][roots[0]]["children"]
    for root in roots:
        parent = _at(doc["nodes"], root)
        uid = parent["name"]
        if uid not in config["objects"]:
            raise ValueError("Unknown GLB owner " + uid)
        for child in parent["children"]:
            node = _at(doc["nodes"], child)
            name = node["name"]
            if name in rows or node.get("children") or "mesh" not in node:
                raise ValueError("Expected one direct mesh per part")
            part = config["parts"][name]
            prim, = _at(doc["meshes"], node["mesh"])["primitives"]
            data, idx = _geometry(doc, binary, prim)
            material = _at(doc["materials"], prim["material"])
            slots = _declarations(name, part, material)
            key_id = part["material_id"]
            mode = material.get("alphaMode", "OPAQUE")
            if mode not in ("OPAQUE", "MASK"):
                raise ValueError(f"Unsupported alphaMode {mode} on {name}")
            pbr = material.get("pbrMetallicRoughness", {})
            mr = pbr.get("metallicRoughnessTexture")
            infos = dict(albedo=pbr.get("baseColorTexture"), normal=material.get("normalTexture"),
                         roughness=mr, metallic=mr, ao=material.get("occlusionTexture"),
                         emission=material.get("emissiveTexture"))
            channels = dict(ao=0, roughness=1, metallic=2)
            maps = {}
            for key, info in infos.items():
                if info is None:
                    continue
                uv = info.get("texCoord", 0)
                if type(uv) is not int or uv not in (0, 1) or f"TEXCOORD_{uv}" not in data:
                    raise ValueError("Missing or invalid UV set for " + key)
                if info.get("extensions"):
                    raise ValueError("Unsupported texture transform")
                image = _at(doc["textures"], info["index"])["source"]
                if key not in slots or slots[key][1] != uv:
                    raise ValueError(f"Part UV sets disagree with GLB for {name}")
                role = slots[key][0]
                if type(image) is not int:
                    raise ValueError("Invalid GLB image index")
                if image not in cache:
                    cache[image] = _image(doc, binary, image)
                image_name, encoded_hash, pixels = cache[image]
                size = (manifest["dimensions"].get(key_id, {}).get(role) if "dimensions" in manifest
                        else [manifest.get("size")]*2)
                if (image_name != f"{key_id}_{role}" or pixels["size"] != size
                        or hashes.setdefault(key_id, {}).setdefault(role, encoded_hash) != encoded_hash):
                    raise ValueError(f"Incorrect embedded image for {name}/{role}")
                maps[key] = dict(pixels, uv=uv, channel=channels.get(key, -1),
                                 srgb=key in ("albedo", "emission"))
            if maps.keys() != slots.keys():
                raise ValueError(f"Incomplete UV declarations for {name}")
            if "normal" in maps:
                _check_frame(data, idx, maps["normal"]["uv"])
            checked_uvs = {maps["normal"]["uv"]} if "normal" in maps else set()
            planar_uv = maps["albedo"]["uv"] if part.get("projection") == "source_planar" and "albedo" in maps else None
            for uv_idx in {m["uv"] for m in maps.values()} - checked_uvs:
                # Planar projection of 3D relief onto a wall plane legitimately maps edge-on faces to zero area.
                _uv_valid_mask(data, idx, uv_idx, max_degenerate=1.0 if uv_idx == planar_uv else 0.01)
            # Compare expanded triangle corners in glTF winding, even if the importer reindexes.
            charts = {k: sha256(a[idx].tobytes()).hexdigest() for k, a in data.items() if k.startswith("TEXCOORD")}
            extension = material.get("extensions", {}).get("KHR_materials_emissive_strength", {})
            strength = float(extension.get("emissiveStrength", 1.0))
            factors = dict(facet=pbr.get("baseColorFactor", [1]*4), roughness=pbr.get("roughnessFactor", 1),
                           metallic=pbr.get("metallicFactor", 1),
                           emission=[float(v) * strength for v in material.get("emissiveFactor", [0]*3)],
                           normal_scale=(infos["normal"] or {}).get("scale", 1),
                           ao_strength=(infos["ao"] or {}).get("strength", 1),
                           cull=2 if material.get("doubleSided") else 0,
                           cutoff=material.get("alphaCutoff", .5) if mode == "MASK" else -1)
            rows[name] = dict(uid=uid, surface=0, maps=maps, charts=charts, factors=factors,
                              family=FAMILIES.index(part["family"]), alpha_mode=mode,
                              tangents=b64encode(compress(data["TANGENT"][idx].tobytes())).decode(),
                              has_color="COLOR_0" in prim["attributes"])
    if hashes != manifest["images"]:
        raise ValueError("Encoded PNG hashes or map roles disagree with authored manifest")
    if rows.keys() != config["parts"].keys():
        raise ValueError("GLB surface coverage mismatch")
    return rows


def check_manifest(expected, actual, where=""):
    if not isinstance(actual, dict) or actual.keys() != expected.keys():
        raise ValueError(f"Texture manifest mismatch at {where}")
    for k, ref in expected.items():
        value = actual[k]
        if isinstance(ref, dict):
            check_manifest(ref, value, where+"/"+k)
        elif k == "tangents":
            # Godot octahedrally packs directions even without mesh compression.
            a, b = (np.frombuffer(decompress(b64decode(x, validate=True)), "<f4") for x in (ref, value))
            if a.shape != b.shape or not np.allclose(a, b, atol=2e-4, rtol=0):
                raise ValueError(f"Tangent or handedness mismatch at {where}")
        elif where.endswith("/factors"):
            if np.shape(value) != np.shape(ref) or not np.allclose(ref, value, atol=2e-6, rtol=0):
                raise ValueError(f"Factor mismatch at {where}/{k}: {ref} vs {value}")
        elif value != ref:
            raise ValueError(f"Binding mismatch at {where}/{k}: {ref} vs {value}")
