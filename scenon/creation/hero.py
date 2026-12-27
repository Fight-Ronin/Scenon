"""Decode an embedded hero into immutable glTF triangle charts for Creation."""
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from types import MappingProxyType

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..core.glb import accessor_layout, array, embedded_image, load_glb
from ..style.packs import PACKS, handpainted

DEFAULT_HERO_STYLE = "genshin"
MATERIAL_VERSION = PACKS[DEFAULT_HERO_STYLE].VERSION
MAX_HERO_BYTES = 32 << 20
MAX_IMAGE_EDGE = 4096
MAX_PIXELS = 16_777_216
MAX_VERTICES = 600_000
MAX_TRIANGLES = 200_000
MAX_DEPTH = 64
REPEAT = 10497


@dataclass
class _Budget:
    vertices: int = 0
    triangles: int = 0
    pixels: int = 0
    image_bytes: int = 0

    def reserve_mesh(self, vertices, corners):
        self.vertices += vertices
        self.triangles += corners // 3
        if (corners % 3 or self.vertices > MAX_VERTICES or self.triangles > MAX_TRIANGLES
                or self.triangles * 3 > MAX_VERTICES):
            raise ValueError("Hero exceeds triangle or vertex budget")

    def reserve_image(self, size, byte_count):
        self.pixels += size[0] * size[1]
        self.image_bytes += byte_count
        if max(size) > MAX_IMAGE_EDGE or self.pixels > MAX_PIXELS or self.image_bytes > MAX_HERO_BYTES * 2:
            raise ValueError("Hero exceeds image budget")


@dataclass(frozen=True)
class AssetPlan:
    """Canonical private decisions and verified in-memory pins. No path resolution at export."""
    document: bytes
    sources: MappingProxyType

    @classmethod
    def freeze(cls, data, sources):
        doc = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
        pins = {}
        for uid, row in data["assets"].items():
            if row["source_sha256"]:
                raw = bytes(sources[uid])
                if sha256(raw).hexdigest() != row["source_sha256"]:
                    raise ValueError("Hero pin mismatch")
                pins[uid] = raw
        return cls(doc, MappingProxyType(pins))

    @property
    def digest(self):
        return sha256(self.document).hexdigest()

    @property
    def data(self):
        return json.loads(self.document)


def _at(items, index):
    if type(index) is not int or not 0 <= index < len(items):
        raise ValueError("Invalid hero GLB index")
    return items[index]


def _pose(node):
    for key, width in (("scale", 3), ("translation", 3), ("rotation", 4), ("matrix", 16)):
        if key in node and (not isinstance(node[key], list) or len(node[key]) != width
                            or any(type(x) not in (float, int) for x in node[key])):
            raise ValueError("Invalid node transform")
    if "matrix" in node:
        if set(node) & {"rotation", "translation", "scale"}:
            raise ValueError("Ambiguous node pose")
        m = np.asarray(node["matrix"], float).reshape(4, 4).T
    else:
        m = np.eye(4)
        m[:3, :3] = Rotation.from_quat(node.get("rotation", [0,0,0,1])).as_matrix() @ np.diag(node.get("scale", [1]*3))
        m[:3, 3] = node.get("translation", [0]*3)
    if (not np.isfinite(m).all() or not np.array_equal(m[3], [0,0,0,1])
            or not np.linalg.det(m[:3, :3]) > 0):
        raise ValueError("Nonfinite, collapsed or reflected node")
    return m


def _tile(raw, budget=None):
    """Validate an imported map, preserving native PNGs and losslessly storing decoded JPEGs."""
    if len(raw) > MAX_HERO_BYTES:
        raise ValueError("Hero exceeds image byte budget")
    if budget is None:
        budget = _Budget()
    with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
        budget.reserve_image(image.size, len(raw))
        image.load()
        if image.format != "PNG":
            out = BytesIO()
            image.convert("RGB").save(out, "PNG")
            raw = out.getvalue()
        return raw


def _surface(doc, binary, prim, pose, images, budget):
    if prim.get("mode", 4) != 4 or "targets" in prim:
        raise ValueError("Expected static triangles")
    attrs = prim["attributes"]
    count = accessor_layout(doc, binary, attrs["POSITION"])[0][0]
    corners = accessor_layout(doc, binary, prim["indices"])[0][0] if "indices" in prim else count
    budget.reserve_mesh(count, corners)
    values = {}
    for k, dim in (("POSITION", 3), ("NORMAL", 3), ("TEXCOORD_0", 2), ("TEXCOORD_1", 2), ("COLOR_0", None)):
        if k not in attrs and k in ("TEXCOORD_1", "COLOR_0"):
            continue
        shape = accessor_layout(doc, binary, attrs[k])[0]
        if shape[0] != count or shape[1] not in ((dim,) if dim else (3, 4)):
            raise ValueError("Invalid hero attribute " + k)
        v = array(doc, binary, attrs[k])
        if not np.isfinite(v).all():
            raise ValueError("Invalid hero attribute " + k)
        values[k] = v
    if "indices" not in prim:
        idx = np.arange(count)
    else:
        if accessor_layout(doc, binary, prim["indices"])[0][1] != 1:
            raise ValueError("Invalid hero indices")
        idx = array(doc, binary, prim["indices"])
        if idx.shape[1] != 1 or idx.dtype.kind != "u" or idx.max() >= count:
            raise ValueError("Invalid hero indices")
        idx = idx.ravel()
    if not len(idx) or len(idx)%3:
        raise ValueError("Incomplete hero triangles")
    values = {k: a[idx] for k, a in values.items()}
    points = values["POSITION"] @ pose[:3,:3].T + pose[:3,3]
    a,b,c = points.reshape(-1,3,3).transpose(1,0,2)
    if not np.isfinite(points).all() or np.any(np.linalg.norm(np.cross(b-a,c-a), axis=1) == 0):
        raise ValueError("Collapsed or nonfinite hero geometry")
    values["POSITION"] = points
    values["NORMAL"] = values["NORMAL"] @ np.linalg.inv(pose[:3,:3])
    mat = deepcopy(_at(doc["materials"], prim["material"]))
    if mat.get("alphaMode", "OPAQUE") not in ("OPAQUE", "MASK") or mat.get("extensions"):
        raise ValueError("Unsupported hero material")
    pbr = mat.setdefault("pbrMetallicRoughness", {})
    slots = {"albedo": pbr.get("baseColorTexture"), "normal": mat.get("normalTexture"),
             "mr": pbr.get("metallicRoughnessTexture"), "ao": mat.get("occlusionTexture"),
             "emission": mat.get("emissiveTexture")}
    if slots["mr"] and slots["mr"] == slots["ao"]:
        slots["orm"] = slots.pop("mr")
        del slots["ao"]
    maps = {}
    for role, info in slots.items():
        if info is None:
            continue
        uv = info.get("texCoord", 0)
        if type(uv) is not int or f"TEXCOORD_{uv}" not in values or info.get("extensions"):
            raise ValueError("Invalid hero UV selector")
        texture = _at(doc["textures"], info["index"])
        if "sampler" in texture:
            sampler = _at(doc.get("samplers", []), texture["sampler"])
            # The delivery shader repeats both axes, including at texture seams.
            if any(sampler.get(axis, REPEAT) != REPEAT for axis in ("wrapS", "wrapT")):
                raise ValueError("Unsupported hero texture wrapping (expected REPEAT)")
        source = texture["source"]
        if source not in images:
            images[source] = _tile(embedded_image(doc, binary, source), budget)
        else:
            # Repeated slots can expand into separate maps during export.
            data = images[source]
            with Image.open(BytesIO(data), formats=["PNG"]) as image:
                budget.reserve_image(image.size, len(data))
        maps[role] = images[source]
    for a in values.values():
        a.flags.writeable = False
    return values, mat, maps


@lru_cache(maxsize=12)
def _decode(raw):
    doc, binary = load_glb(raw, max_bytes=MAX_HERO_BYTES)
    budget = _Budget()
    if len(doc["nodes"]) > 4096 or len(doc["accessors"]) > 8192:
        raise ValueError("Hero exceeds node or accessor budget")
    if doc.get("skins") or doc.get("animations") or doc.get("extensionsRequired"):
        raise ValueError("Unsupported dynamic hero")
    roots = _at(doc["scenes"], doc.get("scene", 0))["nodes"]
    seen, surfaces, images = set(), [], {}

    def visit(i, parent, depth=1):
        if depth > MAX_DEPTH:
            raise ValueError("Hero exceeds traversal depth")
        node = _at(doc["nodes"], i)
        if i in seen:
            raise ValueError("Cycle or ambiguous hero parent")
        seen.add(i)
        pose = parent @ _pose(node)
        if "mesh" in node:
            for prim in _at(doc["meshes"], node["mesh"])["primitives"]:
                if len(surfaces) >= 512:
                    raise ValueError("Hero exceeds surface budget")
                surfaces.append(_surface(doc, binary, prim, pose, images, budget))
        for child in node.get("children", []):
            visit(child, pose, depth+1)

    for i in roots:
        visit(i, np.eye(4))
    if not any("albedo" in maps for _, _, maps in surfaces):
        raise ValueError("Expected a textured hero")
    return surfaces, doc["asset"].get("extras", {})


def fit_asset(raw, target, *, entry=None, offset=(0,0,0)):
    """Normalize in asset space. The approved envelope and its base precede authored yaw."""
    surfaces, extras = _decode(raw)
    if entry is not None and "front" in entry and "front" in extras and entry["front"] != extras["front"]:
        raise ValueError("Conflicting hero front declarations")
    axes = {**extras, **(entry or {})}
    vectors = {sign+axis: d*np.eye(3)[i] for i,axis in enumerate("XYZ") for sign,d in [("+",1),("-", -1)]}
    up, front = vectors.get(axes.get("up")), vectors.get(axes.get("front"))
    if up is None or front is None or up @ front:
        raise ValueError("Missing or ambiguous hero up/front")
    metres = {"m": 1., "cm": .01, "mm": .001}.get(axes.get("units", "m"))
    if metres is None:
        raise ValueError("Unknown hero units")
    basis = np.array([np.cross(front, up), up, -front]) * metres
    points = np.vstack([a["POSITION"] for a,_,_ in surfaces]) @ basis.T
    lo, hi = points.min(0), points.max(0)
    span = hi-lo
    target = np.asarray(target, float)
    if (target.shape != (3,) or not np.isfinite([target, span]).all()
            or min(span) < 1e-6 or min(target) <= 0):
        raise ValueError("Invalid or collapsed hero span")
    if np.linalg.matrix_rank(points-points.mean(0)) < 3:
        raise ValueError("Collapsed hero volume")
    if entry is not None and not np.allclose(span, entry["span_xyz"], atol=1e-5, rtol=1e-5):
        raise ValueError("Indexed span differs from actual bounds")
    ratios = target/span
    # Minimax relative correction. Exact fit when all three ratios fit the band.
    scale = float((ratios.min()+ratios.max())*.5)
    correction = np.clip(ratios/scale, .9, 1.1)
    fitted = span*scale*correction
    if np.any(abs(fitted/target-1) > .10000001):
        raise ValueError("Aspect ratio exceeds 10% fit tolerance")
    pivot = (lo+hi)/2
    pivot[1] = lo[1]
    return dict(basis=basis.tolist(), pivot=pivot.tolist(), uniform_scale=scale,
                axis_correction=correction.tolist(), span_xyz=fitted.tolist(), offset=list(map(float,offset)))


def placed_surfaces(raw, normalization, transform):
    """Transform split charts once. UVs already use the glTF origin."""
    n = normalization
    scale = np.asarray(n["axis_correction"]) * n["uniform_scale"]
    linear = transform[:3,:3] @ np.diag(scale) @ n["basis"]
    shift = transform[:3,:3] @ (n["offset"]-scale*n["pivot"]) + transform[:3,3]
    pieces = []
    for data, mat, maps in _decode(raw)[0]:
        normal = data["NORMAL"] @ np.linalg.inv(linear)
        lengths = np.linalg.norm(normal, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("Invalid hero normals")
        attrs = dict(data, POSITION=data["POSITION"] @ linear.T + shift, NORMAL=normal/lengths)
        pieces.append((attrs, deepcopy(mat), maps))
    return pieces
