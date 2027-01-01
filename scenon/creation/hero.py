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
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
import trimesh

from ..core.glb import accessor_layout, array, embedded_image, load_glb
from ..core.placement import center_of_mass_3d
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


_AXIS_VECTORS = {sign+axis: d*np.eye(3)[i] for i, axis in enumerate("XYZ") for sign, d in [("+", 1.0), ("-", -1.0)]}
_BASE_NORM_KEYS = frozenset({"basis", "pivot", "uniform_scale", "axis_correction", "span_xyz", "offset"})
_CLOUD_OVERRIDE_KEYS = frozenset({"contain_only", "level_base", "front_override"})


def _check_finite_vec3(value, name: str, *, positive: bool = False) -> np.ndarray:
    if isinstance(value, (str, bytes)) or not hasattr(value, "__len__") or len(value) != 3:
        raise ValueError(f"Invalid hero {name}")
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in value):
        raise ValueError(f"Invalid scalar in hero {name}")
    arr = np.asarray(value, float)
    if arr.shape != (3,) or not np.isfinite(arr).all() or (positive and float(arr.min()) <= 0.0):
        raise ValueError(f"Invalid hero {name}")
    return arr


def _has_bool(obj) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, (list, tuple)):
        return any(_has_bool(v) for v in obj)
    return False


def _support_stability(hv: np.ndarray, com: np.ndarray, u: np.ndarray, tol: float) -> tuple[float, float] | None:
    """Return (support_area, com_margin) if com projects strictly inside u's resting polygon."""
    proj_h = hv @ u
    on_plane = hv[proj_h <= float(proj_h.min()) + tol]
    if len(on_plane) < 3:
        return None
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    ax = np.cross(u, ref)
    ax /= np.linalg.norm(ax)
    basis2 = np.stack([ax, np.cross(u, ax)])
    try:
        poly = ConvexHull(on_plane @ basis2.T)
    except QhullError:
        return None
    margin = float(-np.max(poly.equations[:, :2] @ (com @ basis2.T) + poly.equations[:, 2]))
    return (float(poly.volume), margin) if margin > 0.0 else None


def _stable_up(points: np.ndarray, up: np.ndarray, max_tilt_deg: float = 15.0) -> np.ndarray:
    """Return the most stable lower-hull resting normal within max_tilt_deg of up."""
    if not len(points) or len(points) % 3 or not np.isfinite(points).all():
        return up
    span = float(np.ptp(points, axis=0).max())
    if not (span > 1e-6):
        return up
    mesh = trimesh.Trimesh(points, np.arange(len(points)).reshape(-1, 3), process=False)
    com = center_of_mass_3d(mesh)
    if com is None or not np.isfinite(com).all():
        return up
    try:
        hull = ConvexHull(points)
    except QhullError:
        return up
    hv = hull.points[hull.vertices]
    tol = max(1e-4, 0.002 * span)
    if _support_stability(hv, com, up, tol) is not None:
        return up
    cand_up = -hull.equations[:, :3]
    aligned = np.flatnonzero((cand_up @ up) >= float(np.cos(np.radians(max_tilt_deg))))
    if not len(aligned):
        return up
    # Group nearly coplanar facets by 0.01-rounded normal and cap smooth hulls deterministically.
    buckets = {}
    for fi in aligned:
        u = cand_up[fi]
        key = tuple(np.round(u, 2))
        if key not in buckets:
            buckets[key] = [1, u]
        else:
            buckets[key][0] += 1
    ranked = sorted(buckets.items(), key=lambda item: (-item[1][0], item[0]))[:64]
    best_up, best_score = up, (-1.0, -1.0)
    for _, (_, u) in ranked:
        u_unit = u / np.linalg.norm(u)
        score = _support_stability(hv, com, u_unit, tol)
        if score is not None and score > best_score:
            best_score = score
            best_up = u_unit
    return best_up


@lru_cache(maxsize=12)
def _cached_stable_up(raw: bytes, up_name: str) -> tuple[float, float, float]:
    surfaces, _ = _decode(raw)
    raw_points = np.vstack([a["POSITION"] for a, _, _ in surfaces])
    u = _stable_up(raw_points, _AXIS_VECTORS[up_name])
    return (float(u[0]), float(u[1]), float(u[2]))


def _resolve_axes(raw, *, entry=None, level_base=False, front_override=None):
    surfaces, extras = _decode(raw)
    if entry is not None and "front" in entry and "front" in extras and entry["front"] != extras["front"]:
        raise ValueError("Conflicting hero front declarations")
    if entry is not None and (level_base or front_override is not None):
        raise ValueError("Indexed hero does not allow orientation overrides")
    axes = {**extras, **(entry or {})}
    if front_override is not None:
        if not isinstance(front_override, str) or front_override not in _AXIS_VECTORS:
            raise ValueError("Invalid hero front override")
        axes["front"] = front_override
    up_name, front_name = axes.get("up"), axes.get("front")
    up, front = _AXIS_VECTORS.get(up_name), _AXIS_VECTORS.get(front_name)
    if up is None or front is None or up @ front:
        raise ValueError("Missing or ambiguous hero up/front")
    metres = {"m": 1., "cm": .01, "mm": .001}.get(axes.get("units", "m"))
    if metres is None:
        raise ValueError("Unknown hero units")
    raw_points = np.vstack([a["POSITION"] for a, _, _ in surfaces])
    if level_base:
        up_eff = np.asarray(_cached_stable_up(raw, up_name), float)
    else:
        up_eff = up
    front_eff = front - float(front @ up_eff) * up_eff
    norm_f = float(np.linalg.norm(front_eff))
    if not (norm_f > 1e-6):
        raise ValueError("Degenerate hero front after leveling")
    front_eff = front_eff / norm_f
    basis = np.array([np.cross(front_eff, up_eff), up_eff, -front_eff]) * metres
    return raw_points, basis, axes


def cardinal_fronts(raw, target, *, level_base=True) -> list[str]:
    """Order the four cardinal horizontal fronts by best aspect match to target."""
    target_arr = _check_finite_vec3(target, "target", positive=True)
    raw_points, _, axes = _resolve_axes(raw, level_base=level_base)
    up = _AXIS_VECTORS[axes["up"]]
    declared = axes["front"]
    candidates = [name for name, vec in _AXIS_VECTORS.items() if abs(float(vec @ up)) < 1e-6]
    scored = []
    for name in candidates:
        _, basis, _ = _resolve_axes(raw, level_base=level_base, front_override=name)
        pts = raw_points @ basis.T
        span = pts.max(0) - pts.min(0)
        ratios = target_arr / np.maximum(span, 1e-6)
        spread = float(ratios.max() / max(float(ratios.min()), 1e-6))
        scored.append((round(spread, 4), 0 if name == declared else 1, name))
    scored.sort()
    return [name for _, _, name in scored]


def fit_asset(raw, target, *, entry=None, offset=(0,0,0), allow_uniform_fallback=False, contain_only=False,
              level_base=False, front_override=None):
    """Normalize in asset space. The approved envelope and its base precede authored yaw."""
    target = _check_finite_vec3(target, "target", positive=True)
    offset_arr = _check_finite_vec3(offset, "offset")
    if contain_only and (not allow_uniform_fallback or entry is not None):
        raise ValueError("contain_only requires cloud uniform fallback")
    raw_points, basis, _ = _resolve_axes(raw, entry=entry, level_base=level_base, front_override=front_override)
    points = raw_points @ basis.T
    lo, hi = points.min(0), points.max(0)
    span = hi-lo
    if not np.isfinite(span).all() or min(span) < 1e-6:
        raise ValueError("Invalid or collapsed hero span")
    if np.linalg.matrix_rank(points-points.mean(0)) < 3:
        raise ValueError("Collapsed hero volume")
    if entry is not None and not np.allclose(span, entry["span_xyz"], atol=1e-5, rtol=1e-5):
        raise ValueError("Indexed span differs from actual bounds")
    ratios = target/span
    if contain_only:
        if float(ratios.max() / ratios.min()) > 2.2:
            raise ValueError("Aspect ratio exceeds 10% fit tolerance")
        scale = float(ratios.min())
        while scale > 0.0 and np.any(span * scale > target):
            scale = float(np.nextafter(scale, 0.0))
        correction = np.ones(3)
        fitted = span * scale
        if not (scale > 0.0) or np.any(fitted > target):
            raise ValueError("Contained hero exceeds target envelope")
    else:
        # Minimax relative correction. Exact fit when all three ratios fit the band.
        scale = float((ratios.min()+ratios.max())*.5)
        correction = np.clip(ratios/scale, .9, 1.1)
        fitted = span*scale*correction
        if np.any(abs(fitted/target-1) > .10000001):
            if not allow_uniform_fallback or entry is not None or float(ratios.max() / ratios.min()) > 2.2:
                raise ValueError("Aspect ratio exceeds 10% fit tolerance")
            # Preserve authentic generated proportions without squashing into a rough draft box.
            height_scale = float(target[1] / span[1])
            xz_ratio = (span[::2] * height_scale) / target[::2]
            scale = height_scale if np.all((xz_ratio >= .45) & (xz_ratio <= 2.2)) else float(ratios.min())
            correction = np.ones(3)
            fitted = span * scale
    pivot = (lo+hi)/2
    pivot[1] = lo[1]
    return dict(basis=basis.tolist(), pivot=pivot.tolist(), uniform_scale=scale,
                axis_correction=correction.tolist(), span_xyz=fitted.tolist(), offset=offset_arr.tolist())


def cloud_fit_candidates(raw, target, offset):
    """Yield unique canonical normalization dicts for a cloud hero (default first, then contained/leveled)."""
    seen = set()

    def _emit(contain_only=False, level_base=False, front_opt=None):
        norm = fit_asset(raw, target, offset=offset, allow_uniform_fallback=True,
                         contain_only=contain_only, level_base=level_base, front_override=front_opt)
        sig = _canonical_json(norm)
        if sig in seen:
            return None
        seen.add(sig)
        extra = {k: v for k, v in (("contain_only", contain_only), ("level_base", level_base),
                                   ("front_override", front_opt)) if v}
        return dict(norm, **extra) if extra else norm

    for contain_only in (False, True):
        try:
            cand = _emit(contain_only=contain_only)
        except ValueError:
            cand = None
        if cand is not None:
            yield cand
    fronts = cardinal_fronts(raw, target, level_base=True)
    for contain_only in (False, True):
        for front_opt in fronts:
            try:
                cand = _emit(contain_only=contain_only, level_base=True, front_opt=front_opt)
            except ValueError:
                cand = None
            if cand is not None:
                yield cand


def _canonical_json(data) -> str:
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def verify_normalization(raw, pin: dict, *, entry=None, expected_target=None, expected_offset=None):
    """Fail-closed verification of a pinned asset normalization against raw bytes and spec envelope."""
    fit = pin.get("normalization")
    if not isinstance(fit, dict):
        raise ValueError("Missing hero normalization")
    is_cloud = pin.get("route") == "cloud_concept_3d"
    allowed = _BASE_NORM_KEYS | (_CLOUD_OVERRIDE_KEYS if is_cloud else frozenset())
    extra = set(fit) - _BASE_NORM_KEYS
    if not _BASE_NORM_KEYS <= fit.keys() or not set(fit) <= allowed:
        raise ValueError(f"Unsupported normalization keys on {pin.get('route')} asset")
    for k in _BASE_NORM_KEYS:
        if _has_bool(fit[k]):
            raise ValueError(f"Invalid boolean in normalization field {k}")
    target = _check_finite_vec3(pin.get("target_span_xyz"), "target_span_xyz", positive=True)
    offset = _check_finite_vec3(fit["offset"], "offset")
    if expected_target is not None and not np.allclose(target, expected_target, atol=2e-6, rtol=0.0):
        raise ValueError("Pinned target_span_xyz disagrees with spec envelope")
    if expected_offset is not None and not np.allclose(offset, expected_offset, atol=2e-6, rtol=0.0):
        raise ValueError("Pinned normalization offset disagrees with spec envelope")
    contain_only = False
    level_base = False
    front_override = None
    if extra:
        if "contain_only" in fit:
            if fit["contain_only"] is not True:
                raise ValueError("Non-canonical contain_only override")
            contain_only = True
        if "level_base" in fit or "front_override" in fit:
            if fit.get("level_base") is not True or not isinstance(fit.get("front_override"), str):
                raise ValueError("Non-canonical level_base/front_override combination")
            level_base = True
            front_override = fit["front_override"]
    expected_fit = {k: fit[k] for k in _BASE_NORM_KEYS}
    recomputed = fit_asset(raw, target, entry=entry, offset=offset, allow_uniform_fallback=is_cloud,
                           contain_only=contain_only, level_base=level_base, front_override=front_override)
    if _canonical_json(recomputed) != _canonical_json(expected_fit):
        raise ValueError("Changed normalization")
    if contain_only:
        try:
            unconstrained = fit_asset(raw, target, entry=entry, offset=offset, allow_uniform_fallback=True,
                                      contain_only=False, level_base=level_base, front_override=front_override)
        except ValueError:
            unconstrained = None
        if unconstrained is not None and _canonical_json(unconstrained) == _canonical_json(recomputed):
            raise ValueError("Ineffective contain_only override")
    if level_base:
        try:
            default_fit = fit_asset(raw, target, entry=entry, offset=offset, allow_uniform_fallback=True,
                                    contain_only=contain_only, level_base=False, front_override=None)
        except ValueError:
            default_fit = None
        if default_fit is not None and _canonical_json(default_fit) == _canonical_json(recomputed):
            raise ValueError("Ineffective level_base override")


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
