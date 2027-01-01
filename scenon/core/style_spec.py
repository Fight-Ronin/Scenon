"""Strict, self-contained snapshots of local material and lighting themes."""
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
import stat
from types import MappingProxyType

from PIL import Image

from .atmosphere import ATMOSPHERE_PRESETS
from .glb import bounded_bytes
from .json_io import parse
from .paths import local_file, local_path


THEME_ROOT = Path(__file__).resolve().parents[1] / "style" / "themes"
_PRIVATE_DIRS = {"views", "rounds", "creation_build", "world_build", "hero_cache"}
BASE_STYLE_MATERIALS = {
    "genshin": frozenset({"oak_planks", "warm_plaster", "hearth_stone", "woven_rug", "linen_fabric",
                          "painted_wood", "foliage_cluster", "glazed_ceramic", "brushed_brass"}),
    "endfield": frozenset({"cast_concrete", "modular_panel", "ribbed_deck", "carbon_weave",
                           "brushed_titanium", "anodized_slate", "technical_polymer", "ceramic_panel",
                           "synthetic_moss"}),
}
MAX_TILE_FILES = 27
MAX_TOTAL_TILE_BYTES = 48 << 20
ALLOWED_LIGHTING_KEYS = frozenset({
    "sun", "sun_energy", "sun_color", "ambient", "ambient_color", "shadow_tint", "outline_color",
    "sky_top", "sky_horizon", "ground_horizon", "sky_ground", "bloom_intensity", "ink",
})
_ID = re.compile(r"[a-z0-9][a-z0-9_-]{1,39}")
_ROLE = re.compile(r"[a-z0-9_]{1,32}")
_REQUIRED = {"version", "id", "label", "base_style", "description", "palette"}
_OPTIONAL = {"guidance", "role_colors", "materials", "lighting", "emissive", "atmosphere",
             "role_materials", "preserve_pigment_roles"}
_LIGHT_RANGES = {"sun_energy": (0, 2.2), "ambient": (.05, .8), "bloom_intensity": (0, 1), "ink": (0, 2)}
_SURFACE_RANGES = {"roughness_scale": (.1, 3), "metallic_bias": (-1, 1), "normal_scale": (0, 2.5)}
_SLOTS = ("albedo", "normal", "orm")


@dataclass(frozen=True)
class MaterialOverride:
    tint_hex: str | None = None
    roughness_scale: float = 1.0
    metallic_bias: float = 0.0
    normal_scale: float | None = None
    tile_m: tuple[float, float] | None = None
    albedo: str | None = None
    normal: str | None = None
    orm: str | None = None


@dataclass(frozen=True)
class EmissiveOverride:
    primary_hex: str | None = None
    secondary_hex: str | None = None
    strength: float = 1.0


@dataclass(frozen=True)
class AtmosphereOverride:
    preset: str | None = None
    density: float | None = None
    color: str | None = None
    secondary_color: str | None = None
    wind: float | None = None
    flicker: float | None = None


def _empty():
    return MappingProxyType({})


@dataclass(frozen=True)
class ExternalStyleSpec:
    version: int
    id: str
    label: str
    base_style: str
    description: str
    palette: tuple[str, ...]
    spec_sha256: str
    source_path: str
    guidance: str = ""
    role_colors: MappingProxyType = field(default_factory=_empty)
    materials: MappingProxyType = field(default_factory=_empty)
    lighting: MappingProxyType = field(default_factory=_empty)
    emissive: EmissiveOverride | None = None
    tile_bytes: MappingProxyType = field(default_factory=_empty, repr=False)
    atmosphere: AtmosphereOverride | None = None
    legacy_sha256: str | None = field(default=None, repr=False)
    role_materials: MappingProxyType = field(default_factory=_empty)
    preserve_pigment_roles: tuple[str, ...] = ()


def list_builtin_themes() -> tuple[str, ...]:
    return tuple(sorted(path.parent.name for path in THEME_ROOT.glob("*/style.json") if path.is_file()))


def _object(value, name, keys=None):
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object for {name}")
    if keys is not None and (unknown := value.keys() - keys):
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}")
    return value


def _validate_role(token, *, semantic=False):
    # Legacy role_colors accepted underscore-only keys.
    if not isinstance(token, str) or not _ROLE.fullmatch(token) or (semantic and not token.strip("_")):
        raise ValueError(f"Invalid role token {token!r}")


def _semantic_roles(doc):
    # Keep absent fields out of the canonical v1 document.
    materials = _object(doc.get("role_materials", {}), "role_materials")
    if len(materials) > 64:
        raise ValueError("Expected at most 64 role_materials")
    base = doc["base_style"]
    for token, key in materials.items():
        _validate_role(token, semantic=True)
        if not isinstance(key, str) or key not in BASE_STYLE_MATERIALS[base]:
            raise ValueError(f"Unknown material ID {key!r} for {base}")
    preserve = doc.get("preserve_pigment_roles", [])
    if not isinstance(preserve, list) or len(preserve) > 32:
        raise ValueError("Expected a list of at most 32 preserve_pigment_roles")
    seen = set()
    for token in preserve:
        _validate_role(token, semantic=True)
        norm = token.replace("_", "")  # The only separator allowed by _ROLE.
        if norm in seen:
            raise ValueError(f"Duplicate preserve_pigment_roles token {token!r}")
        seen.add(norm)
    return MappingProxyType(materials), tuple(preserve)


def _color(value):
    if not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value):
        raise ValueError(f"Expected #rrggbb color, got {value!r}")
    return value.lower()


def _number(value, key, lo=-math.inf, hi=math.inf):
    if type(value) in (int, float) and lo <= value <= hi:
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"Expected finite {key} in [{lo}, {hi}]")


def _vector(value, key, size, lo, hi):
    if not isinstance(value, list) or len(value) != size:
        raise ValueError(f"Expected {size} numbers for {key}")
    return tuple(_number(v, key, lo, hi) for v in value)


def _tile(path):
    raw = bounded_bytes(path, 8 << 20)
    try:
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
            if max(image.size) > 2048:
                raise ValueError(f"Tile dimensions exceed 2048 pixels: {path.name}")
            image.verify()
        # verify() alone does not decode the compressed pixels.
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
            image.load()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Invalid PNG or JPEG tile: {path.name}") from exc
    return raw


def _identity(path):
    info = path.lstat()
    return info.st_dev, info.st_ino


def _view_inodes(folder):
    """Inventory regular files without opening images or following directory links."""
    for path in folder.iterdir():
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            yield from _view_inodes(path)
        elif stat.S_ISREG(info.st_mode):
            yield info.st_dev, info.st_ino


def _materials(doc, root, base_style, excluded_tile_dirs, *, forbidden_roots, view_inodes):
    materials = _object(doc.get("materials", {}), "materials")
    # On case-insensitive filesystems resolve() may retain the caller's spelling.
    private_dirs = {_identity(folder) for folder in forbidden_roots if folder.is_dir()}
    for key in materials:
        if key not in BASE_STYLE_MATERIALS[base_style]:
            raise ValueError(f"Unknown material ID {key!r} for {base_style}")
    overrides, paths, files = {}, {}, {}
    total_bytes = 0
    for key, row in materials.items():
        _object(row, key, MaterialOverride.__dataclass_fields__)
        if "tint_hex" in row:
            row["tint_hex"] = _color(row["tint_hex"])
        for name, bounds in _SURFACE_RANGES.items():
            if name in row:
                row[name] = _number(row[name], name, *bounds)
        if "tile_m" in row:
            row["tile_m"] = _vector(row["tile_m"], "tile_m", 2, .05, 20.)
        for slot in _SLOTS:
            if slot not in row:
                continue
            name = row[slot]
            if not isinstance(name, str) or not name or any(c in name for c in ("\\", ":", "\0")):
                raise ValueError(f"Invalid relative tile path for {key}.{slot}")
            path = local_file(root, name)
            if (_identity(path) in view_inodes
                    or any(path.is_relative_to(folder) for folder in forbidden_roots)
                    or (private_dirs and any(_identity(parent) in private_dirs for parent in path.parents))
                    or any(part.casefold() in excluded_tile_dirs for part in path.relative_to(root).parts[:-1])):
                raise ValueError("Theme tile references a private checkpoint directory")
            paths[key, slot] = path
        overrides[key] = MaterialOverride(**row)
    # Check the entire inventory before opening even the first texture.
    for path in dict.fromkeys(paths.values()):
        if len(files) >= MAX_TILE_FILES:
            raise ValueError(f"Too many tile files (maximum {MAX_TILE_FILES})")
        raw = _tile(path)
        total_bytes += len(raw)
        if total_bytes > MAX_TOTAL_TILE_BYTES:
            raise ValueError(f"Total tile bytes exceed {MAX_TOTAL_TILE_BYTES}")
        files[path] = raw
    tiles = {key: files[path] for key, path in paths.items()}
    return MappingProxyType(overrides), MappingProxyType(tiles)


def _lighting(doc):
    lighting = _object(doc.get("lighting", {}), "lighting", ALLOWED_LIGHTING_KEYS)
    for key, value in lighting.items():
        if key == "sun":
            lighting[key] = _vector(value, key, 3, -360., 360.)
        elif key in _LIGHT_RANGES:
            lighting[key] = _number(value, key, *_LIGHT_RANGES[key])
        else:
            lighting[key] = _color(value)
    return MappingProxyType(lighting)


def _emissive(doc):
    if "emissive" not in doc:
        return None
    row = _object(doc["emissive"], "emissive", EmissiveOverride.__dataclass_fields__)
    for key, value in row.items():
        row[key] = _number(value, key, 0, 3) if key == "strength" else _color(value)
    return EmissiveOverride(**row)


def _atmosphere(doc):
    if "atmosphere" not in doc:
        return None
    row = _object(doc["atmosphere"], "atmosphere", AtmosphereOverride.__dataclass_fields__)
    for key, value in row.items():
        if key == "preset":
            if not isinstance(value, str) or value not in ATMOSPHERE_PRESETS:
                raise ValueError("Invalid atmosphere preset")
        elif key in ("color", "secondary_color"):
            row[key] = _color(value)
        else:
            row[key] = _number(value, key, 0, 2 if key == "density" else 1)
    return AtmosphereOverride(**row)


def tile_path(raw):
    extension = ".png" if raw.startswith(b"\x89PNG") else ".jpg"
    return f"tiles/{sha256(raw).hexdigest()[:16]}{extension}"


def load_style_spec(path_or_name: str | Path, *, excluded_tile_dirs=(), work_dir=None) -> ExternalStyleSpec:
    name = str(path_or_name)
    path = Path(name)
    if _ID.fullmatch(name) and (THEME_ROOT / name / "style.json").is_file():
        path = THEME_ROOT / name
    if path.is_dir():
        path /= "style.json"
    path = local_file(path.parent, path.name)
    forbidden_roots, view_inodes = (), set()
    if work_dir is not None:
        work = local_path(work_dir)
        forbidden_roots = tuple((work / name).resolve() for name in _PRIVATE_DIRS)
        views = local_path(work / "views")
        if views.is_dir():
            view_inodes.update(_view_inodes(views))
        # Compare directory identities as well as spelling on case-insensitive volumes.
        if work.is_dir():
            for parent in path.parents:
                if parent.samefile(work):
                    if any(part.casefold() in _PRIVATE_DIRS for part in path.parent.relative_to(parent).parts):
                        raise ValueError("StyleSpec lies in a private checkpoint directory")
                    excluded_tile_dirs = _PRIVATE_DIRS.union(excluded_tile_dirs)
                    break
    doc = _object(parse(bounded_bytes(path, 256 << 10).decode("utf-8")), "style", _REQUIRED | _OPTIONAL)
    if missing := _REQUIRED - doc.keys():
        raise ValueError(f"Missing style keys: {sorted(missing)}")
    if type(doc["version"]) is not int or doc["version"] != 1:
        raise ValueError("Expected style version 1")
    if not isinstance(doc["id"], str) or not _ID.fullmatch(doc["id"]):
        raise ValueError("Invalid style id")
    if not isinstance(doc["base_style"], str) or doc["base_style"] not in BASE_STYLE_MATERIALS:
        raise ValueError("Expected genshin or endfield base_style")
    for key, limit in (("label", 64), ("description", 500), ("guidance", 2000)):
        value = doc.get(key, "")
        if not isinstance(value, str) or len(value) > limit or (key == "label" and not value.strip()):
            raise ValueError(f"Invalid {key} (maximum {limit} characters)")
    if not isinstance(doc["palette"], list) or not 3 <= len(doc["palette"]) <= 8:
        raise ValueError("Expected 3 to 8 palette colors")
    doc["palette"] = tuple(map(_color, doc["palette"]))
    roles = _object(doc.get("role_colors", {}), "role_colors")
    for key, value in roles.items():
        _validate_role(key)
        roles[key] = _color(value)
    role_materials, preserve = _semantic_roles(doc)
    lighting = _lighting(doc)
    emissive = _emissive(doc)
    atmosphere = _atmosphere(doc)
    materials, tiles = _materials(doc, path.parent, doc["base_style"], excluded_tile_dirs,
                                  forbidden_roots=forbidden_roots, view_inodes=view_inodes)
    hashes = [(key, slot, sha256(raw).hexdigest()) for (key, slot), raw in sorted(tiles.items())]

    def fingerprint():
        canonical = json.dumps([doc, hashes], sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(canonical.encode()).hexdigest()

    # Relocating a verified tile into a checkpoint must preserve the theme identity.
    legacy = fingerprint()
    for (key, slot), raw in tiles.items():
        doc["materials"][key][slot] = tile_path(raw)
    return ExternalStyleSpec(
        **{k: doc[k] for k in _REQUIRED}, guidance=doc.get("guidance", ""),
        role_colors=MappingProxyType(roles), materials=materials, lighting=lighting, emissive=emissive,
        role_materials=role_materials, preserve_pigment_roles=preserve,
        atmosphere=atmosphere,
        tile_bytes=tiles, spec_sha256=fingerprint(), legacy_sha256=legacy, source_path=str(path),
    )


def lighting_overrides(spec: ExternalStyleSpec) -> dict:
    result = dict(spec.lighting)
    for key, value in result.items():
        if isinstance(value, str):
            result[key] = value[1:].upper() if spec.base_style == "endfield" else value[1:].lower()
        elif key == "sun":
            result[key] = list(value)
    return result
