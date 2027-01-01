"""Resolve an existing World or Creation into one self-contained delivery input."""
import math
import re
from pathlib import Path
from shutil import copyfile

import numpy as np
import trimesh

from ..core.atmosphere import ATMOSPHERE_PRESETS, INTERACTION_KINDS
from ..core.json_io import read, write
from ..core.scene import Scene
from ..core.style_spec import _ID as THEME_ID
from ..core.styles import MOODS, WORLD_STYLE_MAP as WORLD, textured_style
from ..core.walk_surfaces import walkable_uid
from .textures import validate_texture_style

# Frozen IDs from untagged 8.5 exports. Unknown and imported materials carry
# no style evidence. Delivery must stay independent of the live style packs.
_LEGACY_MATERIALS = {
    "genshin": {"oak_planks", "warm_plaster", "hearth_stone", "woven_rug", "linen_fabric",
                "painted_wood", "foliage_cluster", "glazed_ceramic", "brushed_brass"},
    "endfield": {"cast_concrete", "modular_panel", "ribbed_deck", "carbon_weave", "brushed_titanium",
                 "anodized_slate", "technical_polymer", "ceramic_panel", "synthetic_moss"},
}

HORIZON_TILE_MIN, HORIZON_TILE_MAX = .05, 50.

FIELDS = set("""views player routes editable locked probe relations lights size sun sun_energy sun_color
                mood theme_id style_spec_sha256 interior_bounds reflection_probe outdoor_horizon atmosphere interactions
                ambient ambient_color background filmic sun_shadow shadow_distance far ink simplify
                window_glow intent notes sky_top sky_horizon ground_horizon sky_ground bloom_intensity shadow_tint outline_color""".split())


def world_settings(folder):
    """Reuse the native guide and edit set when the World build is available."""
    if not folder.is_dir():
        return {}
    out = dict(filmic=True, ambient=.28, ambient_color="e1e3fa", background="abcee9", sun_energy=0)
    if (folder / "items.json").is_file():
        out["editable"] = read(folder / "items.json")
    if (folder / "rig.json").is_file():
        rig = read(folder / "rig.json")
        out["lights"] = [dict(at=at, color=color, energy=energy, range=reach,
                              shadow=shadow, size=size, attenuation=1.35)
                         for _, at, color, energy, reach, shadow, size in rig["lights"]]
        if rig.get("ornament") or rig.get("local_ornaments"):
            raise ValueError("World ornament overlays are not supported by deliver")
    if (folder / "guide.json").is_file():
        guide = read(folder / "guide.json")
        out["views"] = [dict(eye=g[1:4], at=g[4:7], fov=g[7]) for g in guide]
        path = [[g[1], g[3]] for g in guide]
        segments = [(a, b) for a, b in zip(path, path[1:]) if a != b]
        if segments:
            a, b = segments[0]
            out["player"] = dict(feet=[a[0], .035, a[1]], at=[b[0], 1.59, b[1]],
                                 height=1.7, radius=.20, walk_m=math.dist(a, b))
            out["routes"] = [{"id": f"guide-{i}", "from": start, "to": end}
                             for i, (start, end) in enumerate(segments[1:], 2)]
    return out


def _finite(x):
    try:
        return type(x) in (float, int) and math.isfinite(x)
    except OverflowError:
        return False


def vector(v, size=3):
    if not isinstance(v, list) or len(v) != size or not all(map(_finite, v)):
        raise ValueError(f"Expected {size} finite numbers, got {v}")
    return v


def validate_interior_bounds(bounds):
    x0, x1, y0, y1, z0, z1 = vector(bounds, 6)
    if not (1 <= x1-x0 <= 50 and 1.8 <= y1-y0 <= 12 and 1 <= z1-z0 <= 50):
        raise ValueError("Invalid interior_bounds dimensions")
    return bounds


def validate_outdoor_horizon(cfg):
    required = {"center_xz", "safe_radius", "floor_y", "ground_color", "tile_m", "sky_ambient"}
    optional = {"source_part"}
    if not isinstance(cfg, dict) or not (required <= cfg.keys() <= (required | optional)):
        raise ValueError("Invalid outdoor_horizon fields")
    if "source_part" in cfg:
        value = cfg["source_part"]
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Invalid outdoor_horizon source_part")
    if not all(abs(c) <= 10000.0 for c in vector(cfg["center_xz"], 2)):
        raise ValueError("Invalid outdoor_horizon center_xz range")
    for key, lo, hi in (("safe_radius", 2., 200.), ("floor_y", -1., 1.), ("sky_ambient", 0., 1.)):
        value = cfg[key]
        if type(value) not in (int, float) or not lo <= value <= hi:
            raise ValueError(f"Invalid outdoor_horizon {key}")
    if not all(HORIZON_TILE_MIN <= t <= HORIZON_TILE_MAX for t in vector(cfg["tile_m"], 2)):
        raise ValueError("Invalid outdoor_horizon tile_m")
    color = cfg["ground_color"]
    if not isinstance(color, str) or not re.fullmatch("#?[0-9a-fA-F]{6}", color):
        raise ValueError("Invalid outdoor_horizon ground_color")


def validate_atmosphere(cfg):
    required = {"preset", "density", "color", "secondary_color", "wind", "flicker", "bounds"}
    if not isinstance(cfg, dict) or not required <= cfg.keys() <= required | {"audio", "outdoor"}:
        raise ValueError("Invalid atmosphere fields")
    if not isinstance(cfg["preset"], str) or cfg["preset"] not in ATMOSPHERE_PRESETS:
        raise ValueError("Invalid atmosphere preset")
    for key in ("audio", "outdoor"):
        if type(cfg.get(key, False)) is not bool:
            raise ValueError(f"Invalid atmosphere {key}")
    for key in ("density", "wind", "flicker"):
        if not _finite(cfg[key]) or not 0 <= cfg[key] <= (2 if key == "density" else 1):
            raise ValueError(f"Invalid atmosphere {key}")
    for key in ("color", "secondary_color"):
        if not isinstance(cfg[key], str) or not re.fullmatch("#[0-9a-fA-F]{6}", cfg[key]):
            raise ValueError(f"Invalid atmosphere {key}")
    bounds = vector(cfg["bounds"], 6)
    if not all(abs(c) <= 10000.0 for c in bounds):
        raise ValueError("Invalid atmosphere bounds range")
    x0, x1, y0, y1, z0, z1 = bounds
    if not (1 <= x1-x0 <= 200 and 1.5 <= y1-y0 <= 40 and 1 <= z1-z0 <= 200):
        raise ValueError("Invalid atmosphere bounds")


def _nonblank(value, limit):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


def validate_interactions(rows, ids, lights, locked=()):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of interactions")
    fields = {"lamp": {"light_indices"}, "seat": {"seat_pos", "face_dir"},
              "door": {"hinge_offset", "open_deg"}, "inspect": {"caption"}}
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected an interaction object")
        uid, kind = row.get("uid"), row.get("kind")
        if not isinstance(uid, str) or uid not in ids or uid in seen:
            raise ValueError("Unknown or duplicate interaction uid")
        if uid in locked:
            raise ValueError(f"Invalid interaction on locked object {uid}")
        seen.add(uid)
        if not isinstance(kind, str) or kind not in INTERACTION_KINDS:
            raise ValueError("Invalid interaction kind")
        if row.keys() != {"uid", "kind", "label"} | fields[kind] or not _nonblank(row["label"], 80):
            raise ValueError(f"Invalid {kind} fields or label")
        if kind == "lamp":
            indices = row["light_indices"]
            if (not isinstance(indices, list) or any(type(i) is not int or not 0 <= i < len(lights) for i in indices)
                    or len(set(indices)) != len(indices)):
                raise ValueError("Invalid lamp light_indices")
        elif kind == "seat":
            vector(row["seat_pos"])
            if not any(vector(row["face_dir"])):
                raise ValueError("Invalid seat face_dir")
        elif kind == "door":
            vector(row["hinge_offset"])
            angle = row["open_deg"]
            if not _finite(angle) or not 0 < abs(angle) <= 170:
                raise ValueError("Invalid door open_deg")
        elif not _nonblank(row["caption"], 240):
            raise ValueError("Invalid inspect caption")


def validate(config, ids):
    if "theme_id" in config:
        theme_id = config["theme_id"]
        if not isinstance(theme_id, str) or not THEME_ID.fullmatch(theme_id):
            raise ValueError("Invalid theme_id")
    if "style_spec_sha256" in config:
        digest = config["style_spec_sha256"]
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError("Invalid style_spec_sha256")
    if "atmosphere" in config:
        validate_atmosphere(config["atmosphere"])
    if "interactions" in config:
        locked = set(config.get("locked", ()))
        validate_interactions(config["interactions"], ids, config.get("lights", []), locked=locked)
    if "mood" in config and config["mood"] not in ("day", "golden", "night"):
        raise ValueError("Invalid mood")
    if "interior_bounds" in config:
        validate_interior_bounds(config["interior_bounds"])
    if type(config.get("reflection_probe", False)) is not bool:
        raise ValueError("Invalid reflection_probe")
    if "outdoor_horizon" in config:
        if config.get("reflection_probe"):
            raise ValueError("reflection_probe cannot be used with outdoor_horizon")
        validate_outdoor_horizon(config["outdoor_horizon"])
    if config.get("reflection_probe") and "interior_bounds" not in config:
        raise ValueError("reflection_probe requires interior_bounds")
    for key in ("sky_top", "sky_horizon", "ground_horizon", "sky_ground", "shadow_tint", "outline_color"):
        if key in config and (not isinstance(config[key], str) or not re.fullmatch("#?[0-9a-fA-F]{6}", config[key])):
            raise ValueError(f"Invalid {key}")
    bloom = config.get("bloom_intensity", .12)
    if type(bloom) not in (int, float) or not 0 <= bloom <= 1:
        raise ValueError("Invalid bloom_intensity")
    if not config.get("views") or not config.get("player"):
        raise ValueError("Supply views and player via --settings")
    for view in config["views"]:
        direction = np.subtract(vector(view["at"]), vector(view["eye"]))
        if not np.any(np.cross(direction, vector(view.get("up", [0, 1, 0])))) or not 0 < view.get("fov", 55) < 180:
            raise ValueError("Invalid view")
    width, height = vector(config.get("size", [1600, 900]), 2)
    if not all(type(n) is int and 64 <= n <= 8192 for n in (width, height)):
        raise ValueError("Invalid viewport size")
    p = config["player"]
    feet, at = vector(p["feet"]), vector(p["at"])
    if feet[::2] == at[::2] or not p["height"] >= 2 * p["radius"] > 0 or not p["walk_m"] > 0:
        raise ValueError("Invalid player height, radius or walk")
    if any(k in p and not _finite(p[k]) for k in ("min_walk_y", "spawn_end_y")):
        raise ValueError("Invalid player elevation")
    elevations = [feet[1], p.get("spawn_end_y", feet[1])]
    names = {"spawn"}
    for r in config["routes"]:
        if any(k in r and not _finite(r[k]) for k in ("from_y", "to_y")):
            raise ValueError("Invalid route elevation")
        if (not isinstance(r["id"], str) or not r["id"] or r["id"] in names
                or vector(r.get("from", feet[::2]), 2) == vector(r["to"], 2)):
            raise ValueError("Invalid route or repeated ID")
        names.add(r["id"])
        elevations.extend(r[k] for k in ("from_y", "to_y") if k in r)
    if "min_walk_y" in p and not -2200. <= p["min_walk_y"] <= min(elevations) - .5:
        raise ValueError("Invalid min_walk_y")
    for key in ("editable", "locked"):
        rows = config[key]
        if not isinstance(rows, list) or len(set(rows)) != len(rows) or set(rows) - ids:
            raise ValueError(f"Invalid {key} IDs")
    for edge in config["relations"]:
        if (edge["kind"] not in ("support", "contact", "attach") or
                edge["parent"] == edge["child"] or {edge["parent"], edge["child"]} - ids):
            raise ValueError("Invalid object relation")
    probe = config.get("probe")
    if (not probe or probe["uid"] not in config["editable"] or probe["uid"] in config["locked"]
            or not any(vector(probe["shift"]))):
        raise ValueError("Supply an editable, unlocked probe with a nonzero shift")


def prepare(source, target, style, settings=None):
    root = Path(source)
    native = WORLD.get(style)
    if native and (root / native).is_dir():
        root = root / native
    if native and root.name.lower() in WORLD and root.name.lower() != style:
        raise ValueError("Wrong native World style")
    saved = root / "delivery.json"
    grouped = (root / "world.json").is_file()
    if grouped == bool(native) or grouped == (root / "manifest.json").is_file():
        raise ValueError("Use a World style for Low Poly/Voxel and a Creation export for Anime")
    glb, metadata = ("world.glb", "world.json") if grouped else ("Room.glb", "manifest.json")
    meta = read(root / metadata)
    manifest = meta.get("texture_manifest") if grouped else None
    if grouped and meta.get("style", style) != style:
        raise ValueError(f"Source style mismatch: authored {meta['style']!r}, requested {style!r}")
    if textured_style(style) or (isinstance(manifest, dict) and "style" in manifest):
        validate_texture_style(manifest, style)
        if "style" not in manifest and "style" not in meta and not saved.is_file():
            for origin, ids in _LEGACY_MATERIALS.items():
                if origin != style and ids.intersection(manifest["images"]):
                    raise ValueError(f"Legacy material style mismatch: authored {origin!r}, requested {style!r}")
            if not _LEGACY_MATERIALS.get(style, set()).intersection(manifest["images"]):
                # Scalar and imported-only sources may have no native IDs.
                # Incomplete legacy metadata is not evidence of a mismatch.
                signatures = {(3, 8501, 512): "genshin", (1, 8511, 512): "endfield", (2, 8511, 512): "endfield"}
                signature = tuple(manifest.get(k) for k in ("version", "seed", "size"))
                origin = signatures.get(signature) if all(type(v) is int for v in signature) else None
                if origin and origin != style:
                    raise ValueError(f"Legacy material style mismatch: authored {origin!r}, requested {style!r}")
    target.mkdir()
    files = [glb, metadata]
    if not grouped and any(row.get("original_collision") for row in meta.values()):
        files.append("Room.collision.glb")
    for name in files:
        copyfile(root / name, target / name)
    scene = Scene.load(target)
    opts = {k: v for k, v in scene.settings.items() if k in FIELDS}
    if saved.is_file():
        snapshot = read(saved)
        if snapshot.pop("style") != style:
            raise ValueError("Source belongs to a different style")
        if set(snapshot) - FIELDS:
            raise ValueError("Unknown keys in delivery.json")
        opts.update(snapshot)
    elif native and root.name == native:
        opts.update(world_settings(root.parent / "effective"))
    if settings:
        overrides = read(settings)
        # Checkpoint opt-in metadata. Runtime behavior comes from the derived settings.
        if type(overrides.pop("alive", False)) is not bool:
            raise ValueError("Expected boolean alive setting")
        if set(overrides) - FIELDS:
            raise ValueError(f"Unknown delivery settings: {sorted(set(overrides) - FIELDS)}")
        opts.update(overrides)
    ids = scene.instances.keys()
    opts.setdefault("locked", [])
    opts.setdefault("editable", [k for k in ids if k not in opts["locked"]])
    opts.setdefault("relations", [])
    opts.setdefault("routes", [])
    if "probe" not in opts:
        demo = scene.settings.get("demo") or {}
        uid = demo.get("uid") or next((k for k in opts["editable"] if k in ids
                                       and k not in opts["locked"] and scene.instances[k].collision), None)
        opts["probe"] = dict(uid=uid, shift=demo.get("shift", [.1, 0, 0]))
    validate(opts, ids)
    if ("mood" in opts or opts.get("reflection_probe")) and style not in MOODS:
        raise ValueError("Mood lighting requires a Creation style")
    write(target / "delivery.json", dict(style=style, **opts))
    objects, parts = {}, {}
    for uid, obj in scene.instances.items():
        # Match Godot's merge of transformed local bounding boxes, including rotated assets.
        corners = np.vstack([trimesh.bounds.corners(part.mesh.bounds) for part in obj.parts.values()])
        placed = trimesh.transform_points(corners, obj.mesh_transform)
        center = (placed.min(0) + placed.max(0)) * .5
        objects[uid] = {**obj.options, "center": center.tolist(), "collider": obj.collision,
                        "original_collision": obj.original_collision is not None}
        parts.update({name: part.material for name, part in obj.parts.items()})
    if textured_style(style):
        opts["texture_manifest"] = scene.settings.get("texture_manifest")
    opts["walk_surfaces"] = [u for u, obj in scene.instances.items() if obj.collision and walkable_uid(u)]
    return scene, dict(opts, style=style, objects=objects, parts=parts, triangles=scene.triangles), [
        target / name for name in files if name.endswith(".glb")]
