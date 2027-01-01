"""Stage 3 entry points, free-orbit views, probe selection and delivery settings."""
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import trimesh as tm

from ..core.atmosphere import build_alive_settings
from ..core.glb import srgb_to_linear
from ..core.json_io import read, write
from ..core.scene import Scene
from ..core.styles import STYLES, WORLD_STYLE_MAP, strict_style, textured_style
from ..delivery.build import check_endpoint
from ..delivery.config import HORIZON_TILE_MAX, HORIZON_TILE_MIN, validate_outdoor_horizon, world_settings
from . import agent
from .author import (
    FIXED_ROLES, STYLE_GUIDANCE, _anime_author_prompt, _compact_anchors, _finite_number,
    _hex6, _sanitize_anime_lighting, _sanitize_world_doc,
    _world_author_prompt, author_and_compile, compile_anime_spec, compile_spec,
    compile_world_spec, fixed_uids,
)
from .bind import _ARCH_EXACT, _ARCH_PATTERN, _dependent_closure, _is_arch_uid, validate_contacts
from .clearance import (
    PLAYER_HEIGHT, PLAYER_RADIUS, _component_bounds,
    _floor_geometry, _overhead_bounds, _overhead_components,
    _projected_areas, _projected_floor_tops, _projected_overlap_area, _ray_triangle_hits,
    _select_free_orbit_views, _sightline_clear, _union_polygon_area,
)
from .corridor import (
    MAX_SNAP, _astar_grid, _build_walk_grid, _clip_triangle_polygon, _diagnose_corridor_failure,
    _furniture_bridge, _legacy_path, _nearest_cells, _plan_walk_route, _point_to_segment_dist2,
    _rasterize_obstacle_triangles, _segment_hits, _strict_plan, _supported_run, _swept_centers,
    _walk_grids, _walk_waypoints, check_walk_corridor,
)


def _free_orbit_views(scene: Scene, observation: dict) -> list[dict]:
    """Return up to two clear interior views, preferring opposite corners."""
    views, _ = _select_free_orbit_views(scene, observation)
    return views


def select_probe(scene: Scene, locked_set: set[str], editable: list[str], relations: list[dict],
                 preferred_uid: str | None = None, shift_hint: list[float] | None = None) -> dict | None:
    """Return the first permitted probe whose rounded endpoint introduces no intersections."""
    shifts = []
    if shift_hint is not None:
        x, z = (_finite_number(shift_hint[i], 0.0) for i in (0, 2))
        scale = 0.25 / max(0.25, math.hypot(x, z))
        hint = [round(x * scale, 3), 0.0, round(z * scale, 3)]
        if math.hypot(*hint) > 0.25:  # Rounding a diagonal can push it outside the radius.
            hint = [math.trunc(v * scale * 1000) / 1000 for v in (x, 0, z)]
        if any(hint):
            shifts.append(hint)
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))
    for step in (0.10, 0.06, 0.05, 0.04):
        for dx, dz in directions:
            shift = [dx * step, 0.0, dz * step]
            if shift not in shifts:
                shifts.append(shift)

    for uid in sorted(editable, key=lambda uid: uid != preferred_uid):
        if not scene.instances[uid].collision:
            continue
        moved = _dependent_closure(uid, relations)
        if moved & locked_set:
            continue
        for shift in shifts:
            try:
                check_endpoint(scene, {"moved": sorted(moved), "shift": shift})
            except ValueError:
                continue
            return {"uid": uid, "shift": shift}
    return None


def _srgb_hex(rgb) -> str:
    x = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(x <= .0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - .055)
    return np.rint(srgb * 255).astype("u1").tobytes().hex()


def _floor_color(mesh) -> str | None:
    visual = mesh.visual
    if visual.kind in ("vertex", "face"):
        colors = visual.vertex_colors if visual.kind == "vertex" else visual.face_colors
        if len(colors):
            return _srgb_hex(colors[:, :3].mean(axis=0) / 255.0)

    material = getattr(visual, "material", None)
    factor = getattr(material, "baseColorFactor", None)
    if visual.kind != "texture" and factor is None:
        return None
    # construct.py stores a linear glTF factor. Only the albedo texels are sRGB.
    rgba = np.ones(4) if factor is None else np.asarray(factor)
    rgb = rgba[:3].astype(float)
    if rgba.dtype == np.uint8 or rgba.max() > 1.0:
        rgb /= 255.0
    image = getattr(material, "baseColorTexture", None)
    if image is not None:
        counts = np.asarray(image.convert("RGB").histogram()).reshape(3, 256)
        rgb = rgb * (counts @ srgb_to_linear(np.arange(256)) / max(1, image.width * image.height))
    if visual.kind == "texture":
        # Trimesh keeps glTF COLOR_0 alongside the UVs on TextureVisuals.
        vcol = getattr(visual, "vertex_colors", None)
        if vcol is None:
            vcol = getattr(visual, "vertex_attributes", {}).get("color")
        if vcol is not None:
            colors = np.asarray(vcol)
            if colors.ndim == 2 and len(colors) and colors.shape[1] in (3, 4):
                linear = colors[:, :3]
                scale = 255.0 if linear.dtype == np.uint8 or linear.max() > 1.0 else 1.0
                rgb *= linear.mean(axis=0) / scale
    return _srgb_hex(rgb)


def _rounded(value, digits=3) -> float:
    v = round(float(value), digits)
    return 0.0 if v == 0.0 else v


def _floor_tile(value) -> list[float]:
    pair = value if isinstance(value, (list, tuple)) else (value, value)
    if len(pair) != 2 or not all(type(t) in (int, float) and math.isfinite(t) and t > 0 for t in pair):
        return [1.0, 1.0]
    return [_rounded(min(HORIZON_TILE_MAX, max(HORIZON_TILE_MIN, t)), 6) for t in pair]


def _is_excluded_floor_part(part) -> bool:
    material = part.material
    if material.get("family") in ("emissive", "unlit", 7, 9) or material.get("unlit"):
        return True
    if _hex6(material.get("emission"), "#000000") != "#000000":
        return True
    factor = getattr(getattr(part.mesh.visual, "material", None), "emissiveFactor", None)
    return factor is not None and bool(max(factor[:3], default=0.) > 0.0)


def _floor_surface(floor) -> tuple[str, list[float], str | None]:
    """Use the first colored part, retaining the first eligible tile as a fallback."""
    first = None
    parts = floor.parts.items() if floor else ()
    for name, part in parts:
        if _is_excluded_floor_part(part):
            continue
        if first is None:
            first = part
        color = _floor_color(part.mesh)
        if color is not None:
            return color, _floor_tile(part.material.get("tile_m")), name
    return "7f9a54", _floor_tile(first.material.get("tile_m") if first else None), None


def _named_floor_height(floor) -> tuple[float, float] | None:
    """Return the area and height of the dominant upward-facing level in range."""
    areas = {}
    for part in floor.parts.values():
        mesh = part.mesh.copy().apply_transform(floor.mesh_transform)
        ys = mesh.triangles[:, :, 1]
        horizontal = (mesh.face_normals[:, 1] > .9) & (np.ptp(ys, axis=1) <= 1e-6)
        heights = ys[horizontal].mean(axis=1)
        valid = (heights >= -1.0) & (heights <= 1.0)
        levels, ids = np.unique(heights[valid].round(6), return_inverse=True)
        for level, area in zip(levels, np.bincount(ids, weights=mesh.area_faces[horizontal][valid])):
            if -1.0 <= level <= 1.0:
                areas[level] = areas.get(level, 0.) + area
    if not areas:
        return None
    top = max(areas, key=areas.get)
    return areas[top], top


def _outdoor_horizon(scene: Scene, observation: dict, views: list[dict]) -> dict | None:
    """Keep the garden and all delivery cameras inside the flat apron."""
    if observation.get("has_ceiling") is not False:
        return None

    instances, points = {}, []
    for uid, obj in scene.instances.items():
        parts, corners = {}, []
        for name, part in obj.parts.items():
            if not len(part.mesh.vertices):
                continue
            bounds = part.mesh.bounds
            if bounds is None or not len(bounds):
                continue
            if not np.isfinite(bounds).all():
                raise ValueError(f"Non-finite outdoor_horizon bounds for {uid}/{name}")
            parts[name] = part
            corners.append(tm.bounds.corners(bounds))
        if parts:
            world = tm.transform_points(np.vstack(corners), obj.mesh_transform)
            if not np.isfinite(world).all():
                raise ValueError(f"Non-finite outdoor_horizon world bounds for {uid}")
            points.extend(world[:, ::2])
            instances[uid] = obj if len(parts) == len(obj.parts) else replace(obj, parts=parts)

    priority = ("Floor", "FloorSlab")
    candidates = [instances[uid] for uid in priority if uid in instances]
    candidates.extend(obj for uid, obj in instances.items()
                      if uid not in priority and uid.lower() in ("floor", "floorslab", "ground"))
    floor = candidates[0] if candidates else None
    best = None
    for candidate in candidates:
        level = _named_floor_height(candidate)
        if level is not None and (best is None or (
                level[0] > best[0] and not math.isclose(level[0], best[0], rel_tol=1e-12, abs_tol=1e-12))):
            floor, best = candidate, level
    if best is None:
        floors, top, _ = _floor_geometry(Scene(instances))
        floor_y = _rounded(top, 4) if floors and -1.0 <= top <= 1.0 else 0.0
    else:
        floor_y = _rounded(best[1], 4)

    if "floor_bounds" in observation:
        bounds = observation["floor_bounds"]
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 4
                or not all(type(v) in (int, float) and math.isfinite(v) for v in bounds)
                or bounds[1] < bounds[0] or bounds[3] < bounds[2]):
            raise ValueError("Invalid observation floor_bounds")
        x0, x1, z0, z1 = bounds
        points.extend((x, z) for x in (x0, x1) for z in (z0, z1))
    elif points:
        (x0, z0), (x1, z1) = np.min(points, axis=0), np.max(points, axis=0)
    else:
        x0 = x1 = z0 = z1 = 0.0
    center = [_rounded((x0 + x1) * .5), _rounded((z0 + z1) * .5)]
    points.extend(view[key][::2] for view in views for key in ("eye", "at"))
    radius = max((math.dist(center, p) for p in points), default=0.0) + 2.0
    if radius > 200.0:
        raise ValueError("Outdoor scene exceeds supported outdoor_horizon safe_radius limit (200m)")

    color, tile, part_name = _floor_surface(floor)
    result = dict(center_xz=center, safe_radius=_rounded(max(6.0, radius)),
                  floor_y=floor_y, ground_color=color, tile_m=tile, sky_ambient=.45)
    if isinstance(part_name, str) and part_name.strip():
        result["source_part"] = part_name
    validate_outdoor_horizon(result)
    return result


def build_delivery_settings(scene_dir: Path, observation: dict, binding: dict, style: str,
                            work_dir: Path, *, refine_summary: dict | None = None,
                            strict_route: bool | None = None, archived_views: list | None = None) -> Path:
    """Synthesize validated delivery_settings.json for scenon deliver (8.0.1)."""
    scene = Scene.load(scene_dir)
    ids = list(scene.instances.keys())
    id_set = set(ids)

    strict = strict_style(style) if strict_route is None else strict_route
    if strict:
        validate_contacts(binding, id_set)
    locked_set = fixed_uids(ids, binding)
    locked = [uid for uid in ids if uid in locked_set]
    editable = [uid for uid in ids if uid not in locked_set and scene.instances[uid].collision]
    if not editable:
        raise ValueError("Scene has no unlocked collider-enabled editable object for delivery verification")

    relations = [
        r for r in binding.get("relations", [])
        if r["parent"] in id_set and r["child"] in id_set and r["parent"] != r["child"]
    ]

    probe = binding.get("probe", {})
    chosen_probe = select_probe(scene, locked_set, editable, relations, probe.get("uid"), probe.get("shift_hint"))
    if chosen_probe is None:
        raise ValueError("No collision-free probe shift found for any editable object")

    player, routes = _plan_walk_route(
        scene,
        binding["walk_task"]["start_xz"],
        binding["walk_task"]["end_xz"],
        observation, strict=strict,
    )

    matched_views = [
        {"eye": v["eye"], "at": v["at"], "up": v["up"], "fov": v["fov"]}
        for v in observation["key_views"]
    ]
    if archived_views is None:
        free_views, opposing = _select_free_orbit_views(scene, observation)
    else:
        if archived_views[:len(matched_views)] != matched_views:
            raise ValueError("Archived cameras disagree with the observation")
        free_views, opposing = archived_views[len(matched_views):], True
    if not (matched_views or free_views):
        raise ValueError("Delivery requires at least one matched or free-orbit camera view")
    camera_note = f"Cameras: {len(matched_views)} matched + {len(free_views)} free-orbit."
    if not opposing:
        camera_note += " Free-orbit fallback: no clear opposing pair inside the floor bounds."
    observed_count = sum(1 for o in binding["objects"] if o.get("origin") == "observed")
    confirmed_count = sum(1 for o in binding["objects"] if o.get("tracked_confirmed"))
    missing_bound = sorted({obj["uid"] for obj in binding["objects"]} - id_set)
    gap_note = f" Coverage gaps (missing bound IDs): {', '.join(missing_bound)}." if missing_bound else ""
    refine_note = ""
    if isinstance(refine_summary, dict):
        acc = len(refine_summary.get("accepted_edits") or [])
        ref = len(refine_summary.get("refused_edits") or [])
        refine_note = (
            f" Refinement ({refine_summary.get('stop_reason', 'done')}): "
            f"{refine_summary.get('rounds_executed', 0)} round(s), {acc} accepted, {ref} refused."
        )
    notes = (
        f"Style: {STYLES[style]} ({binding.get('style_reason', '')}). "
        f"{camera_note} "
        f"Grounded {observed_count}/{len(binding['objects'])} objects from calibrated depth "
        f"({confirmed_count} multi-view confirmed). Route: {binding['walk_task'].get('description', 'walk')}.{gap_note}{refine_note}"
    )

    payload = {
        "alive": False,
        "intent": binding["intent"],
        "notes": notes,
        "views": matched_views + free_views,
        "player": player,
        "routes": routes,
        "locked": locked,
        "editable": editable,
        "relations": relations,
        "probe": chosen_probe,
    }
    if style in WORLD_STYLE_MAP:
        payload.update(filmic=True, ambient=0.28, ambient_color="e1e3fa", background="abcee9", sun_energy=0)
    horizon = _outdoor_horizon(scene, observation, matched_views + free_views)
    if horizon is not None:
        payload["outdoor_horizon"] = horizon

    out_path = Path(work_dir) / "delivery_settings.json"
    write(out_path, payload)
    return out_path


def _is_emissive_part(part) -> bool:
    material = part.material
    if _hex6(material.get("emission"), "#000000") != "#000000":
        return True
    visual = part.mesh.visual
    pbr = getattr(visual, "material", None)
    strength = material.get("extensions", {}).get("KHR_materials_emissive_strength", {}).get("emissiveStrength", 1.)
    factors = (material.get("emissiveFactor"), getattr(pbr, "emissiveFactor", None))
    if strength > 0 and any(f is not None and np.any(np.asarray(f) > 0) for f in factors):
        return True
    if material.get("family") != "emissive":
        return False
    # Scalar inserts also emit their pigment. A zero-strength theme bakes
    # black into both the pigment and the glTF emission factor.
    pigment = material.get("pbrMetallicRoughness", {}).get("baseColorFactor", getattr(pbr, "baseColorFactor", None))
    if pigment is not None and not np.any(np.asarray(pigment)[:3] > 0):
        return False
    if visual.kind in ("vertex", "face"):
        return bool(np.any(visual.vertex_colors[:, :3] > 0))
    return pigment is not None or all(f is None for f in factors)


def attach_alive(path, scene, scene_dir, *, style, theme=None, mood=None):
    """Use final world-space geometry and the light order used by delivery.prepare."""
    settings = read(path)
    bounds = {uid: obj.world_mesh().bounds for uid, obj in scene.instances.items()}
    objects = {uid: dict(center=box.mean(axis=0).tolist(), label=scene.instances[uid].options.get("label"))
               for uid, box in bounds.items()}
    emissive_uids = {uid for uid, obj in scene.instances.items()
                     if any(_is_emissive_part(part) for part in obj.parts.values())}
    boxes = np.array(list(bounds.values()))
    volume = [boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)]
    source = scene.settings if scene.grouped else world_settings(Path(scene_dir).parent / "effective")
    settings["alive"] = True
    settings.update(build_alive_settings(
        objects, bounds, volume, settings.get("lights", source.get("lights", [])), style=style,
        locked=settings.get("locked", []), theme_id=theme.id if theme else None, emissive_uids=emissive_uids,
        theme_atmosphere=theme.atmosphere if theme else None, outdoor=bool(settings.get("outdoor_horizon")),
        mood=mood or settings.get("mood", source.get("mood")),
    ))
    editable = objects.keys() - set(settings.get("locked", ()))
    relations = settings.get("relations", ())
    claimed = set()
    interactions = []
    for row in settings["interactions"]:  # infer_interactions emits rows in UID order.
        if row["kind"] == "door":
            closure = _dependent_closure(row["uid"], relations)
            if not closure <= editable or not claimed.isdisjoint(closure):
                continue
            claimed.update(closure)
        interactions.append(row)
    settings["interactions"] = interactions
    write(path, settings)
