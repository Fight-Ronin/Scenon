"""Stage 3 entry points, free-orbit views, probe selection and delivery settings."""
import math
from pathlib import Path

from ..core.json_io import write
from ..core.scene import Scene
from ..core.styles import STYLES, WORLD_STYLE_MAP, strict_style, textured_style
from ..delivery.build import check_endpoint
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

    out_path = Path(work_dir) / "delivery_settings.json"
    write(out_path, payload)
    return out_path
