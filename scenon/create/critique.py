"""Ceiling coverage, relation diagnostics and scene repair prompts."""
import json
import math

import numpy as np

from ..core.layout import _surface, check as check_relations
from ..core.scene import Scene
from ..core.styles import STYLES, WORLD_STYLE_MAP
from ..core.sweep import wall_contacts, wall_panels
from .bind import _valid_contact_normal
from .canopy import _projected_floor_tops, _projected_overlap_area, _union_polygon_area
from .clearance import _floor_geometry


def _safe_float(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        out = float(value)
    except OverflowError:
        return None
    return out if math.isfinite(out) else None


def ceiling_coverage(scene: Scene, observation: dict) -> dict | None:
    """Measure exact overhead enclosure ratio over compiled Floor slabs for indoor captures."""
    if not isinstance(observation, dict) or observation.get("has_ceiling") is not True:
        return None
    non_empty = Scene()
    for uid, inst in scene.instances.items():
        mesh = inst.world_mesh()
        if len(mesh.vertices) and len(mesh.faces):
            non_empty.instances[uid] = inst
    if not non_empty.instances:
        return None
    floors, floor_y, others = _floor_geometry(non_empty, include_visuals=True)
    if not floors:
        return None
    tops = _projected_floor_tops(floors, floor_y)
    if not len(tops):
        return None
    floor_area = _union_polygon_area(tops)
    if floor_area <= 1e-6:
        return None
    parsed_ceil = _safe_float(observation.get("ceiling_y"))
    ceil_y = min(6.0, max(1.5, parsed_ceil)) if parsed_ceil is not None else 2.6
    # Exclude hanging lights/fixtures well below the ceiling plane while allowing stepped ceilings.
    min_y = max(floor_y + 1.35, ceil_y - 0.35)
    overhead = []
    for _, mesh in others:
        tris = mesh.triangles
        if not len(tris):
            continue
        down = (mesh.face_normals[:, 1] < -0.5) & (tris[:, :, 1].min(axis=1) >= min_y)
        if down.any():
            overhead.append(tris[down][:, :, ::2])
    covered = _projected_overlap_area(np.vstack(overhead), tops, floor_area=floor_area) if overhead else 0.0
    covered = min(floor_area, max(0.0, float(covered)))
    ratio = covered / floor_area
    cov_out = round(ratio, 4)
    if ratio < 0.95 - 1e-9 and cov_out >= 0.95:
        cov_out = 0.9499
    return {
        "coverage": cov_out,
        "covered_m2": round(covered, 3),
        "floor_m2": round(floor_area, 3),
        "uncovered_m2": round(max(0.0, floor_area - covered), 3),
    }


def _failed_relation_details(scene: Scene, failures: list[dict], binding: dict) -> list[dict]:
    # The public failure records omit the normal needed to measure a contact.
    contacts = {(r["parent"], r["child"]): r for r in binding.get("relations") or []
                if isinstance(r, dict) and r.get("kind") == "contact"
                and isinstance(r.get("parent"), str) and isinstance(r.get("child"), str)
                and _valid_contact_normal(r)}
    edges = {}
    for failure in failures:
        if not isinstance(failure, dict):
            continue
        kind, parent, child = failure.get("kind"), failure.get("parent"), failure.get("child")
        if not isinstance(parent, str) or not isinstance(child, str):
            continue
        if parent == child or parent not in scene.instances or child not in scene.instances:
            continue
        if kind == "support":
            edges[kind, parent, child] = failure
        elif kind == "contact" and (parent, child) in contacts:
            edges[kind, parent, child] = contacts[parent, child]
    if not edges:
        return []

    objects = {obj["uid"]: obj for obj in binding["objects"]}
    rows = check_relations(scene, edges.values())["rows"]
    for row in rows:
        del row["passed"]
        raw_gap = row["gap_m"]
        near_flush = raw_gap is not None and math.isfinite(raw_gap) and -0.008 <= raw_gap <= 0.009
        for key in ("gap_m", "p01_m"):
            value = row[key]
            row[key] = round(value, 4) if value is not None and math.isfinite(value) else None
        if row.get("kind") == "support" and row.get("stable") is False and row.get("patch", 0) > 0 and near_flush:
            child_mesh = scene.instances[row["child"]].world_mesh()
            patch = []
            _surface(scene.instances[row["parent"]].world_mesh(), child_mesh, [0, 1, 0], patch_out=patch)
            row["child_center_xz"] = child_mesh.bounds.mean(0)[::2].round(3).tolist()
            row["contact_center_xz"] = np.mean(patch, axis=0)[::2].round(3).tolist()
        child = objects.get(row["child"], {})
        row.update({key: child[key] for key in ("anchor_xyz", "span_xyz") if key in child})
    return rows


def _critique_prompt(diag: dict, spec: dict, binding: dict, style: str, round_idx: int,
                     scene: Scene | None = None, *, prior_rejected: list[dict] = ()) -> str:
    is_world = style in WORLD_STYLE_MAP
    missing_detail = [o for o in binding["objects"] if o["uid"] in set(diag["missing_bound"])]
    upsert_schema = (
        '{"op":"upsert","uid":"ExactUid","asset_name":"AssetName","asset":{"parts":[...],"pitch":0.035},'
        '"instance":{"id":"ExactUid","asset":"AssetName","at":[x,y,z],"yaw":0},"movable":true}'
        if is_world
        else '{"op":"upsert","uid":"ExactUid","group":{"uid":"ExactUid","at":[x,y,z],"yaw":0,"parts":[...]}}'
    )
    compact_diag = {k: v for k, v in diag.items() if k not in ("clearance_boxes", "intersection_details")}
    bounds_block = ""
    if scene is not None:
        uids = set(diag.get("blocking_uids", ()))
        for pair in diag.get("collisions", ()):
            uids.update(pair)
        failures = [r for r in diag.get("relation_failures") or [] if isinstance(r, dict)
                    and isinstance(r.get("parent"), str) and isinstance(r.get("child"), str)]
        for rel in failures:
            uids.update((rel["parent"], rel["child"]))
        aabbs = {}
        for uid in sorted(uids & scene.instances.keys()):
            bounds = scene.instances[uid].world_mesh().bounds
            if bounds is not None:
                aabbs[uid] = {"min": bounds[0].round(3).tolist(), "max": bounds[1].round(3).tolist()}
        for a, b in diag.get("collisions", ()):
            if (a in diag["locked"]) == (b in diag["locked"]) or not {a, b} <= aabbs.keys():
                continue
            fixed, item = (a, b) if a in diag["locked"] else (b, a)
            panels = wall_panels(scene.instances[fixed].world_mesh())
            for normal, depth in wall_contacts(scene.instances[item].world_mesh(), panels, diag.get("floor_bounds")):
                contact = dict(parent=fixed, inward_normal=normal.round(6).tolist(), depth_m=float(depth))
                aabbs[item].setdefault("wall_contacts", []).append(contact)
        bounds_block = f"\n\nDefect object world AABB bounds (meters):\n{json.dumps(aabbs, ensure_ascii=False)}"
        if failures:
            details = _failed_relation_details(scene, failures, binding)
            if details:
                bounds_block += f"\n\nFailed relation diagnostics:\n{json.dumps(details, ensure_ascii=False)}"
    ceil_cov = _safe_float(diag.get("ceiling_coverage"))
    if ceil_cov is not None and ceil_cov < 0.95:
        bounds_block += (
            f"\n\nCeiling enclosure warning: overhead coverage is only {100.0 * ceil_cov:.2f}% of floor area. "
            "If Ceiling is editable, extend/upsert Ceiling across floor_bounds and close vertical soffits so sky never leaks indoors."
        )
    if prior_rejected:
        bounds_block += (
            "\n\nPreviously rejected edits (do NOT repeat these; try a smaller delta, "
            "a lateral/different direction, or an upsert with a more compact footprint):\n"
            f"{json.dumps(list(prior_rejected)[-12:], ensure_ascii=False)}"
        )
    return f"""You are Scenon's scene critic and repair author (Round {round_idx}, style={STYLES[style]}).
Inspect the deterministic diagnosis below and propose 1 to 6 minimal, independent atomic edits to fix blocking defects.

User intent: {binding["intent"]}
Diagnosis:
{json.dumps(compact_diag, ensure_ascii=False, indent=2)}{bounds_block}

Missing bound objects (if any — MUST restore with exact uid at anchor_xyz / base_y):
{json.dumps(missing_detail, ensure_ascii=False, indent=2)}

Locked objects (including user-locked objects and static fixtures):
{json.dumps(diag["locked"], ensure_ascii=False)}

Object relations:
{json.dumps(binding.get("relations", []), ensure_ascii=False)}

Current scene spec:
{json.dumps(spec, separators=(",", ":"))[:14000]}

Hard rules:
1. Prioritize fixing hard failures (missing_bound, collisions, relation_failures, blocked route, invalid probe).
2. NEVER move, edit, or remove a locked object or any target whose dependency chain reaches one. Follow these rules from the edit target:
   - attach is bidirectional. NEVER edit anything attached to a locked/static object in either direction.
   - support is directional (parent -> child). NEVER move a parent that supports a locked/static child.
     You MAY move or upsert an editable child resting on a locked/static parent because editing the child does not move its parent.
   If the ONLY fix requires violating a lock, return {{"edits":[{{"op":"refuse","reason":"explain causal lock conflict"}}]}}.
3. Never delete walls/floor or shrink the player. Keep observed objects inside the room. Use wall_contacts inward_normal to separate from the intersecting panel.
   You may repair unlocked visual objects even when their collider is disabled, subject to the same dependency rules.
4. For stable=false at -0.008<=gap_m<=0.009, compare child_center_xz with contact_center_xz on the actual supporting surface. Move an overhanging base onto that surface or upsert an offset pedestal under the child's center. Leave >=0.01 m below upper lintels and shelves.

Return ONLY one strict JSON object:
{{
  "edits": [
    {{"op": "move", "uid": "ExactUid", "delta": [dx, dy, dz]}},
    {upsert_schema},
    {{"op": "remove", "uid": "ExactUid"}},
    {{"op": "refuse", "reason": "only if unfixable due to lock conflict"}}
  ]
}}
No markdown, no extra prose."""
