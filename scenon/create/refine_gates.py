"""Refinement permissions, hard gates and calibrated diagnostics."""
from collections import deque
import re
from pathlib import Path

import numpy as np

from ..core.glb import geometry_digest
from ..core.layout import check as check_relations, inspect as inspect_layout
from ..core.scene import Scene, merge_geometry
from ..core.styles import strict_style, textured_style
from ..core.sweep import leaves_floor, vertical_crossing, wall_panels
from ..creation.observe import Capture, views as sample_views
from ..creation.verify import inspect as inspect_depth
from .bind import _is_finite_vec3, _valid_contact_normal, validate_contacts
from .clearance import _floor_geometry, _rigid_attachment
from .compile import check_walk_corridor, fixed_uids, select_probe
from .critique import _critique_prompt, _failed_relation_details, _safe_float, ceiling_coverage
from .elevation import upward_mask
from .frame import _has_usable_depth, evaluation_partition
from .geometry import collision_diagnostics, compiled_floor_bounds, crosses_wall, room_heights

MIN_SOFT_GAIN = 0.01

AttachmentRefs = dict[tuple[str, str], Scene]


def _locked_and_relations(scene: Scene, binding: dict) -> tuple[set[str], list[str], list[dict]]:
    ids = list(scene.instances.keys())
    id_set = set(ids)
    if strict_style(binding.get("style")):
        validate_contacts(binding, id_set)
    locked = fixed_uids(ids, binding)
    editable = [uid for uid in ids if uid not in locked and scene.instances[uid].collision]
    relations = []
    for r in binding.get("relations", []):
        if r["parent"] not in id_set or r["child"] not in id_set or r["parent"] == r["child"]:
            continue
        if r.get("kind") == "contact" and not _valid_contact_normal(r):
            continue
        relations.append(r)
    return locked, editable, relations


def locked_dependency_chain(uid: str, relations: list[dict], locked_set: set[str]) -> list[str] | None:
    """Return shortest causal path [uid, '--kind-->', ..., locked_uid] if editing uid touches a locked object."""
    if uid in locked_set:
        return [uid]
    queue = deque([(uid, [uid])])
    visited = {uid}
    while queue:
        cur, chain = queue.popleft()
        for rel in relations:
            kind, parent, child = rel["kind"], rel["parent"], rel["child"]
            nxt = None
            edge = None
            if kind == "attach":
                if cur == parent:
                    nxt, edge = child, "--attach-->"
                elif cur == child:
                    nxt, edge = parent, "--attach-->"
            elif kind == "support" and cur == parent:
                nxt, edge = child, "--support-->"
            if nxt and nxt not in visited:
                nxt_chain = [*chain, edge, nxt]
                if nxt in locked_set:
                    return nxt_chain
                visited.add(nxt)
                queue.append((nxt, nxt_chain))
    return None


def check_edit_permission(edit: dict, locked_set: set[str], relations: list[dict]) -> tuple[bool, str | None]:
    """Fail-closed permission gate: block direct edits to locked items or edits dragging locked dependents."""
    op = str(edit.get("op", "")).lower()
    if op == "refuse":
        return False, str(edit.get("reason") or "Agent explicitly refused conflicting request.")
    uid = str(edit.get("uid", "")).strip()
    if not uid:
        return False, "Refused: missing target uid."
    if op not in ("move", "upsert", "remove"):
        return False, f"Refused: unsupported edit op {op!r}."
    if uid in locked_set:
        return False, f"Refused: '{uid}' is locked/protected."
    chain = locked_dependency_chain(uid, relations, locked_set)
    if chain is not None:
        return False, f"Refused: editing '{uid}' couples to locked object via {' '.join(chain)}."
    return True, None


def _has_valid_probe(scene: Scene, locked_set: set[str], editable: list[str], relations: list[dict],
                     binding: dict | None = None) -> bool:
    probe = (binding or {}).get("probe", {})
    return select_probe(scene, locked_set, editable, relations, probe.get("uid"), probe.get("shift_hint")) is not None


def merge_exposures(*records):
    result = {}
    for record in records:
        if not isinstance(record, dict):
            return None
        for reason, ids in record.items():
            if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
                return None
            result.setdefault(reason, set()).update(ids)
    return {key: sorted(values) for key, values in result.items()}


def _observation_exposures(observation):
    frames = dict(key_views=[v["frame"] for v in observation.get("key_views", [])])
    if "geometry_sample_frames" in observation:
        frames["geometry_sample_frames"] = observation["geometry_sample_frames"]
    return frames


def exposure_record(observation, binding, provider_crop_frames=(), previous=None):
    """Persist the union by reason, including unsuccessful lifts and rejected crops."""
    rows = binding.get("objects", [])
    frames = dict(**_observation_exposures(observation),
                  evidence=[int(e[1:]) for o in rows for e in o.get("evidence", [])
                            if isinstance(e, str) and re.fullmatch(r"[fF][0-9]+", e)],
                  lifted_anchors=[a.get("frame") for o in rows for a in o.get("lifted_anchors", [])],
                  provider_crop_frames=list(provider_crop_frames))
    frames["tracked_views"] = [int(str(i).lower().removeprefix("f"))
                               for o in rows for i in o.get("best_views", [])
                               if re.fullmatch(r"[fF]?[0-9]+", str(i))]
    walk = binding.get("walk_task") or {}
    for key in ("start", "end"):
        if isinstance(walk.get(key), dict) and "frame" in walk[key]:
            frames.setdefault("walk_anchors", []).append(walk[key]["frame"])
    return merge_exposures({} if previous is None else previous, binding.get("exposure_frames", {}), frames)


def binding_exposure_complete(binding):
    # Surviving anchors and camera fallbacks cannot identify failed lift attempts.
    frames = binding.get("exposure_frames")
    if not isinstance(frames, dict) or not {"color", "walk", "tracking"} <= frames.keys():
        return False
    walk = binding.get("walk_task", {})
    return bool(frames["walk"]) or all(
        walk.get(k + "_source") != "observed" or (isinstance(walk.get(k), dict) and "frame" in walk[k])
        for k in ("start", "end")
    )


def _depth_metrics(scene_dir: Path, observation: dict, capture_dir: Path | None, *, split_key: str,
                   exposure=None, audit=None, complete=True) -> dict | None:
    part = observation.get("partition")
    held = split_key == "test"
    if not isinstance(part, dict) or split_key not in ("test", "fit_guard"):
        return None
    original = part.get("test", [])
    if held:
        reasons = merge_exposures(exposure, _observation_exposures(observation))
        if audit is not None:
            audit.update(test_ids=original, exclusions=reasons or {}, remaining_ids=[],
                         unusable_depth_ids=[], scored_ids=[], count=0, reason="Missing exposure provenance")
        if reasons is None or not complete:
            return None
    if capture_dir is None or not (Path(capture_dir) / "transforms.json").is_file():
        if audit is not None:
            audit.update(reason="Capture unavailable")
        return None
    capture = Capture(capture_dir, load_sparse=False)
    if (part != evaluation_partition(capture.poses)
            or any(type(i) is not int for values in part.values() for i in values)):
        if audit is not None:
            audit.update(reason="Invalid evaluation partition")
        return None
    if held:
        if any(i >= len(capture.frames) for values in reasons.values() for i in values):
            return None
        ids = sorted(set(original).difference(*reasons.values()))
        if audit is not None:
            audit.update(remaining_ids=ids, reason="No independent usable frames")
    else:
        ids = sorted(part["fit"] + part["guard"])
    if not ids:
        return None
    glb = scene_dir / ("world.glb" if (scene_dir / "world.json").is_file() else "Room.glb")
    if not glb.is_file():
        return None
    stride = 4
    valid_ids = [i for i in ids if _has_usable_depth(capture.depth(i)[::stride, ::stride])]
    if audit is not None:
        audit["unusable_depth_ids"] = sorted(set(ids)-set(valid_ids))
    if not valid_ids:
        return None
    step = max(1, len(valid_ids) // 6)
    chosen = valid_ids[::step][:6]
    if audit is not None:
        audit.update(scored_ids=chosen, count=len(chosen), reason=None)
    t_canon = np.asarray(observation["t_canon"], float)
    seq = list(sample_views(capture, chosen, stride=stride, transform=t_canon))
    report = inspect_depth(glb, seq, tolerance=0.12)
    per_group = {}
    for row in report["views"].values():
        for uid, info in row.get("groups", {}).items():
            per_group.setdefault(uid, []).append(float(info["score"]))
    worst = sorted(((float(np.mean(vals)), uid) for uid, vals in per_group.items()))[:4]
    return {
        "mean_score": round(float(report["score"]), 4),
        "views": [int(v.name) for v in seq],
        "worst_groups": [{"uid": uid, "score": round(s, 4)} for s, uid in worst],
    }


def _floor_supports(scene, reference, bound, edges, required=frozenset()):
    """Compare directional support against the physical floor surface."""
    supported = {e["child"] for e in edges if e["kind"] == "support"}
    surface_id = "__floor_support_surface__"
    while surface_id in scene.instances or surface_id in reference.instances:
        surface_id += "_"
    slabs, _, _ = _floor_geometry(reference, named=True)
    floors = dict(slabs)
    if not floors:
        for uid in sorted(required):
            yield dict(kind="support", parent=surface_id, child=uid, passed=False)
        return
    candidates = sorted((bound & reference.instances.keys()) - supported - floors.keys() - required)
    if not candidates and not required:
        return

    def measure(source, slabs, children):
        # Measure the assembled slabs together so contact can straddle a seam.
        union = Scene(instances={uid: source.instances[uid] for uid in children})
        surface = merge_geometry(list(slabs))
        surface.update_faces(upward_mask(surface))
        surface.remove_unreferenced_vertices()
        union.add_world(surface_id, None, np.eye(4), surface, {})
        links = [dict(kind="support", parent=surface_id, child=uid) for uid in children]
        return check_relations(union, links)["rows"]

    flush = sorted(required)
    if candidates:
        flush.extend(row["child"] for row in measure(reference, floors.values(), candidates) if row["passed"])
    if flush:
        # Keep a real, unambiguous slab name in diagnostics for the critic.
        supports = floors.keys() - set(flush)
        label = next(iter(supports)) if len(supports) == 1 else surface_id
        slabs, _, _ = _floor_geometry(scene, named=True)
        current = [mesh for uid, mesh in slabs if uid not in flush]
        if current:
            for row in measure(scene, current, flush):
                yield dict(row, parent=label)
        else:
            for uid in flush:
                yield dict(kind="support", parent=label, child=uid, passed=False)


def diagnose(scene_dir: Path, observation: dict, binding: dict, style: str, *,
             capture_dir: Path | None = None, include_test: bool = False,
             reference: Scene | None = None, restored: AttachmentRefs | None = None,
             depth_metrics=_depth_metrics, provider_crop_frames=(), exposure_complete=True,
             prior_exposures=None, required_mounts=(), strict_route: bool | None = None,
             attachment_reference: Scene | None = None, reference_relations=None) -> dict:
    """Run unified, style-agnostic hard-gate and calibrated depth diagnosis."""
    scene = Scene.load(scene_dir)
    strict = strict_style(style) if strict_route is None else strict_route
    if strict:
        validate_contacts(binding, scene.instances)
    locked_set, editable, relations = _locked_and_relations(scene, binding)
    bound_uids = [o["uid"] for o in binding["objects"]]
    missing_bound = sorted(uid for uid in bound_uids if uid not in scene.instances)

    attachments = [r for r in relations if r["kind"] == "attach"]
    attach_pairs = _norm_pairs((r["parent"], r["child"]) for r in attachments)
    check_edges = [r for r in relations if r["kind"] != "attach"]
    if strict:
        meshes = {uid: obj.world_mesh() for uid, obj in scene.instances.items()}
        rows = check_relations(scene, check_edges)["rows"]
        required = {o["uid"] for o in binding["objects"] if o.get("mount") == "floor" and o["uid"] in meshes
                    and (o["uid"] in required_mounts or reference and o["uid"] not in reference.instances)}
        # An explicit remount supersedes floor contact inferred from the source pose.
        remounted = {o["uid"] for o in binding["objects"] if o["uid"] in required_mounts
                     and o.get("mount") in ("wall", "ceiling", "object")}
        candidates = (set(bound_uids) & meshes.keys()) - remounted
        rows.extend(_floor_supports(scene, reference or scene, candidates, check_edges, required))
    else:
        layout = inspect_layout(scene, editable, check_edges)
        rows, hits = layout["relations"], layout["collisions"]
    relation_failures = [
        {"kind": r["kind"], "parent": r["parent"], "child": r["child"]}
        for r in rows if not r["passed"]
    ]
    prior_attachments = None if reference_relations is None else {
        (r["parent"], r["child"]) for r in reference_relations if r["kind"] == "attach"
    }
    for edge in attachments:
        parent, child = edge["parent"], edge["child"]
        if prior_attachments is not None and (parent, child) not in prior_attachments:
            # The edit validated contact. This accepted pose will define the next rigid frame.
            continue
        ref = attachment_reference or reference
        if ref is None or parent not in ref.instances or child not in ref.instances:
            ref = (restored or {}).get((parent, child))
        if ref is None:
            # First appearance supplies a rigid frame only for the draft.
            # A substitution always supplies its independent procedural reference.
            ref = scene
        if not _rigid_attachment(scene, ref, edge):
            if strict:
                attach_pairs.discard(tuple(sorted((parent, child))))
            relation_failures.append({"kind": "attach", "parent": parent, "child": child})

    if strict:
        intersections = collision_diagnostics(meshes, attach_pairs)
    else:
        intersections = dict(collisions=[list(p) for p in hits if tuple(sorted(p)) not in attach_pairs],
                             attachment_exemptions=[list(p) for p in sorted(_norm_pairs(hits) & attach_pairs)])
    walk = check_walk_corridor(
        scene,
        binding["walk_task"]["start_xz"],
        binding["walk_task"]["end_xz"],
        observation, strict=strict,
    )
    probe_ok = _has_valid_probe(scene, locked_set, editable, relations, binding)

    hard_failures = (
        len(missing_bound)
        + len(intersections["collisions"])
        + len(relation_failures)
        + (0 if walk["reachable"] else 1)
        + (0 if probe_ok else 1)
    )
    depth = depth_metrics(scene_dir, observation, capture_dir, split_key="fit_guard")
    ceil_cov = ceiling_coverage(scene, observation)
    out = {
        "style": style,
        "passed_hard": hard_failures == 0,
        "hard_failures": hard_failures,
        "missing_bound": missing_bound,
        **intersections,
        "geometry_sha256": geometry_digest(scene_dir),
        "relation_failures": relation_failures,
        "route_reachable": walk["reachable"],
        "route_issue": walk.get("route_issue"),
        "blocking_uids": walk["blocking_uids"],
        "clearance_boxes": walk["clearance_boxes"],
        "floor_bounds": observation.get("floor_bounds"),
        "probe_ok": probe_ok,
        "locked": sorted(locked_set),
        "editable": editable,
        "depth_score": depth["mean_score"] if depth else None,
        "depth_detail": depth,
        "ceiling_coverage": ceil_cov["coverage"] if ceil_cov else None,
    }
    out["vertical_bounds"] = room_heights(reference or scene, observation)
    if include_test:
        exposure = exposure_record(observation, binding, provider_crop_frames, prior_exposures)
        geometry_known = "geometry_sample_frames" in observation
        exposure_complete = (exposure_complete and geometry_known and exposure is not None
                             and binding_exposure_complete(binding))
        audit = {"exposure_complete": exposure_complete}
        held = depth_metrics(scene_dir, observation, capture_dir, split_key="test",
                             exposure=exposure, audit=audit, complete=exposure_complete)
        if not geometry_known:
            audit["reason"] = "Missing Stage 1 geometry exposure provenance"
        out["heldout"] = audit
        out["heldout_test_score"] = held["mean_score"] if exposure_complete and held else None
    return out


def _norm_pairs(pairs) -> set[tuple[str, str]]:
    return {tuple(sorted((str(a), str(b)))) for a, b in pairs}


def _norm_rels(rows) -> set[tuple[str, str, str]]:
    return {(str(r["kind"]), str(r["parent"]), str(r["child"])) for r in rows}


def enclosure_violation(before, after, binding, floor_bounds, vertical_bounds=None):
    """Check compiled extents, including dependents and visual-only objects, before scoring a repair."""
    locked = fixed_uids(before.instances, binding)
    if vertical_bounds is None:
        vertical_bounds = room_heights(before, {"floor_bounds": floor_bounds})
    panels = None
    for obj in binding["objects"]:
        uid = obj["uid"]
        if obj.get("origin", "observed") != "observed" or uid in locked or uid not in after.instances:
            continue
        old = before.instances[uid].world_mesh() if uid in before.instances else None
        new = after.instances[uid].world_mesh()
        if old is not None and np.allclose(old.bounds, new.bounds, rtol=0, atol=1e-6):
            continue
        prior = old.bounds if old is not None else None
        bounds = compiled_floor_bounds(before) if old is None and floor_bounds is None else floor_bounds
        if bounds is not None and leaves_floor(prior, new.bounds, bounds):
            return f"{uid} would leave the floor bounds"
        if plane := vertical_crossing(prior, new.bounds, vertical_bounds):
            return f"{uid} would cross the {plane} plane"
        if panels is None:
            panels = [p for key in sorted(locked) for p in wall_panels(before.instances[key].world_mesh())]
        anchor = obj.get("anchor_xyz")
        anchor = anchor if _is_finite_vec3(anchor) else None
        for panel, axis in panels:
            if crosses_wall(old, new, panel, axis, bounds, anchor):
                return f"{uid} would cross an interior wall plane"
    return None


def regression(before, candidate, baseline):
    """Shared monotonic hard constraints for substitutions and repairs."""
    cand_missing = set(candidate["missing_bound"])
    cand_cols = _norm_pairs(candidate["collisions"])
    cand_rels = _norm_rels(candidate["relation_failures"])
    # Reject ANY newly introduced missing bound object, collision pair, relation failure, blocked route, or broken probe.
    for ref_name, ref in (("current", before), ("v0", baseline)):
        new_missing = cand_missing - set(ref["missing_bound"])
        if new_missing:
            return f"Introduced missing bound object(s) {sorted(new_missing)} vs {ref_name}"
        new_cols = cand_cols - _norm_pairs(ref["collisions"])
        if new_cols:
            return f"Introduced new collision(s) {sorted(new_cols)} vs {ref_name}"
        new_rels = cand_rels - _norm_rels(ref["relation_failures"])
        if new_rels:
            return f"Introduced relation failure(s) {sorted(new_rels)} vs {ref_name}"
        if ref["route_reachable"] and not candidate["route_reachable"]:
            return f"Blocked previously clear walk route vs {ref_name}"
        if ref["probe_ok"] and not candidate["probe_ok"]:
            return f"Invalidated editable probe vs {ref_name}"

    return None


def _gate_accepts(before: dict, candidate: dict, baseline: dict) -> tuple[bool, str]:
    """Strict monotonic gate comparing candidate against both current accepted state and v0 baseline."""
    reason = regression(before, candidate, baseline)
    if reason:
        return False, reason
    if candidate["hard_failures"] < before["hard_failures"]:
        return True, f"Reduced hard failures {before['hard_failures']} -> {candidate['hard_failures']}"

    if candidate["hard_failures"] > before["hard_failures"]:
        return False, f"Increased hard failures {before['hard_failures']} -> {candidate['hard_failures']}"

    # When hard gates are already green, accept only on measurable calibrated depth gain.
    if before["passed_hard"] and candidate["passed_hard"]:
        b_score, c_score = before.get("depth_score"), candidate.get("depth_score")
        if b_score is not None and c_score is not None and (c_score - b_score) >= MIN_SOFT_GAIN:
            return True, f"Improved fit/guard depth score {b_score:.4f} -> {c_score:.4f}"
    return False, "No net improvement over current accepted version"


def _locked_snapshot(scene: Scene, locked_set: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        uid: (scene.instances[uid].transform.copy(), scene.instances[uid].world_mesh().bounds.copy())
        for uid in locked_set if uid in scene.instances
    }


def _locked_unchanged(before_snap: dict, after_scene: Scene) -> tuple[bool, str | None]:
    for uid, (tf0, b0) in before_snap.items():
        if uid not in after_scene.instances:
            return False, f"Refused: locked object '{uid}' was removed."
        inst = after_scene.instances[uid]
        if not np.allclose(inst.transform, tf0, atol=1e-4) or not np.allclose(inst.world_mesh().bounds, b0, atol=1e-4):
            return False, f"Refused: locked object '{uid}' geometry or transform changed."
    return True, None
