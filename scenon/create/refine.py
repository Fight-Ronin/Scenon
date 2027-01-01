"""Scenon 8.0.3: Hard-gate-driven, fail-closed, resumable critique and finite repair loop."""
from collections.abc import Callable
from copy import deepcopy
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from ..core.json_io import read, write
from ..core.layout import groups as relation_groups
from ..core.paths import local_file, local_path
from ..core.scene import Scene
from ..core.styles import WORLD_STYLE_MAP, policy_version
from ..creation.construct import industrial_profile
from ..creation.restyle import current_style_spec
from . import agent, clearance, refine_gates
from .batch_author import sanitize_spec_materials
from .binding_rules import _is_finite_num
from .clearance import _rigid_attachment, settle_layout
from .compile import _dependent_closure, check_walk_corridor, compile_spec, fixed_uids, select_probe
from .edit_io import load_manifest, refinement_observation_digest, resume_recipe, scene_root
from .refine_gates import (
    MIN_SOFT_GAIN, AttachmentRefs, geometry_digest, _critique_prompt, _depth_metrics, _gate_accepts,
    _has_valid_probe, _is_finite_vec3, _locked_and_relations, _locked_snapshot,
    _locked_unchanged, _norm_pairs, _norm_rels, check_edit_permission, locked_dependency_chain,
)

SOFT_DEPTH_THRESHOLD = 0.55
POLICY_VERSION = 6  # Diagnosis and repairs evolve independently of the Stage 3 draft.


def engineering_acceptance(summary: dict | None) -> dict:
    """Summarize the final gates without treating skipped checks as a pass."""
    if summary is None:
        return dict(engineering_passed=False, final_hard_failures=0, reason="Refinement was skipped")
    count = summary.get("final_hard_failures")
    final = summary.get("final_diagnosis") or {}
    reason = None
    if count:
        reason = f"Engineering acceptance failed with {count} residual hard failure(s)"
    elif any(row.get("probe_ok") is False for row in (summary, final)):
        reason = "Engineering acceptance failed the edit probe"
    elif any(row.get(key) is False for row in (summary, final) for key in ("walk_reachable", "route_reachable")):
        reason = "Engineering acceptance failed the walk route"
    elif count != 0 or final.get("hard_failures") != 0 or final.get("passed_hard") is not True:
        reason = "Engineering acceptance requires a passing final diagnosis with zero hard failures"
    return dict(engineering_passed=reason is None, final_hard_failures=count, reason=reason)


def diagnose(scene_dir: Path, observation: dict, binding: dict, style: str, *,
             capture_dir: Path | None = None, include_test: bool = False,
             reference: Scene | None = None, restored: AttachmentRefs | None = None, provider_crop_frames=(),
             exposure_complete=True, prior_exposures=None) -> dict:
    """Run unified, style-agnostic hard-gate and calibrated depth diagnosis."""
    result = refine_gates.diagnose(scene_dir, observation, binding, style, capture_dir=capture_dir,
                                   include_test=include_test, reference=reference, restored=restored,
                                   depth_metrics=_depth_metrics, provider_crop_frames=provider_crop_frames,
                                   exposure_complete=exposure_complete, prior_exposures=prior_exposures)
    return dict(result, refinement_policy_version=POLICY_VERSION)


def apply_spec_edit(spec: dict, edit: dict, style: str, relations: list[dict] = (), *,
                    scene: Scene | None = None) -> dict:
    """Apply one atomic edit to a deep copy of either a World or Creation spec."""
    out = deepcopy(spec)
    op = str(edit.get("op", "")).lower()
    uid = str(edit.get("uid", "")).strip()
    is_world = style in WORLD_STYLE_MAP

    if op == "rotate" and not is_world:
        angle = edit.get("delta_yaw")
        groups = {group["uid"]: group for group in out["groups"]}
        if uid not in groups or not _is_finite_num(angle):
            raise ValueError(f"Invalid rotation for {uid}")
        # walk.gd rotates the whole assembly about the selected node's bounds center.
        root = scene.instances.get(uid) if scene is not None else None
        bounds = root.world_mesh().bounds if root is not None else None
        px, _, pz = bounds.mean(axis=0).tolist() if bounds is not None else groups[uid].get("at", [0, 0, 0])
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for member in _dependent_closure(uid, relations):
            if member not in groups:
                raise ValueError(f"Missing rotation dependent {member}")
            group = groups[member]
            x, y, z = group.get("at", [0, 0, 0])
            dx, dz = x - px, z - pz
            group["at"] = [px + c * dx + s * dz, y, pz - s * dx + c * dz]
            group["yaw"] = group.get("yaw", 0) + angle
        return out

    if op == "move":
        delta = edit.get("delta")
        if not _is_finite_vec3(delta):
            raise ValueError(f"Invalid move delta for {uid}: {delta}")
        moved_ids = _dependent_closure(uid, relations)
        rows = out.get("room", {}).get("instances", []) if is_world else out.get("groups", [])
        key = "id" if is_world else "uid"
        found = False
        for row in rows:
            if row.get(key) in moved_ids:
                at = row.get("at", [0.0, 0.0, 0.0])
                row["at"] = [float(v) + float(d) for v, d in zip(at, delta, strict=True)]
                if row[key] == uid:
                    found = True
        if not found:
            raise ValueError(f"Cannot move unknown object {uid!r}")
        return out

    if op == "remove":
        if is_world:
            instances = out.get("room", {}).get("instances", [])
            kept = [inst for inst in instances if inst.get("id") != uid]
            if len(kept) == len(instances):
                raise ValueError(f"Cannot remove unknown object {uid!r}")
            out["room"]["instances"] = kept
            out["items"] = [i for i in out.get("items", []) if i != uid]
        else:
            groups = out.get("groups", [])
            kept = [grp for grp in groups if grp.get("uid") != uid]
            if len(kept) == len(groups):
                raise ValueError(f"Cannot remove unknown group {uid!r}")
            out["groups"] = kept
        return out

    if op == "upsert":
        if is_world:
            inst = edit.get("instance")
            asset_name = edit.get("asset_name") or (inst.get("asset") if isinstance(inst, dict) else None)
            asset = edit.get("asset")
            if not isinstance(inst, dict) or not asset_name:
                raise ValueError("World upsert requires 'instance' and 'asset_name'")
            inst = deepcopy(inst)
            inst["id"] = uid
            inst["asset"] = asset_name
            instances = out.setdefault("room", {}).setdefault("instances", [])
            if isinstance(asset, dict):
                # Never overwrite an existing asset referenced by any other instance (prevents mutating locked objects).
                other_users = [row.get("id") for row in instances if row.get("asset") == asset_name and row.get("id") != uid]
                if other_users:
                    raise ValueError(
                        f"Refused: asset {asset_name!r} is shared with instance(s) {other_users}; use a unique asset_name"
                    )
                out.setdefault("room", {}).setdefault("assets", {})[asset_name] = deepcopy(asset)
            replaced = False
            for idx, row in enumerate(instances):
                if row.get("id") == uid:
                    instances[idx] = inst
                    replaced = True
                    break
            if not replaced:
                instances.append(inst)
            if edit.get("movable", True) and uid not in out.setdefault("items", []):
                out["items"].append(uid)
        else:
            grp = edit.get("group")
            if not isinstance(grp, dict) or not grp.get("parts"):
                raise ValueError("Anime upsert requires 'group' with nonempty 'parts'")
            # Resolve against the actual edit UID, just as in initial authoring.
            grp, = sanitize_spec_materials({"groups": [dict(grp, uid=uid)]}, style)["groups"]
            groups = out.setdefault("groups", [])
            replaced = False
            for idx, row in enumerate(groups):
                if row.get("uid") == uid:
                    groups[idx] = grp
                    replaced = True
                    break
            if not replaced:
                groups.append(grp)
        return out

    raise ValueError(f"Unsupported edit op {op!r}")


def _settle_targets(scene: Scene, movable: list[str], locked_set: set[str], relations: list[dict]) -> set[str]:
    return clearance._settle_targets(scene, movable, locked_set, relations, permission=check_edit_permission)


def _try_deterministic_settle(spec: dict, scene_dir: Path, diag: dict, binding: dict,
                              style: str, diagnose_candidate: Callable[[Path], dict],
                              baseline: dict, *, asset_plan=None) -> tuple[dict | None, dict | None, list[dict], list[dict], bool]:
    """Tier A: Try zero-LLM layout.settle() for pure collision/corridor failures on unlocked objects."""
    if diag["missing_bound"]:
        return None, None, [], [], False
    if not (diag["collisions"] or not diag["route_reachable"] or diag["relation_failures"]):
        return None, None, [], [], False

    scene = Scene.load(scene_dir)
    locked_set, _, relations = _locked_and_relations(scene, binding)
    locked_snap = _locked_snapshot(scene, locked_set)

    offenders = set()
    for a, b in diag["collisions"]:
        offenders.update((a, b))
    offenders.update(diag["blocking_uids"])
    for rel in diag["relation_failures"]:
        offenders.add(rel["child"])

    repairable = []
    blocked_offenders = []
    for uid in sorted(offenders):
        if uid not in scene.instances:
            continue
        ok, reason = check_edit_permission({"op": "move", "uid": uid}, locked_set, relations)
        if ok:
            repairable.append(uid)
        else:
            blocked_offenders.append({"op": "move", "uid": uid, "reason": reason})

    # Only report a pure lock conflict when ZERO offending objects are free to move (and no missing/probe defects exist).
    if not repairable:
        pure_lock = bool(blocked_offenders) and not diag["missing_bound"] and diag["probe_ok"]
        return None, None, [], blocked_offenders if pure_lock else [], pure_lock

    movable = [uid for uid in repairable if scene.instances[uid].collision]
    settle_ids = _settle_targets(scene, movable, locked_set, relations) if movable else set()
    if not settle_ids:
        return None, None, [], [], False

    clearance = diag.get("clearance_boxes") or ()
    floor_bounds = diag.get("floor_bounds")
    vertical_bounds = diag.get("vertical_bounds")
    _, audit = settle_layout(scene, sorted(settle_ids), relations, clearance=clearance, limit=0.65,
                             floor_bounds=floor_bounds, vertical_bounds=vertical_bounds)
    shifts = audit.get("shifts") or {}
    if not shifts:
        return None, None, [], [], False

    by_uid = {}
    shift_refused = []
    for uid, delta in shifts.items():
        if not any(abs(float(v)) > 1e-4 for v in delta):
            continue
        ok, reason = check_edit_permission({"op": "move", "uid": uid}, locked_set, relations)
        if not ok:
            shift_refused.append({"op": "move", "uid": uid, "reason": reason})
            continue
        by_uid[uid] = {"op": "move", "uid": uid, "delta": [float(v) for v in delta]}

    # A filtered shift must never leave only part of a rigid attachment moving.
    attachments = [r for r in relations if r["kind"] == "attach"]
    for group in relation_groups(scene, attachments, by_uid):
        if any(uid not in by_uid for uid in group):
            for uid in group:
                by_uid.pop(uid, None)
    applied_edits = list(by_uid.values())
    if not applied_edits:
        return None, None, [], shift_refused, False

    cand_spec = spec
    for edit in applied_edits:
        cand_spec = apply_spec_edit(cand_spec, edit, style, relations=())

    with TemporaryDirectory(prefix="scenon-settle-") as tmp:
        cand_dir = compile_spec(cand_spec, Path(tmp), binding, style, asset_plan=asset_plan)
        cand_scene = Scene.load(cand_dir)
        lock_ok, lock_err = _locked_unchanged(locked_snap, cand_scene)
        if not lock_ok:
            return None, None, [], [{"op": "move", "reason": lock_err}], False
        if refine_gates.enclosure_violation(scene, cand_scene, binding, floor_bounds, vertical_bounds):
            return None, None, [], [], False
        cand_diag = diagnose_candidate(cand_dir)
    accepted, why = _gate_accepts(diag, cand_diag, baseline)
    if accepted:
        return cand_spec, cand_diag, [{**e, "source": "layout.settle", "why": why} for e in applied_edits], shift_refused, False
    return None, None, [], shift_refused, False


def r0_fingerprint(capture_dir: Path | None, binding: dict, style: str, observation: dict | None = None, *,
                   asset_plan=None) -> dict:
    """Identify the draft and diagnosis by their binding, permissions and observed frame."""
    fingerprint = {
        "policy_version": policy_version(style),
        "capture_dir": str(Path(capture_dir).resolve()) if capture_dir else None,
        "intent": binding["intent"],
        "style": style,
        "binding_sha256": hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest(),
    }
    if theme := current_style_spec(style):
        fingerprint["style_spec_sha256"] = theme.spec_sha256
    if style == "endfield":
        profile = industrial_profile()
        for key in ("material_version", "harmonization_version"):
            fingerprint[key] = profile[key]
    if observation is not None:
        fingerprint["observation_sha256"] = refinement_observation_digest(observation)
    if asset_plan is not None:
        fingerprint["asset_plan_sha256"] = asset_plan.digest
    return fingerprint


def checkpoint_root(work_dir):
    """Preflight the whole checkpoint tree before reading, writing or removing any of it."""
    root = local_path(Path(work_dir) / "rounds")
    if root.exists():
        for checkpoint in root.iterdir():
            if not re.fullmatch(r"r(?:0|[1-9][0-9]*)", checkpoint.name):
                continue
            if local_path(checkpoint).parent != root or not checkpoint.is_dir():
                raise ValueError("Invalid refinement checkpoint")
            for child in checkpoint.rglob("*"):
                if child.is_symlink() or not child.resolve().is_relative_to(checkpoint):
                    raise ValueError("Unsafe refinement checkpoint descendant")
    return root


def _invalidate_rounds(root):
    for stale in root.iterdir():
        if re.fullmatch(r"r[1-9][0-9]*", stale.name) and stale.is_dir():
            if local_path(stale).parent != root:
                raise ValueError("Refusing to remove checkpoint outside rounds")
            shutil.rmtree(stale)


def _record_exposures(r0_dir, observation, binding, crops, images, reuse):
    """Record before critique so a failed or interrupted request cannot erase exposure."""
    path = r0_dir / "exposures.json"
    identity = observation.get("calibration_sha256", observation.get("capture_dir"))
    previous = read(path) if path.is_file() else {}
    same = previous.get("capture") == identity and bool(previous)
    known = {Path(v["image"]): v["frame"] for v in observation.get("key_views", []) if v.get("image")}
    shown = [known.get(Path(p)) for p in images]
    complete = previous.get("complete") is True if same else not reuse
    prior = previous.get("frames") if same else {}
    frames = refine_gates.exposure_record(observation, binding, crops, prior)
    frames = refine_gates.merge_exposures(frames, {"refinement": [i for i in shown if i is not None]})
    complete = (complete and None not in shown and frames is not None and prior is not None
                and refine_gates.binding_exposure_complete(binding))
    _save_exposures(r0_dir, observation, frames, complete)
    return frames, complete


def _save_exposures(r0_dir, observation, frames, complete):
    path = r0_dir / "exposures.json"
    identity = observation.get("calibration_sha256", observation.get("capture_dir"))
    pending = path.with_suffix(".tmp")
    write(pending, dict(capture=identity, frames=frames or {}, complete=complete))
    pending.replace(path)


def refine_scene(spec: dict, scene_dir: Path, observation: dict, binding: dict, style: str,
                 work_dir: Path, *, capture_dir: Path | None = None, max_rounds: int = 2,
                 polish: bool = False, resume: bool = False, model: str | None = None,
                 usage: list[dict] | None = None, runner=None, render_images: list[Path] = (),
                 asset_plan=None, accepted_checkpoint=None) -> tuple[dict, Path, dict]:
    """Run hard-gate-driven, resumable finite refinement (up to max_rounds) preserving v0 baseline."""
    rounds_dir = checkpoint_root(work_dir)
    r0_dir = rounds_dir / "r0"
    r0_dir.mkdir(parents=True, exist_ok=True)

    # Record the immutable v0 baseline.
    r0_diag_path = r0_dir / "diagnosis.json"
    r0_spec_path = r0_dir / "spec.json"
    r0_meta_path = r0_dir / "meta.json"
    fingerprint = r0_fingerprint(capture_dir, binding, style, observation=observation, asset_plan=asset_plan)
    reuse_r0 = (resume and r0_diag_path.is_file() and r0_spec_path.is_file()
                and r0_meta_path.is_file() and read(r0_meta_path) == fingerprint)
    if reuse_r0:
        baseline_diag = read(r0_diag_path)
        reuse_r0 = baseline_diag.get("refinement_policy_version") == POLICY_VERSION
    if reuse_r0:
        recipe = resume_recipe(work_dir, load_manifest(work_dir))
        reuse_r0 = recipe is not None
    if reuse_r0 and asset_plan is not None:
        reuse_r0 = recipe == spec and baseline_diag.get("geometry_sha256") == geometry_digest(scene_dir)
    if not reuse_r0:
        # Fresh r0 baseline: clear any orphaned r1..rN checkpoints from previous runs.
        _invalidate_rounds(rounds_dir)
        # Invalidate even a matching prior fingerprint until both payloads are complete.
        r0_meta_path.unlink(missing_ok=True)
        write(r0_spec_path, spec)
        recipe = spec

    crops = asset_plan.data["provider_crop_frames"] if asset_plan is not None else ()
    prior, complete = _record_exposures(r0_dir, observation, binding, crops, render_images, reuse_r0)

    # The main build directory may already contain a later round on resume.
    def clean_spec(saved):
        # Older checkpoints may contain unsanitized overrides from accepted upserts.
        return saved if style in WORLD_STYLE_MAP else sanitize_spec_materials(saved, style)

    current_spec = clean_spec(recipe)
    r0_scene_dir = compile_spec(current_spec, r0_dir / "scene", binding, style, asset_plan=asset_plan)
    r0_scene = Scene.load(r0_scene_dir)
    restored: AttachmentRefs = {}
    pending = {(e["parent"], e["child"]) for e in binding.get("relations", [])
               if e["kind"] == "attach" and not {e["parent"], e["child"]} <= r0_scene.instances.keys()}

    def remember_attachments(accepted: Scene):
        for parent, child in pending.copy():
            if parent in accepted.instances and child in accepted.instances:
                restored[parent, child] = Scene(instances={k: accepted.instances[k] for k in (parent, child)})
                pending.remove((parent, child))

    diagnose_candidate = partial(diagnose, observation=observation, binding=binding, style=style,
                                 capture_dir=capture_dir, reference=r0_scene, restored=restored)
    r0_geometry = geometry_digest(r0_scene_dir)
    if asset_plan is not None and r0_geometry != geometry_digest(scene_dir):
        raise ValueError("Round zero differs from resolved hero build")
    if reuse_r0:
        if baseline_diag.get("geometry_sha256") != r0_geometry:
            raise ValueError("Cached round-zero geometry digest mismatch")
    else:
        baseline_diag = diagnose_candidate(r0_scene_dir)
        write(r0_diag_path, baseline_diag)
        pending_meta = r0_meta_path.with_suffix(".tmp")
        write(pending_meta, fingerprint)
        pending_meta.replace(r0_meta_path)

    # Later rounds also depend on the exact draft spec.
    digest = hashlib.sha256(json.dumps(current_spec, sort_keys=True).encode()).hexdigest()
    round_fingerprint = {**fingerprint, "r0_sha256": digest, "refinement_policy_version": POLICY_VERSION}

    current_diag = deepcopy(baseline_diag)
    current_scene_dir = r0_scene_dir
    replay_relations = _locked_and_relations(r0_scene, binding)[2] if pending else []
    history = []
    stop_reason = "budget_zero" if max_rounds <= 0 else "completed_rounds"

    for r in range(1, max(0, int(max_rounds)) + 1):
        r_dir = rounds_dir / f"r{r}"
        rec_path = r_dir / "record.json"
        spec_path = r_dir / "spec.json"
        if resume and rec_path.is_file() and spec_path.is_file():
            rec = read(rec_path)
            valid = rec.get("fingerprint") == round_fingerprint
            if valid:
                cached_spec = clean_spec(read(spec_path))
                with TemporaryDirectory(prefix="scenon-verify-") as tmp:
                    saved = compile_spec(cached_spec, Path(tmp), binding, style, asset_plan=asset_plan)
                    if (rec["after"].get("geometry_sha256") != geometry_digest(saved)
                            or rec.get("before_sha256") != current_diag["geometry_sha256"]):
                        raise ValueError(f"Cached round {r} geometry digest mismatch")
            if not valid:
                resume = False
            if valid:
                # A replayed edit still depends on images from its original critique.
                saved_frames = refine_gates.merge_exposures(prior, rec.get("exposure_frames"))
                complete = complete and rec.get("exposure_complete") is True and saved_frames is not None
                if saved_frames is not None:
                    prior = saved_frames
                _save_exposures(r0_dir, observation, prior, complete)
                # A restored pair can move again within its first round. Replay
                # only until all such pairs have their first accepted geometry.
                for edit in rec["accepted"]:
                    if not pending:
                        break
                    relations = () if edit["source"] == "layout.settle" else replay_relations
                    current_spec = apply_spec_edit(current_spec, edit, style, relations)
                    if edit["op"].lower() == "move":
                        continue  # Only changes to membership can complete a pair.
                    with TemporaryDirectory(prefix="scenon-replay-") as tmp:
                        replay_scene = Scene.load(compile_spec(current_spec, Path(tmp), binding, style, asset_plan=asset_plan))
                    _, _, replay_relations = _locked_and_relations(replay_scene, binding)
                    remember_attachments(replay_scene)
                history.append(rec)
                current_spec = cached_spec
                current_diag = rec["after"]
                if rec.get("stop_after"):
                    stop_reason = rec["stop_after"]
                    break
                continue

        # Early stop when all hard gates pass and soft polish is neither needed nor evaluable.
        depth_val = current_diag.get("depth_score")
        needs_soft = depth_val is not None and (polish or depth_val < SOFT_DEPTH_THRESHOLD)
        if current_diag["passed_hard"] and not needs_soft:
            stop_reason = "early_stop_clean"
            break

        r_dir.mkdir(parents=True, exist_ok=True)
        before_sha256 = current_diag.get("geometry_sha256")
        accepted_edits = []
        refused_edits = []
        rejected_edits = []
        stop_after = None

        # Ensure current_scene_dir matches current_spec before diagnosing/settling.
        if r > 1:
            current_scene_dir = compile_spec(current_spec, r_dir / "before_build", binding, style, asset_plan=asset_plan)

        # Tier A: Fast deterministic layout.settle() for pure collision/corridor/support issues.
        settled_spec, settled_diag, s_acc, s_ref, pure_lock_conflict = _try_deterministic_settle(
            current_spec, current_scene_dir, current_diag, binding, style, diagnose_candidate, baseline_diag,
            asset_plan=asset_plan,
        )
        refused_edits.extend(s_ref)
        if settled_spec is not None and settled_diag is not None:
            current_spec = settled_spec
            current_diag = settled_diag
            accepted_edits.extend(s_acc)
            current_scene_dir = compile_spec(current_spec, r_dir / "settled_build", binding, style, asset_plan=asset_plan)
            if current_diag["passed_hard"] and not (polish and current_diag.get("depth_score") is not None):
                stop_after = "fixed_by_settle"
        elif pure_lock_conflict:
            # Every offending object for the hard failure is locked or coupled to a locked object -> honest fast stop.
            stop_after = "refused_lock_conflict"

        # Tier B: Invoke the same Codex Agent if defects remain and we did not fast-stop on a pure lock conflict.
        if stop_after is None and (not current_diag["passed_hard"] or needs_soft):
            scene_now = Scene.load(current_scene_dir)
            prior_rejected = [e for rec in history for e in (rec.get("rejected") or ())]
            prompt = _critique_prompt(current_diag, current_spec, binding, style, r, scene=scene_now,
                                      prior_rejected=prior_rejected)
            raw_text = agent.request(prompt, list(render_images), model=model, usage=usage, runner=runner)
            parsed = agent.extract_json(raw_text)
            proposed = parsed.get("edits") if isinstance(parsed, dict) else None
            if not isinstance(proposed, list):
                proposed = []

            locked_set, _, relations = _locked_and_relations(scene_now, binding)
            locked_snap = _locked_snapshot(scene_now, locked_set)

            explicit_refusal = False
            for edit in proposed[:6]:
                if not isinstance(edit, dict):
                    continue
                if str(edit.get("op", "")).lower() == "refuse":
                    explicit_refusal = True
                    refused_edits.append({"op": "refuse", "reason": str(edit.get("reason") or "Conflict with locks")})
                    continue

                ok, reason = check_edit_permission(edit, locked_set, relations)
                if not ok:
                    refused_edits.append({**edit, "reason": reason})
                    continue

                try:
                    cand_spec = apply_spec_edit(current_spec, edit, style, relations=relations, scene=scene_now)
                    with TemporaryDirectory(prefix=f"scenon-r{r}-") as tmp:
                        cand_dir = compile_spec(cand_spec, Path(tmp), binding, style, asset_plan=asset_plan)
                        cand_scene = Scene.load(cand_dir)
                        lock_ok, lock_err = _locked_unchanged(locked_snap, cand_scene)
                        if not lock_ok:
                            refused_edits.append({**edit, "reason": lock_err})
                            continue
                        reason = refine_gates.enclosure_violation(
                            scene_now, cand_scene, binding, observation.get("floor_bounds"), current_diag.get("vertical_bounds"))
                        if reason:
                            rejected_edits.append({**edit, "reason": reason})
                            continue
                        cand_diag = diagnose_candidate(cand_dir)
                except Exception as exc:
                    msg = str(exc)
                    if msg.startswith("Refused:"):
                        refused_edits.append({**edit, "reason": msg})
                    else:
                        rejected_edits.append({**edit, "reason": f"Build failed: {exc}"})
                    continue

                keep, why = _gate_accepts(current_diag, cand_diag, baseline_diag)
                if keep:
                    current_spec = cand_spec
                    current_diag = cand_diag
                    accepted_edits.append({**edit, "source": "agent", "why": why})
                    current_scene_dir = compile_spec(current_spec, r_dir / "accepted_build", binding, style, asset_plan=asset_plan)
                    # Refresh locked_set, relations, and locked snapshot after every accepted edit in the batch.
                    scene_now = Scene.load(current_scene_dir)
                    remember_attachments(scene_now)
                    locked_set, _, relations = _locked_and_relations(scene_now, binding)
                    locked_snap = _locked_snapshot(scene_now, locked_set)
                else:
                    rejected_edits.append({**edit, "reason": why})

            if not accepted_edits:
                if explicit_refusal or refused_edits:
                    stop_after = "refused_lock_conflict"
                else:
                    stop_after = "no_gain"
            elif current_diag["passed_hard"] and not (polish and current_diag.get("depth_score") is not None):
                stop_after = "fixed_by_agent"

        record = {
            "round": r,
            "before_sha256": before_sha256,
            "fingerprint": round_fingerprint,
            "exposure_frames": prior,
            "exposure_complete": complete,
            "accepted": accepted_edits,
            "refused": refused_edits,
            "rejected": rejected_edits,
            "after": current_diag,
            "stop_after": stop_after,
        }
        write(spec_path, current_spec)
        write(rec_path, record)
        history.append(record)
        if stop_after:
            stop_reason = stop_after
            break

    # Strict styles still need independent final checks when replaying zero rounds.
    retained = resume and max_rounds == 0 and accepted_checkpoint is not None
    if retained:
        current_spec = accepted_checkpoint.spec
        final_scene_dir = scene_root(work_dir, style)
        expected = accepted_checkpoint.manifest["geometry_sha256"]
    else:
        final_scene_dir = compile_spec(current_spec, work_dir, binding, style, asset_plan=asset_plan)
        expected = current_diag["geometry_sha256"]
    if geometry_digest(final_scene_dir) != expected:
        raise ValueError("Final geometry differs from accepted refinement")
    if asset_plan is not None:
        final = Scene.load(final_scene_dir)
        ok, reason = _locked_unchanged(_locked_snapshot(r0_scene, set(baseline_diag["locked"])), final)
        if not ok:
            raise ValueError(reason)
    if not retained:
        write(Path(work_dir) / "stage3_spec.json", current_spec)
    final_diag = diagnose_candidate(final_scene_dir, include_test=True, prior_exposures=prior,
                                    exposure_complete=complete)

    summary = {
        "max_rounds": int(max_rounds),
        "rounds_executed": len(history),
        "stop_reason": stop_reason,
        "v0_hard_failures": baseline_diag["hard_failures"],
        "final_hard_failures": final_diag["hard_failures"],
        "v0_depth_score": baseline_diag.get("depth_score"),
        "final_depth_score": final_diag.get("depth_score"),
        "heldout_test_score": final_diag.get("heldout_test_score"),
        "heldout": final_diag.get("heldout"),
        "final_diagnosis": final_diag,
        "accepted_edits": [e for row in history for e in row["accepted"]],
        "refused_edits": [e for row in history for e in row["refused"]],
        "history": history,
    }
    write(local_file(rounds_dir, "refine_summary.json", writing=True), summary)
    return current_spec, final_scene_dir, summary
