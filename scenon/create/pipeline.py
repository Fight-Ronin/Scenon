"""End-to-end 8.0.2 orchestrator: video + natural-language intent -> standalone Godot delivery."""
from contextlib import ExitStack, nullcontext
import math
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import time

import numpy as np

from ..core.glb import digest, geometry_digest
from ..core.json_io import read, write
from ..core.paths import local_path
from ..core.scene import Scene
from ..core.styles import STYLES, get_profile, strict_style, textured_style
from ..creation.observe import Capture
from ..creation.restyle import active_theme_pack
from ..delivery.build import deliver
from .assets import HeroAssetProvider, explicit_cloud_uids, procedural_plan, resolve_asset_plan, select_focal_uids
from .author import validate_strict_geometry
from .bind import (VALID_RELATIONS, VALID_ROLES, _is_finite_num, bind_intent, binding_fingerprint,
                   effective_style, infer_style_hint, sanitize_uid, validate_contacts)
from .compile import attach_alive, author_and_compile, build_delivery_settings, compile_spec
from .edit_io import (backup_refinement, checkpoint_inputs, checkpoint_update, publication, resume_recipe,
                      save_manifest, scene_root)
from .frame import (_camera_view_dict, calibration_sha256, evaluation_partition, legacy_calibration_sha256,
                    observe_capture, raster_sha256, require_usable_depth, verified_views)
from .looks import resolve_theme, theme_lighting
from .refine import checkpoint_root, engineering_acceptance, r0_fingerprint, refine_scene


def _resolve_capture(source: Path, work_dir: Path, *, max_frames: int, max_edge: int,
                     resume: bool) -> Path:
    """Use an existing calibrated capture directory, or ingest raw video/photos into work_dir."""
    src = local_path(source)
    if not src.exists():
        raise FileNotFoundError(src)
    if src.is_dir() and (src / "transforms.json").is_file():
        return src

    ingest_dir = work_dir / "ingest"
    if resume and (ingest_dir / "transforms.json").is_file():
        return ingest_dir

    from ..adapters.video_ingest import ingest_video

    ingest_video(
        src,
        ingest_dir,
        max_frames=max_frames,
        max_edge=max_edge,
        adaptive=True,
        level_from_depth=True,
    )
    return ingest_dir


def _finite_number(value) -> bool:
    try:
        return _is_finite_num(value)
    except OverflowError:
        return False


def _finite_vector(value, size: int) -> bool:
    return isinstance(value, list) and len(value) == size and all(map(_finite_number, value))


def _validate_reused_binding(binding: dict) -> None:
    objects = binding.get("objects") if isinstance(binding, dict) else None
    if not isinstance(objects, list) or not objects:
        raise ValueError("--reuse-binding requires a nonempty objects list")

    uids = set()
    seen = set()
    for i, obj in enumerate(objects):
        uid = obj.get("uid") if isinstance(obj, dict) else None
        if not isinstance(uid, str) or sanitize_uid(uid) != uid:
            raise ValueError(f"--reuse-binding invalid objects[{i}].uid")
        if uid.lower() in seen:
            raise ValueError(f"--reuse-binding duplicate uid {uid!r}")
        seen.add(uid.lower())
        uids.add(uid)
        if not isinstance(obj.get("role"), str) or obj["role"] not in VALID_ROLES:
            raise ValueError(f"--reuse-binding invalid role for {uid}")
        # Stage 2 uses provenance labels. Coordinate origins, like anchors, must be finite.
        if ("origin" in obj and obj["origin"] not in ("observed", "inferred")
                and not _finite_vector(obj["origin"], 3)):
            raise ValueError(f"--reuse-binding invalid origin for {uid}")
        if "anchor_xyz" in obj and not _finite_vector(obj["anchor_xyz"], 3):
            raise ValueError(f"--reuse-binding invalid anchor_xyz for {uid}")
        if "base_y" in obj and not _finite_number(obj["base_y"]):
            raise ValueError(f"--reuse-binding invalid base_y for {uid}")
        if "span_xyz" in obj and (not _finite_vector(obj["span_xyz"], 3) or min(obj["span_xyz"]) <= 0):
            raise ValueError(f"--reuse-binding invalid span_xyz for {uid}")

    walk = binding.get("walk_task")
    if not isinstance(walk, dict) or not all(_finite_vector(walk.get(k), 2) for k in ("start_xz", "end_xz")):
        raise ValueError("--reuse-binding requires finite walk_task start_xz and end_xz pairs")
    start, end = walk["start_xz"], walk["end_xz"]
    if math.hypot(end[0] - start[0], end[1] - start[1]) < 0.20 - 1e-9:
        raise ValueError("--reuse-binding walk_task endpoints must be at least 0.20 m apart")

    relations = binding.get("relations", [])
    if not isinstance(relations, list):
        raise ValueError("--reuse-binding relations must be a list")
    seen_relations = set()
    for rel in relations:
        if (not isinstance(rel, dict)
                or not all(isinstance(rel.get(k), str) and rel[k] in uids for k in ("parent", "child"))
                or rel["parent"] == rel["child"]
                or not isinstance(rel.get("kind"), str) or rel["kind"] not in VALID_RELATIONS):
            raise ValueError("--reuse-binding invalid relation")
        key = (rel["kind"], rel["parent"], rel["child"])
        if key in seen_relations:
            raise ValueError(f"--reuse-binding duplicate relation {key!r}")
        seen_relations.add(key)
        # Legacy bindings can omit normals. Textured creation additionally validates the complete edge set.
        if rel["kind"] == "contact" and "normal" in rel:
            normal = rel["normal"]
            if not _finite_vector(normal, 3) or math.hypot(*normal) <= 1e-6:
                raise ValueError("--reuse-binding invalid contact normal")

    if "probe" in binding:
        probe = binding["probe"]
        if (not isinstance(probe, dict) or not isinstance(probe.get("uid"), str) or probe["uid"] not in uids
                or ("shift_hint" in probe and not _finite_vector(probe["shift_hint"], 3))):
            raise ValueError("--reuse-binding invalid probe")


def _load_binding(path: Path, intent: str, style: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    binding = read(path)
    _validate_reused_binding(binding)
    style = effective_style(style, intent)
    chosen_style = style if style != "auto" else infer_style_hint(intent) or binding.get("style")
    if not isinstance(chosen_style, str) or chosen_style not in STYLES:
        raise ValueError(f"Unknown binding style {chosen_style!r}")
    if textured_style(chosen_style) and style == "auto":
        chosen_style = "toon"
    if strict_style(chosen_style):
        validate_contacts(binding, {o["uid"] for o in binding["objects"]})
    if chosen_style != binding.get("style"):
        binding["style_reason"] = f"Selected {STYLES[chosen_style]} for the reused binding"
    binding["intent"] = intent
    binding["style"] = chosen_style
    return binding


def _validate_frame_mapping(obs, capture):
    canon = obs.get("t_canon")
    if not isinstance(canon, list) or len(canon) != 4 or not all(_finite_vector(v, 4) for v in canon):
        raise ValueError("Invalid canonical frame")
    poses = np.asarray(canon) @ capture.poses
    path = obs.get("camera_floor_path")
    if (obs.get("frame_count") != len(poses) or not isinstance(path, list) or len(path) != len(poses)
            or not all(_finite_vector(p, 2) for p in path)
            or not np.allclose(poses[:, (0, 2), 3], path, atol=.000501, rtol=0)):
        raise ValueError("Changed ordered frame mapping")
    views = obs.get("key_views")
    if not isinstance(views, list) or not views:
        raise ValueError("Missing key views")
    seen = set()
    for view in views:
        i = view.get("frame") if isinstance(view, dict) else None
        if type(i) is not int or not 0 <= i < len(poses) or i in seen:
            raise ValueError("Invalid key frame mapping")
        seen.add(i)
        expected = _camera_view_dict(capture, i, np.asarray(canon))
        if (list(capture.sizes[i]) != [view.get("width"), view.get("height")]
                or any(view.get(k) != expected[k] for k in ("eye", "up", "fov"))
                or not _finite_vector(view.get("at"), 3)):
            raise ValueError("Changed key frame pose or FOV")
        direction = np.subtract(view["at"], view["eye"])
        length = np.linalg.norm(direction)
        forward = poses[i, :3, 2]
        # Stage 1 rounds both endpoints to four decimal places.
        if (not length or not np.allclose(direction/length, forward/np.linalg.norm(forward),
                                          atol=.00025, rtol=0)):
            raise ValueError("Changed key frame direction")


def _validate_observation(obs, capture, work_dir=None):
    _validate_frame_mapping(obs, capture)
    # Reconstructing the key views alone cannot prove non-key intrinsics or frame identity.
    if obs.get("calibration_sha256") != calibration_sha256(capture):
        raise ValueError("Missing or changed observation calibration")
    split = obs.get("partition")
    if (split != evaluation_partition(capture.poses)
            or any(type(i) is not int for ids in split.values() for i in ids)):
        raise ValueError("Changed evaluation frame partition")
    views_dir = obs.get("views_dir")
    if not isinstance(views_dir, str) or Path(views_dir).name != "views":
        raise ValueError("Missing private key frame directory")
    if work_dir is None:
        work_dir = Path(views_dir).parent
    if str(local_path(Path(work_dir) / "views")) != views_dir:
        raise ValueError("Changed private key frame directory")
    verified_views(obs, capture, work_dir)


# Frozen ortho804_45663149/work_toon only. Never derive missing trust from the live capture.
_ORTHO804_45663149 = {
    "stage1": "e39e3509be77c28d629f498c05cc5e7725a2248e241fe1b2d5cba441ffb476b3",
    "stage2": "04a14a8a7f403f1d7542ddc3d0a9cc5cf656b110a024765b2ef60c2aa1c832bc",
    "transforms": "3014efdcf1a6b67b04a2529f382d3bd28cc9f8760bd85aaa4472eb5b05da9bf2",
    "calibration_v1": "ed6e638a7533002fb70335ac9d0455d19abab209301a9f2c0204da03967c26a4",
    "rasters": "e8be29c2482737ca157c91146624891ff5eb89beae8093982a5efeaaaa1f5f4f",
}


def _frozen_archive_matches(path, active):
    return _ORTHO804_45663149 == dict(
        stage1=digest(path.with_name("stage1_observation.json")), stage2=digest(path),
        transforms=digest(active.path / "transforms.json"),
        calibration_v1=legacy_calibration_sha256(active), rasters=raster_sha256(active),
    )


def _check_legacy_provenance(path, source, observation, binding):
    # r0 hashed the complete JSON before _load_binding replaced intent and style.
    original = read(path)
    meta = read(path.parent / "rounds/r0/meta.json")
    if (not isinstance(original, dict) or not isinstance(meta, dict)
            or "calibration_sha256" in original or "binding_sha256" in original):
        raise ValueError("Invalid pre-hash binding provenance")
    expected = r0_fingerprint(source["capture_dir"], original, original["style"], source)
    required = {"capture_dir", "intent", "style", "binding_sha256"}
    if not required.issubset(meta) or not meta.items() <= expected.items():
        raise ValueError("Legacy binding does not match rounds/r0/meta.json")
    if binding_fingerprint(original, source) != binding_fingerprint(binding, source):
        raise ValueError("Loaded legacy binding anchors changed")

    # Require either a retained Stage 1 digest or the exact frozen archive.
    active = Capture(observation["capture_dir"], load_sparse=False)
    _validate_observation(observation, active)
    if "calibration_sha256" not in source:
        if not _frozen_archive_matches(path, active):
            raise ValueError("Missing or changed legacy capture calibration")
    elif source["calibration_sha256"] != observation["calibration_sha256"]:
        raise ValueError("Missing or changed legacy capture calibration")
    _validate_frame_mapping(source, active)
    # Compare the recorded Stage 1 data, allowing new fields and relocated paths.
    for field in source.keys() - {"capture_dir", "key_views", "views_dir", "checkpoint_version"}:
        if source[field] != observation[field]:
            raise ValueError(f"Changed legacy observation field {field}")
    fields = ("frame", "eye", "at", "up", "fov", "width", "height")
    for old, new in zip(source["key_views"], observation["key_views"], strict=True):
        if any(old[k] != new[k] for k in fields):
            raise ValueError("Changed legacy key view")
    # The old sidecar only stored key-view dimensions. Check every calibrated
    # size against its raster, including frames with no key view or anchor.
    for i in range(source["frame_count"]):
        active.depth(i)
        active.image(i)
    return active


def _check_provenance(path, observation, binding):
    sidecar = path.with_name("stage1_observation.json")
    if not sidecar.is_file():
        raise ValueError("Missing binding provenance (stage1_observation.json)")
    source = read(sidecar)
    if not isinstance(source, dict) or not source.get("capture_dir"):
        raise ValueError("Missing capture calibration")
    if "calibration_sha256" not in binding and "binding_sha256" not in binding:
        try:
            capture = _check_legacy_provenance(path, source, observation, binding)
        except (OSError, KeyError, TypeError, IndexError, OverflowError, AttributeError) as exc:
            raise ValueError("Missing or malformed legacy binding provenance") from exc
    else:
        capture = Capture(source["capture_dir"], load_sparse=False)
        _validate_observation(source, capture, path.parent)
        _validate_observation(observation, Capture(observation["capture_dir"], load_sparse=False))
        if (source["calibration_sha256"] != observation["calibration_sha256"]
                or binding.get("calibration_sha256") != observation["calibration_sha256"]
                or source["t_canon"] != observation["t_canon"]
                or [v["frame"] for v in source["key_views"]] != [v["frame"] for v in observation["key_views"]]
                or binding.get("binding_sha256") != binding_fingerprint(binding, observation)):
            raise ValueError("Binding calibration, frame mapping or anchors changed")
    for obj in binding["objects"]:
        anchors, evidence = obj.get("lifted_anchors", []), obj.get("evidence", [])
        if (not isinstance(anchors, list) or not all(isinstance(a, dict) for a in anchors)
                or not isinstance(evidence, list) or not all(isinstance(e, str) for e in evidence)):
            raise ValueError("Invalid binding evidence mapping")
        frames = [a.get("frame") for a in anchors]
        frames += [int(e[1:]) for e in evidence if re.fullmatch(r"f[0-9]+", e)]
        if any(type(i) is not int or not 0 <= i < len(capture.frames) for i in frames):
            raise ValueError("Invalid binding evidence mapping")


def create_world(source, destination, intent: str, *, style: str = "auto", godot: str | None = None,
                 style_spec: str | Path | None = None, alive: bool = False,
                 model: str | None = None, render: bool = False, max_frames: int = 36,
                 max_edge: int = 768, work_dir=None, resume: bool = False,
                 skip_deliver: bool = False, refine_rounds: int = 2, polish: bool = False,
                 runner=None, reuse_binding: Path | None = None, hero_library=None,
                 hero_provider: HeroAssetProvider | None = None,
                 cloud_uids=(), cloud_focal: int = 0, hero_cache=None, allow_failed_preview: bool = False) -> dict:
    """Autonomously observe, bind intent, author style-native geometry, refine and deliver a Godot world."""
    if not str(intent or "").strip():
        raise ValueError("Provide a non-empty --intent describing the target world")
    dest = Path(destination).absolute()
    private_work = local_path(work_dir if work_dir else dest.parent / f".{dest.name}.scenon_work")
    style, theme = resolve_theme(style, style_spec, infer="auto", work_dir=private_work)
    if style != "auto" and style not in STYLES:
        raise ValueError(f"Unknown style {style!r}; choose auto or one of {sorted(STYLES)}")
    if isinstance(refine_rounds, bool) or not isinstance(refine_rounds, int) or refine_rounds < 0:
        raise ValueError("refine_rounds must be a non-negative integer")
    if type(cloud_focal) is not int or cloud_focal < 0:
        raise ValueError("cloud_focal must be a non-negative integer")
    cloud_uids = explicit_cloud_uids(cloud_uids)
    style = effective_style(style, intent)
    target = dest.resolve()
    bind_path = private_work / "stage2_binding.json"
    sealed = checkpoint_inputs(private_work, resume=True) if resume else None
    had_checkpoint = sealed is not None
    sealed_recipe = resume_recipe(private_work, sealed.manifest) if sealed else None
    resume_rounds = resume and (not sealed or sealed_recipe is not None)
    reuse_plan = resume and (sealed is None or sealed.plan is not None)
    binding = None
    if reuse_binding is not None:
        reuse_path = Path(reuse_binding)
        source_path, target_path = reuse_path.resolve(), bind_path.resolve()
        if (source_path == target_path
                or (target_path.exists() and os.path.samefile(reuse_path, target_path))
                or os.path.normcase(str(source_path)) == os.path.normcase(str(target_path))):
            raise ValueError("reuse_binding cannot point to the active work_dir stage2_binding.json")
        binding = _load_binding(reuse_path, intent, style)

    if not skip_deliver and (dest.exists() or dest.is_symlink()):
        raise FileExistsError(f"Choose a new destination. Already exists: {dest}")

    if not skip_deliver and private_work.is_relative_to(target):
        raise ValueError("work_dir must be outside destination so private caches never leak into delivery")
    if textured_style(style):
        hero_cache = local_path(hero_cache if hero_cache is not None else private_work / "hero_cache")
        if not skip_deliver and (target.is_relative_to(hero_cache) or hero_cache.is_relative_to(target)):
            raise ValueError("Hero cache and destination must not overlap")
    private_work.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    usage: list[dict] = []
    report_path = private_work / "create_report.json"
    report = {
        "intent": intent,
        "style": binding["style"] if binding is not None else style,
        "style_reason": binding.get("style_reason", "") if binding is not None else "",
        "work_dir": str(private_work),
        "destination": str(dest),
        "usage": usage,
    }

    if theme:
        report.update(style_spec_id=theme.id, style_spec_sha256=theme.spec_sha256)
    stage = "ingest"
    reuse_accepted = False
    cleanup = ExitStack()
    rollback = None
    try:
        # Stage 0: Calibrated video/photo ingestion (stays inside private work dir).
        capture_dir = _resolve_capture(Path(source), private_work, max_frames=max_frames,
                                       max_edge=max_edge, resume=resume)
        report["capture_dir"] = str(capture_dir)

        # Stage 1: Deterministic canonical room framing & key-view selection.
        stage = "observe"
        obs_path = private_work / "stage1_observation.json"
        observation = sealed.observation if sealed else None
        if sealed is None and resume and obs_path.is_file():
            observation = read(obs_path)
        if (not observation or observation.get("capture_dir") != str(capture_dir.resolve())
                or observation.get("usable_depth_frames", 0) <= 0
                or not observation.get("geometry_sample_frames")
                or (observation.get("wall_planes") and "wall_plane_frames" not in observation)):
            if binding is None:
                # Drop old anchors before observe_capture can publish a new frame.
                bind_path.unlink(missing_ok=True)
                sealed = None
            observation = observe_capture(capture_dir, private_work)
        else:
            require_usable_depth(capture_dir)
        if strict_style(style):
            _validate_observation(observation, Capture(capture_dir, load_sparse=False), private_work)

        # Stage 2: Pixel-grounded intent binding + deterministic 3D lift & multi-view tracking.
        stage = "bind"
        if binding is not None:
            if strict_style(style):
                _check_provenance(reuse_path, observation, binding)
                if "binding_sha256" not in binding:
                    # Only upgrade the verified private copy, so resume uses modern checks.
                    binding["calibration_sha256"] = observation["calibration_sha256"]
                    binding["binding_sha256"] = binding_fingerprint(binding, observation)
            write(bind_path, binding)
        else:
            if sealed:
                binding = sealed.binding
            elif resume and bind_path.is_file():
                binding = read(bind_path)
            if (not binding or binding.get("intent") != intent
                    or (style == "auto" and textured_style(binding.get("style")))
                    or (style != "auto" and binding.get("style") != style)):
                binding = bind_intent(capture_dir, observation, intent, private_work,
                                      style=style, model=model, usage=usage, runner=runner)
            elif strict_style(style):
                _validate_reused_binding(binding)
                validate_contacts(binding, {o["uid"] for o in binding["objects"]})
                _check_provenance(bind_path, observation, binding)
        chosen_style = binding["style"]
        report["style"] = chosen_style
        report["style_reason"] = binding.get("style_reason", "")

        scratch = Path(cleanup.enter_context(TemporaryDirectory(dir=private_work, prefix="draft-")))
        with active_theme_pack(theme):
            # Stage 3: Style-native authoring & single-route compilation.
            stage = "author"
            rounds = checkpoint_root(private_work)
            r0_meta = rounds / "r0/meta.json"
            r0_spec = rounds / "r0/spec.json"
            profile = get_profile(chosen_style)
            asset_plan = procedural_plan(binding) if profile.textured else None
            # Only reuse the authored recipe here. Resolve and verify all pins
            # before considering any cached diagnosis, edit or attachment frame.
            draft = r0_fingerprint(capture_dir, binding, chosen_style, observation=observation)
            old = read(r0_meta) if resume_rounds and r0_meta.is_file() and r0_spec.is_file() else {}
            cached = {k: v for k, v in old.items() if k != "asset_plan_sha256"} == draft
            same_checkpoint = sealed is not None and binding == sealed.binding and observation == sealed.observation
            reuse_accepted = same_checkpoint and not profile.strict_gates and refine_rounds == 0
            refining = refine_rounds > 0 or profile.strict_gates
            draft_work = scratch if cached and sealed and refining else private_work
            recipe = None
            if reuse_accepted:
                # The accepted build may be several rounds ahead of the draft.
                recipe = sealed_recipe
                spec, scene_dir = sealed.spec, scene_root(private_work, chosen_style)
            elif cached:
                recipe = spec = sealed_recipe if sealed else read(r0_spec)
                if spec is None:
                    raise ValueError("Missing verified round-zero recipe")
                scene_dir = compile_spec(spec, draft_work, binding, chosen_style, asset_plan=asset_plan)
                if profile.strict_gates:
                    validate_strict_geometry(Scene.load(scene_dir), binding, observation)
                elif refine_rounds == 0:
                    write(private_work / "stage3_spec.json", spec)
            else:
                if same_checkpoint and profile.textured:
                    rollback = cleanup.enter_context(backup_refinement(private_work, scratch))
                scene_dir, spec = author_and_compile(
                    observation, binding, private_work, model=model, usage=usage, runner=runner, asset_plan=asset_plan,
                    max_repairs=2 if profile.strict_gates else 1,
                )
            if profile.textured:
                stage = "assets"
                if hero_provider is not None and cloud_focal > 0:
                    cloud_uids.update(select_focal_uids(binding, Scene.load(scene_dir), observation, cloud_focal,
                                                        hero_library=hero_library))
                asset_plan = resolve_asset_plan(
                    spec, scene_dir, observation, binding, private_work, hero_library=hero_library,
                    hero_provider=hero_provider, cloud_uids=cloud_uids, hero_cache=hero_cache,
                    resume=reuse_plan, theme=theme, persist=not resume,
                )
                fingerprint = r0_fingerprint(capture_dir, binding, chosen_style, observation, asset_plan=asset_plan)
                resume_rounds = resume_rounds and old == fingerprint
                if same_checkpoint and cached and asset_plan.digest != sealed.manifest["asset_plan_sha256"]:
                    rollback = cleanup.enter_context(backup_refinement(private_work, scratch))
                reuse_accepted = (same_checkpoint and resume_rounds and refine_rounds == 0
                                  and asset_plan.digest == sealed.manifest["asset_plan_sha256"])
                report["asset_plan_sha256"] = asset_plan.digest
                report["asset_plan"] = str(private_work/"asset_plan.json")
                scene_dir = compile_spec(spec, draft_work, binding, chosen_style, asset_plan=asset_plan)
            report["scene_dir"] = str(scene_dir)

            # Stage 3.5 (8.0.3): Hard-gate-driven critique & finite refinement loop.
            refine_summary = None
            if refining:
                stage = "refine"
                recipe = spec
                spec, scene_dir, refine_summary = refine_scene(
                    spec,
                    scene_dir,
                    observation,
                    binding,
                    chosen_style,
                    private_work,
                    capture_dir=capture_dir,
                    max_rounds=refine_rounds,
                    asset_plan=asset_plan,
                    polish=polish,
                    resume=resume_rounds,
                    accepted_checkpoint=sealed if reuse_accepted else None,
                    model=model,
                    usage=usage,
                    runner=runner,
                )
                report["scene_dir"] = str(scene_dir)
                report["refinement"] = refine_summary

        stage = "acceptance"
        acceptance = engineering_acceptance(refine_summary)
        report.update(acceptance=acceptance, engineering_passed=acceptance["engineering_passed"])
        failed_preview = profile.strict_gates and not report["engineering_passed"]
        if failed_preview and not allow_failed_preview:
            raise RuntimeError(acceptance["reason"])
        if profile.strict_gates:
            try:
                validate_strict_geometry(Scene.load(scene_dir), binding, observation)
            except ValueError as exc:
                acceptance.update(engineering_passed=False, reason=str(exc))
                report["engineering_passed"] = False
                raise

        accepted = geometry_digest(scene_dir)
        if reuse_accepted and accepted != sealed.manifest["geometry_sha256"]:
            raise ValueError("Checkpoint geometry digest mismatch")
        if refine_summary and refine_summary["final_diagnosis"]["geometry_sha256"] != accepted:
            raise ValueError("Accepted geometry digest differs from the final refinement")
        settings_path = None
        if not (failed_preview and skip_deliver):
            stage = "prepare_delivery"
            try:
                settings_path = build_delivery_settings(
                    scene_dir, observation, binding, chosen_style, private_work, refine_summary=refine_summary,
                )
            except ValueError as exc:
                if not failed_preview:
                    raise
                # A missing probe or unreachable route can prevent even a private draft.
                report["delivery_error"] = str(exc)
            else:
                if theme:
                    write(settings_path, {**read(settings_path), **theme_lighting(theme)})
                if alive:
                    attach_alive(settings_path, Scene.load(scene_dir), scene_dir, style=chosen_style, theme=theme)
                report["delivery_settings"] = str(settings_path)

        # Stage 4: keep successful delivery private until checkpoint finalization succeeds.
        publish = not skip_deliver and not failed_preview
        with publication(dest) if publish else nullcontext((None, None, None)) as (_, _, output):
            if not skip_deliver and settings_path is not None:
                stage = "deliver"
                if not godot:
                    raise ValueError("Godot executable is required for delivery (pass --godot or set GODOT)")
                if failed_preview:
                    output = Path(mkdtemp(dir=private_work, prefix="preview-")) / "draft"
                    report["preview_destination"] = str(output)
                report["delivery"] = deliver(scene_dir, output, chosen_style, godot,
                                             settings=settings_path, render=render)
                if failed_preview:
                    report["preview_dir"] = str(output)
                report["review_html"] = str((output if failed_preview else dest) / "Review.html")
            report.update(status="preview_failed" if failed_preview else "ok", refinement=refine_summary,
                          elapsed_s=round(time.monotonic() - started, 2))
            if failed_preview:
                if not had_checkpoint:
                    write(report_path, report)
            else:
                stage = "checkpoint"
                views = verified_views(observation, Capture(capture_dir, load_sparse=False), private_work, digests=True)
                with checkpoint_update(private_work, pending_plan=asset_plan if resume else None,
                                       theme=theme) as staged_report:
                    save_manifest(private_work, observation, binding, spec, theme, alive, report,
                                  asset_plan_used=asset_plan is not None, accepted_geometry=accepted,
                                  view_digests=views, r0_spec_used=recipe is not None, expected_recipe=recipe)
                    write(staged_report, report)
                if rollback is not None:
                    rollback.pop_all()
    except Exception as exc:
        if (rollback is not None or (stage == "checkpoint" and (had_checkpoint or report_path.exists()))
                or (reuse_accepted and stage in ("prepare_delivery", "deliver"))):
            raise  # Preserve the matching success report on rollback.
        try:
            report.pop("manifest_version", None)
            error = str(exc) if stage == "acceptance" else f"{type(exc).__name__}: {exc}"
            report.update(status="failed", failed_stage=stage, error=error,
                          elapsed_s=round(time.monotonic() - started, 2))
            write(report_path, report)
        except Exception:
            pass  # A reporting error must not mask the stage failure.
        raise
    finally:
        cleanup.close()

    return report
