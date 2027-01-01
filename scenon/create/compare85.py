"""Build native-resolution M3 evidence from two already delivered rooms."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from subprocess import TimeoutExpired
import sys
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageStat
import trimesh as tm

from ..core.executables import godot_executable
from ..core.collision import intersects
from ..core.glb import digest
from ..core.json_io import parse, read, write
from ..core.scene import Scene
from ..creation.observe import Capture
from ..delivery import build
from . import assets, clearance, compile, refine_gates
from .author import FIXED_ROLES, _is_arch_uid
from .bind import binding_fingerprint
from .local_clearance import LocalObstacles
from .pipeline import _check_provenance, _validate_reused_binding
from .refine import engineering_acceptance, r0_fingerprint

STYLES = ("toon", "genshin")
LABELS = ("Original", "8.0 Toon", "8.5A Genshin")
HEADER = 36
CAMERA = ("eye", "at", "up", "fov")


def _verify_pair(work):
    observations = {s: read(work[s] / "stage1_observation.json") for s in STYLES}
    active = observations["genshin"]
    bindings = {}
    for style in STYLES:
        path = work[style] / "stage2_binding.json"
        binding = read(path)
        _validate_reused_binding(binding)
        if binding.get("style") != style:
            raise ValueError(f"Wrong {style} binding")
        if style == "genshin" and not binding.get("binding_sha256"):
            raise ValueError("Missing Genshin binding fingerprint")
        # This verifies the original legacy sidecars against their retained hashes
        # before allowing an upgrade. Modern fingerprints include every raster.
        _check_provenance(path, active, binding)
        bindings[style] = binding

    # Compare the canonical JSON, including nested types. The fingerprint
    # excludes only style, style_reason, intent and the fingerprint itself.
    control = dict(bindings["toon"], calibration_sha256=active["calibration_sha256"])
    if binding_fingerprint(control, active) != bindings["genshin"]["binding_sha256"]:
        raise ValueError("Binding changed outside the permitted style and intent fields")
    fields = ("frame", "width", "height", *CAMERA)
    old, new = [observations[s]["key_views"] for s in STYLES]
    frames = [v["frame"] for v in new]
    if (len(old) != 6 or len(new) != 6 or frames != sorted(frames)
            or any(x[k] != y[k] for x, y in zip(old, new) for k in fields)):
        raise ValueError("Expected the same six ordered calibrated cameras")
    return active, bindings


class _OrbitGeometry:
    """Cache world-space triangles, including visual meshes without colliders."""

    def __init__(self, scene):
        floors, self.y, obstacles = clearance._floor_geometry(scene, include_visuals=True)
        if not floors:
            raise ValueError("No compiled floor for free-orbit cameras")
        self.tops = np.vstack([m.triangles[clearance._walk_floor_faces(m, self.y)] for m in floors])
        self.lo = np.min([m.bounds[0, ::2] for m in floors], axis=0)
        self.hi = np.max([m.bounds[1, ::2] for m in floors], axis=0)
        self.centers = [m.bounds.mean(0)[::2] for uid, m in obstacles if not _is_arch_uid(uid)]
        self.meshes = [m for _, m in obstacles]
        self.tris = np.vstack([m.triangles for m in self.meshes]) if obstacles else np.empty((0, 3, 3))
        self.lower, self.upper = self.tris.min(1), self.tris.max(1)

    def rejection(self, eye, at):
        x, y, z = eye
        if not len(clearance._ray_triangle_hits([x, self.y + .1, z], [x, self.y - .1, z], self.tops)):
            return "unsupported"
        # A clear lens alone can sit above a roof. Check the column below
        # it as well as the headroom and the full ray to the common target.
        foot = [x, self.y + .05, z]
        head = [x, y + .18, z]
        for a, b, reason in ((foot, head, "headroom"), (eye, at, "occluded")):
            near = ((self.upper >= np.minimum(a, b)) & (self.lower <= np.maximum(a, b))).all(1)
            if not clearance._sightline_clear(a, b, self.tris[near], t_min=0, t_max=1):
                return reason
        lens = tm.creation.box([.36] * 3).apply_translation(eye)
        for mesh in self.meshes:
            if (np.all(mesh.bounds[1] >= lens.bounds[0]) and np.all(mesh.bounds[0] <= lens.bounds[1])
                    and intersects(lens, mesh)):
                return "lens clearance"
        return None


def _eye_candidates(center, angle, lo, hi, heights):
    rad = math.radians(angle)
    direction = np.array([math.cos(rad), math.sin(rad)])
    edge = np.where(direction > 0, hi, lo)
    radius = min((edge[i] - center[i]) / d for i, d in enumerate(direction) if abs(d) > 1e-9)
    for scale in (.85, .65, .45, .3):
        if radius * scale < .8:
            break
        x, z = center + direction * radius * scale
        for y in heights:
            yield [float(x), float(y), float(z)]


def _shared_orbits(scenes, observation, audit):
    """Search opposite rays first, keeping the widest safe fallback across targets."""
    geometry = {s: _OrbitGeometry(scene) for s, scene in scenes.items()}
    lo = np.max([g.lo for g in geometry.values()], axis=0)
    hi = np.min([g.hi for g in geometry.values()], axis=0)
    floor = max(g.y for g in geometry.values())
    ceiling = observation.get("ceiling_y", floor + 2.6)
    if np.any(hi <= lo) or ceiling <= floor + .8:
        raise ValueError("No shared floor or headroom for free-orbit cameras")
    centers = [c for g in geometry.values() for c in g.centers]
    middle = (lo + hi) / 2
    focus = np.mean(centers, axis=0) if centers else middle
    if np.any(focus <= lo) or np.any(focus >= hi):
        focus = middle
    rejected = Counter()
    audit.update(rejections=rejected, attempts=[])
    best = None
    # Each bearing is paired with its exact reverse, even for off-center furniture.
    bearings = [d for angle in (45, 135, 0, 90, 15, 30, 60, 75, 105, 120, 150, 165)
                for d in (angle, angle + 180)]
    targets = [(focus, .85), (focus, 1.25), (middle, .85)]
    heights = list(dict.fromkeys(min(ceiling - .25, floor + h) for h in (2.1, 1.6, 1.2)))
    for center, height in targets:
        at = [float(center[0]), min(floor + height, ceiling - .5), float(center[1])]
        if any(row["at"] == at for row in audit["attempts"]):
            continue
        safe = {}
        attempt = dict(at=at, safe_bearings=[], rejected=[])
        audit["attempts"].append(attempt)
        for angle in bearings:
            for eye in _eye_candidates(center, angle, lo, hi, heights):
                for style, geo in geometry.items():
                    reason = geo.rejection(eye, at)
                    if reason:
                        rejected[f"{style}: {reason}"] += 1
                        attempt["rejected"].append(dict(eye=eye, style=style, reason=reason))
                        break
                else:
                    safe[angle] = dict(eye=eye, at=at, up=[0, 1, 0], fov=60)
                    attempt["safe_bearings"].append(angle)
                    break
            if angle in safe and angle - 180 in safe:
                audit.update(opposing=True, separation_deg=180, fallback=None)
                return [safe[angle - 180], safe[angle]]
        for a, b in combinations(safe, 2):
            gap = abs(math.remainder(a - b, 360))
            if gap >= 45 and (best is None or gap > best[0]):
                best = gap, [safe[a], safe[b]]
    if best is None:
        raise ValueError("No two shared safe free-orbit views at least 45 degrees apart")
    audit.update(opposing=False, separation_deg=best[0], fallback="No clear opposing pair across shared targets")
    return best[1]


def _panel(images):
    """Add labels above the pixels. Each column occupies exactly one viewport."""
    if len(images) not in (2, 3) or len({im.size for im in images}) != 1:
        raise ValueError("Expected two or three equal-sized images")
    w, h = images[0].size
    out = Image.new("RGB", (w * len(images), h + HEADER), "#17202a")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=min(19, max(8, w // 7)))
    for i, (label, im) in enumerate(zip(LABELS[-len(images):], images)):
        draw.text((i * w + w // 2, HEADER // 2), label, fill="white", font=font, anchor="mm")
        out.paste(im, (i * w, HEADER))
    return out


def _image(path, size, diagnostics):
    with Image.open(path) as im:
        if im.format != "PNG" or im.size != tuple(size):
            raise ValueError(f"Expected {size} PNG: {path}")
        im.load()
        rgb = im.convert("RGB")
    luma = rgb.convert("L")
    dark, bright = luma.getextrema()
    if dark == bright:
        raise ValueError(f"Blank image: {path}")
    diagnostics.update(size=list(size), mean_luma=round(ImageStat.Stat(luma).mean[0], 4),
                       mean_saturation=round(ImageStat.Stat(rgb.convert("HSV")).mean[1] / 255, 5))
    return rgb


def _assemble(out, rows):
    for i, row in enumerate(rows):
        names = [f"{style.title()}/Views/{i:02d}.png" for style in STYLES]
        if row["kind"] == "matched":
            names.insert(0, f"original_{i:02d}.png")
        stats = row["images"] = {}
        panel = _panel([_image(out / name, row["size"], stats.setdefault(name, {})) for name in names])
        name = ("triptych" if len(names) == 3 else "orbit") + f"_{i:02d}.png"
        panel.save(out / name)
        w, h = row["size"]
        _image(out / name, (len(names) * w, h + HEADER), stats.setdefault(name, {}))


def _camera_rows(out, capture, observation, orbits):
    rows = []
    for i, view in enumerate(observation["key_views"]):
        frame = view["frame"]
        source = capture.frames[frame]
        Image.fromarray(capture.image(frame)).save(out / f"original_{i:02d}.png")
        rows.append(dict(kind="matched", camera={k: view[k] for k in CAMERA},
                         size=capture.sizes[frame].tolist(), frame=frame, file=source["file_path"],
                         timestamp=source.get("timestamp"), intrinsics=capture.K[frame].tolist(),
                         source_sha256=digest(capture.raster_path(frame, "file_path"))))
    rows.extend(dict(kind="free_orbit", camera=view, size=rows[0]["size"]) for view in orbits)
    return rows


def _render(out, sources, snapshots, rows, godot, batches):
    by_size = {}
    for index, row in enumerate(rows):
        by_size.setdefault(tuple(row["size"]), []).append(index)
    for size, indices in by_size.items():
        # In a mixed capture retain each self-contained review with its local
        # numbering and copy the raw PNGs into the global camera order.
        mixed = len(by_size) > 1
        folder = out / "batches" / f"{size[0]}x{size[1]}" if mixed else out
        folder.mkdir(parents=True, exist_ok=True)
        settings = folder / "settings.json"
        overrides = dict(views=[rows[i]["camera"] for i in indices], size=list(size))
        write(settings, overrides)
        if mixed and 0 in indices:
            write(out / "settings.json", overrides)
        batches.append(dict(folder=str(folder.relative_to(out)), indices=indices, size=list(size)))
        for style in STYLES:
            dest = folder / style.title()
            report = build.deliver(sources[style], dest, style, godot, settings=settings, render=True) or {}
            batches[-1].setdefault("engine", {})[style] = {
                k: report.get(k) for k in ("godot_version", "rendering_device")}
            saved = read(dest / "Source/delivery.json")
            if saved != {**snapshots[style], **overrides}:
                raise ValueError(f"{style} camera, viewport or preserved delivery settings changed")
            with ZipFile(dest / "Game.zip") as archive:
                runtime = parse(archive.read("Game/world.json"))
                if any(runtime.get(k) != v for k, v in overrides.items()):
                    raise ValueError(f"{style} archived cameras or viewport changed")
            if mixed:
                views = out / style.title() / "Views"
                views.mkdir(parents=True, exist_ok=True)
                for local, index in enumerate(indices):
                    shutil.copyfile(dest / f"Views/{local:02d}.png", views / f"{index:02d}.png")


def _route(scene, observation, task, config):
    player = config["player"]
    start = player["feet"][::2]
    heading = np.subtract(player["at"][::2], start)
    spawn_end = (start + heading * (player["walk_m"] / np.linalg.norm(heading))).tolist()
    segments = [(start, spawn_end)] + [(r.get("from", start), r["to"]) for r in config["routes"]]
    finish = segments[-1][1]
    a, b = task["start_xz"], task["end_xz"]
    offsets = [math.dist(start, a), math.dist(finish, b)]
    result = dict(requested_xz=[a, b], delivered_xz=[start, finish],
                  start_displacement_m=offsets[0], end_displacement_m=offsets[1], failures=[])
    failures = result["failures"]
    if max(offsets) > compile.MAX_SNAP:
        failures.append("Endpoint displacement exceeds 0.45 m")
    try:
        _, (grid, boundary) = compile._strict_plan(scene, a, b, observation, planner=compile._plan_walk_route)
    except ValueError as exc:
        failures.append(f"Unreachable requested task: {exc}")
        return result
    obstacles = grid[5]
    # The strict path above certifies the requested endpoints. Check the actual
    # rounded path from that anchor, including the two snap connectors.
    previous = a
    field = obstacles.field if isinstance(obstacles, LocalObstacles) else None
    level = field.at(a) if field else None
    heights = [(None, player.get("spawn_end_y"))]
    heights.extend((r.get("from_y"), r.get("to_y")) for r in config["routes"])
    heights.append((None, observation.get("end_y")))
    for i, (p, q) in enumerate([*segments, (finish, b)]):
        if 0 < i < len(segments) and math.dist(previous, p) > .001:
            failures.append(f"Discontinuous route at segment {i}")
        for (x, y), expected in zip(((previous, p), (p, q)), heights[i]):
            # A serialized waypoint has lost its in-memory layer. Follow the
            # incoming support even when this segment crosses an underpass.
            if field:
                _, profile = field.run_from(x, y, level)
                arrival = field.at(y, reference=profile[-1])
            else:
                arrival = None
            if (not compile._supported_run(x, y, boundary, obstacles, start_y=level, end_y=arrival)
                    or (field and expected is not None and abs(arrival-expected) > .001)):
                failures.append(f"Unsupported segment or snap connector {i}")
                break
            level = arrival
        previous = q
    return result


def _optional(path):
    return read(path) if path.is_file() else {}


def _reproducibility():
    index = assets.BUNDLED / "index.json"
    record = dict(git_revision=None, dirty_diff_sha256=None, godot_version=None, rendering_device=None,
                  hero_index_sha256=digest(index) if index.is_file() else None)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).parents[2], stderr=subprocess.DEVNULL,
                                       timeout=10)

    try:
        record["git_revision"] = git("rev-parse", "HEAD").decode().strip()
        record["dirty_diff_sha256"] = sha256(git("diff", "--binary", "--no-ext-diff", "HEAD")).hexdigest()
        # A working tree may include new source modules outside the tracked diff.
        root = Path(__file__).parents[2]
        paths = git("ls-files", "--others", "--exclude-standard", "-z", "--", "scenon/*.py")
        record["untracked_source_sha256"] = {os.fsdecode(p): digest(root / os.fsdecode(p))
                                             for p in paths.split(b"\0") if p}
    except (OSError, subprocess.SubprocessError):
        pass  # Installed wheels need not have a checkout.
    return record


def _interaction_contract(room, roles, config):
    probe = config["probe"]["uid"]
    if room == "living" and probe != "SmallChest":
        raise ValueError("Living must deliver SmallChest as the probe")
    if room == "dining":
        tables = [uid for uid in roles if "table" in uid.lower()]
        dining = [uid for uid in tables if "dining" in uid.lower()]
        if not any(roles[u] in FIXED_ROLES and u in config["locked"] for u in (dining or tables)):
            raise ValueError("Dining requires a locked table")
        if not any("chair" in u.lower() and role == "editable" and u in config["editable"]
                   for u, role in roles.items()):
            raise ValueError("Dining requires an editable chair")


def _genshin_evidence(work, source, scene, observation, binding, config, report, summary, plan):
    """Check the complete modern derivation chain. Legacy Toon predates these sidecars."""
    final = summary.get("final_diagnosis") or {}
    if final.get("geometry_sha256") != refine_gates.geometry_digest(source):
        raise ValueError("Missing or mismatched Genshin geometry digest")
    meta = _optional(work / "rounds/r0/meta.json")
    expected_meta = r0_fingerprint(observation["capture_dir"], binding, "genshin", observation)
    if (not plan or report.get("asset_plan_sha256") != digest(work / "asset_plan.json")
            or meta != dict(expected_meta, asset_plan_sha256=report["asset_plan_sha256"])
            or plan.get("binding_sha256") != sha256(assets._canonical(binding)).hexdigest()):
        raise ValueError("Missing or mismatched asset plan digest or binding")
    if report.get("status") not in ("ok", "preview_failed") or report.get("refinement") != summary:
        raise ValueError("Genshin creation report failed or disagrees with refinement summary")
    fields = ("missing_bound", "collisions", "relation_failures")
    if (any(not isinstance(final.get(k), list) for k in fields)
            or any(type(final.get(k)) is not bool for k in ("route_reachable", "probe_ok", "passed_hard"))):
        raise ValueError("Incomplete Genshin hard diagnostics")
    count = sum(len(final[k]) for k in fields) + (not final["route_reachable"]) + (not final["probe_ok"])
    if (type(final.get("hard_failures")) is not int or type(summary.get("final_hard_failures")) is not int
            or count != final["hard_failures"] or count != summary["final_hard_failures"]
            or final["passed_hard"] != (count == 0) or final.get("style") != "genshin"
            or any(sorted(final.get(k, [])) != sorted(config[k]) for k in ("locked", "editable"))):
        raise ValueError("Inconsistent Genshin hard diagnostics")
    # Legacy reports only recorded completion. Keep diagnostic previews for the
    # comparison panels, then fail the comparison on the verified residuals.
    if "acceptance" in report or "engineering_passed" in report or report["status"] == "preview_failed":
        expected = engineering_acceptance(summary)
        if (report.get("acceptance") != expected or report.get("engineering_passed") is not expected["engineering_passed"]
                or expected["engineering_passed"] != (count == 0)
                or report["status"] != ("preview_failed" if count else "ok")):
            raise ValueError("Inconsistent Genshin engineering acceptance")
    raw = refine_gates._norm_pairs(final["raw_intersections"])
    blocking = refine_gates._norm_pairs(final["collisions"])
    exempt = refine_gates._norm_pairs(final["attachment_exemptions"])
    direct = refine_gates._norm_pairs((r["parent"], r["child"]) for r in config["relations"]
                                      if r["kind"] == "attach")
    boundary = {tuple(d["pair"]) for d in final["intersection_details"]
                if d["components"] and all(c["classification"] == "boundary" for c in d["components"])}
    if (not exempt <= direct or exempt & blocking or raw != (blocking | exempt | (boundary & raw))
            or blocking != refine_gates._norm_pairs(final["confirmed_penetrations"] + final["unresolved_intersections"])
            or not refine_gates._norm_pairs(final["prop_collisions"]) <= blocking):
        raise ValueError("Inconsistent Genshin intersection diagnostics")
    # A route label or a failed candidate in the plan is insufficient. Creation
    # emits imported UV charts on every part of an actually substituted UID.
    placements = []
    expected = assets.procedural_plan(binding).data["assets"]
    if plan.get("assets", {}).keys() != expected.keys():
        raise ValueError("Incomplete Genshin asset routes")
    for uid, row in plan["assets"].items():
        if row.get("route") not in (assets.LOCAL, assets.FALLBACK, assets.CLOUD):
            raise ValueError(f"Unknown asset route for {uid}")
        if row["route"] != assets.LOCAL:
            continue
        parts = scene.instances[uid].parts
        if (not row.get("asset_id") or not row.get("normalization")
                or not re.fullmatch("[0-9a-f]{64}", row.get("source_sha256") or "")
                or not parts or not all(p.material.get("projection") == "imported" for p in parts.values())):
            raise ValueError(f"Unverified local library placement for {uid}")
        placements.append(uid)
    return sorted(placements)


def _audit_build(work, source, scene, config, observation, binding, *, room=None):
    style = binding["style"]
    roles = {o["uid"]: o["role"] for o in binding["objects"]}
    if config["style"] != style or config["relations"] != binding.get("relations", []):
        raise ValueError(f"Wrong style or relations in {source}")
    if config["views"][:6] != [{k: v[k] for k in CAMERA} for v in observation["key_views"]]:
        raise ValueError(f"Source matched cameras disagree with Stage 1: {source}")
    missing_locks = []
    for uid, role in roles.items():
        if (uid not in scene.instances or (uid in config["editable"]) != (role == "editable")
                or (role == "editable" and uid in config["locked"])):
            raise ValueError(f"{style} missing or changed bound role for {uid}")
        if role in FIXED_ROLES and uid not in config["locked"]:
            # Preserve the historical control for visual comparison, but the
            # manifest must still fail the engineering gate for a dropped lock.
            if style == "toon" and not binding.get("binding_sha256") and role == "static":
                missing_locks.append(uid)
            else:
                raise ValueError(f"{style} missing required {role} lock for {uid}")

    _interaction_contract(room or work.parent.name, roles, config)
    plan = _optional(work / "asset_plan.json")
    report = _optional(work / "create_report.json")
    summary = _optional(work / "rounds/refine_summary.json")
    placements = []
    if style == "genshin":
        placements = _genshin_evidence(work, source, scene, observation, binding, config, report, summary, plan)
    else:
        summary = summary or report.get("refinement") or {}
    history = summary.get("history", [])
    final = summary.get("final_diagnosis") or (history[-1]["after"] if history else {})
    if style == "toon":
        if "geometry_sha256" in final and final["geometry_sha256"] != refine_gates.geometry_digest(source):
            raise ValueError(f"{style} diagnosis does not match delivered geometry")
        if "asset_plan_sha256" in report and report["asset_plan_sha256"] != digest(work / "asset_plan.json"):
            raise ValueError("Asset plan changed since creation")
    residuals = {k: v for k, v in final.items() if k not in ("clearance_boxes", "heldout", "heldout_test_score")}
    residuals.setdefault("hard_failures", summary.get("final_hard_failures"))
    inputs = [work / name for name in ("stage1_observation.json", "stage2_binding.json", "asset_plan.json",
                                        "create_report.json", "rounds/r0/meta.json", "rounds/refine_summary.json", "rounds/r0/exposures.json")]
    inputs.extend(source / name for name in ("delivery.json", "world.glb", "world.json"))
    inputs.extend(source.parent / name for name in ("Game.zip", "Review.html", "verified.json"))
    audit = dict(source=str(source), work=str(work), sha256={str(p): digest(p) for p in inputs if p.is_file()},
                 route=_route(scene, observation, binding["walk_task"], config),
                 probe=config["probe"], locked=config["locked"], editable=config["editable"],
                 asset_routes=plan.get("assets", {}), material_version=plan.get("material_version"),
                 recipe_version=plan.get("recipe_version"), stop_reason=summary.get("stop_reason"),
                 refused=summary.get("refused_edits", []), rejected=[e for r in history for e in r.get("rejected", [])],
                 residuals=residuals, local_placements=placements, missing_locks=missing_locks)
    held = summary.get("heldout") or {}
    log = _optional(work / "rounds/r0/exposures.json")
    # Each build has its own sampling history, even with identical cameras.
    observed = read(work / "stage1_observation.json")
    record = refine_gates.exposure_record(observed, binding, plan.get("provider_crop_frames", []))
    evidence = refine_gates.merge_exposures(record, held.get("exclusions", {}), log.get("frames", {}))
    complete = (bool(observed.get("geometry_sample_frames"))
                and refine_gates.binding_exposure_complete(binding) and held.get("exposure_complete") is True
                and isinstance(held.get("exclusions"), dict) and evidence is not None
                and (not log or (log.get("capture") == observation["calibration_sha256"]
                                 and log.get("complete") is True)))
    audit.update(exposure_complete=complete, exposures=evidence)
    return audit


def _common_depth(observation, sources, audits):
    exposure = refine_gates.merge_exposures(*(a["exposures"] for a in audits.values()))
    complete = all(a["exposure_complete"] for a in audits.values())
    scores = {}
    common = {}
    for style, source in sources.items():
        audit = {}
        scores[style] = refine_gates._depth_metrics(
            source, observation, observation["capture_dir"], split_key="test",
            exposure=exposure, audit=audit, complete=complete)
        if common and audit != common:
            raise ValueError("Held-out frame selection differs between styles")
        common = audit
    if not complete and exposure is not None:
        # A legacy record can exclude known exposures but cannot certify the rest.
        common["unverified_candidates"] = sorted(set(common["test_ids"]).difference(*exposure.values()))
    return dict(**common, scores=scores, exposure_complete=complete)


def _delivery_source(report, destination):
    if report.get("status") == "preview_failed":
        preview = report.get("preview_dir") or report.get("delivery_dir") or report.get("preview_destination")
        if preview:
            destination = Path(preview)
    return destination / "Source"


def compare_room(room, control, godot):
    out = room / "comparison"
    out.mkdir()  # Never merge evidence with a previous or partial run.
    roots = {"toon": control, "genshin": room}
    work = {s: roots[s] / f"work_{s}" for s in STYLES}
    manifest = dict(room=room.name, godot=str(godot), invocation=sys.orig_argv, status="failed",
                    batches=[], free_orbit={}, builds={}, failures=[], reproducibility=_reproducibility())
    try:
        observation, bindings = _verify_pair(work)
        reports = {s: _optional(work[s] / "create_report.json") for s in STYLES}
        sources = {s: _delivery_source(reports[s], roots[s] / s.title()) for s in STYLES}
        roles = {o["uid"]: o["role"] for o in bindings["genshin"]["objects"]}
        frames = [v["frame"] for v in observation["key_views"]]
        if room.name == "living":
            frozen = control.resolve() != room.resolve()
            if (frames != [1, 2, 3, 5, 8, 10] or roles.get("SmallChest") != "editable"
                    or (len(roles) != 11 if frozen else len(roles) < 11)):
                raise ValueError("Expected the frozen living-room frame and role map")
        capture = Capture(observation["capture_dir"], load_sparse=False)
        manifest.update(capture_dir=str(capture.path), calibration_sha256=observation["calibration_sha256"],
                        transforms_sha256=digest(capture.path / "transforms.json"), roles=roles,
                        t_canon=observation["t_canon"], labels=LABELS, header_px=HEADER,
                        projection="Stage 1 rounded poses and vertical FOV from fy (30–110 degrees). "
                                   "Godot assumes square pixels and a centered principal point.",
                        diagnostics="Mean HSV saturation [0,1] and BT.601 luma [0,255] on decoded RGB.")
        scenes = {s: Scene.load(sources[s]) for s in STYLES}
        configs = {s: read(sources[s] / "delivery.json") for s in STYLES}
        for s in STYLES:
            audit = _audit_build(work[s], sources[s], scenes[s], configs[s], observation, bindings[s], room=room.name)
            manifest["builds"][s] = audit
            for uid in audit["missing_locks"]:
                manifest["failures"].append(f"{s} missing required static lock for {uid}")
        candidate = manifest["builds"]["genshin"]
        # Retain the original delivery's engine record even if redelivery fails.
        original = reports["genshin"].get("delivery", {})
        for key in ("godot_version", "rendering_device"):
            manifest["reproducibility"][key] = original.get(key)
        manifest["failures"].extend(candidate["route"]["failures"])
        if not candidate["local_placements"]:
            manifest["failures"].append("No actual local library placement in Genshin")
        if candidate["residuals"]["hard_failures"]:
            manifest["failures"].append("Genshin has residual hard failures")
        orbits = _shared_orbits(scenes, observation, manifest["free_orbit"])
        rows = manifest["views"] = _camera_rows(out, capture, observation, orbits)
        manifest["heldout"] = _common_depth(observation, sources, manifest["builds"])
        _render(out, sources, configs, rows, godot, manifest["batches"])
        engine = manifest["batches"][0]["engine"]["genshin"]
        manifest["reproducibility"].update({k: v for k, v in engine.items() if v})
        _assemble(out, rows)
        if manifest["failures"]:
            raise ValueError("Comparison failed engineering checks: " + ", ".join(manifest["failures"]))
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["error"] = str(exc)
        raise
    finally:
        manifest["sha256"] = {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
        write(out / "manifest.json", manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--living-reference", type=Path)
    parser.add_argument("--godot", default=os.environ.get("GODOT") or None)
    parser.add_argument("--rooms", default="living,dining")
    args = parser.parse_args(argv)
    rooms = [r.strip() for r in args.rooms.split(",")]
    if set(rooms) - {"living", "dining"} or len(set(rooms)) != len(rooms):
        parser.error("--rooms must select living, dining or both once each")
    if "living" in rooms and args.living_reference is None:
        parser.error("--living-reference is required for living")
    try:
        godot = godot_executable(args.godot)
    except ValueError as exc:
        parser.error(str(exc))
    failed = False
    for name in rooms:
        room = args.root / name
        try:
            compare_room(room, args.living_reference if name == "living" else room, godot)
            print(room / "comparison/manifest.json")
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, BadZipFile, TimeoutExpired) as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
