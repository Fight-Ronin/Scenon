"""Stage 2: Pixel-grounded intent binding and deterministic multi-view 3D lifting."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..core.json_io import write
from ..core.styles import STYLES, strict_style, textured_style
from ..creation.observe import Capture, views as sample_views
from ..creation.tracking import track
from . import agent
# Keep the binding API available to existing callers.
from .binding_rules import (
    ENDFIELD_HINT, STYLE_KEYS, VALID_MOUNTS, VALID_RELATIONS, VALID_ROLES,
    _ARCH_EXACT, _ARCH_PATTERN, _AUTO_STYLES, _FLOOR_UID_RE, _NEGATED,
    _bind_prompt, _contact_normal, _dependent_closure, _is_arch_uid, _is_finite_num,
    _is_finite_vec3, _is_floor_uid, _valid_contact_normal, _wants_endfield,
    effective_style, infer_style_hint, sanitize_uid, validate_contacts,
)
from .frame import verified_views
from .walk_snap import (
    PLAYER_RADIUS as PLAYER_RADIUS,
    PLAYER_HEIGHT as PLAYER_HEIGHT,
    _MIN_WALK as _MIN_WALK,
    _walk_obstacle_bounds as _walk_obstacle_bounds,
    _walk_bounds as _walk_bounds,
    _walk_cells as _walk_cells,
    _corners as _corners,
    _diameter_pair as _diameter_pair,
    _snap_boxes as _snap_boxes,
    _nearest_walk_point as _nearest_walk_point,
    snap_walk_task_to_free as snap_walk_task_to_free,
)


def _sample_depth_and_color(capture: Capture, frame: int, u: float, v: float):
    """Sample robust median positive depth and median sRGB hex around (u, v)."""
    w, h = int(capture.sizes[frame, 0]), int(capture.sizes[frame, 1])
    x = int(np.clip(round(float(u)), 0, w - 1))
    y = int(np.clip(round(float(v)), 0, h - 1))
    depth = capture.depth(frame)
    rgb = capture.image(frame)

    z = None
    for rad in (2, 5):
        patch = depth[max(0, y - rad) : min(h, y + rad + 1), max(0, x - rad) : min(w, x + rad + 1)]
        valid = patch[np.isfinite(patch) & (patch > 0.05)]
        if len(valid):
            z = float(np.median(valid))
            break

    cpatch = rgb[max(0, y - 2) : min(h, y + 3), max(0, x - 2) : min(w, x + 3)].reshape(-1, 3)
    med = np.median(cpatch, axis=0).astype(int)
    hex_color = "#{:02x}{:02x}{:02x}".format(int(med[0]), int(med[1]), int(med[2]))
    return x, y, z, hex_color


def _lift_pixel(capture: Capture, t_canon: np.ndarray, frame: int, u: float, v: float):
    x, y, z, hex_color = _sample_depth_and_color(capture, frame, u, v)
    if z is None:
        return None, hex_color, (x, y)
    pt_cap = capture.unproject(frame, (x, y), z)
    pt_can = t_canon[:3, :3] @ pt_cap + t_canon[:3, 3]
    if not np.isfinite(pt_can).all():
        return None, hex_color, (x, y)
    return pt_can, hex_color, (x, y)


def _fallback_walk_endpoints(observation: dict) -> tuple[list[float], list[float]]:
    """Choose the two farthest observed camera floor projections as guaranteed walkable fallback."""
    pts = np.asarray(observation["camera_floor_path"], float)
    if len(pts) >= 2:
        dmat = np.linalg.norm(pts[:, None] - pts[None, :], axis=-1)
        i, j = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
        if float(dmat[i, j]) >= 0.5:
            return [round(float(pts[i, 0]), 3), round(float(pts[i, 1]), 3)], [
                round(float(pts[j, 0]), 3),
                round(float(pts[j, 1]), 3),
            ]
    x_lo, x_hi, z_lo, z_hi = observation["floor_bounds"]
    cx, cz = 0.5 * (x_lo + x_hi), 0.5 * (z_lo + z_hi)
    span_z = max(0.8, 0.35 * (z_hi - z_lo))
    return [round(cx, 3), round(cz + span_z, 3)], [round(cx, 3), round(cz - span_z, 3)]


def lift_binding(capture: Capture, observation: dict, raw_plan: dict, *, forced_style: str | None = None,
                 intent: str = "") -> dict:
    """Deterministically lift 2D pixel anchors into canonical 3D coordinates with multi-view tracking."""
    t_canon = np.asarray(observation["t_canon"], float)
    x_lo, x_hi, z_lo, z_hi = observation["floor_bounds"]
    key_frame_set = {v["frame"] for v in observation["key_views"]}
    n_frames = len(capture.frames)

    if not forced_style and _wants_endfield(intent):
        forced_style = "endfield"
    style = forced_style or str(raw_plan.get("style", "")).strip().lower()
    if style not in STYLE_KEYS or (textured_style(style) and not forced_style):
        style = infer_style_hint(intent) or "toon"

    # Keep ALL key_views frames first so every key-view anchor is tracked, then pad with fit views.
    fit_ids = list(observation["partition"].get("fit") or range(n_frames))
    extra_fit = [i for i in fit_ids if i not in key_frame_set]
    budget = max(0, 12 - len(key_frame_set))
    sampled_extra = extra_fit[:: max(1, len(extra_fit) // max(1, budget))][:budget] if budget and extra_fit else []
    track_ids = sorted(key_frame_set | set(sampled_extra))
    track_stride = 2 if max(capture.sizes.max(axis=0)) > 480 else 1
    t_views = list(sample_views(capture, track_ids, stride=track_stride, transform=t_canon))
    t_images = {str(i): capture.image(i)[::track_stride, ::track_stride] for i in track_ids}
    track_id_set = set(track_ids)

    raw_objects = raw_plan.get("objects")
    if not isinstance(raw_objects, list) or not raw_objects:
        raise ValueError("Binding plan must contain at least one object")

    used_uids: set[str] = set()
    explicit_raw_uids: set[str] = set()
    floor_ids: set[str] = set()
    uid_remap: dict[str, str] = {}
    seeds: list[dict] = []
    lifted_objects: list[dict] = []
    mount_inputs = {}
    color_frames, walk_frames = set(), set()

    for idx, item in enumerate(raw_objects[:24]):
        if not isinstance(item, dict):
            continue
        explicit = item.get("uid") or item.get("label")
        if explicit:
            explicit_raw_uids.add(str(explicit))
        raw_uid = str(explicit or f"Obj{idx + 1}")
        base_uid = sanitize_uid(raw_uid, f"Obj{idx + 1}")
        uid = base_uid
        suffix = 2
        while uid.lower() in {u.lower() for u in used_uids}:
            uid = f"{base_uid}_{suffix}"
            suffix += 1
        used_uids.add(uid)
        if explicit or raw_uid not in uid_remap:
            uid_remap[raw_uid] = uid
        if _is_floor_uid(raw_uid) or _is_floor_uid(base_uid) or _is_floor_uid(uid):
            floor_ids.add(uid)

        role = str(item.get("role", "editable")).lower()
        if role not in VALID_ROLES:
            role = "editable"

        approx = item.get("approx_size", [0.6, 0.6, 0.6])
        if not (isinstance(approx, list) and len(approx) == 3 and all(_is_finite_num(v) and float(v) > 0.02 for v in approx)):
            approx = [0.6, 0.6, 0.6]
        approx = [round(float(np.clip(v, 0.05, 6.0)), 3) for v in approx]
        raw_mount = item.get("mount")
        raw_mount = raw_mount.strip().lower() if isinstance(raw_mount, str) else None
        mount_inputs[uid] = (raw_mount if raw_mount in VALID_MOUNTS else None, approx[1])

        anchors_in = item.get("anchors") or []
        lifted_pts = []
        colors = []
        evidence_frames = []
        primary_seed = None

        for a in anchors_in[:6]:
            if not isinstance(a, dict):
                continue
            frame = a.get("frame")
            if not _is_finite_num(frame):
                continue
            frame = int(round(frame))
            if not (0 <= frame < n_frames):
                continue
            u, v = a.get("u"), a.get("v")
            if not (_is_finite_num(u) and _is_finite_num(v)):
                continue
            pt, hex_col, (px, py) = _lift_pixel(capture, t_canon, frame, u, v)
            color_frames.add(frame)
            colors.append(hex_col)
            if pt is not None:
                lifted_pts.append(
                    {
                        "frame": frame,
                        "pixel": [px, py],
                        "part": str(a.get("part", "center")),
                        "xyz": [round(float(c), 4) for c in pt],
                    }
                )
                if frame not in evidence_frames:
                    evidence_frames.append(frame)
                if primary_seed is None and frame in track_id_set:
                    primary_seed = {
                        "uid": uid,
                        "view": str(frame),
                        "uv": [float(px) / track_stride, float(py) / track_stride],
                        "radius": 0.08,
                    }

        if primary_seed is not None:
            seeds.append(primary_seed)

        if lifted_pts:
            arr = np.array([p["xyz"] for p in lifted_pts], float)
            center = np.median(arr, axis=0)
            base_y = max(0.0, float(arr[:, 1].min()))
            if len(arr) >= 2:
                raw_span = np.ptp(arr, axis=0)
                span = [
                    round(float(max(raw_span[k], approx[k] * 0.5)), 3) if raw_span[k] > 0.04 else approx[k]
                    for k in range(3)
                ]
            else:
                span = approx
            # Clamp extreme outlier depths gently into an expanded room envelope.
            cx = float(np.clip(center[0], x_lo - 1.5, x_hi + 1.5))
            cy = float(np.clip(center[1], 0.0, observation["ceiling_y"]))
            cz = float(np.clip(center[2], z_lo - 1.5, z_hi + 1.5))
            anchor_xyz = [round(cx, 3), round(cy, 3), round(cz, 3)]
            origin = "observed"
        else:
            cx, cz = 0.5 * (x_lo + x_hi), 0.5 * (z_lo + z_hi)
            anchor_xyz = [round(cx, 3), round(0.5 * approx[1], 3), round(cz, 3)]
            base_y = 0.0
            span = approx
            origin = "inferred"

        lifted_objects.append(
            {
                "uid": uid,
                "label": str(item.get("label") or uid),
                "role": role,
                "material": str(item.get("material") or "matte").lower(),
                "origin": origin,
                "evidence": [f"f{f:03d}" for f in evidence_frames],
                "anchor_xyz": anchor_xyz,
                "base_y": round(min(base_y, anchor_xyz[1]), 3),
                "span_xyz": span,
                "measured_color": colors[0] if colors else "#b0a698",
                "lifted_anchors": lifted_pts,
                "notes": str(item.get("notes") or ""),
            }
        )

    if not lifted_objects:
        raise ValueError("Binding plan contained no valid objects")

    # Run deterministic multi-view parallax tracking for every grounded object seed.
    tracked = track(t_views, t_images, seeds) if seeds else {}
    for obj in lifted_objects:
        t = tracked.get(obj["uid"])
        if t:
            support_count = sum(1 for row in t["views"].values() if row.get("state") == "support")
            obj["tracked_confirmed"] = bool(t["confirmed"])
            obj["support_views"] = support_count
            obj["best_views"] = t["best"]
        else:
            obj["tracked_confirmed"] = False
            obj["support_views"] = 0
            obj["best_views"] = []

    strict = strict_style(style)
    valid_ids = {o["uid"] for o in lifted_objects}
    nonfloor_ids = valid_ids - floor_ids
    implicit_floor_linked: set[str] = set()
    unresolved_partner: set[str] = set()
    listed_floor_linked: set[str] = set()
    relations = []
    seen_rel = {}
    # A truncated raw UID can coincide with a generated UID of a retained object.
    truncated_raw = {
        str(item.get("uid") or item.get("label") or "") for item in raw_objects[24:] if isinstance(item, dict)
    } - explicit_raw_uids
    truncated_raw.discard("")
    for rel in raw_plan.get("relations") or []:
        if not isinstance(rel, dict):
            continue
        raw_p, raw_c = str(rel.get("parent", "")), str(rel.get("child", ""))
        p = "" if raw_p in truncated_raw else uid_remap.get(raw_p, raw_p)
        c = "" if raw_c in truncated_raw else uid_remap.get(raw_c, raw_c)
        kind = str(rel.get("kind", "")).lower()
        listed = p in valid_ids and c in valid_ids
        valid_relation = p != c and kind in VALID_RELATIONS
        # Keep mount evidence when a partner is unlisted or beyond the object limit.
        if valid_relation and not listed:
            if c in valid_ids:
                if _is_floor_uid(raw_p):
                    implicit_floor_linked.add(c)
                else:
                    unresolved_partner.add(c)
            elif kind in ("attach", "contact") and p in valid_ids:
                if _is_floor_uid(raw_c):
                    implicit_floor_linked.add(p)
                else:
                    unresolved_partner.add(p)
        if listed and valid_relation:
            if p in floor_ids and c in nonfloor_ids:
                listed_floor_linked.add(c)
            elif kind in ("attach", "contact") and c in floor_ids and p in nonfloor_ids:
                listed_floor_linked.add(p)
            key = (p, c, kind)
            edge = {"parent": p, "child": c, "kind": kind}
            if kind == "contact" and (strict or "normal" in rel):
                try:
                    edge["normal"] = _contact_normal(rel)
                except (ValueError, OverflowError):
                    if strict:
                        raise
            if key not in seen_rel:
                seen_rel[key] = edge
                relations.append(edge)
            elif "normal" in edge and "normal" not in seen_rel[key]:
                seen_rel[key].update(normal=edge["normal"])
            elif strict and kind == "contact" and not np.allclose(edge["normal"], seen_rel[key]["normal"]):
                raise ValueError("Conflicting contact normals")
        elif kind == "contact" and strict:
            raise ValueError("Invalid contact endpoints")
    if strict:
        validate_contacts({"relations": relations}, valid_ids)

    floor_linked = implicit_floor_linked | listed_floor_linked
    support_children, coupled_children, coupled_any = set(), set(), set()
    for edge in relations:
        p, c = edge["parent"], edge["child"]
        if p not in nonfloor_ids or c not in nonfloor_ids:
            continue
        if edge["kind"] == "support":
            support_children.add(c)
        else:
            # Infer mounts only for children, but either partner can justify an explicit object mount.
            coupled_children.add(c)
            coupled_any.update((p, c))
    for obj in lifted_objects:
        uid = obj["uid"]
        raw_mount, approx_y = mount_inputs[uid]
        if uid in support_children:
            mount = "object"
        elif raw_mount == "object" and uid not in coupled_any and (uid in floor_linked or uid in unresolved_partner):
            mount = "floor"
        elif raw_mount is not None:
            mount = raw_mount
        elif uid in coupled_children:
            mount = "object"
        elif uid in floor_linked or observation.get("has_ceiling") is False:
            mount = "floor"
        else:
            continue  # Preserve unlabeled indoor fixtures at their measured base.
        obj["mount"] = mount
        if mount == "floor":
            obj["base_y"] = 0.0
            if lifted_pts := obj["lifted_anchors"]:
                max_y = max(0.0, max(float(p["xyz"][1]) for p in lifted_pts))
                grounded_y = min(max_y, approx_y * 1.5, 6.0)
                obj["span_xyz"][1] = round(max(float(obj["span_xyz"][1]), grounded_y), 3)

    # Lift walk_task start and end floor anchors (falling back to camera path if invalid/out of room).
    fb_start, fb_end = _fallback_walk_endpoints(observation)
    walk_raw = raw_plan.get("walk_task") if isinstance(raw_plan.get("walk_task"), dict) else {}

    def _lift_floor_pt(node, fallback):
        if isinstance(node, dict) and _is_finite_num(node.get("frame")):
            f = int(round(node["frame"]))
            if 0 <= f < n_frames and _is_finite_num(node.get("u")) and _is_finite_num(node.get("v")):
                walk_frames.add(f)
                pt, _, _ = _lift_pixel(capture, t_canon, f, node["u"], node["v"])
                if pt is not None and (x_lo + 0.15 <= pt[0] <= x_hi - 0.15) and (z_lo + 0.15 <= pt[2] <= z_hi - 0.15):
                    return [round(float(pt[0]), 3), round(float(pt[2]), 3)], "observed"
        return fallback, "camera_fallback"

    start_xz, start_src = _lift_floor_pt(walk_raw.get("start"), fb_start)
    end_xz, end_src = _lift_floor_pt(walk_raw.get("end"), fb_end)
    if math.hypot(end_xz[0] - start_xz[0], end_xz[1] - start_xz[1]) < _MIN_WALK:
        start_xz, end_xz = fb_start, fb_end
        start_src = end_src = "camera_fallback"
    start_xz, end_xz, start_snapped, end_snapped = snap_walk_task_to_free(
        start_xz, end_xz, lifted_objects, observation["floor_bounds"],
        camera_floor_path=observation.get("camera_floor_path"),
        wall_planes=observation.get("wall_planes"), has_ceiling=observation.get("has_ceiling"))
    if start_snapped:
        start_src = "snapped_clear"
    if end_snapped:
        end_src = "snapped_clear"

    probe_raw = raw_plan.get("probe") if isinstance(raw_plan.get("probe"), dict) else {}
    raw_probe = str(probe_raw.get("uid", ""))
    probe_uid = "" if raw_probe in truncated_raw else uid_remap.get(raw_probe, raw_probe)
    if probe_uid not in valid_ids:
        probe_uid = next((o["uid"] for o in lifted_objects if o["role"] == "editable"), lifted_objects[0]["uid"])
    shift = probe_raw.get("shift_hint", [0.1, 0.0, 0.0])
    if not (isinstance(shift, list) and len(shift) == 3 and all(_is_finite_num(v) for v in shift) and any(shift)):
        shift = [0.1, 0.0, 0.0]
    shift = [float(v) for v in shift]
    norm = math.hypot(shift[0], shift[2])
    if norm > 0.25:
        shift = [shift[0] * 0.25 / norm, 0.0, shift[2] * 0.25 / norm]

    return {
        "intent": intent,
        "style": style,
        "style_reason": str(raw_plan.get("style_reason") or f"Selected {style} for the user request."),
        "mood": raw_plan.get("mood") if isinstance(raw_plan.get("mood"), dict) else {"tone": "natural"},
        "objects": lifted_objects,
        "exposure_frames": {"color": sorted(color_frames), "walk": sorted(walk_frames), "tracking": track_ids},
        "relations": relations,
        "walk_task": {
            "description": str(walk_raw.get("description") or "Walk across the main observed space"),
            "start_xz": start_xz,
            "end_xz": end_xz,
            "start_source": start_src,
            "end_source": end_src,
        },
        "probe": {"uid": probe_uid, "shift_hint": [round(float(v), 3) for v in shift]},
    }


def binding_fingerprint(binding, observation):
    """Bind the ordered calibration and canonical frame to the immutable anchor data."""
    mutable = {"style", "intent", "style_reason", "binding_sha256"}
    payload = dict(binding={k: v for k, v in binding.items() if k not in mutable},
                   t_canon=observation["t_canon"], partition=observation["partition"],
                   frames=[v["frame"] for v in observation["key_views"]])
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def bind_intent(capture_dir: Path, observation: dict, intent: str, work_dir: Path, *,
                style: str = "auto", model: str | None = None, usage: list[dict] | None = None,
                runner=None) -> dict:
    """Ask the visual Agent to bind intent + pixel anchors, then lift deterministically to 3D."""
    style = effective_style(style, intent)
    forced_style = None if style == "auto" else style
    if forced_style is not None and forced_style not in STYLE_KEYS:
        raise ValueError(f"Unknown style: {style}")

    capture = Capture(capture_dir, load_sparse=False)
    images = verified_views(observation, capture, work_dir)
    prompt = _bind_prompt(observation, intent, forced_style)
    raw_text = agent.request(prompt, images, model=model, usage=usage, runner=runner)
    raw_plan = agent.extract_json(raw_text)
    if not isinstance(raw_plan, dict):
        raise ValueError("Binding response must be a JSON object")

    binding = lift_binding(capture, observation, raw_plan, forced_style=forced_style, intent=intent)
    if "calibration_sha256" in observation:
        binding["calibration_sha256"] = observation["calibration_sha256"]
        binding["binding_sha256"] = binding_fingerprint(binding, observation)
    write(Path(work_dir) / "stage2_binding.json", binding)
    return binding
