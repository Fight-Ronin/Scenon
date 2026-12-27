"""Calibrated, exposure-limited projection on private restyle builds."""
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from ..core.scene import Scene
from ..creation.observe import Capture
from ..creation.projection import (RECIPE_VERSION, bilinear, components, include_relief, rectangle,
                                   rewrite, texture)
from ..creation.restyle import assert_geometry_preserved
from ..delivery.textures import texture_manifest
from .bind import binding_fingerprint
from .clearance import _ray_triangle_hits
from .frame import calibration_sha256, evaluation_partition
from .pipeline import _validate_frame_mapping


def _category(obj):
    text = " ".join(re.sub("[^a-z]", "", str(obj.get(k, "")).lower()) for k in ("uid", "label"))
    if obj.get("origin") != "observed" or re.search(
            "window|mirror|screen|television|glass|floor|fittedcarpet|wallshell|curtain", text):
        return
    if re.search("arearug|patternedrug", text):
        return "rug"
    if re.search("artwork|painting|poster|portrait|framedpicture|illustration|tapestry", text):
        return "artwork"


def _panel(instance, group, rug, obj):
    angle = np.radians(float(group.get("yaw", 0)))
    right = np.array([np.cos(angle), 0., -np.sin(angle)])
    front = np.array([0., 1., 0.]) if rug else np.cross([0, 1, 0], right)
    pieces = list(components(instance))
    points = np.vstack([t.reshape(-1, 3) for _, _, t, _, _ in pieces])
    extent = np.ptp(points @ np.array([right, np.cross(right, front)]).T, axis=0)
    if rug and np.ptp(points[:, 1]) > .050001:
        raise ValueError("rug_height")
    panels = [p for piece in pieces if (p := rectangle(piece, front, right, rug))
              and p.size.prod() >= .35 * extent.prod()]
    if not panels:
        raise ValueError("no_planar_field")
    if rug:
        panel = max(panels, key=lambda p: (p.size.prod(), p.corners[0, 1]))
    else:
        panel = max(panels, key=lambda p: (p.corners.mean(0) @ front, p.size.prod()))
        hints = [obj.get(k, "") for k in ("uid", "label", "notes")]
        hints.extend(a.get("part", "") for a in obj.get("lifted_anchors", []))
        framed = any(re.search(r"fram(e|ing)", str(hint), re.I) for hint in hints)
        if len(panels) > 1 or framed or (panel.size / extent).min() < .96:
            panel.inset = float(np.clip(.55 * (1 - (panel.size / extent).min()), .05, .16))
    include_relief(panel, pieces)
    return panel


def _capture(obs, binding):
    if not all(obs.get(k) for k in ("capture_dir", "calibration_sha256", "partition", "t_canon", "key_views")):
        raise ValueError("missing_calibration")
    cap = Capture(obs["capture_dir"], load_sparse=False)
    split = obs["partition"]
    # The checkpoint hash covers all raster bytes. No held-out image or depth is decoded.
    if (binding.get("binding_sha256") != binding_fingerprint(binding, obs)
            or binding.get("calibration_sha256") != obs["calibration_sha256"]
            or calibration_sha256(cap) != obs["calibration_sha256"]
            or split != evaluation_partition(cap.poses)
            or any(type(i) is not int for ids in split.values() for i in ids)):
        raise ValueError("calibration_integrity")
    allowed = (set(split["fit"]) | set(split["guard"])) - set(split["test"])
    views = [v for v in obs["key_views"] if v["frame"] in allowed]
    if not views:
        raise ValueError("no_permitted_frames")
    _validate_frame_mapping(dict(obs, key_views=views), cap)
    cap.poses = np.asarray(obs["t_canon"]) @ cap.poses
    rotations = cap.poses[:, :3, :3]
    if (not np.allclose(cap.poses[:, 3], [0, 0, 0, 1])
            or not np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4)
            or np.any(np.linalg.det(rotations) <= 0)):
        raise ValueError("invalid_camera_pose")
    return cap, {v["frame"] for v in views}


def _edges(q):
    return np.roll(q, -1, axis=0) - q


def _register(rgb, predicted, anchors, inset):
    short = np.linalg.norm(_edges(predicted), axis=1).min()
    area = cv2.contourArea(predicted.astype("f"))
    center = predicted.mean(0)
    anchors = [p for p in anchors if np.linalg.norm(p - center) <= .70 * np.sqrt(area)]
    if not anchors:
        raise ValueError("missing_illustration_anchor")
    # One short edge of search, with contour support for the bounded anchor displacement.
    shift = np.median(anchors, axis=0) - center
    x, y = np.maximum(0, np.floor(predicted.min(0) - short + np.minimum(shift, 0))).astype(int)
    X, Y = np.ceil(predicted.max(0) + short + np.maximum(shift, 0)).astype(int)
    gray = cv2.cvtColor(rgb[y:Y, x:X], cv2.COLOR_RGB2GRAY)
    candidates = []
    for threshold in (0, 48, 64, 80, 96, 112, 128):
        mask = (gray < threshold).astype("uint8") if threshold else cv2.Canny(gray, 50, 150)
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            quad = cv2.approxPolyDP(contour, .02 * cv2.arcLength(contour, True), True)
            # Holes in the dark mask have positive winding (inner frame).
            if (len(quad) != 4 or not cv2.isContourConvex(quad)
                    or not .65 <= cv2.contourArea(quad, oriented=True) / area <= 2.5):
                continue
            q = quad.reshape(4, 2) + [x, y]
            if (np.linalg.norm(q.mean(0) - center) > .70 * np.sqrt(area)
                    or not any(cv2.pointPolygonTest(q.astype("f"), tuple(p), False) > 0 for p in anchors)):
                continue
            q = min((np.roll(q, i, axis=0) for i in range(4)), key=lambda v: np.linalg.norm(v - predicted))
            a, b = _edges(q), _edges(predicted)
            if np.all((a*b).sum(1) >= np.cos(np.radians(20))*np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1)):
                candidates.append((threshold, q))
    stable = [q for t, q in candidates if any(t != u and np.abs(q-r).max() <= 3 for u, r in candidates)]
    if not stable or np.ptp(stable, axis=0).max() > max(5, .1*short):
        raise ValueError("uncertain_registration")
    q = np.median(stable, axis=0)
    return q + 2 * inset * (q.mean(0) - q)


def _measure(cap, i, panel, world, metrics):
    camera = cap.poses[i, :3, 3]
    if cap._camera(i, world)[:, 2].min() < .10:
        raise ValueError("camera_depth")
    q = cap.project(i, world)
    view = camera - world.mean(0)
    cosine = float(panel.normal @ view / np.linalg.norm(view))
    area = cv2.contourArea(q.astype("f"))
    edge = float(np.linalg.norm(_edges(q), axis=1).min())
    margin = float(np.minimum(q, cap.sizes[i] - 1 - q).min())
    metrics.update(cosine=cosine, area_px=area, short_edge_px=edge, margin_px=margin)
    if cosine < (.45 if panel.rug else .65):
        raise ValueError("oblique")
    if area < (6000 if panel.rug else 2500) or edge < 48:
        raise ValueError("too_small")
    if margin < 8:
        raise ValueError("out_of_bounds")
    return q


def _occlusion(meshes, eye, points, metrics):
    blocked = np.zeros(len(points), bool)
    blockers = set()
    low, high = np.minimum(eye, points), np.maximum(eye, points)
    for other, tri in meshes.items():
        a, b = tri.min(1), tri.max(1)
        keep = ((a <= high.max(0)) & (b >= low.min(0))).all(1)
        if not keep.any():
            continue
        tri, a, b = tri[keep], a[keep], b[keep]
        for j in np.flatnonzero(((a.min(0) <= high) & (b.max(0) >= low)).all(1)):
            subset = tri[((a <= high[j]) & (b >= low[j])).all(1)]
            if not len(subset):
                continue
            t = _ray_triangle_hits(eye, points[j], subset)
            if np.any((t > 1e-7) & (t < 1 - .005 / np.linalg.norm(points[j] - eye))):
                blocked[j] = True
                blockers.add(other)
    metrics.update(blocked_samples=int(blocked.sum()), sample_count=len(points), blockers=sorted(blockers))
    if blockers:
        raise ValueError("mesh_occlusion")


def _visible(cap, i, meshes, world, metrics):
    u, v = np.mgrid[.025:.975:17j, .025:.975:17j].reshape(2, -1, 1)
    points = bilinear(world, u, v)
    _occlusion(meshes, cap.poses[i, :3, 3], points, metrics)
    x, y = np.rint(cap.project(i, points)).astype(int).T
    depth = cap.depth(i)[y, x]
    valid = np.isfinite(depth) & (depth > 0)
    metrics["valid_depth_fraction"] = float(valid.mean())
    if valid.mean() < .95:
        raise ValueError("depth_coverage")
    residual = depth / cap._camera(i, points)[:, 2] - 1
    median, p95 = np.percentile(np.abs(residual[valid]), [50, 95])
    metrics.update(median_relative_error=float(median), p95_relative_error=float(p95))
    foreground = (valid & (residual < -.15)).reshape(17, 17).astype("uint8")
    if cv2.connectedComponentsWithStats(foreground)[2][1:, -1].max(initial=0) >= 4:
        raise ValueError("depth_foreground")
    if median > .10 or p95 > .15:
        raise ValueError("depth_disagreement")


def _sample(cap, i, panel, obj, meshes, row):
    world = panel.corners
    quad = _measure(cap, i, panel, world, row)
    _visible(cap, i, meshes, world, row)
    rgb = cap.image(i)
    if panel.inset:
        anchors = [np.asarray(a["pixel"], float) for a in obj.get("lifted_anchors", [])
                   if a["frame"] == i and not re.search("frame|border|edge|trim", a.get("part", ""), re.I)]
        quad = _register(rgb, quad, anchors, panel.inset)
        eye = cap.poses[i, :3, 3]
        rays = cap.unproject(i, quad, 1) - eye
        if np.any(rays @ panel.normal >= -1e-6):
            raise ValueError("oblique")
        z = ((world[0] - eye) @ panel.normal) / (rays @ panel.normal)
        world = eye + z[:, None] * rays
        row.update(predicted=dict(row), inset=panel.inset)
        _measure(cap, i, panel, world, row)
        _visible(cap, i, meshes | {obj["uid"]: panel.occluders(world)}, world, row)
    row.update(quad=quad.tolist(), score=float(row["cosine"]**2 * np.sqrt(row["area_px"])
               * min(1., row["margin_px"]/32) * row["valid_depth_fraction"] * np.exp(-4*row["median_relative_error"])))
    return rgb, quad


def _select(cap, allowed, panel, obj, meshes, style, palette):
    evidence = {int(e[1:]) for e in obj.get("evidence", []) if isinstance(e, str) and re.fullmatch(r"f\d+", e)}
    if not evidence & allowed:
        raise ValueError("no_permitted_evidence")
    anchors = {a["frame"] for a in obj.get("lifted_anchors", [])}
    best, failures = None, []
    for i in sorted(allowed):
        row = dict(uid=obj["uid"], frame=i)
        try:
            rgb, quad = _sample(cap, i, panel, obj, meshes, row)
            png, size = texture(rgb, quad, panel.size, style, palette)
        except (ValueError, KeyError, OSError, cv2.error) as exc:
            reason = str(exc) if re.fullmatch("[a-z_]+", str(exc)) else "invalid_raster"
            failures.append(dict(row, status="skipped", reason=reason))
            continue
        rank = (i in anchors or i in evidence, row["score"], -i)
        if best is None or rank > best[0]:
            row.update(status="applied", resolution=size.tolist(), recipe_version=RECIPE_VERSION)
            best = rank, row, (obj["uid"], panel, png, size)
    if best:
        return best[1:]
    return max(failures, key=lambda r: ("sample_count" in r, r["frame"] in evidence,
                                        r.get("cosine", -1))), None


def project_observed_surfaces(scene_dir, observation, binding, spec, *, style):
    """Apply to a disposable compiled directory only after both independent checks pass."""
    audit = dict(applied=[], skipped=[])
    targets = [(o, kind) for o in binding["objects"] if (kind := _category(o))]
    if not targets:
        return audit
    try:
        if style not in ("genshin", "endfield"):
            raise ValueError("unsupported_style")
        cap, allowed = _capture(observation, binding)
    except (ValueError, OSError, TypeError, KeyError, IndexError, cv2.error) as exc:
        reason = str(exc) if re.fullmatch("[a-z_]+", str(exc)) else "invalid_calibration_or_raster"
        audit["skipped"] = [dict(uid=o["uid"], status="skipped", reason=reason) for o, _ in targets]
        return audit
    root = Path(scene_dir)
    scene = Scene.load(root)
    meshes = {uid: inst.world_mesh().triangles for uid, inst in scene.instances.items()}
    groups = {g["uid"]: g for g in spec["groups"]}
    palette = (binding.get("mood") or {}).get("palette_hex")
    jobs = []
    for obj, kind in targets:
        uid = obj["uid"]
        try:
            if uid not in groups or uid not in scene.instances:
                raise ValueError("missing_group")
            panel = _panel(scene.instances[uid], groups[uid], kind == "rug", obj)
            occluders = meshes | {uid: panel.occluders(panel.corners)}
            row, job = _select(cap, allowed, panel, obj, occluders, style, palette)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            reason = str(exc) if re.fullmatch("[a-z_]+", str(exc)) else "invalid_surface"
            row, job = dict(uid=uid, status="skipped", reason=reason), None
        audit[row["status"]].append(row)
        if job:
            jobs.append(job)
    if jobs:
        with TemporaryDirectory(dir=root.parent) as tmp:
            candidate = Path(tmp)
            try:
                meta = rewrite(root, candidate, scene, jobs)
                texture_manifest(candidate/"world.glb", meta)
                assert_geometry_preserved(scene, Scene.load(candidate))
            except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                audit["skipped"].extend(dict(r, status="skipped", reason="invalid_rewrite",
                                             error=type(exc).__name__) for r in audit["applied"])
                audit["applied"].clear()
            else:
                for name in ("world.glb", "world.json"):
                    (candidate/name).replace(root/name)
    return audit
