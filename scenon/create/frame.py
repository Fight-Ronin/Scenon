"""Stage 1: Deterministic capture framing, floor/wall alignment and key-view selection."""
import hashlib
import json
import math
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..core.json_io import write
from ..core.paths import local_file, local_path
from ..creation.identity import partition
from ..creation.observe import Capture, surface_samples, views as sample_views
from ..creation.structure import plane as fit_plane


def _rotation_align_up(normal: np.ndarray) -> np.ndarray:
    """Minimal proper rotation mapping a unit vector onto +Y."""
    n = np.asarray(normal, float)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    if n[1] < 0:
        n = -n
    target = np.array([0.0, 1.0, 0.0])
    v = np.cross(n, target)
    s = float(np.linalg.norm(v))
    c = float(np.dot(n, target))
    if s < 1e-8:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)
    return np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def _wall_vertical_axis(normals: np.ndarray) -> np.ndarray | None:
    """Estimate up from the common perpendicular to distinct wall directions."""
    if not len(normals):
        return None
    valid = normals[np.isfinite(normals).all(axis=1)]
    horiz = valid[np.abs(valid[:, 1]) < 0.35]
    if len(horiz) < 100:
        return None
    try:
        _, s, vt = np.linalg.svd(horiz, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(s).all() or s[1] <= 1e-6 or s[2] >= 0.5 * s[1]:
        return None
    wall_up = vt[-1]
    norm = np.linalg.norm(wall_up)
    if not np.isfinite(wall_up).all() or not np.isfinite(norm) or norm <= 1e-12:
        return None
    if wall_up[1] < 0:
        wall_up = -wall_up
    wall_up = wall_up / norm
    return wall_up if wall_up[1] >= math.cos(math.radians(22.0)) else None


def _select_level_normal(floor_normal: np.ndarray, normals: np.ndarray, cam_centers: np.ndarray) -> np.ndarray:
    """Check large floor tilts against wall directions and camera height variation."""
    fn = np.asarray(floor_normal, float)
    norm = np.linalg.norm(fn)
    if not np.isfinite(fn).all() or not np.isfinite(norm) or norm <= 1e-12:
        return np.array([0.0, 1.0, 0.0])
    fn = fn / norm
    if fn[1] < 0:
        fn = -fn
    tilt_deg = math.degrees(math.acos(np.clip(fn[1], -1.0, 1.0)))
    if tilt_deg <= 6.0:
        return fn

    cand = fn
    wall_up = _wall_vertical_axis(normals)
    if wall_up is not None and np.dot(fn, wall_up) < math.cos(math.radians(10.0)):
        cand = wall_up

    if len(cam_centers):
        cam_centers = cam_centers[np.isfinite(cam_centers).all(axis=1)]
    if len(cam_centers) >= 2 and math.hypot(np.ptp(cam_centers[:, 0]), np.ptp(cam_centers[:, 2])) >= 1.0:
        raw_y = cam_centers[:, 1]
        rot_y = (cam_centers @ _rotation_align_up(cand).T)[:, 1]
        if (cand[1] < math.cos(math.radians(6.0))
                and np.ptp(rot_y) > max(0.8, 1.5 * np.ptp(raw_y))
                and np.std(rot_y) > max(0.35, 1.5 * np.std(raw_y))):
            return np.array([0.0, 1.0, 0.0])
    return cand


def _dominant_wall_yaw(normals: np.ndarray) -> float:
    """4-fold circular mean of horizontal wall normals to align dominant axes to X/Z."""
    horiz = normals[np.abs(normals[:, 1]) < 0.25]
    if len(horiz) < 30:
        return 0.0
    angles = np.arctan2(horiz[:, 2], horiz[:, 0])
    c4 = float(np.mean(np.cos(4.0 * angles)))
    s4 = float(np.mean(np.sin(4.0 * angles)))
    if math.hypot(c4, s4) < 0.12:
        return 0.0
    # r_yaw maps (cos a, 0, sin a) -> (cos(a - yaw), 0, sin(a - yaw)), so +theta cancels theta -> 0.
    return 0.25 * math.atan2(s4, c4)


def _estimate_floor_y(up_y: np.ndarray, *, width: float = 0.12, min_inliers: int = 24,
                      min_fraction: float = 0.15) -> float:
    """Find the lowest well-supported upward horizontal plane so low-tail depth noise cannot drag y_floor down."""
    vals = np.asarray(up_y, float)
    vals = vals[np.isfinite(vals)]
    if not len(vals):
        return 0.0
    if len(vals) < min_inliers:
        return float(np.quantile(vals, 0.08))
    needed = max(min_inliers, int(math.ceil(min_fraction * len(vals))))
    low_cap = float(np.quantile(vals, 0.55)) + 0.15
    low = np.sort(vals[vals <= low_cap])
    if len(low) >= needed:
        # Partition into contiguous vertical clusters first so sparse outliers below the
        # floor can never borrow support across a >4 cm gap from the real floor above.
        splits = np.r_[0, np.flatnonzero(np.diff(low) > 0.04) + 1, len(low)]
        for s, e in zip(splits[:-1], splits[1:]):
            cluster = low[s:e]
            if len(cluster) < needed:
                continue
            right = np.searchsorted(cluster, cluster + width, side="right")
            counts = right - np.arange(len(cluster))
            qualified = np.flatnonzero(counts >= needed)
            if len(qualified):
                first = int(qualified[0])
                peak_end = int(np.searchsorted(cluster, cluster[first] + 0.5 * width, side="right"))
                best = first + int(np.argmax(counts[first:peak_end]))
                return float(np.median(cluster[best:int(right[best])]))
    return float(np.quantile(vals, 0.08))


def _estimate_ceiling(pts_canon: np.ndarray, nrm_rot: np.ndarray, *, band: float = 0.24,
                      min_inliers: int = 20, min_down_fraction: float = 0.45,
                      min_scene_fraction: float = 0.015) -> tuple[bool, float | None]:
    """Require support from up to two disjoint overhead slabs for a stepped ceiling."""
    if (pts_canon.ndim != 2 or nrm_rot.ndim != 2 or pts_canon.shape[1] != 3
            or nrm_rot.shape[1] != 3 or len(pts_canon) != len(nrm_rot)):
        return False, None
    finite = np.isfinite(pts_canon).all(axis=1) & np.isfinite(nrm_rot).all(axis=1)
    pts_valid, nrm_valid = pts_canon[finite], nrm_rot[finite]
    if not len(pts_valid):
        return False, None
    dn = pts_valid[nrm_valid[:, 1] < -0.72]
    if len(dn) < min_inliers:
        return False, None
    dn_hi = dn[dn[:, 1] > 1.8]
    if len(dn_hi) < min_inliers:
        return False, None

    ys = np.sort(dn_hi[:, 1])
    n = len(ys)
    limit = band + 1e-9
    # Globally optimal O(n) cover by one or two disjoint `band`-wide slabs via prefix/suffix split.
    pre_c = np.zeros(n + 1, dtype=int)
    pre_span: list[tuple[int, int]] = [(0, 0)] * (n + 1)
    left = 0
    for right_i in range(n):
        while ys[right_i] - ys[left] > limit:
            left += 1
        c = right_i + 1 - left
        if c >= min_inliers and c >= pre_c[right_i]:
            pre_c[right_i + 1], pre_span[right_i + 1] = c, (left, right_i + 1)
        else:
            pre_c[right_i + 1], pre_span[right_i + 1] = pre_c[right_i], pre_span[right_i]

    if pre_c[n] < min_inliers:
        return False, None

    suf_c = np.zeros(n + 1, dtype=int)
    suf_span: list[tuple[int, int]] = [(0, 0)] * (n + 1)
    right_i = n - 1
    for left in range(n - 1, -1, -1):
        while ys[right_i] - ys[left] > limit:
            right_i -= 1
        c = right_i + 1 - left
        if c >= min_inliers and c > suf_c[left + 1]:
            suf_c[left], suf_span[left] = c, (left, right_i + 1)
        else:
            suf_c[left], suf_span[left] = suf_c[left + 1], suf_span[left + 1]

    totals = pre_c + suf_c
    split = int(np.argmax(totals))
    total_band = int(totals[split])
    if total_band / len(dn) < min_down_fraction or total_band / len(pts_valid) < min_scene_fraction:
        return False, None

    c1, c2 = int(pre_c[split]), int(suf_c[split])
    a1, b1 = pre_span[split]
    a2, b2 = suf_span[split]
    if c2 > c1 or (c2 == c1 and c2 > 0):
        height = float(np.median(ys[a2:b2]))
    else:
        height = float(np.median(ys[a1:b1]))
    return True, height


def _fine_samples(view):
    """Give each view a reproducible sample order independent of other views."""
    if view is None:
        return None
    try:
        pair = surface_samples(view)
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            return None
        pts, nrm = map(np.asarray, pair)
    except (AttributeError, IndexError, TypeError, ValueError, OverflowError):
        return None
    if (pts.ndim != 2 or pts.shape[1] != 3 or pts.shape != nrm.shape
            or pts.dtype.kind not in "iuf" or nrm.dtype.kind not in "iuf"):
        return None
    ids = np.flatnonzero(np.isfinite(pts).all(axis=1) & np.isfinite(nrm).all(axis=1))
    if not len(ids):
        return None
    # Any prefix is a uniform sample without replacement, so reducing the
    # quota later selects exactly the same rows as starting with that quota.
    np.random.default_rng(len(ids)).shuffle(ids)
    return pts, nrm, ids


def _resample_ceiling(capture: Capture, sample_ids: list[int], t_canon: np.ndarray) -> tuple[bool, float | None]:
    """Retry grazing surfaces with a narrower depth stencil in the existing frame."""
    samples = []
    budget, total = 120_000, 0
    views = sample_views(capture, sample_ids, stride=2)
    if views is None:
        return False, None
    for view in views:
        pair = _fine_samples(view)
        if pair is None:
            continue
        pts, nrm, ids = pair
        count = len(ids)
        total += count
        # Retain proportional shares of the budget without buffering full views.
        if total > budget:
            for i, (n, p, q) in enumerate(samples):
                quota = budget * n // total
                samples[i] = (n, p[:quota].copy(), q[:quota].copy())
            ids = ids[:budget * count // total]
        samples.append((count, pts[ids], nrm[ids]))
    if not samples:
        return False, None
    _, points, normals = zip(*samples)
    c_pts, c_nrm = np.vstack(points), np.vstack(normals)
    rot = t_canon[:3, :3]
    return _estimate_ceiling(c_pts @ rot.T + t_canon[:3, 3], c_nrm @ rot.T)


def _estimate_wall_planes(points: np.ndarray, normals: np.ndarray, *, min_samples: int = 60,
                          min_inliers: int = 40, min_fraction: float = 0.15) -> dict:
    """Estimate interior wall coordinates from inward-facing canonical surface samples."""
    finite = np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1)
    vertical = finite & (np.abs(normals[:, 1]) < 0.25) & (points[:, 1] > 0.25)
    wall_planes = {}
    for key, ax, sign in (("west_x", 0, 1), ("east_x", 0, -1), ("north_z", 2, 1), ("south_z", 2, -1)):
        vals = points[vertical & (normals[:, ax] * sign > 0.75), ax]
        if len(vals) < min_samples:
            continue
        # Find the densest 24 cm interval independent of the coordinate range.
        vals = np.sort(vals)
        right = np.searchsorted(vals, vals + 0.24, side="right")
        counts = right - np.arange(len(vals))
        best = int(np.argmax(counts))
        inliers = vals[best:right[best]]
        if len(inliers) >= min_inliers and len(inliers) / len(vals) >= min_fraction:
            wall_planes[key] = {"coord": round(float(np.median(inliers)), 3), "support": int(len(inliers))}
    # Opposite faces of a divider can each win their mode but face outwards.
    for low, high in (("west_x", "east_x"), ("north_z", "south_z")):
        if low in wall_planes and high in wall_planes and wall_planes[low]["coord"] >= wall_planes[high]["coord"]:
            del wall_planes[low], wall_planes[high]
    return wall_planes


def _select_key_frames(poses: np.ndarray, max_views: int, usable_ids: Collection[int] | None = None,
                       *, split: dict | None = None) -> list[int]:
    """Prefer depth-bearing frames, then maximize diversity of position and direction."""
    n = len(poses)
    k = min(max(1, max_views), n)
    if n <= k:
        return list(range(n))

    centers = poses[:, :3, 3]
    scale = max(0.05, float(np.linalg.norm(np.ptp(centers, axis=0))))
    feat = np.column_stack([centers / scale, 0.75 * poses[:, :3, 2]])
    dist = np.linalg.norm(feat[:, None] - feat[None, :], axis=-1)

    # Partition the full trajectory so filtering depth never renumbers frames.
    all_ids = set(range(n))
    fit = pool = all_ids
    if n >= 10:
        if split is None:
            split = partition(poses)
        fit = set(split["fit"])
        pool = fit.union(split["guard"])

    usable = pool if usable_ids is None else pool.intersection(usable_ids)
    if len(pool) < k:
        # Expose only the minimum number of test frames needed to reach k.
        picked = sorted(pool)
        pool = all_ids
    elif len(usable) >= k:
        fit_usable = fit & usable
        pool = fit_usable if len(fit_usable) >= k else usable
        picked = [min(pool)]
    else:
        # Keep usable fit/guard frames and fill the remaining slots with RGB.
        picked = sorted(usable) or [min(pool)]
    remaining = sorted(pool.difference(picked))
    while len(picked) < k:
        nxt = max(remaining, key=lambda idx: float(dist[idx, picked].min()))
        picked.append(nxt)
        remaining.remove(nxt)
    return sorted(picked)


def _ruler_jpeg(rgb: np.ndarray, frame_idx: int) -> bytes:
    """Attach an outside pixel coordinate ruler so the VLM reads exact (u, v) without occlusion."""
    h, w = rgb.shape[:2]
    top, left = 34, 46
    canvas = np.full((h + top, w + left, 3), 26, dtype=np.uint8)
    canvas[top:, left:] = rgb

    step = 100 if max(w, h) <= 800 else 200
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Header label in top-left corner
    cv2.putText(canvas, f"F{frame_idx}", (4, 22), font, 0.5, (255, 220, 120), 1, cv2.LINE_AA)

    for u in range(0, w, step):
        x = left + u
        cv2.line(canvas, (x, top - 8), (x, top), (220, 220, 220), 1)
        cv2.putText(canvas, str(u), (x + 2, top - 12), font, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(canvas, (left + w - 1, top - 6), (left + w - 1, top), (180, 180, 180), 1)

    for v in range(0, h, step):
        y = top + v
        cv2.line(canvas, (left - 8, y), (left, y), (220, 220, 220), 1)
        cv2.putText(canvas, str(v), (3, y + 4), font, 0.4, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.line(canvas, (left - 6, top + h - 1), (left, top + h - 1), (180, 180, 180), 1)

    bgr = canvas[:, :, ::-1]
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise ValueError("Could not encode annotated view")
    return encoded.tobytes()


def verified_views(observation, capture, work_dir, *, digests=False):
    """Only pass the exact calibrated, ruler-annotated JPEGs to the visual agent."""
    root = local_path(Path(work_dir) / "views")
    images = []
    hashes = {}
    for order, view in enumerate(observation["key_views"]):
        idx = view["frame"]
        path = local_file(root, f"view_{order:02d}_f{idx:03d}.jpg")
        if view.get("image") != str(path):
            raise ValueError("Changed key frame image path")
        expected = _ruler_jpeg(capture.image(idx), idx)
        with path.open("rb") as stream:
            if stream.read(len(expected) + 1) != expected:
                raise ValueError("Changed key frame image")
        images.append(path)
        if digests:
            hashes[path.name] = hashlib.sha256(expected).hexdigest()
    return hashes if digests else images


def evaluation_partition(poses):
    n = len(poses)
    return partition(poses) if n >= 10 else dict(fit=list(range(n)), guard=[], block=[], spread=[], test=[])


def legacy_calibration_sha256(capture):
    if (not np.isfinite(capture.poses).all() or not np.isfinite(capture.K).all()
            or np.any(capture.K[:, (0, 1), (0, 1)] <= 0) or np.any(capture.sizes <= 0)):
        raise ValueError("Invalid capture calibration")
    fields = ("id", "frame_id", "file_path", "depth_file_path", "source_stem", "timestamp", "w", "h",
              "fl_x", "fl_y", "cx", "cy", "transform_matrix")
    frames = [{k: f.get(k) for k in fields} for f in capture.frames]
    return hashlib.sha256(json.dumps(frames, sort_keys=True, allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True, slots=True, eq=False)
class RasterSnapshot:
    """An immutable capture can retain the ordered digest after dropping unused frames."""
    raster_digest: str


def raster_sha256(capture, *, read_digest=None):
    if isinstance(capture, RasterSnapshot):
        return capture.raster_digest
    # Fixed-width digests, interleaved RGB then depth in original frame order.
    pairs = hashlib.sha256()
    for i in range(len(capture.frames)):
        for key in ("file_path", "depth_file_path"):
            with capture.raster_path(i, key).open("rb") as stream:
                digest = (hashlib.file_digest(stream, "sha256").digest() if read_digest is None
                          else read_digest(i, key, stream))
                pairs.update(digest)
    return pairs.hexdigest()


def calibration_sha256(capture):
    scale = capture.meta["depth_scale"]
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid calibration depth scale")
    payload = dict(version=2, calibration=legacy_calibration_sha256(capture),
                   depth_scale=scale, rasters=raster_sha256(capture))
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _camera_view_dict(capture: Capture, idx: int, t_canon: np.ndarray) -> dict:
    """Convert calibrated OpenCV Y-up camera pose into a canonical Godot view dictionary."""
    pose = t_canon @ capture.poses[idx]
    eye = pose[:3, 3]
    forward = pose[:3, 2]
    forward = forward / max(float(np.linalg.norm(forward)), 1e-12)
    up = -pose[:3, 1]
    up = up / max(float(np.linalg.norm(up)), 1e-12)

    depth = capture.depth(idx)
    h, w = depth.shape
    patch = depth[h // 3 : (2 * h) // 3, w // 3 : (2 * w) // 3]
    valid = patch[np.isfinite(patch) & (patch > 0.1)]
    dist = float(np.clip(np.median(valid), 0.8, 6.0)) if len(valid) else 2.0
    at = eye + forward * dist
    fy = float(capture.K[idx, 1, 1])
    fov = float(np.clip(2.0 * math.degrees(math.atan(h / (2.0 * max(fy, 1.0)))), 30.0, 110.0))
    return dict(
        frame=int(idx),
        width=int(w),
        height=int(h),
        eye=[round(float(x), 4) for x in eye],
        at=[round(float(x), 4) for x in at],
        up=[round(float(x), 4) for x in up],
        fov=round(fov, 2),
    )


def _has_usable_depth(depth: np.ndarray) -> bool:
    return bool((np.isfinite(depth) & (depth > 0)).any())


_NO_DEPTH = "Calibrated capture has no usable depth maps; cannot ground 3D geometry"


def require_usable_depth(capture_dir: Path) -> None:
    """Recheck live rasters before trusting a cached observation."""
    capture = Capture(capture_dir, load_sparse=False)
    if not any(_has_usable_depth(capture.depth(i)) for i in range(len(capture.frames))):
        raise ValueError(_NO_DEPTH)


def observe_capture(capture_dir: Path, work_dir: Path, *, max_views: int = 6, stride: int = 8) -> dict:
    """Analyze a calibrated Capture into a canonical floor-at-y=0 frame and ruler-annotated key views."""
    capture = Capture(capture_dir, load_sparse=False)
    n = len(capture.frames)
    usable_depth_frames = [i for i in range(n) if _has_usable_depth(capture.depth(i))]
    if not usable_depth_frames:
        raise ValueError(_NO_DEPTH)
    split = evaluation_partition(capture.poses)
    test_ids = set(split["test"])
    cameras = capture.poses[:, :3, 3]
    non_test_cams = cameras[[i for i in range(n) if i not in test_ids]]
    camera_fallback = not len(non_test_cams)
    if camera_fallback:
        non_test_cams = cameras
    non_test_usable = [i for i in usable_depth_frames if i not in test_ids]
    candidates = non_test_usable or usable_depth_frames
    count = len(candidates)
    sample_ids = [candidates[round(i)] for i in np.linspace(0, count - 1, min(16, count))]

    # Preserve frame identity through subsampling, including views with no valid stencils.
    views = sample_views(capture, sample_ids, stride=max(1, stride))
    all_pts, all_nrm = zip(*(surface_samples(view) for view in views))
    frame_ids = np.repeat(sample_ids, [len(pts) for pts in all_pts])
    step = max(1, len(frame_ids) // 40000)
    points = np.vstack(all_pts)[::step]
    normals = np.vstack(all_nrm)[::step]
    frame_ids = frame_ids[::step]
    finite_rows = np.isfinite(points).all(axis=1) & np.isfinite(normals).all(axis=1)
    points, normals, frame_ids = points[finite_rows], normals[finite_rows], frame_ids[finite_rows]

    # Recover floor plane (upward-facing normals in lower 45% of scene height).
    floor_normal = np.array([0.0, 1.0, 0.0])
    floor_rms = None
    floor_support = 0
    up_mask = normals[:, 1] > 0.72 if len(normals) else np.zeros(0, dtype=bool)
    up_pts = points[up_mask]
    if len(up_pts) >= 20:
        y_cut = float(np.quantile(up_pts[:, 1], 0.45))
        low_up = up_pts[up_pts[:, 1] <= y_cut + 0.15]
        if len(low_up) >= 12:
            try:
                fitted = fit_plane(low_up, tolerance=0.05, preferred=[0, 1, 0], degrees=22, seed=0)
                floor_normal = np.asarray(fitted["normal"], float)
                floor_rms = round(float(fitted["rms"]), 4)
                floor_support = len(fitted["support"])
            except ValueError:
                pass

    floor_normal = _select_level_normal(floor_normal, normals, non_test_cams)
    r_level = _rotation_align_up(floor_normal)
    pts_lvl = points @ r_level.T if len(points) else points
    nrm_lvl = normals @ r_level.T if len(normals) else normals

    yaw = _dominant_wall_yaw(nrm_lvl) if len(nrm_lvl) else 0.0
    cy, sy = math.cos(yaw), math.sin(yaw)
    r_yaw = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], float)
    rot = r_yaw @ r_level

    pts_rot = points @ rot.T if len(points) else points
    nrm_rot = normals @ rot.T if len(normals) else normals
    geometry_cams_rot = non_test_cams @ rot.T
    cams_rot = cameras @ rot.T

    # Floor Y offset from lowest strongly-supported upward surface mode (or 5th percentile, or cameras - 1.5m).
    up_rot = pts_rot[nrm_rot[:, 1] > 0.72]
    if len(pts_rot):
        if len(up_rot) >= 12:
            y_floor = _estimate_floor_y(up_rot[:, 1])
        else:
            y_floor = float(np.quantile(pts_rot[:, 1], 0.05))
        cx = float(np.median(pts_rot[:, 0]))
        cz = float(np.median(pts_rot[:, 2]))
    else:
        y_floor = float(np.median(geometry_cams_rot[:, 1])) - 1.5
        cx = float(np.median(geometry_cams_rot[:, 0]))
        cz = float(np.median(geometry_cams_rot[:, 2]))

    # On sloping ground the dominant upward surface can be above downhill eyes.
    if len(cams_rot):
        min_cam = float(np.min(cams_rot[:, 1]))
        if min_cam - y_floor < 0.18 - 1e-9:
            max_floor = min_cam - 0.18
            below = up_rot[up_rot[:, 1] <= max_floor]
            y_floor = min(max_floor, _estimate_floor_y(below[:, 1])) if len(below) >= 12 else max_floor

    t_canon = np.eye(4)
    t_canon[:3, :3] = rot
    t_canon[:3, 3] = np.array([-cx, -y_floor, -cz], float)

    pts_canon = pts_rot + t_canon[:3, 3] if len(pts_rot) else pts_rot
    cams_canon = geometry_cams_rot + t_canon[:3, 3]
    # Only fit and guard samples may supply wall coordinates to the author.
    wall_mask = np.isin(frame_ids, split["fit"] + split["guard"])
    wall_planes = _estimate_wall_planes(pts_canon[wall_mask], nrm_rot[wall_mask])

    if len(pts_canon) >= 10:
        x_lo, x_hi = [float(v) for v in np.quantile(pts_canon[:, 0], [0.02, 0.98])]
        z_lo, z_hi = [float(v) for v in np.quantile(pts_canon[:, 2], [0.02, 0.98])]
        y_hi = float(np.quantile(pts_canon[:, 1], 0.98))
        has_ceiling, detected_ceiling_y = _estimate_ceiling(pts_canon, nrm_rot)
        if not has_ceiling and stride > 2:
            has_ceiling, detected_ceiling_y = _resample_ceiling(capture, sample_ids, t_canon)
        ceiling_y = float(np.clip(
            detected_ceiling_y if has_ceiling and detected_ceiling_y is not None else max(y_hi, 2.6), 2.3, 4.5))
    else:
        x_lo, x_hi = float(cams_canon[:, 0].min()) - 2.0, float(cams_canon[:, 0].max()) + 2.0
        z_lo, z_hi = float(cams_canon[:, 2].min()) - 2.0, float(cams_canon[:, 2].max()) + 2.0
        has_ceiling = True
        ceiling_y = 2.7

    # Enforce clearance at the stored precision, even above the depth estimate cap.
    if has_ceiling and len(cams_canon):
        min_ceil = float(cams_canon[:, 1].max()) + 0.20
        ceiling_y = round(max(ceiling_y, min_ceil), 3)
        if ceiling_y < min_ceil:
            ceiling_y = round(ceiling_y + 0.001, 3)
    else:
        ceiling_y = round(ceiling_y, 3)

    # Include only the cameras used for geometry in the floor envelope.
    x_lo = min(x_lo, float(cams_canon[:, 0].min()) - 0.6)
    x_hi = max(x_hi, float(cams_canon[:, 0].max()) + 0.6)
    z_lo = min(z_lo, float(cams_canon[:, 2].min()) - 0.6)
    z_hi = max(z_hi, float(cams_canon[:, 2].max()) + 0.6)
    # Guarantee a minimally walkable room footprint even for narrow-baseline clips.
    if x_hi - x_lo < 2.6:
        mid = 0.5 * (x_lo + x_hi)
        x_lo, x_hi = mid - 1.3, mid + 1.3
    if z_hi - z_lo < 2.6:
        mid = 0.5 * (z_lo + z_hi)
        z_lo, z_hi = mid - 1.3, mid + 1.3

    key_indices = _select_key_frames(capture.poses, max_views, usable_depth_frames, split=split)
    views_dir = local_path(Path(work_dir) / "views")
    views_dir.mkdir(parents=True, exist_ok=True)
    key_views = []
    for order, idx in enumerate(key_indices):
        img_path = local_file(views_dir, f"view_{order:02d}_f{idx:03d}.jpg", writing=True)
        img_path.write_bytes(_ruler_jpeg(capture.image(idx), idx))
        view_info = _camera_view_dict(capture, idx, t_canon)
        view_info["image"] = str(img_path)
        key_views.append(view_info)

    # Keep the ordered path aligned with every frame for calibration checks.
    camera_path = cams_rot + t_canon[:3, 3]
    observation = {
        "capture_dir": str(Path(capture_dir).resolve()),
        "frame_count": n,
        "calibration_sha256": calibration_sha256(capture),
        "usable_depth_frames": len(usable_depth_frames),
        "geometry_sample_frames": list(range(n)) if camera_fallback else sample_ids,
        "geometry_used_test_fallback": camera_fallback or not non_test_usable,
        "t_canon": t_canon.tolist(),
        "floor_rms_m": floor_rms,
        "floor_support_points": floor_support,
        "wall_yaw_deg": round(math.degrees(yaw), 2),
        "wall_plane_frames": np.unique(frame_ids[wall_mask]).tolist(),
        "wall_planes": wall_planes,
        "floor_bounds": [round(x_lo, 3), round(x_hi, 3), round(z_lo, 3), round(z_hi, 3)],
        "ceiling_y": ceiling_y,
        "has_ceiling": has_ceiling,
        "camera_floor_path": [[round(float(c[0]), 3), round(float(c[2]), 3)] for c in camera_path],
        "camera_height_median": round(float(np.median(cams_canon[:, 1])), 3),
        "partition": split,
        "views_dir": str(views_dir),
        "key_views": key_views,
    }
    write(Path(work_dir) / "stage1_observation.json", observation)
    return observation
