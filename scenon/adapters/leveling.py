"""Gravity alignment from camera-space depth normals."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def level_poses_from_depth(views, capture, *, max_views=20, max_tilt_deg=30.0, points=None):
    """Refine world vertical (+Z) using normals of horizontal surfaces.

    Camera-up averaging alone retains the photographer's average downward pitch on handheld
    captures. Dense depth maps cover untextured surfaces that lack SIFT tracks,
    so a 10-degree cone mean-shift around ``cam_up`` recovers true gravity within ~1-2 deg
    without altering per-frame camera-space depth values.
    """
    if not views:
        return 0.0
    cam_up = -np.mean([v.pose[:3, 1] for v in views], axis=0)
    norm_u = float(np.linalg.norm(cam_up))
    if norm_u < 1e-8:
        return 0.0
    cam_up = cam_up / norm_u

    pick_idx = np.unique(np.linspace(0, len(views) - 1, min(max_views, len(views)), dtype=int))
    all_normals = []
    for idx in pick_idx:
        v = views[int(idx)]
        dpath = Path(capture) / "depth" / f"{Path(v.frame.name).stem}.png"
        if not dpath.is_file():
            continue
        mm = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED)
        if mm is None or mm.ndim != 2:
            continue
        d = mm.astype(np.float32) * 0.001
        h, w = d.shape
        step = max(1, min(4, min(h, w) // 32))
        ds = d[::step, ::step]
        if ds.shape[0] < 3 or ds.shape[1] < 3:
            continue
        u, vv = np.meshgrid(np.arange(0, w, step, dtype=np.float32), np.arange(0, h, step, dtype=np.float32))
        fx, fy, cx, cy = float(v.k[0, 0]), float(v.k[1, 1]), float(v.k[0, 2]), float(v.k[1, 2])
        if fx <= 0 or fy <= 0:
            continue
        pts_c = np.stack(((u - cx) * ds / fx, (vv - cy) * ds / fy, ds), axis=-1)
        pts_w = pts_c @ v.pose[:3, :3].T + v.pose[:3, 3]
        du = pts_w[:-1, 1:] - pts_w[:-1, :-1]
        dv = pts_w[1:, :-1] - pts_w[:-1, :-1]
        n = np.cross(dv, du)
        nl = np.linalg.norm(n, axis=-1)
        d00, d01, d10 = ds[:-1, :-1], ds[:-1, 1:], ds[1:, :-1]
        ok = (
            (d00 > 0.25) & (d01 > 0.25) & (d10 > 0.25)
            & (np.abs(d01 - d00) < 0.15 * d00)
            & (np.abs(d10 - d00) < 0.15 * d00)
            & (nl > 1e-6)
        )
        if ok.any():
            all_normals.append(n[ok] / nl[ok, None])

    if not all_normals:
        return 0.0
    normals = np.vstack(all_normals)
    dots = normals @ cam_up
    min_cos = float(np.cos(np.deg2rad(max_tilt_deg)))
    near = np.abs(dots) >= min_cos
    if int(near.sum()) < 200:
        return 0.0
    signed = normals[near] * np.sign(dots[near])[:, None]
    est = signed.mean(axis=0)
    nlen = float(np.linalg.norm(est))
    if nlen < 1e-8:
        return 0.0
    est = est / nlen
    inliers = 0
    for cone_deg in (28.0, 20.0, 14.0, 10.0, 10.0):
        cone = (signed @ est) >= float(np.cos(np.deg2rad(cone_deg)))
        inliers = int(cone.sum())
        if inliers < 200:
            return 0.0
        nxt = signed[cone].mean(axis=0)
        nlen = float(np.linalg.norm(nxt))
        if nlen < 1e-8:
            return 0.0
        est = nxt / nlen
    if inliers < int(0.25 * len(signed)) or float(est @ cam_up) < min_cos:
        return 0.0
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(est[2], -1.0, 1.0))))
    if tilt_deg < 0.2 or tilt_deg > max_tilt_deg:
        return 0.0
    rot = Rotation.align_vectors([[0.0, 0.0, 1.0]], [est])[0].as_matrix()
    for v in views:
        v.pose[:3] = rot @ v.pose[:3]
    if points is not None and len(points):
        points[:] = points @ rot.T
    return tilt_deg
