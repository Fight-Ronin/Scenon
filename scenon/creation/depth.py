"""Calibrated backprojection, surface sampling and depth transfer."""
import warnings

import numpy as np

from .verify import validated_views


def backproject(k, pose, uv, z):
    """Lift pixel centres and axial depth through an OpenCV camera-to-world pose."""
    xy = (np.asarray(uv) - k[:2, 2]) / k[[0, 1], [0, 1]]
    rays = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1)
    return (rays * np.asarray(z)[..., None]) @ pose[:3, :3].T + pose[:3, 3]


def surface_samples(view):
    """World points and camera-facing normals on continuous five-pixel stencils."""
    depth = np.asarray(view.depth, float)
    if view.mask is not None:
        depth = np.where(view.mask, depth, 0.)
    y, x = np.mgrid[1:depth.shape[0]-1, 1:depth.shape[1]-1]
    yy = y.ravel()[:, None] + [0, 0, 0, -1, 1]
    xx = x.ravel()[:, None] + [0, -1, 1, 0, 0]
    z = depth[yy, xx]
    valid = np.isfinite(z).all(1) & (z > 0).all(1)
    # Do not bridge a depth discontinuity when estimating the tangent plane.
    valid &= np.ptp(z, axis=1) < .04 + .025 * z[:, 0]
    uv = np.stack((xx[valid], yy[valid]), axis=-1)
    points = backproject(view.K, view.cam_to_world, uv, z[valid])
    center, left, right, top, bottom = points.transpose(1, 0, 2)
    normal = np.cross(bottom - top, right - left)
    return center, normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-18)


def _project_depth(view, k, pose, shape):
    """Nearest visible depth at each pixel, with one vote per camera."""
    y, x = np.nonzero(np.isfinite(view.depth) & (view.depth > 0))
    points = backproject(view.K, view.cam_to_world, np.c_[x, y], view.depth[y, x])
    local = (points - pose[:3, 3]) @ pose[:3, :3]
    q = local[local[:, 2] > 0] @ k.T
    x, y = np.rint(q[:, :2] / q[:, 2:]).astype(int).T
    inside = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
    depth = np.full(shape, np.inf)
    np.minimum.at(depth, (y[inside], x[inside]), q[inside, 2])
    depth[~np.isfinite(depth)] = np.nan
    return depth


def reproject(views, k, pose, shape):
    """Transfer visible source depths. A ray without a vote has zero depth."""
    layers = [_project_depth(v, k, pose, shape) for v in validated_views(views)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nan_to_num(np.nanmedian(layers, axis=0), nan=0.)
