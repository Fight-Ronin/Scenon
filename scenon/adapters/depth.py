"""Metric stereo and pooled monocular depth, cross-view filtering and gravity leveling."""
from pathlib import Path

import cv2
import numpy as np

from .leveling import level_poses_from_depth
from .sfm import _size


def estimate_dense_scene_height(views, capture, *, max_views=16, min_samples=100, min_fraction=0.15):
    """Estimate leveled vertical floor-to-ceiling span (metres) from dense depth maps.

    Sparse SfM tracks often cluster on textured mid-wall furniture and miss untextured
    floors/ceilings, inflating scene_height scale. Returns None when a clear indoor
    floor+ceiling pair is not observed (e.g. outdoor or partial clips).
    """
    if not views:
        return None
    pick_idx = np.unique(np.linspace(0, len(views) - 1, min(max_views, len(views)), dtype=int))
    up_chunks, down_chunks = [], []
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
        step = max(1, min(6, min(h, w) // 24))
        ds = d[::step, ::step]
        if ds.shape[0] < 4 or ds.shape[1] < 4:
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
        if not ok.any():
            continue
        nz_grid = np.zeros_like(nl)
        nz_vals = n[ok, 2] / nl[ok]
        # Orient normals toward the camera so floor faces +Z and ceiling faces -Z.
        ray_to_cam = v.pose[:3, 3] - pts_w[:-1, :-1][ok]
        flip = np.einsum("ij,ij->i", n[ok], ray_to_cam) < 0
        nz_grid[ok] = np.where(flip, -nz_vals, nz_vals)
        # Require a 2x2 contiguous normal neighborhood so 1-row depth discontinuities on vertical
        # walls can never masquerade as horizontal floor/ceiling planes.
        up_m = ok & (nz_grid > 0.72)
        dn_m = ok & (nz_grid < -0.72)
        up_int = up_m[:-1, :-1] & up_m[1:, :-1] & up_m[:-1, 1:] & up_m[1:, 1:]
        dn_int = dn_m[:-1, :-1] & dn_m[1:, :-1] & dn_m[:-1, 1:] & dn_m[1:, 1:]
        pts_int = pts_w[:-2, :-2]
        if up_int.any():
            up_chunks.append(pts_int[up_int])
        if dn_int.any():
            # Require per-component 2D horizontal extent in each view so disconnected
            # narrow wall-step/molding ribbons can never pool into a fake ceiling plane.
            n_lbl, lbl_map = cv2.connectedComponents(dn_int.astype(np.uint8), connectivity=4)
            for cid in range(1, n_lbl):
                rows_c, cols_c = np.nonzero(lbl_map == cid)
                if len(rows_c) < 16 or (int(rows_c.max()) - int(rows_c.min())) < 2 or (int(cols_c.max()) - int(cols_c.min())) < 2:
                    continue
                comp_pts = pts_int[rows_c, cols_c]
                xy = comp_pts[:, :2]
                xy_c = xy - xy.mean(axis=0)
                eigs = np.linalg.eigvalsh((xy_c.T @ xy_c) / len(xy_c))
                if float(np.sqrt(max(eigs[0], 0.0))) >= 0.12 and float(np.sqrt(max(eigs[1], 0.0))) >= 0.20:
                    down_chunks.append(comp_pts)

    if not up_chunks or not down_chunks:
        return None
    up_pts = np.vstack(up_chunks)
    down_pts = np.vstack(down_chunks)
    up_pts = up_pts[np.isfinite(up_pts).all(axis=1)]
    down_pts = down_pts[np.isfinite(down_pts).all(axis=1)]
    if len(up_pts) < min_samples or len(down_pts) < min_samples:
        return None

    # Lowest strongly-supported contiguous upward floor plane mode.
    up_z = up_pts[:, 2]
    needed_up = max(min_samples, int(np.ceil(min_fraction * len(up_z))))
    low_up = np.sort(up_z[up_z <= float(np.quantile(up_z, 0.55)) + 0.15])
    if len(low_up) < needed_up:
        return None
    width_u = 0.14
    z_floor = None
    splits_u = np.r_[0, np.flatnonzero(np.diff(low_up) > 0.04) + 1, len(low_up)]
    for s, e in zip(splits_u[:-1], splits_u[1:]):
        cluster = low_up[s:e]
        if len(cluster) < needed_up:
            continue
        right_u = np.searchsorted(cluster, cluster + width_u, side="right")
        counts_u = right_u - np.arange(len(cluster))
        qual_u = np.flatnonzero(counts_u >= needed_up)
        if len(qual_u):
            first_u = int(qual_u[0])
            peak_end_u = int(np.searchsorted(cluster, cluster[first_u] + 0.5 * width_u, side="right"))
            best_u = first_u + int(np.argmax(counts_u[first_u:peak_end_u]))
            z_floor = float(np.median(cluster[best_u:int(right_u[best_u])]))
            break
    if z_floor is None:
        return None

    # Dominant downward ceiling plane strictly above floor with genuine 2D horizontal area.
    ceil_pts = down_pts[down_pts[:, 2] > z_floor + 0.5]
    if len(ceil_pts) < min_samples:
        return None
    order_d = np.argsort(ceil_pts[:, 2])
    ceil_pts = ceil_pts[order_d]
    ceil_z = ceil_pts[:, 2]
    right_d = np.searchsorted(ceil_z, ceil_z + 0.18, side="right")
    counts_d = right_d - np.arange(len(ceil_z))
    best_d = int(np.argmax(counts_d))
    inliers_d = ceil_pts[best_d:right_d[best_d]]
    if len(inliers_d) < max(min_samples // 2, int(np.ceil(min_fraction * len(ceil_z)))):
        return None
    # Reject 1D ribbons/edges by requiring genuine horizontal 2D extent via XY covariance eigenvalues.
    xy = inliers_d[:, :2]
    xy_centered = xy - xy.mean(axis=0)
    eigvals = np.linalg.eigvalsh((xy_centered.T @ xy_centered) / len(xy_centered))
    if float(np.sqrt(max(eigvals[0], 0.0))) < 0.08 or float(np.sqrt(max(eigvals[1], 0.0))) < 0.15:
        return None
    z_ceil = float(np.median(inliers_d[:, 2]))
    span = z_ceil - z_floor
    return float(span) if span > 0.5 else None


def _neighbors(i, views, scene_depth):
    target = views[i].pose
    candidates = []
    if scene_depth <= 0:
        return []
    for j, other in enumerate(views):
        offset = target[:3, :3].T @ (other.pose[:3, 3] - target[:3, 3])
        ratio = np.linalg.norm(offset) / scene_depth
        overlap = target[:3, 2] @ other.pose[:3, 2]
        if .03 <= ratio <= .35 and overlap >= .70:
            # Prefer lateral parallax and similar orientation at a moderate baseline.
            lateral = np.linalg.norm(offset[:2]) / np.linalg.norm(offset)
            cost = abs(ratio - .12) + (1 - overlap) + .2 * (1 - lateral)
            candidates.append((cost, j))
    return [j for _, j in sorted(candidates)[:3]]


def _scaled_k(view, size):
    k = view.k.copy()
    ratios = np.array(size) / view.size
    k[:2] *= ratios[:, None]
    k[:2, 2] += (ratios - 1) * .5
    return k


def _disparity(left, right, valid_left, valid_right):
    """Positive horizontal disparity with a separately measured reverse match."""
    width = left.shape[1]
    span = min(128, (width // 3) // 16 * 16)
    if span < 16 or left.shape[0] < 5:
        return np.zeros_like(left, dtype=np.float32)
    def compute(a, b, minimum):
        sgbm = cv2.StereoSGBM_create(minDisparity=minimum, numDisparities=span, blockSize=5,
                                     P1=8*25, P2=32*25, uniquenessRatio=8, speckleWindowSize=50,
                                     speckleRange=2, disp12MaxDiff=1)
        return sgbm.compute(a, b).astype(np.float32) / 16

    d = compute(left, right, 0)
    reverse = compute(right, left, 1 - span)
    y, x = np.indices(d.shape)
    xr = np.rint(x - d).astype(int)
    inside = (xr >= 0) & (xr < width)
    xr = xr.clip(0, width - 1)
    dr = reverse[y, xr]
    ok = (d > 0) & inside & valid_left & valid_right[y, xr] & (dr > -span) & (dr < 0)
    return np.where(ok & (abs(d + dr) <= 1.5), d, 0)


def _pair_depth(view, other, gray, other_gray):
    """Rectify in either epipolar direction, then recover target-camera axial Z."""
    size = gray.shape[1::-1]
    if other_gray.shape != gray.shape:
        other_gray = cv2.resize(other_gray, size, interpolation=cv2.INTER_AREA)
    k1, k2 = _scaled_k(view, size), _scaled_k(other, size)
    relative = np.linalg.inv(other.pose) @ view.pose
    r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(
        k1, None, k2, None, size, relative[:3, :3], relative[:3, 3:4],
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=-1)
    axis = int(abs(p2[1, 3]) > abs(p2[0, 3]))
    flipped = p2[axis, 3] > 0

    def orient(a):
        a = a.T if axis else a
        return np.fliplr(a) if flipped else a

    def rectify(image, k, r, p):
        x, y = cv2.initUndistortRectifyMap(k, None, r, p, size, cv2.CV_32FC1)
        valid = (x >= 0) & (x < size[0]-1) & (y >= 0) & (y < size[1]-1)
        return orient(cv2.remap(image, x, y, cv2.INTER_LINEAR)), orient(valid)

    left, mask1 = rectify(gray, k1, r1, p1)
    right, mask2 = rectify(other_gray, k2, r2, p2)
    d = _disparity(left, right, mask1, mask2)
    if flipped:
        d = np.fliplr(d)
    if axis:
        d = d.T
    # For each original pixel, transform its ray [x,y,1] to the rectified
    # camera. Its new Z component is the ratio Z_rectified / Z_original.
    y, x = np.indices(gray.shape, dtype=np.float32)
    rays = np.stack(((x-k1[0, 2])/k1[0, 0], (y-k1[1, 2])/k1[1, 1], np.ones_like(x)), axis=-1)
    rect = rays @ r1.T
    rz = rect[:, :, 2]
    uv = rect[:, :, :2] / np.maximum(rz[:, :, None], 1e-8)
    uv = uv * [p1[0, 0], p1[1, 1]] + p1[:2, 2]
    disp = cv2.remap(d, uv.astype(np.float32), None, cv2.INTER_NEAREST)
    z = np.zeros_like(disp)
    np.divide(abs(p2[axis, 3]), disp * rz, out=z, where=(disp > 0) & (rz > 0))
    return np.where((z >= .2) & (z <= 12.), z, 0.)


def _fuse(estimates):
    """Use the largest group agreeing within 10%, preserving single observations."""
    values = np.sort(np.stack(estimates), axis=0)
    support = np.zeros(values.shape[1:], dtype=np.uint8)
    result = np.zeros_like(values[0])
    for start in range(len(values)):
        for end in range(start, len(values)):
            count = end - start + 1
            valid = (values[start] > 0) & (values[end] <= 1.1 * values[start]) & (count > support)
            mid = (start + end) // 2
            median = .5 * (values[mid] + values[(start + end + 1) // 2])
            result[valid] = median[valid]
            support[valid] = count
    result[(support < 2) & (np.count_nonzero(values, axis=0) >= 2)] = 0
    return result


def _external_maps(directory, views, *, require_source_stem=False):
    # Choose one naming convention for the sequence. After subsampling, a source
    # frame number can also be a different frame's sequential output number.
    paths = [directory / (v.frame.source_stem + ".png") for v in views]
    numbered = [directory / Path(v.frame.name).with_suffix(".png") for v in views]
    if len(set(paths)) != len(paths) or not all(p.is_file() for p in paths):
        if require_source_stem:
            raise ValueError(f"After uniform fallback or window fallback, external depth in {directory} must match every "
                             "registered source stem uniquely (<source_stem>.png). Sequential "
                             "frame_NNNN.png names are ambiguous.")
        if not all(p.is_file() for p in numbered):
            raise ValueError(f"Missing depth PNGs in {directory}. Match all registered source stems "
                             "or all extracted frame names.")
        paths = numbered
    elif require_source_stem and all(p.is_file() for p in numbered):
        if any(not source.samefile(frame) for source, frame in zip(paths, numbered)):
            raise ValueError(f"After uniform fallback or window fallback, external depth in {directory} is ambiguous: "
                             "source stems and sequential frame_NNNN.png names map to different files.")
    for path in paths:
        with path.open("rb") as file:
            if file.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Expected a PNG at {path}")
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 2 or image.dtype != np.uint16:
            raise ValueError(f"Expected a single-channel uint16 depth PNG at {path}")
        yield image


def _neighbor_samples(xyz, view, other, k, depth, min_z):
    relative = np.linalg.inv(other.pose) @ view.pose
    projected = xyz @ relative[:3, :3].T + relative[:3, 3]
    uvw = projected @ k.T
    uv = np.rint(uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-8))
    inside = (projected[:, 2] > min_z) & ((uv >= 0) & (uv < depth.shape[1::-1])).all(axis=1)
    u, v = uv[inside].astype(int).T
    return inside, projected[inside, 2], depth[v, u]


def _stereo_maps(views, visible_xyz, capture):
    grays = []
    neighbors = []
    for i, view in enumerate(views):
        gray = cv2.imread(str(capture / "images" / view.frame.name), cv2.IMREAD_GRAYSCALE)
        grays.append(cv2.resize(gray, _size(view.size, 480), interpolation=cv2.INTER_AREA))
        xyz = visible_xyz[i]
        neighbors.append(_neighbors(i, views, np.median(xyz[:, 2]) if len(xyz) else 0.))
    maps = []
    for i, view in enumerate(views):
        estimates = [_pair_depth(view, views[j], grays[i], grays[j]) for j in neighbors[i]]
        depth = _fuse(estimates) if estimates else np.zeros_like(grays[i], dtype=np.float32)
        median = cv2.medianBlur(depth, 5)
        valid = (depth > 0) & (abs(depth - median) <= .05 * depth)
        # Log-depth gives the bilateral filter a relative range tolerance.
        # Keep missing rays masked while smoothing subpixel disparity noise.
        log_depth = np.log(np.maximum(median, .001))
        smooth = cv2.bilateralFilter(log_depth, 11, .025, 4)
        maps.append(np.where(valid, np.exp(smooth), 0.))

    # Check the fused surface against independent depth maps from up to two
    # neighboring cameras to remove patches that survive a single pair test.
    intrinsics = [_scaled_k(v, d.shape[1::-1]) for v, d in zip(views, maps)]
    for i, (view, depth) in enumerate(zip(views, maps)):
        y, x = np.nonzero(depth)
        pixels = np.column_stack((x, y, np.ones_like(x)))
        xyz = (pixels @ np.linalg.inv(intrinsics[i]).T) * depth[y, x, None]
        support = np.zeros(len(x), dtype=int)
        for j in neighbors[i]:
            inside, z, measured = _neighbor_samples(xyz, view, views[j], intrinsics[j], maps[j], 0.)
            support[inside] += abs(measured - z) <= np.maximum(.01, .015*z)
        supported = support >= min(2, len(neighbors[i]))
        confirmed = np.zeros_like(depth)
        confirmed[y[supported], x[supported]] = depth[y[supported], x[supported]]
        yield np.rint(confirmed * 1000).clip(0, 65535).astype(np.uint16)


def _predict_mono_inv_depth(session, rgb):
    h, w = rgb.shape[:2]
    scale = 518 / max(h, w)
    nh, nw = (max(14, round(n * scale / 14) * 14) for n in (h, w))
    image = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    image -= np.float32([.485, .456, .406])
    image /= np.float32([.229, .224, .225])
    tensor = np.ascontiguousarray(image.transpose(2, 0, 1)[None])
    prediction = session.run(None, {session.get_inputs()[0].name: tensor})[0][0]
    return cv2.resize(prediction, (w, h), interpolation=cv2.INTER_LINEAR)


def align_mono_inv_depth(pred, sparse_uv, sparse_z, *, min_points=8):
    """Fit metric inverse Z to relative inverse depth at sparse image observations."""
    d, y = _inv_depth_samples(pred, sparse_uv, sparse_z)
    return _fit_inv_depth_samples(d, y, min_points=min_points)


def _inv_depth_samples(pred, sparse_uv, sparse_z):
    uv = np.rint(np.asarray(sparse_uv).reshape(-1, 2))
    sparse_z = np.asarray(sparse_z, dtype=float)
    valid = np.isfinite(sparse_z) & (sparse_z > .1) & ((uv >= 0) & (uv < pred.shape[::-1])).all(axis=1)
    u, v = uv[valid].astype(int).T
    d = pred[v, u].astype(np.float64)
    finite = np.isfinite(d)
    return d[finite], 1. / sparse_z[valid][finite]


def _fit_inv_depth_samples(d, y, *, min_points=8):
    """Robustly fit y = a*d + b to paired relative and metric inverse depths."""
    if len(d) < min_points or np.ptp(y) == 0:
        return None

    # A bounded Theil-Sen seed keeps high-leverage bad tracks out of the fit.
    sample = np.random.default_rng(0).choice(len(d), min(128, len(d)), replace=False)
    left, right = np.triu_indices(len(sample), 1)
    i, j = sample[left], sample[right]
    different = d[i] != d[j]
    i, j = i[different], j[different]
    if not len(i):
        return None
    a = np.median((y[i] - y[j]) / (d[i] - d[j]))
    b = np.median(y - a*d)
    design = np.column_stack((d, np.ones_like(d)))
    for _ in range(8):
        fitted = a*d + b
        # |1/fitted - 1/y| / (1/y) <= 25%, written without division.
        inliers = (fitted > 0) & (abs(y - fitted) <= .25 * fitted)
        if inliers.sum() < 8:
            return None
        residual = (y - fitted)[inliers]
        cutoff = max(1e-10, 1.345 * 1.4826 * np.median(abs(residual - np.median(residual))))
        weights = np.sqrt(np.minimum(1., cutoff / np.maximum(abs(residual), 1e-12)))
        (a, b), _, rank, _ = np.linalg.lstsq(design[inliers] * weights[:, None], y[inliers] * weights, rcond=None)
        if rank < 2 or a <= 0:
            return None
    fitted = a*d + b
    return a, b, float(np.mean((fitted > 0) & (abs(y - fitted) <= .25 * fitted)))


def _eval_tilted_inv_depth(pred, params):
    """Evaluate regularized 4-parameter tilted inverse-depth field a*pred + b + cx*xn + cy*yn."""
    a, b, cx, cy = params
    h, w = pred.shape[:2]
    inv_z = np.float32(a) * pred + np.float32(b)
    if abs(cx) > 1e-8 or abs(cy) > 1e-8:
        xn = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        yn = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        inv_z = inv_z + np.float32(cx) * xn + np.float32(cy) * yn
    return np.where((inv_z > 1 / 12.) & (inv_z < 1 / .2), 1. / np.maximum(inv_z, 1e-6), 0.).astype(np.float32)


def _fit_tilted_params(pred, uv, z_target, weights, init_ab, *, tilt_reg=0.35):
    """Fit regularized 4-param (a, b, cx, cy) inverse-depth calibration removing monocular plane tilt."""
    a0, b0 = init_ab
    h, w = pred.shape[:2]
    uv = np.rint(np.asarray(uv).reshape(-1, 2))
    z_target = np.asarray(z_target, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    valid = (
        np.isfinite(z_target) & (z_target > 0.15) & (z_target < 12.0)
        & ((uv >= 0) & (uv < np.array([w, h]))).all(axis=1)
    )
    if int(valid.sum()) < 20:
        return (float(a0), float(b0), 0.0, 0.0)
    u, v = uv[valid].astype(int).T
    d = pred[v, u].astype(np.float64)
    y = 1.0 / z_target[valid]
    wt = weights[valid]
    ok = np.isfinite(d) & np.isfinite(y) & (wt > 0)
    if int(ok.sum()) < 20:
        return (float(a0), float(b0), 0.0, 0.0)
    u, v, d, y, wt = u[ok], v[ok], d[ok], y[ok], wt[ok]
    xn = (2.0 * u / max(w - 1, 1)) - 1.0
    yn = (2.0 * v / max(h - 1, 1)) - 1.0
    # Filter gross outliers against initial (a0, b0) fit before tilted refinement.
    init_y = a0 * d + b0
    inl = (init_y > 0) & (np.abs(y - init_y) <= 0.25 * np.maximum(init_y, 1e-4))
    if int(inl.sum()) < 20:
        return (float(a0), float(b0), 0.0, 0.0)
    d, xn, yn, y, wt = d[inl], xn[inl], yn[inl], y[inl], wt[inl]
    # Solve weighted ridge regression: min sum w_i (a*d + b + cx*xn + cy*yn - y)^2 + reg*(cx^2 + cy^2)
    X = np.column_stack((d, np.ones_like(d), xn, yn))
    sw = np.sqrt(wt)
    Xw = X * sw[:, None]
    yw = y * sw
    reg = float(tilt_reg * np.sum(wt))
    ata = Xw.T @ Xw + np.diag([0.0, 0.0, reg, reg])
    atb = Xw.T @ yw
    try:
        sol = np.linalg.solve(ata, atb)
    except np.linalg.LinAlgError:
        return (float(a0), float(b0), 0.0, 0.0)
    a, b, cx, cy = [float(x) for x in sol]
    if not np.isfinite(sol).all() or a <= 0.2 * a0 or a >= 3.0 * a0:
        return (float(a0), float(b0), 0.0, 0.0)
    # Clamp tilt terms conservatively so depth cannot invert near borders.
    med_y = max(float(np.median(y)), 0.1)
    cx = float(np.clip(cx, -0.18 * med_y, 0.18 * med_y))
    cy = float(np.clip(cy, -0.18 * med_y, 0.18 * med_y))
    return (a, b, cx, cy)


def _consistent_mono_maps(views, maps):
    """Multi-view median depth refinement that suppresses monocular jitter without punching wall holes."""
    for i, (view, depth) in enumerate(zip(views, maps)):
        candidates = []
        for j, other in enumerate(views):
            if j == i:
                continue
            cosine = view.pose[:3, 2] @ other.pose[:3, 2]
            if cosine >= .5 and np.any(view.pose[:3, 3] != other.pose[:3, 3]):
                candidates.append((-cosine, j))
        neighbors = [j for _, j in sorted(candidates)[:4]]
        y, x = np.nonzero(depth)
        if not len(x) or not neighbors:
            yield np.rint(depth * 1000).clip(0, 65535).astype(np.uint16)
            continue
        pixels = np.column_stack((x, y, np.ones_like(x)))
        xyz = (pixels @ np.linalg.inv(view.k).T) * depth[y, x, None]
        z_self = depth[y, x].astype(np.float32)

        obs_count = np.zeros(len(x), dtype=np.int16)
        agree_count = np.zeros(len(x), dtype=np.int16)
        contradict_count = np.zeros(len(x), dtype=np.int16)
        # Accumulate agreeing neighbor depths (transformed back into view i's axial Z via scale ratio).
        samples = [z_self]
        for j in neighbors:
            inside, z_in_j, measured_j = _neighbor_samples(xyz, view, views[j], views[j].k, maps[j], .2)
            if not inside.any():
                continue
            has_m = measured_j > 0
            idx_in = np.flatnonzero(inside)[has_m]
            if not len(idx_in):
                continue
            z_j = z_in_j[has_m]
            m_j = measured_j[has_m]
            obs_count[idx_in] += 1
            diff = np.abs(m_j - z_j)
            ok = diff <= np.maximum(.12, .18 * z_j)
            bad = diff > np.maximum(.20, .28 * z_j)
            agree_count[idx_in[ok]] += 1
            contradict_count[idx_in[bad]] += 1
            # Map neighbor depth discrepancy gently into view i's depth for smoothing.
            est_i = np.full(len(x), np.nan, dtype=np.float32)
            est_i[idx_in[ok]] = (z_self[idx_in[ok]] * (m_j[ok] / np.maximum(z_j[ok], 1e-4))).astype(np.float32)
            samples.append(est_i)

        # Blend depth with agreeing neighbors via nanmedian to flatten frame-to-frame waviness.
        stacked = np.stack(samples, axis=0)
        with np.errstate(all="ignore"):
            refined = np.nanmedian(stacked, axis=0)
        refined = np.where(np.isfinite(refined) & (agree_count >= 1), refined, z_self)
        # Only discard true flying-edge/occlusion outliers contradicted by >= 2 independent neighbors
        # with zero agreeing support (never punch holes in walls/curtains from 1 drifted neighbor).
        discard = (agree_count == 0) & (contradict_count >= min(2, len(neighbors))) & (obs_count >= min(2, len(neighbors)))
        out = depth.copy()
        out[y, x] = np.where(discard, 0.0, refined)
        yield np.rint(out * 1000).clip(0, 65535).astype(np.uint16)


def _mono_maps(views, visible_xyz, capture, session, *,
               predict=_predict_mono_inv_depth, fit_tilted=_fit_tilted_params):
    raw_preds, fits, sparse_uvs, sparse_zs = [], [], [], []
    for view, xyz in zip(views, visible_xyz):
        bgr = cv2.imread(str(capture / "images" / view.frame.name))
        pred = predict(session, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        uv = (xyz @ view.k.T)[:, :2] / np.maximum(xyz[:, 2:3], 1e-6) if len(xyz) else np.empty((0, 2))
        z_s = xyz[:, 2] if len(xyz) else np.empty((0,))
        fit = align_mono_inv_depth(pred, uv, z_s, min_points=12)
        raw_preds.append(pred)
        fits.append(fit)
        sparse_uvs.append(uv)
        sparse_zs.append(z_s)
    if not raw_preds:
        return
    good = [fit[:2] for fit in fits if fit is not None]
    if good:
        fallback = np.median(good, axis=0)
    else:
        # Individually sparse views may still constrain a shared scale and offset.
        samples = [_inv_depth_samples(p, uv, z) for p, uv, z in zip(raw_preds, sparse_uvs, sparse_zs)]
        d, y = zip(*samples)
        pooled = _fit_inv_depth_samples(np.concatenate(d), np.concatenate(y), min_points=12)
        fallback = pooled[:2] if pooled is not None and pooled[0] > 0 else (0., 0.)
    params = []
    for pred, fit, uv, z_s in zip(raw_preds, fits, sparse_uvs, sparse_zs):
        ab = fallback if fit is None else fit[:2]
        if ab[0] <= 0:
            params.append((0.0, 0.0, 0.0, 0.0))
        else:
            params.append(fit_tilted(pred, uv, z_s, np.ones(len(z_s)), ab, tilt_reg=0.35))

    # 2 rounds of joint multi-view consistency refinement tying overlapping frames onto a shared 3D scene.
    maps = [_eval_tilted_inv_depth(p, prm) for p, prm in zip(raw_preds, params)]
    if fallback[0] > 0 and len(views) >= 3:
        neighbor_lists = []
        for i, v in enumerate(views):
            cands = []
            for j, o in enumerate(views):
                if j == i:
                    continue
                cos = float(v.pose[:3, 2] @ o.pose[:3, 2])
                if cos >= 0.55 and np.any(v.pose[:3, 3] != o.pose[:3, 3]):
                    cands.append((-cos, j))
            neighbor_lists.append([j for _, j in sorted(cands)[:4]])

        for _ in range(2):
            new_params = list(params)
            for i, (view, pred, uv_s, z_s) in enumerate(zip(views, raw_preds, sparse_uvs, sparse_zs)):
                ab0 = params[i][:2]
                if ab0[0] <= 0 or not neighbor_lists[i]:
                    continue
                h, w = pred.shape[:2]
                gy = np.linspace(int(h * 0.08), int(h * 0.92), 12, dtype=int)
                gx = np.linspace(int(w * 0.08), int(w * 0.92), 16, dtype=int)
                yy, xx = np.meshgrid(gy, gx, indexing="ij")
                g_u, g_v = xx.ravel(), yy.ravel()
                d_cur = maps[i][g_v, g_u]
                ok_g = d_cur > 0.25
                if not ok_g.any():
                    continue
                g_u, g_v, d_cur = g_u[ok_g], g_v[ok_g], d_cur[ok_g]
                pix = np.column_stack((g_u, g_v, np.ones_like(g_u)))
                xyz_g = (pix @ np.linalg.inv(view.k).T) * d_cur[:, None]
                extra_uv, extra_z, extra_w = [], [], []
                for j in neighbor_lists[i]:
                    inside, z_in_j, m_j = _neighbor_samples(xyz_g, view, views[j], views[j].k, maps[j], 0.25)
                    if not inside.any():
                        continue
                    ok_m = (m_j > 0.25) & (np.abs(m_j - z_in_j) <= np.maximum(0.15, 0.25 * z_in_j))
                    if not ok_m.any():
                        continue
                    idx_ok = np.flatnonzero(inside)[ok_m]
                    z_est_i = d_cur[idx_ok] * (m_j[ok_m] / np.maximum(z_in_j[ok_m], 1e-4))
                    extra_uv.append(np.column_stack((g_u[idx_ok], g_v[idx_ok])))
                    extra_z.append(z_est_i)
                    extra_w.append(np.full(len(idx_ok), 0.35, dtype=np.float64))
                if extra_uv:
                    all_uv = np.vstack([uv_s, *extra_uv]) if len(uv_s) else np.vstack(extra_uv)
                    all_z = np.concatenate([z_s, *extra_z]) if len(z_s) else np.concatenate(extra_z)
                    all_w = np.concatenate([np.full(len(z_s), 3.0), *extra_w]) if len(z_s) else np.concatenate(extra_w)
                    new_params[i] = fit_tilted(pred, all_uv, all_z, all_w, ab0, tilt_reg=0.40)
            params = new_params
            maps = [_eval_tilted_inv_depth(p, prm) for p, prm in zip(raw_preds, params)]
    yield from _consistent_mono_maps(views, maps)
