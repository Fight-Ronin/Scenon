"""Recover a Z-up, pinhole RGB-D capture from overlapping phone images on CPU."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import ssl
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


MONO_MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
MONO_MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
MONO_MODEL_CACHE = Path.home() / ".cache/playlatch/depth_anything_v2_vits.onnx"
MONO_MODEL_BASE_CACHE = Path.home() / ".cache/playlatch/depth_anything_v2_vitb.onnx"


@dataclass
class Keyframe:
    name: str
    source_stem: str
    timestamp: float
    size: tuple[int, int]


@dataclass
class CameraView:
    frame: Keyframe
    size: tuple[int, int]
    k: np.ndarray
    pose: np.ndarray
    observed: np.ndarray  # indices into the filtered sparse point array


def _size(size, max_edge):
    ratio = min(1., max_edge / max(size))
    return tuple(max(1, round(n * ratio)) for n in size)


def _save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not write {path}")


@contextmanager
def _video(path):
    video = cv2.VideoCapture(str(path))
    try:
        if not video.isOpened():
            raise ValueError(f"Could not open video {path}")
        yield video
    finally:
        video.release()


def _video_frames(video):
    while True:
        ok, image = video.read()
        if not ok:
            return
        yield None, image


def _photos(paths):
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read photo {path}")
        yield path.stem, image


def _select(frames, count, fps, images, max_frames, max_edge):
    selected = []
    current_bucket = -1

    def save_best(candidate):
        _, index, stem, image = candidate
        size = _size(image.shape[1::-1], max_edge)
        if size != image.shape[1::-1]:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        name = f"frame_{len(selected):04d}.jpg"
        _save(images / name, image)
        selected.append(Keyframe(name, stem or f"frame_{index:04d}", index / fps, size))

    best = None
    decoded = 0
    for i, (stem, image) in enumerate(frames):
        decoded = i + 1
        bucket = min(max_frames - 1, i * min(count, max_frames) // max(1, count))
        if bucket != current_bucket:
            if best is not None:
                save_best(best)
            best = None
            current_bucket = bucket
        sharpness = 0.
        if count > max_frames:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        if best is None or sharpness > best[0]:
            best = sharpness, i, stem, image
    if best is not None:
        save_best(best)
    return selected, decoded


def _select_video(path, images, max_frames, max_edge):
    with _video(path) as video:
        count = video.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = video.get(cv2.CAP_PROP_FPS)
        fps = fps if np.isfinite(fps) and fps > 0 else 30.
        if np.isfinite(count) and count >= 1:
            frames, decoded = _select(_video_frames(video), int(count), fps, images, max_frames, max_edge)
            if decoded == int(count):
                return frames
        else:
            decoded = 0
            while video.grab():
                decoded += 1
    # A container can omit the frame count or estimate it from its bitrate.
    # Once the actual length is known, re-open to get the correct time buckets.
    with _video(path) as video:
        frames, _ = _select(_video_frames(video), decoded, fps, images, max_frames, max_edge)
    return frames


def extract_keyframes(input_path, images, max_frames=48, max_edge=960):
    """Keep the sharpest frame per uniform bucket, with ties in input order."""
    path, images = Path(input_path), Path(images)
    if max_frames < 5 or max_edge < 1:
        raise ValueError("max_frames must be at least 5 and max_edge must be positive")
    images.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in
                       {".jpg", ".jpeg", ".png"})
        frames, _ = _select(_photos(paths), len(paths), 30., images, max_frames, max_edge)
    elif path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}:
        frames = _select_video(path, images, max_frames, max_edge)
    else:
        raise ValueError(f"Expected a video file or photo directory, got {path}")
    if len(frames) < 5:
        raise ValueError(f"At least 5 frames are required, extracted {len(frames)}")
    return frames


def run_sfm(frames, sfm, matcher):
    """Return the largest undistorted model and its sparse observation tracks."""
    if matcher not in {"auto", "sequential", "exhaustive"}:
        raise ValueError(f"Unknown feature matcher: {matcher}")
    images, db, models = sfm / "input", sfm / "database.db", sfm / "models"
    models.mkdir()
    shared = len({f.size for f in frames}) == 1
    mode = pycolmap.CameraMode.SINGLE if shared else pycolmap.CameraMode.PER_IMAGE
    reader = pycolmap.ImageReaderOptions(camera_model="SIMPLE_RADIAL")
    extract_opts = pycolmap.FeatureExtractionOptions(num_threads=4)
    extract_opts.sift.peak_threshold = 0.004
    extract_opts.sift.domain_size_pooling = True
    pycolmap.extract_features(db, images, image_names=[f.name for f in frames],
                              camera_mode=mode, reader_options=reader, device=pycolmap.Device.cpu,
                              extraction_options=extract_opts)
    verification = pycolmap.TwoViewGeometryOptions()
    verification.ransac.random_seed = 0
    options = dict(device=pycolmap.Device.cpu, verification_options=verification,
                   matching_options=pycolmap.FeatureMatchingOptions(num_threads=4))
    if matcher == "exhaustive" or len(frames) <= 30:
        pycolmap.match_exhaustive(db, **options)
    else:
        pairs = pycolmap.SequentialPairingOptions(overlap=20, quadratic_overlap=True)
        pycolmap.match_sequential(db, pairing_options=pairs, **options)
    mapping = pycolmap.IncrementalPipelineOptions(min_model_size=5, random_seed=0, num_threads=1)
    reconstructions = pycolmap.incremental_mapping(db, images, models, options=mapping)
    largest = max(reconstructions, key=lambda i: reconstructions[i].num_reg_images(), default=None)
    registered = reconstructions[largest].num_reg_images() if largest is not None else 0
    if registered < 5:
        raise ValueError(f"SfM registered {registered}/{len(frames)} frames; at least 5 overlapping "
                         "views with texture and camera translation are required")
    undistorted = sfm / "undistorted"
    pycolmap.undistort_images(undistorted, models / str(largest), images, num_threads=4)
    model = pycolmap.Reconstruction(undistorted / "sparse")
    points, indices = [], {}
    for pid, point in model.points3D.items():
        if point.error <= 4. and np.isfinite(point.xyz).all():
            indices[pid] = len(points)
            points.append(point.xyz)
    views = []
    for frame in frames:
        image = model.find_image_with_name(frame.name)
        if image is None or not image.has_pose:
            continue
        camera = image.camera
        k = camera.calibration_matrix()
        # COLMAP locates the first pixel center at (0.5, 0.5), OpenCV at (0, 0).
        k[:2, 2] -= .5
        pose = np.eye(4)
        pose[:3] = image.cam_from_world().inverse().matrix()
        observed = [indices[p.point3D_id] for p in image.get_observation_points2D()
                    if p.point3D_id in indices]
        views.append(CameraView(frame, (camera.width, camera.height), k, pose, np.array(observed, int)))
    return views, np.asarray(points).reshape(-1, 3)


def align_and_scale_poses(views, points, scale_meters=None, room_height_m=2.6):
    """Level the shared world and apply the same similarity to centers and tracks."""
    up = -np.mean([v.pose[:3, 1] for v in views], axis=0)
    if np.linalg.norm(up) < 1e-8:
        raise ValueError("Cannot infer vertical from opposing camera up directions")
    level = Rotation.align_vectors([[0., 0., 1.]], [up / np.linalg.norm(up)])[0].as_matrix()
    points = points @ level.T
    scale, mode = 1., "unscaled"
    if scale_meters is not None:
        scale, mode = scale_meters, "explicit"
    elif room_height_m is not None and len(points):
        low, high = np.percentile(points[:, 2], [2, 98])
        if high - low > 1e-6:
            scale, mode = room_height_m / (high - low), "room_height"
    for view in views:
        view.pose[:3] = level @ view.pose[:3]
        view.pose[:3, 3] *= scale
    return points * scale, float(scale), mode


def level_poses_from_depth(views, capture, *, max_views=20, max_tilt_deg=30.0, points=None):
    """Refine world vertical (+Z) using dense depth surface normals (floor/ceiling/tables).

    Camera-up averaging alone retains the photographer's average downward pitch on handheld
    walkthroughs. Dense depth maps cover untextured floors and ceilings that lack SIFT tracks,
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


def _external_maps(directory, views):
    # Choose one naming convention for the sequence. After subsampling, a source
    # frame number can also be a different frame's sequential output number.
    paths = [directory / (v.frame.source_stem + ".png") for v in views]
    if len(set(paths)) != len(paths) or not all(p.is_file() for p in paths):
        numbered = [directory / Path(v.frame.name).with_suffix(".png") for v in views]
        if not all(p.is_file() for p in numbered):
            raise ValueError(f"Missing depth PNGs in {directory}. Match all registered source stems "
                             "or all extracted frame names.")
        paths = numbered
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


def _download_mono_model():
    cache = MONO_MODEL_CACHE
    cache.parent.mkdir(parents=True, exist_ok=True)
    cafile = "/etc/ssl/cert.pem" if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file() else None
    context = ssl.create_default_context(cafile=cafile)
    with TemporaryDirectory(dir=cache.parent) as tmp:
        path = Path(tmp) / "model.onnx"
        with urlopen(MONO_MODEL_URL, context=context, timeout=60) as response, path.open("wb") as output:
            shutil.copyfileobj(response, output)
        with path.open("rb") as model:
            if hashlib.file_digest(model, "sha256").hexdigest() != MONO_MODEL_SHA256:
                raise ValueError("Depth Anything V2 download failed SHA-256 verification")
        path.replace(cache)


def _mono_session(mono_model, required):
    if mono_model is not None:
        model_path = Path(mono_model).expanduser()
    else:
        base_candidate = MONO_MODEL_CACHE.with_name("depth_anything_v2_vitb.onnx")
        model_path = base_candidate if base_candidate.is_file() else MONO_MODEL_CACHE
    cached = model_path.is_file()
    if not required and not cached:
        return None
    try:
        import onnxruntime as ort
    except ImportError as exc:
        if required:
            raise RuntimeError("mono-sfm requires onnxruntime: pip install onnxruntime") from exc
        return None
    if not cached:
        if mono_model is not None:
            raise FileNotFoundError(f"Monocular depth model does not exist: {model_path}")
        _download_mono_model()
    return ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])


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
    uv = np.rint(np.asarray(sparse_uv).reshape(-1, 2))
    sparse_z = np.asarray(sparse_z, dtype=float)
    valid = np.isfinite(sparse_z) & (sparse_z > .1) & ((uv >= 0) & (uv < pred.shape[::-1])).all(axis=1)
    u, v = uv[valid].astype(int).T
    d = pred[v, u].astype(np.float64)
    finite = np.isfinite(d)
    d, y = d[finite], 1. / sparse_z[valid][finite]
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
        agree_masks = [np.ones(len(x), dtype=bool)]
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
            am = np.zeros(len(x), dtype=bool)
            am[idx_in[ok]] = True
            agree_masks.append(am)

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


def _mono_maps(views, visible_xyz, capture, session):
    raw_preds, fits, sparse_uvs, sparse_zs = [], [], [], []
    for view, xyz in zip(views, visible_xyz):
        bgr = cv2.imread(str(capture / "images" / view.frame.name))
        pred = _predict_mono_inv_depth(session, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        uv = (xyz @ view.k.T)[:, :2] / np.maximum(xyz[:, 2:3], 1e-6) if len(xyz) else np.empty((0, 2))
        z_s = xyz[:, 2] if len(xyz) else np.empty((0,))
        fit = align_mono_inv_depth(pred, uv, z_s, min_points=12)
        raw_preds.append(pred)
        fits.append(fit)
        sparse_uvs.append(uv)
        sparse_zs.append(z_s)
    good = [fit[:2] for fit in fits if fit is not None]
    # No successful fit means there is no evidence of metric depth in this capture.
    fallback = np.median(good, axis=0) if good else (0., 0.)
    params = []
    for pred, fit, uv, z_s in zip(raw_preds, fits, sparse_uvs, sparse_zs):
        ab = fallback if fit is None else fit[:2]
        if ab[0] <= 0:
            params.append((0.0, 0.0, 0.0, 0.0))
        else:
            params.append(_fit_tilted_params(pred, uv, z_s, np.ones(len(z_s)), ab, tilt_reg=0.35))

    # 2 rounds of joint multi-view consistency refinement tying overlapping frames onto one flat 3D room.
    maps = [_eval_tilted_inv_depth(p, prm) for p, prm in zip(raw_preds, params)]
    if good and len(views) >= 3:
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
                    new_params[i] = _fit_tilted_params(pred, all_uv, all_z, all_w, ab0, tilt_reg=0.40)
            params = new_params
            maps = [_eval_tilted_inv_depth(p, prm) for p, prm in zip(raw_preds, params)]
    yield from _consistent_mono_maps(views, maps)


def estimate_depth_maps(views, points, capture, depth_dir=None, depth_backend="auto", mono_model=None):
    """Write depth in millimetres and assess coverage and agreement on SfM tracks."""
    (capture / "depth").mkdir()
    visible_xyz = []
    for view in views:
        xyz = (points[view.observed] - view.pose[:3, 3]) @ view.pose[:3, :3]
        visible_xyz.append(xyz[xyz[:, 2] > 0])
    if depth_dir is not None:
        backend = "external"
        maps = _external_maps(Path(depth_dir), views)
    else:
        if depth_backend not in {"auto", "mono-sfm", "stereo"}:
            raise ValueError(f"Unknown depth backend: {depth_backend}")
        session = None if depth_backend == "stereo" else _mono_session(mono_model, required=depth_backend == "mono-sfm")
        if session is None:
            backend = "stereo"
            maps = _stereo_maps(views, visible_xyz, capture)
        else:
            backend = "mono-sfm"
            maps = _mono_maps(views, visible_xyz, capture, session)
    coverage, errors = [], []
    for view, xyz, mm in zip(views, visible_xyz, maps, strict=True):
        if mm.shape[1::-1] != view.size:
            mm = cv2.resize(mm, view.size, interpolation=cv2.INTER_NEAREST_EXACT)
        _save(capture / "depth" / Path(view.frame.name).with_suffix(".png"), mm)
        coverage.append(np.count_nonzero(mm) / mm.size)
        uv = np.rint((xyz @ view.k.T)[:, :2] / xyz[:, 2:3]).astype(int)
        inside = ((uv >= 0) & (uv < view.size)).all(axis=1)
        x, y = uv[inside].T
        dense = mm[y, x] * .001
        errors.extend(np.abs(dense - xyz[inside, 2])[dense > 0])
    return dict(depth_backend=backend, depth_frames=len(views), median_depth_coverage=float(np.median(coverage)),
                sparse_dense_samples=len(errors),
                sparse_dense_median_error_m=float(np.median(errors)) if errors else None)


def ingest_video(input_path, output_dir, *, max_frames=48, max_edge=960, matcher="sequential",
                 scale_meters=None, room_height_m=2.6, depth_dir=None, keep_sfm=False,
                 depth_backend="auto", mono_model=None, level_from_depth=False):
    """Publish a complete capture into a new or empty directory."""
    started = perf_counter()
    for name, value in (("scale_meters", scale_meters), ("room_height_m", room_height_m)):
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use a new or empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".playlatch-", dir=output.parent) as temp:
        root = Path(temp)
        sfm, capture = root / "sfm", root / "capture"
        capture.mkdir()
        frames = extract_keyframes(input_path, sfm / "input", max_frames, max_edge)
        views, points = run_sfm(frames, sfm, matcher)
        points, scale, mode = align_and_scale_poses(views, points, scale_meters, room_height_m)
        images = sfm / "undistorted" / "images"
        if keep_sfm:
            shutil.copytree(images, capture / "images")
            sfm.rename(capture / "sfm")
        else:
            images.rename(capture / "images")
        metrics = estimate_depth_maps(views, points, capture, depth_dir, depth_backend, mono_model)
        if level_from_depth:
            tilt_deg = level_poses_from_depth(views, capture, points=points)
            metrics["level_tilt_deg"] = round(float(tilt_deg), 3)
            # Re-normalize room_height scale along the newly leveled gravity +Z axis so downward
            # handheld camera pitch does not inflate vertical span and shrink metric scale.
            if tilt_deg >= 0.2 and mode == "room_height" and room_height_m is not None and len(points):
                low, high = np.percentile(points[:, 2], [2, 98])
                if high - low > 1e-6:
                    corr = float(room_height_m / (high - low))
                    if abs(corr - 1.0) > 1e-3:
                        for v in views:
                            v.pose[:3, 3] *= corr
                        points *= corr
                        scale *= corr
                        for dpath in (capture / "depth").glob("*.png"):
                            mm = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED)
                            if mm is not None and mm.ndim == 2:
                                scaled_mm = np.rint(mm.astype(np.float64) * corr).clip(0, 65535).astype(np.uint16)
                                cv2.imwrite(str(dpath), scaled_mm)
                        if metrics.get("sparse_dense_median_error_m") is not None:
                            metrics["sparse_dense_median_error_m"] = float(metrics["sparse_dense_median_error_m"]) * corr
        records = [dict(file_path=f"images/{v.frame.name}",
                        depth_file_path=f"depth/{Path(v.frame.name).stem}.png",
                        timestamp=v.frame.timestamp, fl_x=v.k[0, 0], fl_y=v.k[1, 1],
                        cx=v.k[0, 2], cy=v.k[1, 2], w=v.size[0], h=v.size[1],
                        transform_matrix=v.pose.tolist()) for v in views]
        metadata = dict(coordinate_convention="opencv", depth_scale=.001, frames=records)
        (capture / "transforms.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        capture.rename(output)
    return dict(frames_extracted=len(frames), frames_registered=len(views), **metrics,
                scale_applied=scale, scale_mode=mode, output_dir=str(output), elapsed_s=perf_counter()-started)
