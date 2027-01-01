"""Select sharp frames and register calibrated views with COLMAP."""
from contextlib import contextmanager
from dataclasses import dataclass
from inspect import getattr_static
from itertools import islice
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import cv2
import numpy as np
import pycolmap
from scipy.spatial.transform import Rotation


@dataclass
class Keyframe:
    name: str
    source_stem: str
    timestamp: float
    size: tuple[int, int]
    source_key: str | None = None  # Original photo filename, including the extension.


@dataclass
class _VideoTiming:
    """Decoded length and time base shared across selections of one video."""
    decoded_count: int = 0
    fps: float | None = None

    def window_indices(self, max_frames):
        """Center a 3 Hz sample on the decoded clip, independent of bucket sharpness."""
        window_s = (max_frames - 1) / 3.0
        if self.decoded_count <= max_frames or self.decoded_count / self.fps <= window_s + 1e-6:
            return []
        last = self.decoded_count - 1
        span = min(last, max(max_frames - 1, round(window_s * self.fps)))
        start = (last - span) // 2
        return np.linspace(start, start + span, max_frames, dtype=int).tolist()


class _SfMRecoveryError(ValueError):
    """A different keyframe selection may yield a usable reconstruction."""


@dataclass
class CameraView:
    frame: Keyframe
    size: tuple[int, int]
    k: np.ndarray
    pose: np.ndarray
    observed: np.ndarray  # indices into the filtered sparse point array
    radial: tuple | None = None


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
        yield path, image


def _motion(previous, gray):
    """Median corner displacement on thumbnails, discounting noise and cuts."""
    corners = cv2.goodFeaturesToTrack(previous, 64, .01, 8)
    if corners is None:
        return 0.
    tracked, status, error = cv2.calcOpticalFlowPyrLK(previous, gray, corners, None,
                                                      winSize=(15, 15), maxLevel=2)
    valid = (status[:, 0] == 1) & (error[:, 0] < 25)
    if valid.sum() < 5:
        return 0.
    shift = np.linalg.norm((tracked - corners)[valid, 0], axis=1)
    return float(np.clip(np.median(shift) - .2, 0., 20.))


def _adaptive_indices(frames, max_frames):
    """Divide a blend of elapsed time and visual travel into ordered intervals."""
    motion, sharpness = [], []
    previous = None
    for _, image in frames:
        thumb = cv2.resize(image, (192, 144), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        sharpness.append(cv2.Laplacian(gray, cv2.CV_32F).var())
        if previous is not None:
            motion.append(_motion(previous, gray))
        previous = gray

    count = len(sharpness)
    if count <= max_frames:
        return list(range(count))
    # The time component still covers textureless views and long pauses.
    travel = np.cumsum([0., *motion])
    progress = np.linspace(0., 1., count)
    if travel[-1] > 0:
        progress = .4 * progress + .6 * travel / travel[-1]
    sharpness = np.asarray(sharpness)
    selected = []
    start = 0
    for i in range(max_frames):
        # Reserve at least one distinct source frame for every remaining interval.
        stop = int(np.searchsorted(progress, (i + 1) / max_frames, side="right"))
        stop = min(max(stop, start + 1), count - (max_frames - i - 1))
        quality = sharpness[start:stop]
        distance = np.abs(progress[start:stop] * max_frames - (i + .5))
        score = quality / max(1., quality.max()) - distance
        selected.append(start + int(score.argmax()))
        start = stop
    return selected


def _select(frames, count, fps, images, max_frames, max_edge, *, indices=None):
    selected = []
    current_bucket = -1

    def save_best(candidate):
        _, index, photo, image = candidate
        size = _size(image.shape[1::-1], max_edge)
        if size != image.shape[1::-1]:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        name = f"frame_{len(selected):04d}.jpg"
        _save(images / name, image)
        stem = photo.stem if photo is not None else f"frame_{index:04d}"
        selected.append(Keyframe(name, stem, index / fps, size, photo.name if photo is not None else None))

    best = None
    decoded = 0
    for i, (photo, image) in enumerate(frames):
        decoded = i + 1
        if indices is not None:
            if i in indices:
                save_best((0., i, photo, image))
            continue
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
            best = sharpness, i, photo, image
    if best is not None:
        save_best(best)
    return selected, decoded


def _video_fps(video):
    fps = video.get(cv2.CAP_PROP_FPS)
    return fps if fps is not None and np.isfinite(fps) and 1e-3 <= fps <= 1e4 else 30.


def _select_video(path, images, max_frames, max_edge, adaptive, timing, choose_indices=_adaptive_indices):
    indices = None
    with _video(path) as video:
        count = timing.decoded_count or video.get(cv2.CAP_PROP_FRAME_COUNT)
        if timing.fps is None:
            timing.fps = _video_fps(video)
        fps = timing.fps
        if adaptive:
            # Scan actual decoded frames, then replay sequentially without seeking.
            indices = set(choose_indices(_video_frames(video), max_frames))
        elif np.isfinite(count) and count >= 1:
            frames, decoded = _select(_video_frames(video), int(count), fps, images, max_frames, max_edge)
            if decoded == int(count):
                timing.decoded_count = decoded
                return frames
            count = decoded
        else:
            count = 0
            while video.grab():
                count += 1
    # A container can omit the frame count or estimate it from its bitrate.
    # Once the actual length is known, re-open to get the correct time buckets.
    with _video(path) as video:
        frames, timing.decoded_count = _select(_video_frames(video), count, fps, images,
                                              max_frames, max_edge, indices=indices)
        if adaptive and len(frames) != len(indices):
            raise ValueError(f"Could not re-read all selected frames from {path}")
    return frames


def _overlap_window(path, images, indices, fps, max_edge):
    """Replay from zero to preserve exact source stems even on variable-rate video."""
    stop = indices[-1] + 1
    with _video(path) as video:
        images.mkdir(parents=True)
        selected, _ = _select(islice(_video_frames(video), stop), stop, fps, images,
                              len(indices), max_edge, indices=set(indices))
        if len(selected) != len(indices):
            raise ValueError(f"Could not re-read all selected frames from {path}")
        return selected


def extract_keyframes(input_path, images, max_frames=48, max_edge=960, *, adaptive=False, _timing=None,
                      choose_indices=_adaptive_indices):
    """Keep sharp frames in uniform time buckets or opt into motion-aware spacing."""
    path, images = Path(input_path), Path(images)
    if max_frames < 5 or max_edge < 1:
        raise ValueError("max_frames must be at least 5 and max_edge must be positive")
    images.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in
                       {".jpg", ".jpeg", ".png"})
        indices = None
        if adaptive and len(paths) > max_frames:
            indices = set(choose_indices(_photos(paths), max_frames))
        frames, _ = _select(_photos(paths), len(paths), 30., images, max_frames, max_edge,
                            indices=indices)
    elif path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".m4v"}:
        frames = _select_video(path, images, max_frames, max_edge, adaptive, _timing or _VideoTiming(),
                               choose_indices)
    else:
        raise ValueError(f"Expected a video file or photo directory, got {path}")
    if len(frames) < 5:
        raise ValueError(f"At least 5 frames are required, extracted {len(frames)}")
    return frames


def _map_model(frames, images, work, matcher, camera_model, colmap):
    """Fit one lens model using its own database and the shared input images."""
    db, models = work / "database.db", work / "models"
    models.mkdir(parents=True)
    shared = len({f.size for f in frames}) == 1
    mode = colmap.CameraMode.SINGLE if shared else colmap.CameraMode.PER_IMAGE
    reader = colmap.ImageReaderOptions(camera_model=camera_model)
    extract_opts = colmap.FeatureExtractionOptions(num_threads=4)
    extract_opts.sift.peak_threshold = 0.004
    extract_opts.sift.domain_size_pooling = True
    colmap.extract_features(db, images, image_names=[f.name for f in frames],
                              camera_mode=mode, reader_options=reader, device=colmap.Device.cpu,
                              extraction_options=extract_opts)
    verification = colmap.TwoViewGeometryOptions()
    verification.ransac.random_seed = 0
    options = dict(device=colmap.Device.cpu, verification_options=verification,
                   matching_options=colmap.FeatureMatchingOptions(num_threads=4))
    if matcher == "exhaustive" or len(frames) <= 30:
        colmap.match_exhaustive(db, **options)
    else:
        pairs = colmap.SequentialPairingOptions(overlap=20, quadratic_overlap=True)
        colmap.match_sequential(db, pairing_options=pairs, **options)
    mapping = colmap.IncrementalPipelineOptions(min_model_size=5, random_seed=0, num_threads=1)
    reconstructions = colmap.incremental_mapping(db, images, models, options=mapping)
    largest = max(reconstructions, key=lambda i: reconstructions[i].num_reg_images(), default=None)
    if largest is None:
        return None, None
    return reconstructions[largest], models / str(largest)


def _mean_error(recon):
    if recon is None:
        return math.inf
    errors = np.fromiter((p.error for p in recon.points3D.values()), dtype=float)
    valid = errors[np.isfinite(errors) & (errors >= 0.)]
    return float(valid.mean()) if len(valid) else math.inf


def _extract_usable(frames, recon_dir, recon, images, undistorted_dir, colmap):
    """Undistort one reconstruction and validate its views and sparse tracks."""
    registered = recon.num_reg_images() if recon is not None else 0
    if registered < 5:
        raise _SfMRecoveryError(f"SfM registered {registered}/{len(frames)} frames; at least 5 "
                                "overlapping views with texture and camera translation are required")
    undistorted_dir.mkdir()
    colmap.undistort_images(undistorted_dir, recon_dir, images, num_threads=4)
    model = colmap.Reconstruction(undistorted_dir / "sparse")
    points, indices = [], {}
    for pid, point in model.points3D.items():
        if 0. <= point.error <= 4. and point.track.length() >= 2 and np.isfinite(point.xyz).all():
            indices[pid] = len(points)
            points.append(point.xyz)
    points = np.asarray(points).reshape(-1, 3)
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
        if not (np.isfinite(pose).all() and np.isfinite(k).all() and k[0, 0] > 0 and k[1, 1] > 0):
            continue
        observed = np.array([indices[p.point3D_id] for p in image.get_observation_points2D()
                             if p.point3D_id in indices], dtype=int)
        if not np.any((points[observed] - pose[:3, 3]) @ pose[:3, 2] > 0):
            continue
        original = recon.find_image_with_name(frame.name).camera
        views.append(CameraView(frame, (camera.width, camera.height), k, pose, observed,
                                tuple(original.params)))
    if not len(points) or len(views) < 5:
        raise _SfMRecoveryError(f"Invalid SfM reconstruction: {len(views)} usable views; expected "
                                "at least 5 with finite poses, valid intrinsics and positive-depth tracks")
    centers = np.array([v.pose[:3, 3] for v in views])
    max_spread = float(np.linalg.norm(centers - centers.mean(axis=0), axis=1).max())
    if max_spread <= 1e-6:
        raise _SfMRecoveryError("Invalid SfM reconstruction: insufficient camera translation")
    return views, points


def _choose_model(frames, images, sfm, matcher, colmap, staging):
    """Compare usable views only after validating each lens in isolation."""
    radial_dir, opencv_dir = staging / "radial", staging / "opencv"
    recon, path = _map_model(frames, images, sfm, matcher, "SIMPLE_RADIAL", colmap)
    # Require an explicit model ID, including for backends with dynamic attributes.
    model_ids = getattr(colmap, "CameraModelId", None)
    can_retry = len(frames) > 0 and getattr_static(model_ids, "OPENCV", None) is not None
    try:
        primary = _extract_usable(frames, path, recon, images, radial_dir, colmap)
    except _SfMRecoveryError as exc:
        if not can_retry:
            raise
        primary, primary_error = None, exc
    else:
        if not can_retry:
            return radial_dir, primary
        reg_ratio = recon.num_reg_images() / len(frames)
        mean_err = _mean_error(recon)
        max_k1 = max((abs(c.params[3]) for c in recon.cameras.values() if len(c.params) >= 4), default=0.)
        if not (reg_ratio < .85 or mean_err > 1.2 or max_k1 > .18):
            return radial_dir, primary

    try:
        other, path = _map_model(frames, images, sfm / "opencv", matcher, "OPENCV", colmap)
        candidate = _extract_usable(frames, path, other, images, opencv_dir, colmap)
    except (RuntimeError, ValueError, OSError) as exc:
        if primary is None:
            raise primary_error from exc
        if not isinstance(exc, _SfMRecoveryError):
            warnings.warn(f"OPENCV calibration failed, retaining SIMPLE_RADIAL: {exc}", RuntimeWarning)
        return radial_dir, primary

    if primary is None or len(candidate[0]) > len(primary[0]):
        return opencv_dir, candidate
    if len(candidate[0]) == len(primary[0]) and _mean_error(other) <= .90 * mean_err:
        return opencv_dir, candidate
    return radial_dir, primary


def run_sfm(frames, sfm, matcher, *, colmap=pycolmap):
    """Publish the selected undistorted images alongside their validated tracks."""
    if matcher not in {"auto", "sequential", "exhaustive"}:
        raise ValueError(f"Unknown feature matcher: {matcher}")
    sfm.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=sfm) as staging:
        selected, result = _choose_model(frames, sfm / "input", sfm, matcher, colmap, Path(staging))
        selected.rename(sfm / "undistorted")
        return result


def align_and_scale_poses(views, points, scale_meters=None, scene_height_m=2.6):
    """Level the shared world and apply the same similarity to centers and tracks."""
    up = -np.mean([v.pose[:3, 1] for v in views], axis=0)
    if np.linalg.norm(up) < 1e-8:
        raise ValueError("Cannot infer vertical from opposing camera up directions")
    level = Rotation.align_vectors([[0., 0., 1.]], [up / np.linalg.norm(up)])[0].as_matrix()
    points = points @ level.T
    scale, mode = 1., "unscaled"
    if scale_meters is not None:
        scale, mode = scale_meters, "explicit"
    elif scene_height_m is not None and len(points):
        low, high = np.percentile(points[:, 2], [2, 98])
        if high - low > 1e-6:
            scale, mode = scene_height_m / (high - low), "scene_height"
    for view in views:
        view.pose[:3] = level @ view.pose[:3]
        view.pose[:3, 3] *= scale
    return points * scale, float(scale), mode


def _detail_image(image, view):
    """Undo the registered SIMPLE_RADIAL or OPENCV lens in the original pixel grid."""
    if len(view.radial) == 4:
        fx, cx, cy, k1 = view.radial
        fy = fx
        dist = np.array([k1, 0., 0., 0.])
    else:
        fx, fy, cx, cy, k1, k2, p1, p2 = view.radial
        dist = np.array([k1, k2, p1, p2])
    sx, sy = np.array(image.shape[1::-1]) / view.frame.size
    source_k = np.array([[fx*sx, 0, cx*sx-.5], [0, fy*sy, cy*sy-.5], [0, 0, 1.]])
    size = tuple(round(a*b) for a,b in zip(view.size, (sx,sy)))
    target_k = view.k.copy()
    target_k[:2,2] += .5
    target_k[:2] *= (np.array(size)/view.size)[:,None]
    target_k[:2,2] -= .5
    grid = cv2.initUndistortRectifyMap(source_k, dist, None, target_k, size, cv2.CV_32FC1)
    return cv2.remap(image, *grid, cv2.INTER_LINEAR)


def _write_details(source, dest, views):
    dest.mkdir()
    wanted = {v.frame.source_key or v.frame.source_stem: v for v in views}
    if len(wanted) != len(views):
        raise ValueError("Detail frames require unique source names")
    def emit(name, image):
        if name in wanted:
            view = wanted.pop(name)
            _save(dest / view.frame.name, _detail_image(image, view))
    if source.is_dir():
        for path, image in _photos(sorted(p for p in source.iterdir() if p.name in wanted)):
            emit(path.name, image)
    else:
        with _video(source) as video:
            for i, (_, image) in enumerate(_video_frames(video)):
                emit(f"frame_{i:04d}", image)
                if not wanted:
                    break
    if wanted:
        raise ValueError("Could not retrieve all original detail frames")
