"""Recover a Z-up, pinhole RGB-D capture from overlapping video frames or photos on CPU."""
from functools import partial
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

from . import depth
from .depth import (
    _consistent_mono_maps, _disparity, _eval_tilted_inv_depth, _external_maps,
    _fit_inv_depth_samples, _fit_tilted_params, _fuse, _inv_depth_samples,
    _neighbor_samples, _neighbors, _pair_depth, _predict_mono_inv_depth, _scaled_k,
    _stereo_maps, align_mono_inv_depth, estimate_dense_scene_height, level_poses_from_depth,
)
from .sfm import (
    CameraView, Keyframe, _SfMRecoveryError, _VideoTiming, _adaptive_indices,
    _detail_image, _motion, _overlap_window, _photos, _save, _select, _select_video as _sample_video,
    _size, _video, _video_fps, _video_frames, _write_details, align_and_scale_poses,
    extract_keyframes as _extract, run_sfm as _register,
)

MONO_MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
MONO_MODEL_SHA256 = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c"
MONO_MODEL_CACHE = Path.home() / ".cache/scenon/depth_anything_v2_vits.onnx"
MONO_MODEL_BASE_NAME = "depth_anything_v2_vitb.onnx"


# Resolve replaceable backends and sampling policies at call time for existing callers.
def _select_video(path, images, max_frames, max_edge, adaptive, timing):
    return _sample_video(path, images, max_frames, max_edge, adaptive, timing, _adaptive_indices)


def extract_keyframes(input_path, images, max_frames=48, max_edge=960, *, adaptive=False, _timing=None):
    """Keep sharp frames in uniform time buckets or opt into motion-aware spacing."""
    return _extract(input_path, images, max_frames, max_edge, adaptive=adaptive,
                    _timing=_timing, choose_indices=_adaptive_indices)


def run_sfm(frames, sfm, matcher):
    """Return the largest undistorted model and its sparse observation tracks."""
    return _register(frames, sfm, matcher, colmap=pycolmap)


def _mono_maps(views, visible_xyz, capture, session):
    yield from depth._mono_maps(views, visible_xyz, capture, session,
                                predict=_predict_mono_inv_depth, fit_tilted=_fit_tilted_params)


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
        base_candidate = MONO_MODEL_CACHE.with_name(MONO_MODEL_BASE_NAME)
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


def estimate_depth_maps(views, points, capture, depth_dir=None, depth_backend="auto", mono_model=None,
                        *, require_source_stem=False):
    """Write depth in millimetres and assess coverage and agreement on SfM tracks."""
    (capture / "depth").mkdir()
    visible_xyz = []
    for view in views:
        xyz = (points[view.observed] - view.pose[:3, 3]) @ view.pose[:3, :3]
        visible_xyz.append(xyz[xyz[:, 2] > 0])
    if depth_dir is not None:
        backend = "external"
        maps = _external_maps(Path(depth_dir), views, require_source_stem=require_source_stem)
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


def _keyframe_selections(input_path, root, max_frames, max_edge, adaptive):
    """Label each attempt before extraction, sharing only the video timing."""
    timing = _VideoTiming()
    extract = partial(extract_keyframes, input_path, max_frames=max_frames, max_edge=max_edge,
                      _timing=timing)
    sfm = root / "sfm"
    yield sfm, "adaptive" if adaptive else "uniform", partial(extract, sfm / "input", adaptive=adaptive)
    if adaptive:
        sfm = root / "sfm_uniform"
        yield sfm, "uniform_fallback", partial(extract, sfm / "input", adaptive=False)

    def extract_window():
        indices = timing.window_indices(max_frames)
        if not indices:
            return []
        return _overlap_window(input_path, sfm / "input", indices, timing.fps, max_edge)

    sfm = root / "sfm_window"
    yield sfm, "window_fallback", extract_window


def ingest_video(input_path, output_dir, *, max_frames=48, max_edge=960, matcher="sequential",
                 scale_meters=None, scene_height_m=2.6, depth_dir=None, keep_sfm=False,
                 depth_backend="auto", mono_model=None, level_from_depth=False,
                 adaptive=False, retain_details=False):
    """Publish a calibrated capture, scaling the robust vertical span to scene_height_m.

    The default span is 2.6 metres. Pass None to disable span scaling, or use
    scale_meters for a known scale.
    """
    started = perf_counter()
    for name, value in (("scale_meters", scale_meters), ("scene_height_m", scene_height_m)):
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive")
    output = Path(output_dir)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Use a new or empty output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".scenon-", dir=output.parent) as temp:
        root = Path(temp)
        capture = root / "capture"
        capture.mkdir()
        attempts = []
        last_exc = None
        seen_sources = set()
        for sfm, selection, extract in _keyframe_selections(input_path, root, max_frames, max_edge, adaptive):
            label = selection.replace("_", " ") if attempts else f"{selection.title()} SfM"
            try:
                frames = extract()
            except Exception as exc:
                if not attempts:
                    raise
                prior = "; ".join(attempts)
                raise ValueError(f"{prior}; {label} preparation failed ({exc})") from exc
            sources = tuple(f.source_key or f.source_stem for f in frames)
            if not sources or sources in seen_sources:
                continue
            seen_sources.add(sources)
            try:
                views, points = run_sfm(frames, sfm, matcher)
                break
            except ValueError as exc:
                if not isinstance(exc, _SfMRecoveryError):
                    if not attempts:
                        raise
                    raise ValueError("; ".join([*attempts, f"{label} failed ({exc})"])) from exc
                attempts.append(f"{label} failed ({exc})")
                last_exc = exc
        else:
            raise ValueError("; ".join(attempts)) from last_exc
        fallback = bool(attempts)
        if retain_details:
            _write_details(Path(input_path), capture/"details", views)
        points, scale, mode = align_and_scale_poses(views, points, scale_meters, scene_height_m)
        images = sfm / "undistorted" / "images"
        if keep_sfm:
            shutil.copytree(images, capture / "images")
            sfm.rename(capture / "sfm")
        else:
            images.rename(capture / "images")
        metrics = estimate_depth_maps(views, points, capture, depth_dir, depth_backend, mono_model,
                                      require_source_stem=fallback)
        if level_from_depth:
            tilt_deg = level_poses_from_depth(views, capture, points=points)
            metrics["level_tilt_deg"] = round(float(tilt_deg), 3)
            # Re-normalize the scene height along the leveled gravity +Z axis using dense
            # floor-to-ceiling depth when available (avoiding sparse mid-wall SIFT inflation),
            # falling back to sparse track span after a non-trivial tilt correction.
            if mode == "scene_height" and scene_height_m is not None:
                corr = None
                dense_h = estimate_dense_scene_height(views, capture)
                if dense_h is not None:
                    corr = float(np.clip(scene_height_m / dense_h, 0.35, 3.0))
                    metrics["dense_scene_height_m"] = round(dense_h, 3)
                elif tilt_deg >= 0.2 and len(points):
                    low, high = np.percentile(points[:, 2], [2, 98])
                    if high - low > 1e-6:
                        corr = float(scene_height_m / (high - low))
                if corr is not None and abs(corr - 1.0) > 1e-3:
                    for v in views:
                        v.pose[:3, 3] *= corr
                    points *= corr
                    scale *= corr
                    for dpath in sorted((capture / "depth").glob("*.png")):
                        mm = cv2.imread(str(dpath), cv2.IMREAD_UNCHANGED)
                        if mm is None or mm.ndim != 2:
                            raise OSError(f"Could not read depth map {dpath} during scene-height rescale")
                        scaled_mm = np.where(
                            mm > 0,
                            np.rint(mm.astype(np.float64) * corr).clip(1, 65535),
                            0,
                        ).astype(np.uint16)
                        if not cv2.imwrite(str(dpath), scaled_mm):
                            raise OSError(f"Could not write rescaled depth map {dpath}")
                    if metrics.get("sparse_dense_median_error_m") is not None:
                        metrics["sparse_dense_median_error_m"] = float(metrics["sparse_dense_median_error_m"]) * corr
        records = [dict(file_path=f"images/{v.frame.name}",
                        depth_file_path=f"depth/{Path(v.frame.name).stem}.png",
                        timestamp=v.frame.timestamp, fl_x=v.k[0, 0], fl_y=v.k[1, 1],
                        cx=v.k[0, 2], cy=v.k[1, 2], w=v.size[0], h=v.size[1],
                        transform_matrix=v.pose.tolist()) for v in views]
        metadata = dict(coordinate_convention="opencv", depth_scale=.001, frames=records,
                        provenance=dict(depth_backend=metrics["depth_backend"],
                                        scale_mode=mode, scale_applied=scale,
                                        frames_extracted=len(frames)))
        if adaptive or fallback:
            metadata["provenance"]["keyframe_selection"] = selection
        if retain_details:
            metadata["provenance"]["details"] = True
        if adaptive or fallback or retain_details:
            for record, view in zip(records, views, strict=True):
                record["source_stem"] = view.frame.source_stem
        (capture / "transforms.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        capture.rename(output)
    return dict(frames_extracted=len(frames), frames_registered=len(views), **metrics,
                scale_applied=scale, scale_mode=mode, output_dir=str(output), elapsed_s=perf_counter()-started)
