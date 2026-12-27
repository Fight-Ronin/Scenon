"""CPU ingestion from encoded video through calibrated Creation observations."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from scenon.adapters import video_ingest as ingest
from scenon.creation.observe import Capture
from scenon.cli import main


ROOT = Path(__file__).resolve().parents[2]
REPLICA = ROOT / "outputs/scenon/replica-room0/images"


def synthetic_room(count):
    """Project independently textured walls, floor and furniture with parallax."""
    rng = np.random.default_rng(268)
    surfaces = [
        [(-4,-2,6), (4,-2,6), (4,2,6), (-4,2,6)],
        [(-4,2,6), (4,2,6), (4,2,1), (-4,2,1)],
        [(-4,-2,1), (4,-2,1), (4,-2,6), (-4,-2,6)],
        [(-4,-2,1), (-4,-2,6), (-4,2,6), (-4,2,1)],
        [(4,-2,6), (4,-2,1), (4,2,1), (4,2,6)],
        [(-1.8,.1,3.6), (-.5,.1,3.6), (-.5,2,3.6), (-1.8,2,3.6)],
        [(.55,-1,4.1), (1.65,-1,4.1), (1.65,.7,4.1), (.55,.7,4.1)],
    ]
    textures = []
    for _ in surfaces:
        noise = rng.integers(20, 230, (110, 175, 3), dtype=np.uint8)
        tex = cv2.resize(noise, (700, 440), interpolation=cv2.INTER_CUBIC)
        for _ in range(90):
            center = tuple(rng.integers([0, 0], [700, 440]).tolist())
            color = tuple(rng.integers(0, 256, 3).tolist())
            cv2.circle(tex, center, int(rng.integers(2, 12)), color, -1, cv2.LINE_AA)
        textures.append(tex)
    src = np.float32([[0, 0], [699, 0], [699, 439], [0, 439]])
    for t in np.linspace(0, 1, count):
        center = np.array([1.7*(t-.5), .15*np.cos(t*4), .22*np.sin(t*5)])
        yaw = (t - .5) * -.27
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        image = np.zeros((384, 640, 3), np.uint8)
        for surface, tex in zip(surfaces, textures):
            xyz = (np.array(surface) - center) @ rotation
            uv = (xyz[:, :2] / xyz[:, 2:3] * 445 + [319.5, 191.5]).astype(np.float32)
            warp = cv2.getPerspectiveTransform(src, uv)
            cv2.warpPerspective(tex, warp, (640, 384), dst=image, borderMode=cv2.BORDER_TRANSPARENT)
        yield image


def write_video(path, images, codec, fps=12.):
    images = iter(images)
    first = next(images)
    size = first.shape[1::-1]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"OpenCV could not encode {path.suffix} using {codec}")
    try:
        writer.write(first)
        for image in images:
            writer.write(image)
    finally:
        writer.release()


class VideoIngestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))

    def cli(self, *args):
        cmd = [sys.executable, "-m", "scenon", *map(str, args)]
        run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=360)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        return run.stdout

    def test_keyframe_blur_rejection(self):
        rng = np.random.default_rng(11)
        frames = []
        for i in range(8):
            sharp = rng.integers(0, 256, (120, 160, 3), dtype=np.uint8)
            blurred = cv2.GaussianBlur(sharp, (17, 17), 4)
            frames.extend((sharp, blurred) if i % 2 else (blurred, sharp))
        path = self.tmp / "blur.avi"
        write_video(path, frames, "MJPG", fps=20)
        selected = ingest.extract_keyframes(path, self.tmp / "images", 8, 80)
        np.testing.assert_allclose([f.timestamp for f in selected], (np.arange(8)*2 + [1,0]*4)/20)
        for frame in selected:
            self.assertEqual(cv2.imread(str(self.tmp / "images" / frame.name)).shape, (60, 80, 3))

        open_video = cv2.VideoCapture
        for reported_count in (0, 120):
            with self.subTest(reported_count=reported_count):
                def missing_metadata(path):
                    reader = Mock(wraps=open_video(path))
                    reader.get.side_effect = {cv2.CAP_PROP_FRAME_COUNT: reported_count,
                                              cv2.CAP_PROP_FPS: 0}.__getitem__
                    return reader

                with patch.object(cv2, "VideoCapture", side_effect=missing_metadata):
                    selected = ingest.extract_keyframes(path, self.tmp / "recount", 8, 80)
                np.testing.assert_allclose([f.timestamp for f in selected], (np.arange(8)*2 + [1,0]*4)/30)

    def test_video_to_creation(self):
        self.check_video_to_creation("stereo")

    def _sparse_video(self):
        # Only four full-span buckets see the room. Blank frames between
        # views also prevent optical flow from concentrating samples here.
        path = self.tmp / "sparse.avi"
        frames = [np.zeros((384, 640, 3), np.uint8)] * 96
        frames[33:62:4] = synthetic_room(8)
        write_video(path, frames, "MJPG", fps=12)
        return path

    def test_sparse_video_recovers_in_one_window(self):
        path, out = self._sparse_video(), self.tmp / "capture"
        with patch.object(ingest, "run_sfm", wraps=ingest.run_sfm) as register:
            result = ingest.ingest_video(path, out, max_frames=8, max_edge=320, depth_backend="stereo")
        self.assertEqual(register.call_count, 2)
        primary, retry = register.call_args_list
        self.assertNotEqual(primary.args[1], retry.args[1])
        self.assertEqual([f.source_stem for f in retry.args[0]],
                         [f"frame_{i:04d}" for i in (33, 37, 41, 45, 49, 53, 57, 61)])
        for call in (primary, retry):
            self.assertEqual(len(call.args[0]), 8)
            self.assertTrue(all(f.size == (320, 192) for f in call.args[0]))
        self.assertEqual(result["frames_extracted"], 8)
        self.assertGreaterEqual(result["frames_registered"], 5)
        self.assertGreater(result["sparse_dense_samples"], 0)
        meta = json.loads((out / "transforms.json").read_text())
        self.assertEqual(meta["provenance"]["keyframe_selection"], "window_fallback")
        self.assertEqual(len(meta["frames"]), result["frames_registered"])
        for record in meta["frames"]:
            index = round(record["timestamp"] * 12)
            self.assertIn(index, range(33, 62, 4))
            self.assertEqual(record["source_stem"], f"frame_{index:04d}")
            self.assertTrue(np.isfinite(record["transform_matrix"]).all())

    def test_window_retry_duration_boundary_and_duplicate_selections(self):
        path = self.tmp / "short.avi"
        for count, adaptive, retries in ((23, False, 0), (24, False, 1), (8, True, 0)):
            frames = [np.zeros((48, 64, 3), np.uint8) for _ in range(count)]
            # Force the last bucket to select the final frame.
            frames[-1][:, ::2] = 255
            write_video(path, frames, "MJPG", fps=10)
            error = ingest._SfMRecoveryError("SfM registered 0/8 frames")
            with (self.subTest(count=count), patch.object(ingest, "run_sfm", side_effect=error) as sfm,
                  patch.object(ingest, "_overlap_window", wraps=ingest._overlap_window) as window):
                with self.assertRaises(ValueError) as caught:
                    ingest.ingest_video(path, self.tmp / "out", max_frames=8, adaptive=adaptive)
                self.assertIs(caught.exception.__cause__, error)
                self.assertEqual(sfm.call_count, 1 + retries)
                self.assertEqual(window.call_count, retries)

    def test_window_uses_decoded_span_even_with_sharp_inner_frames(self):
        path = self.tmp / "inner.avi"
        frames = [np.zeros((48, 64, 3), np.uint8) for _ in range(26)]
        for i in (3, 23):
            frames[i][:, ::2] = 255
        write_video(path, frames, "MJPG", fps=10)
        with (patch.object(ingest, "run_sfm", side_effect=ingest._SfMRecoveryError("SfM registered 0/8")) as sfm,
              self.assertRaisesRegex(ValueError, "window fallback failed")):
            ingest.ingest_video(path, self.tmp / "out", max_frames=8)
        primary, window = [call.args[0] for call in sfm.call_args_list]
        self.assertEqual((primary[0].source_stem, primary[-1].source_stem), ("frame_0003", "frame_0023"))
        self.assertEqual((window[0].source_stem, window[-1].source_stem), ("frame_0001", "frame_0024"))
        self.assertEqual(len({f.source_stem for f in window}), 8)

    def test_window_reuses_validated_fps_across_reopens(self):
        path = self.tmp / "timing.avi"
        write_video(path, [np.zeros((48, 64, 3), np.uint8)] * 96, "MJPG")
        open_video = cv2.VideoCapture
        for raw in (None, 0., np.nan, 1e-300, 1e300, .5, 12.):
            reads = []

            def reader(path):
                video = Mock(wraps=open_video(path))

                def metadata(prop):
                    if prop == cv2.CAP_PROP_FRAME_COUNT:
                        return 120  # Force a recount as well as a window replay.
                    reads.append(prop)
                    return raw if len(reads) == 1 else 1000.

                video.get.side_effect = metadata
                return video

            with (self.subTest(fps=raw), patch.object(cv2, "VideoCapture", side_effect=reader),
                  patch.object(ingest, "run_sfm", side_effect=ingest._SfMRecoveryError("SfM registered 0/8")) as sfm,
                  self.assertRaisesRegex(ValueError, "window fallback failed")):
                ingest.ingest_video(path, self.tmp / "out", max_frames=8, adaptive=raw == 12.)
            self.assertEqual(reads, [cv2.CAP_PROP_FPS])
            indices = {12.: range(33, 62, 4), .5: range(44, 52)}.get(raw, range(12, 83, 10))
            window = sfm.call_args.args[0]
            self.assertEqual([f.source_stem for f in window], [f"frame_{i:04d}" for i in indices])
            fps = raw if raw in (.5, 12.) else 30.
            np.testing.assert_allclose([f.timestamp for f in window], np.array(indices) / fps)

    def test_window_retains_original_pixels_and_source_depth_after_invalid_models(self):
        path, out, depth = self.tmp / "room.avi", self.tmp / "capture", self.tmp / "depth"
        depth.mkdir()
        indices = range(33, 62, 4)
        frames = [np.full((48, 64, 3), i * 2, np.uint8) for i in range(96)]
        for frame in frames:
            frame[5:21, 7:33] = 255
        write_video(path, frames, "MJPG")
        with ingest._video(path) as reader:
            originals = [image for _, image in ingest._video_frames(reader)]
        for i in indices:
            cv2.imwrite(str(depth / f"frame_{i:04d}.png"), np.full((24, 32), 1500 + i, np.uint16))

        def register(frames, sfm, matcher):
            if [f.source_stem for f in frames] != [f"frame_{i:04d}" for i in indices]:
                raise ingest._SfMRecoveryError("Invalid SfM reconstruction: no usable views")
            return self._identity_model(frames, sfm)

        with patch.object(ingest, "run_sfm", side_effect=register) as sfm:
            ingest.ingest_video(path, out, adaptive=True, max_frames=8, max_edge=32,
                                depth_dir=depth, retain_details=True)
        self.assertEqual(sfm.call_count, 3)
        meta = json.loads((out / "transforms.json").read_text())
        self.assertEqual(meta["provenance"]["keyframe_selection"], "window_fallback")
        self.assertEqual(meta["provenance"]["depth_backend"], "external")
        for frame, i in zip(meta["frames"], indices, strict=True):
            self.assertEqual(frame["source_stem"], f"frame_{i:04d}")
            detail = out / "details" / Path(frame["file_path"]).name
            ok, jpg = cv2.imencode(".jpg", originals[i])
            self.assertTrue(ok)
            self.assertEqual(detail.read_bytes(), jpg.tobytes())
            mm = cv2.imread(str(out / frame["depth_file_path"]), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(mm, 1500 + i)

    def test_window_preparation_preserves_prior_failures(self):
        path = self.tmp / "blank.avi"
        write_video(path, [np.zeros((48, 64, 3), np.uint8)] * 96, "MJPG")
        message = ("Adaptive SfM failed .*0/8.*uniform fallback failed .*1/8.*"
                   "window fallback preparation failed")
        for target, method, error in (
            (ingest._VideoTiming, "window_indices", ValueError("Invalid window indices")),
            (ingest, "_overlap_window", ValueError("Could not re-read all selected frames")),
            (ingest, "_overlap_window", OSError("Could not write frame")),
            (ingest, "_overlap_window", cv2.error("Could not decode frame")),
        ):
            failures = [ingest._SfMRecoveryError(f"SfM registered {n}/8") for n in (0, 1)]
            with (self.subTest(error=error), patch.object(ingest, "run_sfm", side_effect=failures),
                  patch.object(target, method, side_effect=error)):
                with self.assertRaisesRegex(ValueError, message) as caught:
                    ingest.ingest_video(path, self.tmp / "out", adaptive=True, max_frames=8)
                self.assertIn(str(error), str(caught.exception))
                self.assertIs(caught.exception.__cause__, error)

    def test_window_rejects_positional_depth_after_adaptive_and_uniform_fail(self):
        path, out, depth = self._sparse_video(), self.tmp / "capture", self.tmp / "depth"
        depth.mkdir()
        for i in range(8):
            cv2.imwrite(str(depth / f"frame_{i:04d}.png"), np.full((12, 16), 1500 + i, np.uint16))
        with patch.object(ingest, "run_sfm", wraps=ingest.run_sfm) as attempts:
            with self.assertRaisesRegex(ValueError, "window fallback.*source stem.*ambiguous"):
                ingest.ingest_video(path, out, adaptive=True, max_frames=8, max_edge=320, depth_dir=depth)
        self.assertEqual(attempts.call_count, 3)
        self.assertFalse(out.exists())

    def test_featureless_video_exhausts_bounded_retries(self):
        path, out = self.tmp / "blank.avi", self.tmp / "capture"
        write_video(path, [np.zeros((96, 128, 3), np.uint8)] * 96, "MJPG", fps=12)
        with patch.object(ingest, "run_sfm", wraps=ingest.run_sfm) as register:
            message = ("Adaptive SfM failed .*SfM registered 0/8.*uniform fallback failed "
                       ".*SfM registered 0/8.*window fallback failed .*SfM registered 0/8")
            with self.assertRaisesRegex(ValueError, message) as caught:
                ingest.ingest_video(path, out, adaptive=True, max_frames=8)
        self.assertIsInstance(caught.exception.__cause__, ingest._SfMRecoveryError)
        self.assertEqual(register.call_count, 3)
        self.assertFalse(out.exists())

    def test_successful_adaptive_video_never_retries(self):
        path, out = self.tmp / "room.avi", self.tmp / "capture"
        write_video(path, synthetic_room(24), "MJPG", fps=6)
        with (patch.object(ingest, "extract_keyframes", wraps=ingest.extract_keyframes) as extract,
              patch.object(ingest, "run_sfm", wraps=ingest.run_sfm) as register,
              patch.object(ingest, "_overlap_window") as window):
            ingest.ingest_video(path, out, adaptive=True, max_frames=8, max_edge=320, depth_backend="stereo")
        extract.assert_called_once()
        register.assert_called_once()
        window.assert_not_called()
        meta = json.loads((out / "transforms.json").read_text())
        self.assertEqual(meta["provenance"]["keyframe_selection"], "adaptive")
        self.assertTrue(all("source_stem" in f for f in meta["frames"]))

    def test_successful_uniform_video_uses_one_pass(self):
        path = self.tmp / "room.avi"
        write_video(path, synthetic_room(24), "MJPG", fps=6)
        with patch.object(cv2, "VideoCapture", wraps=cv2.VideoCapture) as open_video:
            ingest.ingest_video(path, self.tmp / "out", max_frames=8, max_edge=320, depth_backend="stereo")
        open_video.assert_called_once()

    def _fallback_photos(self):
        photos = self.tmp / "photos"
        photos.mkdir()
        for i in range(10):
            cv2.imwrite(str(photos / f"frame_{i:04d}.png"), np.full((48, 64, 3), i * 20, np.uint8))
        return photos

    def test_both_registration_failures_are_reported(self):
        photos, out = self._fallback_photos(), self.tmp / "capture"
        errors = [ingest._SfMRecoveryError(f"SfM registered {n}/5 frames") for n in (3, 2)]
        with patch.object(ingest, "run_sfm", side_effect=errors) as register:
            message = "Adaptive SfM failed .*3/5.*uniform fallback failed .*2/5"
            with self.assertRaisesRegex(ValueError, message) as caught:
                ingest.ingest_video(photos, out, adaptive=True, max_frames=5)
        self.assertIs(caught.exception.__cause__, errors[-1])
        self.assertEqual(register.call_count, 2)
        self.assertFalse(out.exists())

    def test_unrelated_sfm_error_does_not_retry(self):
        photos, out = self._fallback_photos(), self.tmp / "capture"
        for message in ("Unknown feature matcher: bad", "SfM registered 8/8 but configuration invalid"):
            error = ValueError(message)
            with self.subTest(message=message), patch.object(ingest, "run_sfm", side_effect=error) as register:
                with self.assertRaises(ValueError) as caught:
                    ingest.ingest_video(photos, out, adaptive=True, max_frames=5)
                self.assertIs(caught.exception, error)
                register.assert_called_once()
                self.assertFalse(out.exists())

    def test_sfm_requires_five_individually_usable_views(self):
        frames = [ingest.Keyframe(f"{i}.jpg", str(i), i, (64, 48)) for i in range(6)]
        point = Mock(error=1., xyz=np.array([0., 0., 2.]))
        point.track.length.return_value = 2
        k = np.eye(3)
        camera = Mock(width=64, height=48, params=(24., 32., 24., 0.))
        camera.calibration_matrix.side_effect = k.copy
        poses = np.repeat(np.eye(4)[None, :3], len(frames), axis=0)
        images = {}
        for i, frame in enumerate(frames):
            poses[i, 0, 3] = i * .1
            image = Mock(has_pose=True, camera=camera)
            image.cam_from_world.return_value.inverse.return_value.matrix.return_value = poses[i]
            image.get_observation_points2D.return_value = [Mock(point3D_id=1 if i < 5 else 2)]
            images[frame.name] = image
        model = Mock(points3D={1: point, 2: Mock(error=10.)})
        model.num_reg_images.return_value = 6
        model.find_image_with_name.side_effect = images.get

        with patch.object(ingest, "pycolmap") as colmap:
            colmap.incremental_mapping.return_value = {0: model}
            colmap.Reconstruction.return_value = model
            views, points = ingest.run_sfm(frames, self.tmp, "auto")
            self.assertEqual([v.frame for v in views], frames[:5])
            np.testing.assert_array_equal(points, [point.xyz])
            pose = poses[0]
            for name, array, index, value in (
                ("nan_fx", k, (0, 0), np.nan), ("zero_fy", k, (1, 1), 0.),
                ("nan_pose", pose, (0, 3), np.nan), ("behind", pose, (2, 3), 3.),
                ("zero_depth", pose, (2, 3), 2.), ("no_points", point.xyz, 2, np.nan),
            ):
                sfm = self.tmp / name
                sfm.mkdir()
                original = array[index]
                array[index] = value
                with self.subTest(name=name), self.assertRaisesRegex(ingest._SfMRecoveryError, "Invalid SfM"):
                    ingest.run_sfm(frames, sfm, "auto")
                array[index] = original

            sfm = self.tmp / "coincident"
            sfm.mkdir()
            model.num_reg_images.return_value = 5
            poses[:, 0, 3] = 0.
            with self.assertRaisesRegex(ingest._SfMRecoveryError, "translation"):
                ingest.run_sfm(frames[:5], sfm, "auto")

    def _identity_model(self, frames, sfm):
        (sfm / "undistorted").mkdir()
        (sfm / "input").rename(sfm / "undistorted/images")
        k = np.array([[24., 0., 15.5], [0., 24., 11.5], [0., 0., 1.]])
        views = [ingest.CameraView(f, f.size, k, np.eye(4), np.arange(0), (24., 16., 12., 0.))
                 for f in frames]
        return views, np.empty((0, 3))

    def _ingest_with_uniform_fallback(self, photos, out, *, max_frames=5, registered=None, **kwargs):
        attempts = []

        def register(frames, sfm, matcher):
            attempts.append(sfm)
            if len(attempts) == 1:
                raise ingest._SfMRecoveryError(f"SfM registered 3/{len(frames)} frames; at least 5 required")
            return self._identity_model(frames[:registered], sfm)

        with (patch.object(ingest, "extract_keyframes", wraps=ingest.extract_keyframes) as extract,
              patch.object(ingest, "run_sfm", side_effect=register)):
            ingest.ingest_video(photos, out, adaptive=True, max_frames=max_frames, max_edge=32,
                                depth_backend="stereo", **kwargs)
        self.assertEqual([call.kwargs["adaptive"] for call in extract.call_args_list], [True, False])
        self.assertNotEqual(attempts[0], attempts[1])

    def test_adaptive_registration_retries_uniform_keyframes(self):
        photos, out = self._fallback_photos(), self.tmp / "capture"
        self._ingest_with_uniform_fallback(photos, out, retain_details=True)
        meta = json.loads((out / "transforms.json").read_text())
        self.assertEqual(meta["provenance"]["keyframe_selection"], "uniform_fallback")
        self.assertTrue(meta["provenance"]["details"])
        self.assertEqual([f["source_stem"] for f in meta["frames"]], [f"frame_{i:04d}" for i in range(0, 10, 2)])
        self.assertTrue(all(f["w"] == 32 for f in meta["frames"]))
        for i, frame in enumerate(meta["frames"]):
            detail = cv2.imread(str(out / "details" / Path(frame["file_path"]).name))
            self.assertEqual(detail.shape, (48, 64, 3))
            self.assertEqual(int(detail[24, 32, 0]), i * 40)

    def test_distinct_photo_selections_with_matching_stems_retry(self):
        photos = self.tmp / "photos"
        photos.mkdir()
        for i in range(5):
            for suffix, value in (("jpg", 0), ("png", 255)):
                cv2.imwrite(str(photos / f"{i}.{suffix}"), np.full((48, 64, 3), value, np.uint8))
        # Select the PNGs adaptively. Uniform sharpness ties select the JPEGs.
        with (patch.object(ingest, "_adaptive_indices", return_value=range(1, 10, 2)),
              patch.object(ingest, "run_sfm", side_effect=ingest._SfMRecoveryError("no model")) as sfm,
              self.assertRaisesRegex(ValueError, "uniform fallback failed")):
            ingest.ingest_video(photos, self.tmp / "out", adaptive=True, max_frames=5)
        adaptive, uniform = [call.args[0] for call in sfm.call_args_list]
        self.assertEqual([f.source_stem for f in adaptive], [f.source_stem for f in uniform])
        self.assertEqual([f.source_key for f in adaptive], [f"{i}.png" for i in range(5)])
        self.assertEqual([f.source_key for f in uniform], [f"{i}.jpg" for i in range(5)])

    def test_uniform_fallback_requires_source_depth_names(self):
        photos, out = self._fallback_photos(), self.tmp / "capture"
        depth = self.tmp / "depth"
        depth.mkdir()
        # Some source names overlap the sequential names, but frames 6 and 8 are missing.
        for i in range(5):
            cv2.imwrite(str(depth / f"frame_{i:04d}.png"), np.full((24, 32), 1500 + i, np.uint16))
        with self.assertRaisesRegex(ValueError, "uniform fallback.*source stem.*ambiguous"):
            self._ingest_with_uniform_fallback(photos, out, depth_dir=depth)
        self.assertFalse(out.exists())

        for i in (1, 3):
            (depth / f"frame_{i:04d}.png").unlink()
        for i in (6, 8):
            cv2.imwrite(str(depth / f"frame_{i:04d}.png"), np.full((24, 32), 1500 + i, np.uint16))
        self._ingest_with_uniform_fallback(photos, out, depth_dir=depth)
        capture = Capture(out)
        self.assertEqual(capture.meta["provenance"]["depth_backend"], "external")
        np.testing.assert_allclose([capture.depth(i)[0, 0] for i in range(5)], np.arange(1500, 1510, 2) * .001)

    def test_uniform_fallback_rejects_conflicting_depth_after_partial_registration(self):
        photos, depth, out = self.tmp / "photos", self.tmp / "depth", self.tmp / "capture"
        photos.mkdir()
        depth.mkdir()
        for i in range(8):
            cv2.imwrite(str(photos / f"{i:04d}.png"), np.full((48, 64, 3), i * 20, np.uint8))
        # Uniform selection takes 0, 2, 3, 4, 6, 7. Only the first five register,
        # so both mappings are complete even without a depth map for source 7.
        for i in range(7):
            cv2.imwrite(str(depth / f"{i:04d}.png"), np.full((24, 32), 1500 + i, np.uint16))
            cv2.imwrite(str(depth / f"frame_{i:04d}.png"), np.full((24, 32), 2500 + i, np.uint16))
        with self.assertRaisesRegex(ValueError, "uniform fallback.*ambiguous"):
            self._ingest_with_uniform_fallback(photos, out, max_frames=6, registered=5, depth_dir=depth)
        self.assertFalse(out.exists())

    def test_replica_mono_sfm_to_creation(self):
        try:
            import onnxruntime
        except ImportError:
            self.skipTest("requires ONNX Runtime")
        if not ingest.MONO_MODEL_CACHE.is_file():
            self.skipTest("requires cached Depth Anything V2 Small model")
        self.check_video_to_creation("mono-sfm")

    def check_video_to_creation(self, backend):
        replica = sorted(REPLICA.glob("*.jpg"))[:24]
        if len(replica) == 24:
            def frames():
                for path in replica:
                    image = cv2.imread(str(path))
                    yield cv2.resize(image, ingest._size(image.shape[1::-1], 640), interpolation=cv2.INTER_AREA)
            fixture = "Replica room0"
            images = frames()
        elif backend == "mono-sfm":
            self.skipTest("requires 24 Replica room0 RGB images")
        else:
            fixture = "synthetic room"
            images = synthetic_room(24)
        video, capture = self.tmp / "room.mp4", self.tmp / "capture"
        write_video(video, images, "mp4v")
        summary = json.loads(self.cli("ingest", video, capture, "--max-frames", 20, "--max-edge",
                                      640, "--matcher", "exhaustive", "--depth-backend", backend))
        print(f"{fixture} {backend} ingest: {json.dumps(summary)}", flush=True)
        self.assertEqual(summary["depth_backend"], backend)
        self.assertEqual(summary["frames_extracted"], 20)
        registered = summary["frames_registered"]
        self.assertGreaterEqual(registered, 15)
        self.assertEqual(summary["depth_frames"], registered)
        self.assertGreater(summary["median_depth_coverage"], .10)
        if backend == "mono-sfm":
            self.assertGreaterEqual(registered, 18)
            self.assertGreaterEqual(summary["median_depth_coverage"], .75)
            self.assertLessEqual(summary["sparse_dense_median_error_m"], .10)
        self.assertGreater(summary["sparse_dense_samples"], 0)
        self.assertEqual(summary["scale_mode"], "scene_height")
        self.assertFalse((capture / "sfm").exists())
        metadata = json.loads((capture / "transforms.json").read_text())
        self.assertEqual(metadata["coordinate_convention"], "opencv")
        self.assertEqual(metadata["depth_scale"], .001)
        self.assertEqual(len(metadata["frames"]), registered)
        coverage = []
        for frame in metadata["frames"]:
            shape = (frame["h"], frame["w"])
            self.assertEqual(cv2.imread(str(capture / frame["file_path"])).shape[:2], shape)
            depth = cv2.imread(str(capture / frame["depth_file_path"]), cv2.IMREAD_UNCHANGED)
            self.assertEqual(depth.dtype, np.uint16)
            self.assertEqual(depth.shape, shape)
            self.assertGreater(np.count_nonzero(depth), 0)
            self.assertTrue(((depth == 0) | ((depth >= 200) & (depth <= 12000))).all())
            coverage.append(np.count_nonzero(depth) / depth.size)
        self.assertAlmostEqual(float(np.median(coverage)), summary["median_depth_coverage"])
        poses = np.array([frame["transform_matrix"] for frame in metadata["frames"]])
        up = -poses[:, :3, 1].mean(axis=0)
        np.testing.assert_allclose(up / np.linalg.norm(up), [0, 0, 1], atol=1e-6)
        source = Capture(capture)
        self.assertEqual(len(source.frames), registered)
        self.assertTrue(source.depth(0).any())
        self.assertTrue(np.isfinite(source.poses).all())

    def test_external_depth_photo_folder(self):
        photos, depths, out = (self.tmp / name for name in ("photos", "depths", "out"))
        photos.mkdir()
        depths.mkdir()
        for i, image in enumerate(synthetic_room(12)):
            stem = f"phone-{i:03d}"
            cv2.imwrite(str(photos / (stem + ".jpg")), image)
            depth = np.full((96, 160), 1500 + i, np.uint16)
            depth[:, :40] = 0
            cv2.imwrite(str(depths / (stem + ".png")), depth)
        start = perf_counter()
        with (patch.object(ingest, "_stereo_maps", side_effect=AssertionError("unexpected stereo")),
              patch.object(ingest, "_mono_session", side_effect=AssertionError("unexpected mono")),
              redirect_stdout(StringIO()) as output):
            main(["ingest", str(photos), str(out), "--depth-dir", str(depths), "--scale-meters",
                  "0.25", "--keep-sfm"])
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["depth_backend"], "external")
        print(f"external depth wall_s={perf_counter()-start:.6f} {json.dumps(summary)}", flush=True)
        self.assertEqual(summary["scale_applied"], .25)
        self.assertEqual(summary["scale_mode"], "explicit")
        self.assertTrue((out / "sfm/database.db").is_file())
        source = Capture(out)
        self.assertGreaterEqual(len(source.frames), 5)
        self.assertGreater(len(source.xyz), 0)
        for i, frame in enumerate(source.frames):
            stamp = frame["timestamp"]
            expected = cv2.imread(str(depths / f"phone-{round(stamp*30):03d}.png"), cv2.IMREAD_UNCHANGED)
            actual = cv2.imread(str(out / frame["depth_file_path"]), cv2.IMREAD_UNCHANGED)
            size = (frame["w"], frame["h"])
            np.testing.assert_array_equal(actual, cv2.resize(expected, size, interpolation=cv2.INTER_NEAREST_EXACT))
            np.testing.assert_allclose(source.depth(i), actual.astype(np.float32) * .001)

    def test_scene_height(self):
        with patch.object(ingest, "extract_keyframes", side_effect=RuntimeError("extract")):
            with self.assertRaisesRegex(ValueError, "scene_height_m"):
                ingest.ingest_video("video", self.tmp / "out", scene_height_m=0)
            with self.assertRaises(TypeError):
                ingest.ingest_video("video", self.tmp / "out", room_height_m=3)
            for height in (None, 2.6, 3.1):
                with self.assertRaisesRegex(RuntimeError, "extract"):
                    ingest.ingest_video("video", self.tmp / "out", scene_height_m=height)

    def test_sparse_scale_and_fusion(self):
        view = ingest.CameraView(None, (64, 48), np.eye(3), np.eye(4), np.arange(5))
        view.pose[:3, 3] = [2, 3, 4]
        pts = np.array([[0., i, 3.] for i in range(100)])
        scaled, factor, mode = ingest.align_and_scale_poses([view], pts)
        self.assertEqual(mode, "scene_height")
        self.assertAlmostEqual(np.ptp(np.percentile(scaled[:, 2], [2, 98])), 2.6)
        self.assertAlmostEqual(np.linalg.norm(view.pose[:3, 3]), np.sqrt(29)*factor)
        fused = ingest._fuse(np.float32([[0, 1, 1, 1], [2, 1.08, 2, 1.06], [0, 3, 0, 1.02]]))
        np.testing.assert_allclose(fused, [2, 1.04, 0, 1.02])

    def test_level_poses_from_depth_removes_camera_pitch_tilt(self):
        from scipy.spatial.transform import Rotation

        # Render exact depth maps of a flat horizontal floor z=0 viewed from cameras pitched 15 deg
        # downward, then rotate the whole world by 15 deg so camera-up is aligned with +Z (leaving
        # the real floor tilted by 15 deg). level_poses_from_depth must rotate the floor back to <0.5 deg!
        cap = self.tmp / "level_cap"
        (cap / "depth").mkdir(parents=True)
        w, h = 96, 72
        k = np.array([[90.0, 0.0, w / 2.0], [0.0, 90.0, h / 2.0], [0.0, 0.0, 1.0]])
        tilt = Rotation.from_euler("x", 15.0, degrees=True).as_matrix()
        u, v = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        rays_c = np.stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones_like(u)), axis=-1)
        # Camera in true world: looking forward (+Y_world) and pitched down 15 deg
        # In OpenCV: +Z_cam = forward/down, +X_cam = right, +Y_cam = down/back
        r_true = Rotation.from_euler("x", -(90.0 + 15.0), degrees=True).as_matrix()
        views = []
        for i in range(4):
            c_true = np.array([0.2 * i, -2.0, 1.4])
            rays_w = rays_c @ r_true.T
            # Intersect rays with true horizontal floor z = 0
            t = np.where(rays_w[..., 2] < -0.05, -c_true[2] / np.minimum(rays_w[..., 2], -1e-6), 0.0)
            z_cam = np.where((t > 0.3) & (t < 8.0), t, 0.0)
            mm = np.rint(z_cam * 1000.0).clip(0, 65535).astype(np.uint16)
            kf = ingest.Keyframe(f"f{i}.jpg", f"f{i}", float(i), (w, h))
            cv2.imwrite(str(cap / "depth" / f"f{i}.png"), mm)
            pose = np.eye(4)
            pose[:3, :3] = tilt @ r_true
            pose[:3, 3] = tilt @ c_true
            views.append(ingest.CameraView(kf, (w, h), k, pose, np.arange(1)))
        corr = ingest.level_poses_from_depth(views, cap)
        self.assertGreater(corr, 12.0)
        # Check that true floor normal (tilt @ [0,0,1]) was rotated right onto [0,0,1]!
        # Reconstruct floor points from view 0 after leveling and verify std(z) < 0.02m!
        mm0 = cv2.imread(str(cap / "depth" / "f0.png"), cv2.IMREAD_UNCHANGED).astype(float) * 0.001
        ok = mm0 > 0
        pts_c = rays_c[ok] * mm0[ok, None]
        pts_w = pts_c @ views[0].pose[:3, :3].T + views[0].pose[:3, 3]
        self.assertLess(float(np.std(pts_w[:, 2])), 0.02)

    def test_align_mono_inv_depth_robust_to_outliers(self):
        rng = np.random.default_rng(509)
        pred = rng.uniform(.1, 8., (20, 30))
        v, u = np.indices(pred.shape)
        uv = np.column_stack((u.ravel(), v.ravel()))
        z = 1 / (.12 * pred.ravel() + .15)
        z[::4] *= 5
        a, b, ratio = ingest.align_mono_inv_depth(pred, uv, z)
        np.testing.assert_allclose([a, b], [.12, .15], rtol=.01)
        np.testing.assert_allclose(1 / (a * pred + b), 1 / (.12 * pred + .15), rtol=0, atol=1e-3)
        self.assertAlmostEqual(ratio, .75)
        self.assertIsNone(ingest.align_mono_inv_depth(pred, uv[:7], z[:7]))
        self.assertIsNone(ingest.align_mono_inv_depth(np.ones_like(pred), uv, z))

    def test_mono_alignment_ignores_nonfinite_samples(self):
        pred = np.arange(16, dtype=float).reshape(1, 16)
        uv = np.column_stack((pred.ravel(), np.zeros(16)))
        z = 1. / (.04 * pred.ravel() + .2)
        pred[0, :2] = [np.nan, np.inf]
        uv[2:4, 0] = [np.inf, np.nan]
        z[4:6] = [np.nan, np.inf]
        np.testing.assert_allclose(ingest.align_mono_inv_depth(pred, uv, z), [.04, .2, 1.])
        self.assertIsNone(ingest.align_mono_inv_depth(pred, uv, z, min_points=11))

    def test_mono_maps_pool_sparse_tracks_across_views(self):
        (self.tmp / "images").mkdir()
        # Depth varies vertically, so horizontal camera translations preserve the depth field.
        pred = np.indices((24, 32), dtype=np.float32)[0]
        depth = 1. / (.04 * pred + .2)
        k = np.array([[24., 0., 15.5], [0., 24., 11.5], [0., 0., 1.]])
        views, tracks = [], []
        for i in range(4):
            frame = ingest.Keyframe(f"{i}.jpg", str(i), float(i), (32, 24))
            cv2.imwrite(str(self.tmp / "images" / frame.name), np.zeros((24, 32, 3), np.uint8))
            pose = np.eye(4)
            pose[0, 3] = .08 * i
            views.append(ingest.CameraView(frame, frame.size, k, pose, np.arange(5)))
            v = np.arange(5) * 4 + i
            pixels = np.column_stack((np.full(5, 16), v, np.ones(5)))
            tracks.append((pixels @ np.linalg.inv(k).T) * depth[v, :1])

        with (patch.object(ingest, "_predict_mono_inv_depth", return_value=pred),
              patch.object(ingest, "_fit_tilted_params", wraps=ingest._fit_tilted_params) as fit):
            maps = list(ingest._mono_maps(views, tracks, self.tmp, None))
        # Each view has only five tracks. Both joint rounds must add neighbor samples.
        joint = [call for call in fit.call_args_list if len(call.args[1]) > 5]
        self.assertEqual(len(joint), 2 * len(views))
        self.assertEqual(len(maps), 4)
        for mm in maps:
            self.assertEqual(mm.dtype, np.uint16)
            np.testing.assert_allclose(mm, depth * 1000, atol=1)

        for name, prediction, samples in [
            ("too few", pred, tracks[:2]),
            ("negative slope", -pred, tracks),
            ("empty tracks", pred, [np.empty((0, 3)) for _ in views]),
        ]:
            with (self.subTest(name=name), patch.object(ingest, "_predict_mono_inv_depth", return_value=prediction),
                  patch.object(ingest, "_fit_tilted_params") as fit):
                maps = list(ingest._mono_maps(views[:len(samples)], samples, self.tmp, None))
                fit.assert_not_called()
                self.assertEqual(len(maps), len(samples))
                self.assertFalse(np.any(maps))

    def test_auto_falls_back_without_downloading(self):
        keyframe = ingest.Keyframe("frame.jpg", "frame", 0., (3, 2))
        view = ingest.CameraView(keyframe, keyframe.size, np.eye(3), np.eye(4), np.array([], int))
        missing = self.tmp / "absent.onnx"
        for i, override in enumerate((None, missing)):
            capture = self.tmp / str(i)
            capture.mkdir()
            with (patch.object(ingest, "MONO_MODEL_CACHE", missing),
                  patch.object(ingest, "urlopen", side_effect=AssertionError("unexpected download")),
                  patch.object(ingest, "_stereo_maps", return_value=[np.zeros((2, 3), np.uint16)]) as stereo):
                summary = ingest.estimate_depth_maps([view], np.empty((0, 3)), capture, mono_model=override)
                self.assertEqual(summary["depth_backend"], "stereo")
                stereo.assert_called_once()

    def test_mono_contradiction_filter(self):
        size = (4, 1)
        poses = [np.eye(4) for _ in range(3)]
        for i, pose in enumerate(poses):
            pose[0, 3] = i * .01
        views = [ingest.CameraView(None, size, np.eye(3), p, np.arange(0)) for p in poses]
        maps = np.float32([[[2, 2, 2, 0]], [[0, 4, 4, 3]], [[0, 4, 2, 3]]])
        # Unobserved, contradicted twice, supported once, and missing in the source.
        mm = next(ingest._consistent_mono_maps(views, maps))
        np.testing.assert_array_equal(mm, [[2000, 0, 2000, 0]])

    def test_mono_model_resolution_and_download(self):
        cache = self.tmp / "model.onnx"
        runtime = Mock()
        data = b"test model"
        with (patch.object(ingest, "MONO_MODEL_CACHE", cache),
              patch.dict(sys.modules, onnxruntime=runtime),
              patch.object(ingest, "urlopen", side_effect=lambda *a, **kw: BytesIO(data)) as download):
            with self.assertRaises(FileNotFoundError):
                ingest._mono_session(self.tmp / "explicit.onnx", required=True)
            download.assert_not_called()
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ingest._mono_session(None, required=True)
            self.assertEqual(list(self.tmp.iterdir()), [])
            with patch.object(ingest, "MONO_MODEL_SHA256", hashlib.sha256(data).hexdigest()):
                ingest._mono_session(None, required=True)
            self.assertEqual(cache.read_bytes(), data)
            runtime.InferenceSession.assert_called_once_with(str(cache), providers=["CPUExecutionProvider"])
            download.reset_mock()
            self.assertIs(ingest._mono_session(None, required=False), runtime.InferenceSession.return_value)
            download.assert_not_called()
        with patch.dict(sys.modules, onnxruntime=None):
            self.assertIsNone(ingest._mono_session(cache, required=False))
            with self.assertRaisesRegex(RuntimeError, "pip install onnxruntime"):
                ingest._mono_session(cache, required=True)

    def test_axial_depth_for_signed_and_vertical_baselines(self):
        size = (256, 192)
        k = np.array([[190., 0., 127.5], [0., 190., 95.5], [0., 0., 1.]])
        target = ingest.CameraView(None, size, k, np.eye(4), np.arange(0))
        image = np.random.default_rng(42).integers(0, 256, size[::-1], dtype=np.uint8)
        for offset in ((.18, 0, .02), (-.18, 0, .02), (0, .18, .02), (0, -.18, .02)):
            with self.subTest(offset=offset):
                pose = np.eye(4)
                pose[:3, :3] = cv2.Rodrigues(np.array([[.02], [.03], [0.]]))[0]
                pose[:3, 3] = offset
                other = ingest.CameraView(None, size, k, pose, np.arange(0))
                transform = np.linalg.inv(pose)
                plane = transform[:3, :3].copy()
                plane[:, 2] += transform[:3, 3] / 2.6
                homography = k @ plane @ np.linalg.inv(k)
                pair = cv2.warpPerspective(image, homography, size)
                depth = ingest._pair_depth(target, other, image, pair)
                valid = depth[depth > 0]
                self.assertGreater(len(valid), .15 * image.size)
                self.assertLess(np.median(abs(valid - 2.6)), .05)
        self.assertEqual(ingest._neighbors(0, [target, target], 2.6), [])

    def test_external_depth_names_and_bit_depth(self):
        # The first original stem exists but belongs to the second output frame.
        views = [ingest.CameraView(ingest.Keyframe(f"frame_{i:04d}.jpg", stem, i, (2, 2)),
                                   (2, 2), np.eye(3), np.eye(4), np.arange(0))
                 for i, stem in enumerate(["frame_0001", "frame_0003"])]
        for i in range(2):
            cv2.imwrite(str(self.tmp / f"frame_{i:04d}.png"), np.full((2, 2), 1500+i, np.uint16))
        maps = list(ingest._external_maps(self.tmp, views))
        self.assertEqual([int(d[0, 0]) for d in maps], [1500, 1501])
        cv2.imwrite(str(self.tmp / "frame_0000.png"), np.ones((2, 2), np.uint8))
        with self.assertRaisesRegex(ValueError, "uint16"):
            list(ingest._external_maps(self.tmp, views))

    def test_insufficient_images(self):
        photos = self.tmp / "photos"
        photos.mkdir()
        out = self.tmp / "capture"
        with self.assertRaisesRegex(ValueError, "At least 5"):
            ingest.ingest_video(photos, out)
        self.assertFalse(out.exists())

    def test_estimate_dense_scene_height_recovers_floor_to_ceiling_span(self):
        cap = self.tmp / "dense_height_cap"
        (cap / "depth").mkdir(parents=True)
        w, h = 96, 72
        k = np.array([[70.0, 0.0, w / 2.0], [0.0, 70.0, h / 2.0], [0.0, 0.0, 1.0]])
        uu, vv = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
        rays_c = np.stack([(uu - k[0, 2]) / k[0, 0], (vv - k[1, 2]) / k[1, 1], np.ones_like(uu)], axis=-1)
        # Camera at z=1.8 looking horizontally along +X (+Y_cam = -Z_world, so bottom hits z=0 floor, top hits z=3.9 ceiling).
        r_cam = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        views = []
        for i in range(4):
            c = np.array([0.3 * i, 0.0, 1.8])
            rays_w = rays_c @ r_cam.T
            z_dir = rays_w[..., 2]
            t = np.zeros_like(z_dir)
            # Floor at z = 0.0, ceiling at z = 3.9 -> true vertical span = 3.9 m.
            floor_hit = z_dir < -0.15
            ceil_hit = z_dir > 0.15
            t[floor_hit] = (0.0 - c[2]) / z_dir[floor_hit]
            t[ceil_hit] = (3.9 - c[2]) / z_dir[ceil_hit]
            z_cam = np.where((t > 0.3) & (t < 15.0), t, 0.0)
            mm = np.rint(z_cam * 1000.0).clip(0, 65535).astype(np.uint16)
            kf = ingest.Keyframe(f"f{i}.jpg", f"f{i}", float(i), (w, h))
            cv2.imwrite(str(cap / "depth" / f"f{i}.png"), mm)
            pose = np.eye(4)
            pose[:3, :3] = r_cam
            pose[:3, 3] = c
            views.append(ingest.CameraView(kf, (w, h), k, pose, np.arange(1)))
        span = ingest.estimate_dense_scene_height(views, cap)
        self.assertIsNotNone(span)
        self.assertAlmostEqual(span, 3.9, delta=0.08)

        # Without ceiling rays (outdoor scene), must return None.
        cap_out = self.tmp / "outdoor_cap"
        (cap_out / "depth").mkdir(parents=True)
        for i, v in enumerate(views):
            mm = cv2.imread(str(cap / "depth" / f"f{i}.png"), cv2.IMREAD_UNCHANGED)
            mm[: h // 2, :] = 0
            cv2.imwrite(str(cap_out / "depth" / f"f{i}.png"), mm)
        self.assertIsNone(ingest.estimate_dense_scene_height(views, cap_out))

        # A 40 mm depth step on a vertical wall (no ceiling) must NOT masquerade as a ceiling.
        cap_wall = self.tmp / "wall_step_cap"
        (cap_wall / "depth").mkdir(parents=True)
        w2, h2 = 960, 720
        k2 = np.array([[700.0, 0.0, w2 / 2.0], [0.0, 700.0, h2 / 2.0], [0.0, 0.0, 1.0]])
        uu2, vv2 = np.meshgrid(np.arange(w2, dtype=float), np.arange(h2, dtype=float))
        rays2 = np.stack([(uu2 - k2[0, 2]) / k2[0, 0], (vv2 - k2[1, 2]) / k2[1, 1], np.ones_like(uu2)], axis=-1)
        rays_w2 = rays2 @ r_cam.T
        z_dir2 = rays_w2[..., 2]
        x_dir2 = rays_w2[..., 0]
        t_floor = np.where(z_dir2 < -0.05, -1.5 / np.minimum(z_dir2, -1e-6), np.inf)
        wall_d = np.where(vv2 < 300, 4.04, 4.00)
        t_wall = np.where(x_dir2 > 0.1, wall_d / np.maximum(x_dir2, 1e-6), np.inf)
        z_cam2 = np.minimum(t_floor, t_wall)
        z_cam2 = np.where((z_cam2 > 0.3) & (z_cam2 < 12.0), z_cam2, 0.0)
        mm2 = np.rint(z_cam2 * 1000.0).clip(0, 65535).astype(np.uint16)
        v_wall = []
        for i in range(2):
            kf2 = ingest.Keyframe(f"w{i}.jpg", f"w{i}", float(i), (w2, h2))
            cv2.imwrite(str(cap_wall / "depth" / f"w{i}.png"), mm2)
            p2 = np.eye(4)
            p2[:3, :3] = r_cam
            p2[:3, 3] = [0.0, 0.2 * i, 1.5]
            v_wall.append(ingest.CameraView(kf2, (w2, h2), k2, p2, np.arange(1)))
        # Disconnected or V-shaped narrow wall-ledge depth ramps must NOT pool into a fake ceiling.
        for base_wall in (4.0 - 0.5 * (uu2 < 480), 4.0 / (1.0 + np.abs(uu2 - 480) / 1400.0)):
            wall_ramp = base_wall - 0.1 * np.clip((300 - vv2) / 12.0, 0.0, 1.0)
            t_wall_r = np.where(x_dir2 > 0.1, wall_ramp / np.maximum(x_dir2, 1e-6), np.inf)
            z_cam_r = np.minimum(t_floor, t_wall_r)
            z_cam_r = np.where((z_cam_r > 0.3) & (z_cam_r < 12.0), z_cam_r, 0.0)
            mm_r = np.rint(z_cam_r * 1000.0).clip(0, 65535).astype(np.uint16)
            for i in range(2):
                cv2.imwrite(str(cap_wall / "depth" / f"w{i}.png"), mm_r)
            self.assertIsNone(ingest.estimate_dense_scene_height(v_wall, cap_wall))
