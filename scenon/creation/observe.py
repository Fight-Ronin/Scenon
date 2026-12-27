"""Observe an undistorted video ingest. World coordinates are glTF Y-up.

Pixels are (u, v), with the top-left center at (0, 0). Poses take OpenCV
camera coordinates (right, down, forward) into the world. Depth is axial Z.
All distances inherit ingest's scale assumption, not necessarily metric truth.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from ..core.paths import local_file, local_path
from .depth import backproject, reproject, surface_samples


_Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])


def views(capture, indices, stride=4, transform=None, *, field=None):
    """Sample aligned intrinsics and axial depth, optionally from a fitted field."""
    from .verify import View

    if stride < 1:
        raise ValueError("stride must be positive")
    for i in indices:
        if not 0 <= i < len(capture.frames):
            raise ValueError("Frame outside the capture")
        k = capture.K[i].copy()
        k[:2] /= stride
        pose = capture.poses[i]
        if transform is not None:
            pose = np.asarray(transform) @ pose
        if field is None:
            yield View(str(i), k, pose, capture.depth(i)[::stride, ::stride])
        else:
            from .splat import reference
            shape = tuple((capture.sizes[i, ::-1] + stride - 1) // stride)
            yield reference(field, i, k, pose, shape)[0]


class Capture:
    """Load transforms and optional --keep-sfm observations. Frames are zero-based."""

    def __init__(self, path, *, load_sparse=True):
        self.path = local_path(path)
        self.meta = json.loads(local_file(self.path, "transforms.json").read_text())
        self.frames = self.meta["frames"]
        if self.meta["coordinate_convention"] != "opencv" or not self.frames:
            raise ValueError("Expected a nonempty OpenCV ingest")
        self.poses = _Y_UP @ np.array([f["transform_matrix"] for f in self.frames], float)
        self.K = np.array([[[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]],
                            [0, 0, 1]] for f in self.frames], float)
        self.sizes = np.array([[f["w"], f["h"]] for f in self.frames], int)
        self.xyz = np.empty((0, 3))
        self.rgb = np.empty((0, 3), np.uint8)
        self.tracks = []
        sparse = self.path / "sfm/undistorted/sparse"
        if load_sparse and sparse.is_dir():
            self._sparse(sparse)

    def _sparse(self, sparse):
        import pycolmap
        model = pycolmap.Reconstruction(sparse)
        scale = float(self.meta["provenance"]["scale_applied"])
        lookup = {}
        for i, (frame, pose) in enumerate(zip(self.frames, self.poses)):
            im = model.find_image_with_name(Path(frame["file_path"]).name)
            if im is None or not im.has_pose or im.image_id in lookup:
                raise ValueError(f"Missing or ambiguous SfM image at frame {i}")
            k = im.camera.calibration_matrix()
            k[:2, 2] -= 0.5
            rotation = pose[:3, :3] @ im.cam_from_world().rotation.matrix()
            center = im.projection_center()
            if i == 0:
                rot = rotation
                shift = pose[:3, 3] - scale * (rot @ center)
            if (not np.allclose(rot, rotation, atol=1e-5)
                    or not np.allclose(k, self.K[i])
                    or not np.allclose(scale * (rot @ center) + shift, pose[:3, 3], atol=2e-4)):
                raise ValueError(f"SfM calibration disagrees with frame {i}")
            lookup[im.image_id] = (i, np.array([p.xy for p in im.points2D]) - 0.5)
        xyz, rgb = [], []
        for _, p in sorted(model.points3D.items()):
            if not 0 <= p.error < 4 or p.track.length() < 3 or not np.isfinite(p.xyz).all():
                continue
            track = {lookup[e.image_id][0]: lookup[e.image_id][1][e.point2D_idx]
                     for e in p.track.elements if e.image_id in lookup}
            if len(track) >= 3:
                self.tracks.append(track)
                xyz.append(p.xyz)
                rgb.append(p.color)
        self.xyz = np.asarray(xyz).reshape(-1, 3) @ rot.T * scale + shift
        self.rgb = np.asarray(rgb, np.uint8).reshape(-1, 3)

    def raster_path(self, i, key):
        return local_file(self.path, self.frames[i][key])

    def _read(self, i, key, flags):
        path = self.raster_path(i, key)
        a = cv2.imread(str(path), flags)
        if a is None or tuple(a.shape[:2][::-1]) != tuple(self.sizes[i]):
            raise ValueError(f"Missing or incorrectly sized raster {path}")
        return a

    def image(self, i):
        return self._read(i, "file_path", cv2.IMREAD_COLOR)[:, :, ::-1].copy()

    def depth(self, i):
        """Axial depth in nominal meters. Zero denotes unavailable depth."""
        d = self._read(i, "depth_file_path", cv2.IMREAD_UNCHANGED)
        if d.ndim != 2:
            raise ValueError("Expected single-channel depth")
        return d.astype(np.float32) * float(self.meta["depth_scale"])

    def _camera(self, i, xyz):
        return (np.asarray(xyz) - self.poses[i, :3, 3]) @ self.poses[i, :3, :3]

    def project(self, i, xyz):
        """Project (...,3) to (...,2). Behind-camera pixels are NaN."""
        p = self._camera(i, xyz) @ self.K[i].T
        return p[..., :2] / np.where(p[..., 2:] > 0, p[..., 2:], np.nan)

    def unproject(self, i, uv, z):
        return backproject(self.K[i], self.poses[i], uv, z)

    def _check(self, i, uv):
        p = np.asarray(uv)
        if not (0 <= i < len(self.frames) and p.shape == (2,)
                and (p >= 0).all() and (p < self.sizes[i]).all()):
            raise ValueError("Observation outside the capture")

    def triangulate(self, observations):
        """Least squares ray intersection with geometric diagnostics.

        Reject degenerate or behind-camera fits. For inconsistent picks return
        the residuals, leaving acceptance to the caller's precision requirement.
        """
        if len(observations) < 2:
            raise ValueError("Need at least two different frames")
        for i, p in observations.items():
            self._check(i, p)
        ids = list(observations)
        eyes = self.poses[ids, :3, 3]
        rays = np.array([self.unproject(i, observations[i], 1) for i in ids]) - eyes
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        a = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        if np.linalg.cond(a.sum(axis=0)) > 1e10:
            raise ValueError("Insufficient parallax")
        xyz = np.linalg.solve(a.sum(axis=0), np.einsum("nij,nj->i", a, eyes))
        residuals = [float(np.linalg.norm(self.project(i, xyz) - observations[i])) for i in ids]
        if not np.isfinite(residuals).all():
            raise ValueError("Intersection behind a camera")
        angle = np.degrees(np.arccos(np.clip(np.abs(rays @ rays.T).min(), 0, 1)))
        return dict(xyz=xyz.tolist(), max_parallax_deg=float(angle),
                    error_px=dict(zip(map(str, ids), residuals)), max_error_px=max(residuals))

    def query(self, i, uv, radius=8):
        """Sample depth and nearby distinct landmarks. Never snap to a neighbor.

        Report signed depth disagreement in other frames. Projections are not
        correspondences; a negative residual can indicate occlusion.
        """
        self._check(i, uv)
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Expected nonnegative radius")
        nearby = sorted((float(np.linalg.norm(t[i] - uv)), j)
                        for j, t in enumerate(self.tracks) if i in t)
        neighbors = [dict(id=j, distance_px=r, xyz=self.xyz[j].tolist(),
                          track={str(k): p.tolist() for k, p in self.tracks[j].items()})
                     for r, j in nearby if r <= radius][:8]
        x, y = np.minimum(np.rint(uv).astype(int), self.sizes[i] - 1)
        z = float(self.depth(i)[y, x])
        result = dict(frame=int(i), pixel=[int(x), int(y)], neighbors=neighbors,
                      xyz=None, depth_m=None, median_abs_delta_m=None, projections=[])
        if not z > 0:
            return result
        xyz = self.unproject(i, (x, y), z)
        result.update(xyz=xyz.tolist(), depth_m=z)
        errors = []
        for j in range(len(self.frames)):
            if j == i:
                continue
            p = self.project(j, xyz)
            if not ((p >= 0).all() and (p <= self.sizes[j] - 1).all()):
                continue
            u, v = np.rint(p).astype(int)
            d = self.depth(j)[v, u]
            delta = float(d - self._camera(j, xyz)[2]) if d > 0 else None
            result["projections"].append(dict(frame=j, pixel=p.tolist(), delta_m=delta))
            if delta is not None:
                errors.append(abs(delta))
        if errors:
            result["median_abs_delta_m"] = float(np.median(errors))
        return result

    def export(self, path):
        """Write reference cameras and a colored sparse PLY, never runtime geometry."""
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        poses = [dict(file=f["file_path"], size=self.sizes[i].tolist(),
                      K=self.K[i].tolist(), cam_to_world_cv=self.poses[i].tolist())
                 for i, f in enumerate(self.frames)]
        (out / "poses.json").write_text(json.dumps(poses, allow_nan=False, indent=2) + "\n")
        with (out / "cloud.ply").open("w") as ply:
            ply.write(f"ply\nformat ascii 1.0\nelement vertex {len(self.xyz)}\n"
                      "property float x\nproperty float y\nproperty float z\n"
                      "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for xyz, rgb in zip(self.xyz, self.rgb):
                print(*xyz, *rgb, file=ply)
