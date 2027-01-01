"""Deterministic text and image inputs shared by creation and restyle providers."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import re
from types import MappingProxyType

import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..adapters import hero_providers
from ..core.style_spec import ExternalStyleSpec
from ..creation.observe import Capture
from .frame import RasterSnapshot, calibration_sha256, raster_sha256


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(map(_freeze, value))
    if isinstance(value, np.ndarray):
        return np.frombuffer(value.tobytes(), value.dtype).reshape(value.shape)
    return value


@dataclass(frozen=True, slots=True)
class _Raster:
    """Serve the same encoded bytes to frame.raster_sha256 and OpenCV."""
    raw: bytes

    def open(self, mode):
        if mode != "rb":
            raise ValueError("Read-only capture")
        return BytesIO(self.raw)


@dataclass(frozen=True, slots=True, eq=False)
class VerifiedCapture(RasterSnapshot):
    """Calibration and encoded RGB-D frames with no reference to live files."""
    meta: MappingProxyType
    sizes: np.ndarray
    K: np.ndarray
    poses: np.ndarray
    _rasters: MappingProxyType

    @property
    def frames(self):
        return self.meta["frames"]

    def raster_path(self, i, key):
        return self._rasters[i][key]

    def _decode(self, i, key, flags):
        raw = self._rasters[i][key].raw
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), flags)
        if arr is None or tuple(arr.shape[:2][::-1]) != tuple(self.sizes[i]):
            raise ValueError(f"Invalid {key} raster at frame {i}")
        return arr

    def image(self, i):
        return self._decode(i, "file_path", cv2.IMREAD_COLOR)[:, :, ::-1].copy()

    def depth(self, i):
        d = self._decode(i, "depth_file_path", cv2.IMREAD_UNCHANGED)
        if d.ndim != 2:
            raise ValueError("Expected single-channel depth")
        return d.astype(np.float32) * float(self.meta["depth_scale"])


MAX_FRAME_BYTES = 32 << 20  # Combined encoded RGB and depth.
MAX_CROP_BYTES = 128 << 20
MAX_CAPTURE_BYTES = 16 << 30


def crop_pixels(obj, capture):
    """Eligible source pixels, shared by verification and crop selection."""
    for anchor in obj.get("lifted_anchors") or ():
        if not isinstance(anchor, dict):
            continue
        i = anchor.get("frame")
        if type(i) is not int or not 0 <= i < len(capture.frames):
            continue
        pixel = anchor.get("pixel")
        if (not isinstance(pixel, (list, tuple)) or len(pixel) != 2
                or any(type(n) not in (int, float) for n in pixel)):
            continue
        w, h = capture.sizes[i]
        if not (0 <= pixel[0] < w and 0 <= pixel[1] < h):
            continue
        x, y = map(int, pixel)
        yield i, x, y


def verified_capture(observation, frames=None, *, objects=None) -> VerifiedCapture | None:
    """Hash the complete capture once, retaining only requested RGB-D pairs."""
    expected = observation.get("calibration_sha256")
    if not isinstance(expected, str) or not expected:
        return None
    try:
        capture = Capture(observation["capture_dir"], load_sparse=False)
        if objects is not None:
            frames = (i for obj in objects for i, _, _ in crop_pixels(obj, capture))
        elif frames is None:
            frames = [0] if len(capture.frames) == 1 else [v["frame"] for v in observation.get("key_views", ())]
        wanted = {i for i in frames if type(i) is int and 0 <= i < len(capture.frames)}
        rasters = {}
        frame_size = total = retained = 0

        def read_digest(i, key, stream):
            nonlocal frame_size, total, retained
            if key == "file_path":
                frame_size = 0
            digest = sha256()
            buffer = BytesIO() if i in wanted else None
            while chunk := stream.read(256 << 10):
                frame_size += len(chunk)
                total += len(chunk)
                if frame_size > MAX_FRAME_BYTES or total > MAX_CAPTURE_BYTES:
                    raise ValueError("Capture exceeds verification byte limit")
                digest.update(chunk)
                if buffer is not None:
                    retained += len(chunk)
                    if retained > MAX_CROP_BYTES:
                        raise ValueError("Crop frames exceed retention limit")
                    buffer.write(chunk)
            if buffer is not None:
                rasters.setdefault(i, {})[key] = _Raster(buffer.getvalue())
            return digest.digest()

        digest = raster_sha256(capture, read_digest=read_digest)
        snapshot = VerifiedCapture(digest, _freeze(capture.meta), _freeze(capture.sizes),
                                   _freeze(capture.K), _freeze(capture.poses), _freeze(rasters))
        return snapshot if calibration_sha256(snapshot) == expected else None
    except Exception:
        return None


def _clean(value, limit):
    text = "".join(c if c.isprintable() else " " for c in value[:limit])
    return " ".join(text.split())


def theme_hero_brief(kind: str, style: str, theme: ExternalStyleSpec | None, *,
                     uid: str | None = None, single_view: bool = False) -> str:
    hint = ""
    if uid and len(uid) <= 48:
        words = re.sub(r"([a-z])([A-Z])", r"\1 \2", uid)
        hint = " ".join(re.findall("[a-zA-Z]+", words)).lower()
    raw_prop = _clean(kind, 40)
    prop = hint if (raw_prop.lower() == "unknown" and hint) else raw_prop
    if theme is None:
        framing = ("single centered isolated three-quarter view on a clean solid light gray studio background, "
                   "no plinth, ground, or background objects, preserving the photographed subject's silhouette and primary color"
                   if single_view else "isolated multiview sheet")
        if style == "endfield":
            return (f"Original industrial sci-fi hard-surface {prop}, {framing}. "
                    "Clean chamfered panels, dark anodized frame, matte PBR, textured static GLB in metres. "
                    "Declare asset.extras up +Y and front -Z.")
        return (f"Original hand-painted {prop}, {framing}. "
                "Textured static GLB in metres. Declare asset.extras up +Y and front -Z.")

    if hint and hint != prop.lower():
        prop += f" ({hint})"
    palette = " ".join(_clean(color, 7) for color in theme.palette[:8])
    if single_view:
        lead = (f"Hand-painted {_clean(theme.label, 64)} ({_clean(theme.id, 40)}) stylized {prop}. "
                "Preserve the photographed subject's exact iconic silhouette, proportions, and primary hero color. "
                "Isolate ONLY this single object in one centered three-quarter studio view on a clean solid light gray "
                "background with no plinth, ground, grass, walls, or background objects. "
                f"Harmonize shading with theme palette {palette}. ")
    else:
        lead = (f"Original {prop} for {_clean(theme.label, 64)} ({_clean(theme.id, 40)}). "
                "Redesign its silhouette, supports and joinery for this genre. Keep function and overall proportions. "
                "Show one isolated object in matching front, side and three-quarter views. "
                f"Use the palette {palette}. ")
    requirements = " Deliver a textured static PBR GLB in metres. Declare asset.extras up +Y, front -Z."
    notes = _clean(theme.description, 350) + " " + _clean(theme.guidance, 800)
    return lead + notes[:1200 - len(lead) - len(requirements)].strip() + requirements


_NON_FOCAL_TOKENS = frozenset({
    "facade", "building", "house", "walkway", "sidewalk", "plinth", "awning", "canopy",
    "hedge", "shrub", "bush", "tree", "trees", "lawn", "grass", "ground", "patio",
    "terrace", "fence", "gate", "pillar", "column",
})
_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|\d+")


def is_non_focal_uid(uid: str, semantic: str | None = None) -> bool:
    """Return True for exterior architecture, terrain, or foliage tokens (word-aware)."""
    tokens = {t.lower() for t in _TOKEN_RE.findall(uid)}
    if tokens & _NON_FOCAL_TOKENS:
        return True
    return isinstance(semantic, str) and semantic.lower() in _NON_FOCAL_TOKENS


def render_mesh_concept(mesh, *, size: int = 512) -> bytes:
    """Orthographic Y-up view. Paint far faces first on a supersampled neutral canvas."""
    if type(size) is not int or not 1 <= size <= hero_providers.MAX_IMAGE_EDGE:
        raise ValueError("Invalid concept image size")
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces)
    if not len(faces) or not np.isfinite(vertices).all():
        raise ValueError("Invalid concept mesh")
    eye = np.array([.72, .55, -1.])
    eye /= np.linalg.norm(eye)
    right = np.cross([0., 1., 0.], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    projected = (vertices - vertices.mean(0)) @ np.stack([right, -up, eye]).T
    xy = projected[:, :2]
    span = np.ptp(xy, axis=0).max()
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Collapsed concept mesh")
    edge = 2 * size
    xy = (xy - (xy.min(0) + xy.max(0)) / 2) * (.86 * edge / span) + edge / 2

    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    normals[normals @ eye < 0] *= -1
    light = .65 * eye + .7 * up - .45 * right
    diffuse = np.clip(normals @ (light / np.linalg.norm(light)), 0, 1)
    shades = np.rint((.38 + .62 * diffuse[:, None]) * [193, 202, 211]).astype(int)
    canvas = Image.new("RGB", (edge, edge), "#f2f2f2")
    draw = ImageDraw.Draw(canvas)
    depth = projected[faces, 2].mean(axis=1)
    for i in np.argsort(depth, kind="stable"):
        draw.polygon(xy[faces[i]].ravel().tolist(), fill=tuple(shades[i].tolist()))
    output = BytesIO()
    canvas.resize((size, size), Image.Resampling.LANCZOS).save(output, "PNG")
    if output.tell() > hero_providers.MAX_BYTES:
        raise ValueError("Oversized concept image")
    return output.getvalue()
