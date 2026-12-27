"""Color conversions shared by World and scan styles."""
from collections.abc import Sequence
from functools import lru_cache
from io import BytesIO
from numbers import Real
import re

import numpy as np
from PIL import Image

from scenon.core.glb import append_bytes, embedded_image, encode_glb, load_glb, srgb_to_linear


def srgb_u8_to_linear_f32(rgb_u8: np.ndarray) -> np.ndarray:
    return np.asarray(srgb_to_linear(np.asarray(rgb_u8, dtype=np.float32)), dtype=np.float32)


def linear_f32_to_srgb_u8(linear: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)
    return np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)


def hex_to_linear_rgb(hex_color: str) -> np.ndarray:
    c = hex_color.lstrip("#")
    srgb_u8 = np.array([int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)], dtype=np.float32)
    return np.asarray(srgb_to_linear(srgb_u8), dtype=np.float32)


def linear_albedo_mean(image: Image.Image) -> np.ndarray:
    """Average decoded texels in linear light without allocating a float image."""
    counts = np.asarray(image.convert("RGB").histogram()).reshape(3, 256)
    return counts @ srgb_to_linear(np.arange(256)) / (image.width * image.height)


def harmonize_base_color(factor, mean, target_hex, *, strength=.95, primary_rgb=None):
    """Move the effective glTF albedo toward a swatch, preserving per-channel brush contrast."""
    _validate([target_hex], strength)
    mean = np.asarray(mean, dtype=float)
    rgb = np.asarray(factor[:3], dtype=float)
    source = linear_rgb_to_oklab(rgb * mean)
    target = linear_rgb_to_oklab(hex_to_linear_rgb(target_hex))
    if primary_rgb is not None:
        # Keep a little of the original light/dark relief around the main finish.
        delta = source[0] - linear_rgb_to_oklab(primary_rgb)[0]
        target[0] = np.clip(target[0] + np.clip(.12 * delta, -.035, .035), 0., 1.)
    desired = oklab_to_linear_rgb(source + strength * (target - source))
    # A factor cannot recover a black texture channel. Keep its original value.
    result = np.divide(desired, mean, out=rgb.copy(), where=mean > 0)
    return [*result.clip(0., 1.).tolist(), factor[3]]


def linear_rgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    """Convert linear sRGB (..., 3) to Björn Ottosson OKLab (..., 3)."""
    c = np.maximum(np.asarray(rgb, dtype=np.float32), 0.0)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_ = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, a, b_], axis=-1).astype(np.float32)


def oklab_to_linear_rgb(lab: np.ndarray) -> np.ndarray:
    """Convert OKLab (..., 3) back to linear sRGB (..., 3) clamped >= 0."""
    return np.clip(_linear(lab), 0., 1.)


def _linear(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b_ = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.stack([r, g, b_], axis=-1).astype(np.float32)


def _validate(palette, strength):
    if isinstance(strength, bool) or not isinstance(strength, Real) or not 0 <= strength <= 1:
        raise ValueError("Expected strength in [0, 1]")
    if (not isinstance(palette, Sequence) or not palette or isinstance(palette, str)
            or any(not isinstance(c, str) or not re.fullmatch("#?[0-9a-fA-F]{6}", c) for c in palette)):
        raise ValueError("Expected a nonempty palette of six-digit hex colors")


def harmonize_texture_oklab(rgba_u8: np.ndarray, palette_hex: Sequence[str], *,
                            strength: float = .35) -> np.ndarray:
    """Pull chroma towards the nearest swatch, compressing only out-of-gamut chroma."""
    _validate(palette_hex, strength)
    if (not isinstance(rgba_u8, np.ndarray) or rgba_u8.dtype != np.uint8 or rgba_u8.ndim != 3
            or rgba_u8.shape[2] != 4 or not rgba_u8.size):
        raise ValueError("Expected a nonempty HxWx4 uint8 image")
    out = rgba_u8.copy()
    if not strength:
        return out
    lab = linear_rgb_to_oklab(srgb_u8_to_linear_f32(rgba_u8[..., :3]))
    ab = lab[..., 1:]
    best = np.full(lab.shape[:2], np.inf)
    nearest = np.empty_like(ab)
    for swatch in linear_rgb_to_oklab([hex_to_linear_rgb(c) for c in palette_hex])[:, 1:]:
        distance = np.square(ab - swatch).sum(-1)
        nearest[distance < best] = swatch
        np.minimum(best, distance, out=best)
    ab += strength * (nearest - ab)
    rgb = _linear(lab)
    outside = ((rgb < 0) | (rgb > 1)).any(-1)
    if outside.any():
        # Bisect along constant-L, constant-hue rays before the final conversion.
        trial = lab[outside]
        chroma = trial[:, 1:].copy()
        low, high = np.zeros(len(trial)), np.ones(len(trial))
        for _ in range(12):
            mid = (low + high) * .5
            trial[:, 1:] = chroma * mid[:, None]
            rgb = _linear(trial)
            ok = ((rgb >= 0) & (rgb <= 1)).all(-1)
            low, high = np.where(ok, mid, low), np.where(ok, high, mid)
        ab[outside] = chroma * low[:, None]
    out[..., :3] = linear_f32_to_srgb_u8(oklab_to_linear_rgb(lab))
    return out


@lru_cache(maxsize=24)
def harmonize_png(data, palette, strength=.35):
    """Cache only immutable encoded tiles, shared between pack and imported materials."""
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
        rgba = np.array(image.convert("RGBA"))
    # Keep the floating-point working set small for native-resolution hero maps.
    rows = max(1, 262144 // rgba.shape[1])
    for start in range(0, len(rgba), rows):
        batch = rgba[start:start+rows]
        batch[:] = harmonize_texture_oklab(batch, palette, strength=strength)
    result = BytesIO()
    Image.fromarray(rgba).save(result, format="PNG", compress_level=2)
    return result.getvalue()


def harmonize_glb_textures(glb_bytes: bytes, palette_hex: Sequence[str], *, strength: float = .35) -> bytes:
    _validate(palette_hex, strength)
    doc, binary = load_glb(glb_bytes)
    color = []
    for mat in doc.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr:
            color.append(pbr["baseColorTexture"])
    if not strength or not color:
        return bytes(glb_bytes)
    processed, clones = {}, {}
    for info in color:
        index = info["index"]
        texture = doc["textures"][index]
        source = texture["source"]
        if source not in processed:
            data = harmonize_png(embedded_image(doc, binary, source), tuple(palette_hex), strength)
            image = doc["images"][source]
            changed = dict(image, bufferView=append_bytes(doc, binary, data), mimeType="image/png")
            changed.pop("uri", None)
            # Extension slots can also reference this image. Leave every original
            # texture and image intact, redirect only the base-color consumers.
            processed[source] = len(doc["images"])
            doc["images"].append(changed)
        if index not in clones:
            clones[index] = len(doc["textures"])
            doc["textures"].append(dict(texture, source=processed[source]))
        info["index"] = clones[index]
    return encode_glb(doc, binary)
