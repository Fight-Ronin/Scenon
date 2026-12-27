"""Local reference art supplies a palette and light mood for an editable world."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re

import numpy as np
from PIL import Image

from scenon.style.color import (
    linear_f32_to_srgb_u8, linear_rgb_to_oklab, oklab_to_linear_rgb, srgb_u8_to_linear_f32,
)


def swatches(image: Path) -> tuple[np.ndarray, np.ndarray]:
    """Split the highest-variance group first. Use visible area as weight."""
    try:
        with Image.open(image) as src:
            if src.width * src.height > 40_000_000:
                raise ValueError("Reference image exceeds 40 megapixels")
            size = min(192, src.width), min(192, src.height)
            rgba = np.asarray(src.convert("RGBA").resize(size, Image.Resampling.BOX)).reshape(-1, 4)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Cannot read reference image {image}") from exc
    pixels = rgba[rgba[:, 3] > 0]
    if not len(pixels):
        raise ValueError("Reference image has no visible pixels")
    lab = linear_rgb_to_oklab(srgb_u8_to_linear_f32(pixels[:, :3])).astype(float)
    alpha = pixels[:, 3].astype(float)

    def group(indices):
        weights = alpha[indices]
        center = np.average(lab[indices], axis=0, weights=weights)
        error = ((lab[indices] - center) ** 2 * weights[:, None]).sum(axis=0)
        # Discount negligible variations in near-flat areas, so a large
        # quiet background does not hide a smaller group with several hues.
        return error - weights.sum() * .012 ** 2, indices, center, weights.sum()

    groups = [group(np.arange(len(lab)))]
    while len(groups) < 8:
        index = max(range(len(groups)), key=lambda i: groups[i][0].max())
        error, indices, center, _ = groups[index]
        axis = error.argmax()
        if error[axis] <= 0:
            break
        left = lab[indices, axis] < center[axis]
        groups[index:index + 1] = [group(indices[left]), group(indices[~left])]
    groups.sort(key=lambda g: -g[3])
    return np.array([g[2] for g in groups]), np.array([g[3] for g in groups]) / alpha.sum()


def _hex(lab: np.ndarray) -> list[str]:
    rgb = linear_f32_to_srgb_u8(oklab_to_linear_rgb(lab))
    return ["#" + row.tobytes().hex() for row in rgb]


def _fit_gamut(lab: np.ndarray) -> np.ndarray:
    """Reduce chroma at fixed lightness instead of clipping one channel."""
    lo, hi = np.zeros((len(lab), 1)), np.ones((len(lab), 1))
    candidate = lab.copy()
    for _ in range(10):
        scale = (lo + hi) / 2
        candidate[:, 1:] = lab[:, 1:] * scale
        rgb = oklab_to_linear_rgb(candidate)
        inside = ((rgb > 0) & (rgb < 1)).all(axis=1, keepdims=True)
        lo = np.where(inside, scale, lo)
        hi = np.where(inside, hi, scale)
    candidate[:, 1:] = lab[:, 1:] * lo
    return candidate


def _grade(colors, palette, weights, strength):
    rgb = np.array([list(bytes.fromhex(c[1:])) for c in colors], dtype=np.uint8)
    src = linear_rgb_to_oklab(srgb_u8_to_linear_f32(rgb)).astype(float)
    # Neutrals pick up the prevailing tint at their own lightness. Saturated
    # paints favor related hues, including small accents in the reference.
    light = src[:, 0]
    # Match the reference tonal distribution without flattening the design.
    # A single swatch has hue information but no reliable exposure information.
    order = np.argsort(palette[:, 0])
    levels, mass = palette[order, 0], weights[order]
    knots = np.cumsum(mass) - .5 * mass
    mapped = np.interp(light, knots, levels)
    spread = np.sqrt(weights @ (palette[:, 0] - weights @ palette[:, 0]) ** 2)
    mix = min(.62, spread * 7)
    exposure = (.92 * light + .08 * (weights @ palette[:, 0])) * (1-mix) + mix * mapped
    distance = (exposure[:, None] - palette[:, 0]) / .16
    tone = weights * np.exp(-.5 * distance ** 2)
    chroma = src[:, 1:]
    similarity = (chroma @ palette[:, 1:].T) / .012
    accent = np.clip(np.linalg.norm(chroma, axis=1, keepdims=True) / .15, 0, 1)
    blend = tone ** (1 - .6 * accent) * np.exp(similarity)
    tint = (blend / blend.sum(axis=1, keepdims=True)) @ palette[:, 1:]
    magnitude = np.linalg.norm(tint, axis=1, keepdims=True)
    tint *= np.minimum(1, (.095 + .08 * accent) / np.maximum(magnitude, 1e-8))
    target = src.copy()
    target[:, 1:] = tint * (.77 - .22 * accent) + chroma * (.23 + .22 * accent)
    target[:, 0] = exposure
    return _hex(_fit_gamut(src + strength * (target - src)))


def _light_grade(colors, palette, strength, base):
    """Keep the light sources luminous and pick up small bright accents."""
    chroma = np.linalg.norm(palette[:, 1:], axis=1)
    accents = palette[(chroma > .07) & (palette[:, 0] > .35)]
    if not colors or not strength or len(palette) < 2 or not len(accents):
        return {c: base[c] for c in colors}
    rgb = np.array([list(bytes.fromhex(c[1:])) for c in colors], dtype=np.uint8)
    src = linear_rgb_to_oklab(srgb_u8_to_linear_f32(rgb)).astype(float)
    hue = accents[:, 1:] / np.linalg.norm(accents[:, 1:], axis=1, keepdims=True)
    choice = (src[:, 1:] @ hue.T + .04 * accents[:, 0]).argmax(1)
    target = accents[choice].copy()
    target[:, 0] = .8 * src[:, 0] + .2 * target[:, 0]
    return dict(zip(colors, _hex(_fit_gamut(src + strength * (target - src)))))


def apply_reference(
    room: dict, rig: dict, image: Path, strength: float = 1.0, *, prepared=None,
) -> tuple[dict, dict, dict]:
    """Return independent JSON recipes and a reusable report. No scene inference.

    Only material colors, emission, lamp tint and lamp energy may change.
    Strength zero still reads the reference and reports its visible palette.
    """
    if type(strength) not in (float, int) or not 0 <= strength <= 1:
        raise ValueError("Reference strength must be a number in [0, 1]")
    palette, weights = swatches(image) if prepared is None else prepared
    room, rig = deepcopy(room), deepcopy(rig)
    fields, sources = [], []
    for asset in room["assets"].values():
        fields.extend((part, "color") for part in asset.get("parts", []) if "color" in part)
        colors = asset.get("pattern", {}).get("palette", [])
        fields.extend((colors, index) for index in range(len(colors)))
        if "emission" in asset.get("surface", {}):
            sources.append((asset["surface"], "emission"))
    lights = rig.get("lights", [])
    sources.extend((light, 2) for light in lights)
    paint_count = len(fields)
    fields.extend(sources)
    originals = [obj[key] for obj, key in fields]
    if not all(isinstance(c, str) and re.fullmatch("#?[0-9a-fA-F]{6}", c) for c in originals):
        raise ValueError("Expected six-digit RGB paint, emission or light color")
    keys = ["#" + c.removeprefix("#").lower() for c in originals]
    colors = sorted(set(keys))
    mapped = _grade(colors, palette, weights, strength) if colors and strength else colors
    color_map = dict(zip(colors, mapped))
    light_colors = sorted(set(keys[paint_count:]))
    light_map = _light_grade(light_colors, palette, strength, color_map)
    energy = 1 + strength * .3 * (float(weights @ palette[:, 0]) - .6)
    if strength:
        for index, ((obj, key), original, color) in enumerate(zip(fields, originals, keys)):
            mapping = light_map if index >= paint_count else color_map
            obj[key] = mapping[color] if original.startswith("#") else mapping[color][1:]
        for light in lights:
            light[3] *= energy
    profile = {
        "palette": _hex(palette),
        "weights": weights.tolist(),
        "monochrome": bool(np.max(np.linalg.norm(palette[:, 1:], axis=1)) < .015),
        "strength": strength,
        "light_energy_scale": energy,
        "color_map": color_map,
        "light_map": light_map,
    }
    return room, rig, profile
