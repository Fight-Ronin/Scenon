"""Author paint, surface finish and lamp colors on a copy of a static world."""
from copy import deepcopy
import re

import numpy as np

from scenon.style.color import linear_rgb_to_oklab, srgb_u8_to_linear_f32
from .reference import _fit_gamut, _hex


def _lab(colors):
    if any(not isinstance(c, str) or not re.fullmatch("#?[a-fA-F0-9]{6}", c) for c in colors):
        raise ValueError("Expected six-digit RGB colors")
    rgb = np.array([list(bytes.fromhex(c.removeprefix("#"))) for c in colors], dtype=np.uint8)
    return linear_rgb_to_oklab(srgb_u8_to_linear_f32(rgb)).astype(float)


def _paint(colors, palette, contrast, strength):
    """Map tones monotonically. Reserve unusual hues for already colorful paints."""
    if not colors or not strength:
        return dict(zip(colors, colors))
    src = _lab(colors)
    mass = np.geomspace(1., .18, len(palette))
    mass /= mass.sum()
    order = palette[:, 0].argsort()
    knots = np.cumsum(mass[order]) - .5 * mass[order]
    level = src[:, 0]
    remap = np.interp(level, knots, palette[order, 0])
    # Retain shading even when all swatches have the same lightness.
    middle = mass @ palette[:, 0]
    target = src.copy()
    target[:, 0] = np.clip(.45 * level + .55 * remap + .5 * (contrast - 1) * (level - middle),
                           .15, .96)
    # Match near the palette quantile before restoring source lightness.
    # Otherwise a small pale accent in a dark image can tint an entire wall.
    distance = (remap[:, None] - palette[:, 0]) / .11
    # Smooth selection avoids abrupt bands along an authored color ramp.
    score = np.log(mass) - .5 * distance**2 + src[:, 1:] @ palette[:, 1:].T / .005
    weights = np.exp(score - score.max(axis=1, keepdims=True))
    target[:, 1:] = .95 * ((weights / weights.sum(axis=1, keepdims=True)) @ palette[:, 1:]) + .05 * src[:, 1:]
    tinted = _hex(_fit_gamut(src + strength * (target - src)))
    return dict(zip(colors, tinted))


def _tint(color, tint, strength, *, glow=False):
    """Keep emission below the brightest lamp colors for the engine's 3.6x multiplier."""
    original = _lab([color])
    target = tint.copy()
    if glow:
        target[0] = min(.76, target[0]) * (.45 + .55 * original[0, 0])
    result = _hex(_fit_gamut(original + strength * (target - original)))[0]
    return result if color.startswith("#") else result[1:]


def apply(room, rig, profile):
    """Apply a reference profile without editing geometry, light placement or collision."""
    for name, low, high in (("roughness", 0, 1), ("energy", .4, 1.6),
                            ("contrast", .6, 1.4), ("strength", 0, 1)):
        value = profile.get(name)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"Expected {name} in [{low}, {high}]")
    if not isinstance(profile.get("palette"), list) or not 5 <= len(profile["palette"]) <= 8:
        raise ValueError("Expected 5–8 palette colors, dominant first")
    palette = _lab(profile["palette"])
    key, fill, glow = _lab([profile.get(k) for k in ("key", "fill", "glow")])
    strength, contrast = profile["strength"], profile["contrast"]
    room, rig = deepcopy(room), deepcopy(rig)
    assets = room["assets"]
    parts = [part for a in assets.values() for part in a["parts"] if "color" in part]
    paints = _paint(sorted({p["color"] for p in parts}), palette, contrast, strength)
    report = {"color_map": paints, "surfaces": {}, "lights": {}}
    if not strength:
        return room, rig, report
    for part in parts:
        part["color"] = paints[part["color"]]
    # Broad architectural planes carry the dominant pigment. A bright wall
    # should not consume the small highlight reserved for lamps and trim.
    for name, asset in assets.items():
        source = room["assets"][name]
        if "pitch" in asset or "emission" in asset.get("surface",{}):
            continue
        for i, part in enumerate(asset["parts"]):
            if part["op"] != "box" or sorted(part["size"])[1] < 2:
                continue
            horizontal = part["size"][1] == min(part["size"])
            anchor = palette[int(horizontal)]
            tone = _lab([part["color"]])[0]
            tint = tone + (.74 * strength) * (anchor - tone)
            tint[0] += .055 * strength
            part["color"] = _hex(_fit_gamut(tint[None]))[0]
            report.setdefault("broad_surfaces",{}).setdefault(name,{})[str(i)] = part["color"]
    for name, asset in assets.items():
        surface = asset.setdefault("surface", {})
        before = surface.get("roughness", .85)
        # Limit mirror-like highlights under close point lights while keeping
        # glossy finishes distinct from the room's default matte finish.
        target = .31 + .46 * profile["roughness"] + .22 * before
        surface["roughness"] = round(before + strength * (target - before), 5)
        changes = {"roughness": [before, surface["roughness"]]}
        if "emission" in surface:
            old = surface["emission"]
            surface["emission"] = _tint(old, glow, strength, glow=True)
            changes["emission"] = [old, surface["emission"]]
        report["surfaces"][name] = changes

    lights = rig["lights"]
    shadows = any(light[5] for light in lights)
    strongest = max(lights, key=lambda row: row[3], default=None)
    for light in lights:
        main = light[5] if shadows else light is strongest
        tint, energy = light[2:4]
        light[2] = _tint(tint, key if main else fill, strength)
        scale = profile["energy"] * (1 if main else 1. - .7 * (contrast - 1.))
        light[3] = min(1000., round(energy * (1 + strength * (scale - 1)), 6))
        report["lights"][light[0]] = {
            "role": "key" if main else "fill",
            "color": [tint, light[2]], "energy": [energy, light[3]],
        }
    return room, rig, report
