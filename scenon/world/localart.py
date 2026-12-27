"""Deterministic concept-art suggestions from color and edge statistics."""
from io import BytesIO
from math import cos, pi, sin
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import direction, reference


def _thumbnail(path):
    try:
        with Image.open(path, formats=("PNG", "JPEG", "WEBP")) as src:
            if src.width * src.height > 64_000_000:
                raise ValueError("Image exceeds 64 MP")
            # Expand indexed transparency before filtering. JPEG thumbnail()
            # can use the decoder's scaled IDCT before allocating full pixels.
            if src.mode == "P" or "transparency" in src.info:
                src = src.convert("RGBA")
            if "A" in src.getbands():
                box = src.getbbox()
                if not box:
                    raise ValueError("Reference image has no visible pixels")
                if box != (0, 0, *src.size):
                    src = src.crop(box)
            src.thumbnail((384, 384), Image.Resampling.BOX)
            if src.mode in ("I", "I;16"):
                src = src.point(lambda v: v / 257).convert("L")
            return ImageOps.exif_transpose(src).convert("RGBA")
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Cannot read concept art image") from exc


def _palette(lab):
    colors = reference._hex(lab)
    if len(colors) < 6:
        # A flat reference gives a hue but no tonal ramp. Keep its paint
        # first and supply related tints and shades for the remaining slots.
        ramp = np.repeat(lab[:1], 6, axis=0)
        ramp[:, 0] = np.linspace(.15, .9, 6)
        ramp = ramp[np.argsort(abs(ramp[:, 0] - lab[0, 0]))]
        colors.extend(reference._hex(reference._fit_gamut(ramp)))
        colors = list(dict.fromkeys(colors))[:6]
    return colors


def _lights(lab, weights):
    levels = lab[:, 0]
    chroma = np.linalg.norm(lab[:, 1:], axis=1)
    key = lab[levels.argmax()]
    fill = np.average(lab, axis=0, weights=weights * (1 - levels) ** 2 + 1e-9)
    glow = lab[(levels * chroma).argmax()]
    lights = np.array([key, fill, glow])
    lights[:, 0] = [.92, .84, .86]
    lights[:, 1:] *= np.array([[.75], [.65], [1.]])
    return reference._hex(reference._fit_gamut(lights))


def _edges(image):
    # Include silhouettes while ignoring RGB stored under transparent pixels.
    values = np.asarray(image.convert("LA"), dtype=np.float32) / 255
    values[:, :, 0] *= values[:, :, 1]
    smooth = cv2.GaussianBlur(values, (7, 7), 1.3)
    x = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=.125)
    y = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=.125)
    power = x*x + y*y
    total = float(power.sum())
    if total < 1e-6:
        return "bevel", 0., 0.
    # The fourth angular moment counts horizontal and vertical lines
    # together, with opposite sign for diagonals. Curves cancel out.
    angle = np.arctan2(y, x)
    aligned = float((power * np.cos(4 * angle)).sum()) / total
    stretch = float((y*y - x*x).sum()) / total
    form = "square" if aligned > .4 else "round" if abs(aligned) < .15 else "bevel"
    fine = float(np.abs(values - smooth).sum(axis=2).mean())
    return form, stretch, fine / (fine + .025)


def _tile(form, stretch, detail):
    """A single open contour, stretched along the prevailing strokes."""
    count = {"square": 4, "bevel": 6, "round": 16}[form]
    span = 22 + 9 * detail
    points = []
    for i in range(count):
        a = (2 * i + 1) * pi / count
        points.append([round(50 + span * (1 + .3 * stretch) * cos(a)),
                       round(50 + span * (1 - .3 * stretch) * sin(a))])
    if form != "round":
        # Leave only a short gap on the longer straight edges.
        points = [[points[0][0], 56], *points, [points[-1][0], 44]]
    tile = [p + q + [3, 0] for p, q in zip(points, points[1:])]
    for p in (points[0], points[-1]):
        tile.append(p + p + [5, 1])
    return tile


def analyze(path: Path) -> dict:
    """Read one local PNG, JPEG or WebP into a reusable art direction."""
    image = _thumbnail(path)
    # Pass only the bounded thumbnail through the existing OKLab reader.
    data = BytesIO()
    image.save(data, format="PNG", compress_level=0)
    lab, weights = reference.swatches(data)
    mean = float(weights @ lab[:, 0])
    spread = float(np.sqrt(weights @ (lab[:, 0] - mean) ** 2))
    form, stretch, detail = _edges(image)
    key, fill, glow = _lights(lab, weights)
    finish = "satin" if spread >= .2 else "matte"
    shape = {"square": "straight", "bevel": "beveled", "round": "rounded"}[form]
    return direction.checked(dict(
        palette=_palette(lab), key=key, fill=fill, glow=glow, form=form,
        energy=round(.75 + .5 * mean, 3), contrast=round(.8 + spread, 3),
        roughness=round(.85 - spread, 3), detail=round(detail, 3),
        tile=_tile(form, stretch, detail),
        rationale=f"Use {shape} edges, a {finish} finish and a {key} key light.",
    ))
