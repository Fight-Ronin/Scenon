"""Screen stylized RGB proofs for visible defects under a fixed art direction.

Scores are heuristic, comparable across variants with the same palette and
cameras. They cannot assess subject, composition intent or artistic merit.
"""
import re

import cv2
import numpy as np


def _unit(x):
    return float(np.clip(x, 0, 1))


def _lab(rgb):
    # Allow for lighting shifts between paint swatches and shaded materials.
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lab[..., 0] *= .55
    return lab


def _energy(gray, sigma):
    smoothed = cv2.GaussianBlur(gray, (0, 0), sigma)
    dx = cv2.Sobel(smoothed, -1, 1, 0, scale=.25)
    dy = cv2.Sobel(smoothed, -1, 0, 1, scale=.25)
    return dx * dx + dy * dy


def _view(rgb, swatches):
    # Native resolution first so downsampling cannot conceal RGB speckle.
    residual = cv2.absdiff(rgb, cv2.medianBlur(rgb, 3))
    speckle = float(np.any(residual > 35, axis=2).mean())
    h, w = rgb.shape[:2]
    scale = min(1., 512 / max(h, w))
    if scale < 1:
        rgb = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    colors = _lab(rgb[::3, ::3])
    distance = np.full(colors.shape[:2], np.inf, dtype=np.float32)
    for paint in swatches:
        np.minimum(distance, np.sum((colors - paint)**2, axis=2), out=distance)
    match = float(np.exp(-distance / (2 * 18**2)).mean())

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    light = float((gray > .98).mean())
    dark = float((gray < .02).mean())
    span = float(np.ptp(np.percentile(gray, [5, 95])))
    blocks = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    broad = float(np.ptp(np.percentile(blocks, [10, 90])))
    hierarchy = (_unit(span / .6) * _unit(broad / .30)) ** .5

    # A broad ramp survives smoothing. Crisp contours lose energy at the
    # larger scale. Dense fine patterns lose much more than clean outlines.
    fine = _energy(gray, .55)
    density = float((fine > .08**2).mean())
    ratio = float(fine.mean()) / max(float(_energy(gray, 1.6).mean()), 1e-9)
    contour = (_unit(density / .025) * _unit((.55 - density) / .27)
               * _unit((ratio - 1.05) / 1.1) * _unit((6 - ratio) / 2))
    exposure = _unit((.55 - light - dark) / .5)
    clean = _unit((.20 - speckle) / .18)
    score = exposure * clean * (.45 + .55 * match) * (hierarchy * contour)**.5

    tips = []
    if match < .65:
        tips.append("Compare shaded materials and light tints with the target swatches.")
    if light > .10:
        tips.append("Recover detail in the brightest surfaces.")
    if dark > .10:
        tips.append("Lift shadow detail.")
    if span < .40 or broad < .18:
        tips.append("Separate large light and shadow masses at thumbnail size.")
    if density < .025 or ratio < 1.9:
        tips.append("Check soft outlines and increase silhouette contrast.")
    if speckle > .025 or density > .30 or ratio > 4:
        tips.append("Inspect noise, thin lines and competing small textures.")
    return dict(score=score, palette_match=match, hierarchy=hierarchy,
                contour=contour, luma_span=span, block_span=broad,
                near_white=light, near_black=dark, speckle=speckle,
                edge_fraction=density, edge_energy_ratio=ratio, advice=tips)


def evaluate(images, *, palette):
    """Return JSON-ready diagnostics for named HWC uint8 RGB views.

    Supply six-digit sRGB hex swatches, optionally prefixed with '#'.
    The score combines the view mean (75%) and weakest view (25%).
    """
    if not isinstance(images, dict) or not images:
        raise ValueError("Expected a nonempty dictionary of RGB views")
    if (not isinstance(palette, (tuple, list)) or not palette
            or any(not isinstance(p, str) or not re.fullmatch(r"#?[0-9A-Fa-f]{6}", p)
                   for p in palette)):
        raise ValueError("Expected one or more RRGGBB swatches")
    paints = [list(bytes.fromhex(p.lstrip("#"))) for p in palette]
    swatches = _lab(np.array([paints], dtype=np.uint8))[0]
    views = {}
    for name, rgb in images.items():
        if (not isinstance(name, str) or not isinstance(rgb, np.ndarray)
                or rgb.dtype != np.uint8 or rgb.ndim != 3
                or rgb.shape[2] != 3 or not rgb.size):
            raise ValueError(f"Expected a named HWC uint8 RGB image for {name!r}")
        views[name] = _view(rgb, swatches)
    scores = [v["score"] for v in views.values()]
    return dict(score=.75 * sum(scores) / len(scores) + .25 * min(scores),
                views=views, weakest_view=min(views, key=lambda k: views[k]["score"]),
                scope="Visual defect screening only. Review the actual images for artistic quality.")
