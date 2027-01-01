"""Compile local prompts and reference images into portable StyleSpec v1 packs."""
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager, suppress
import errno
from io import BytesIO
import json
import os
from pathlib import Path
import re
from secrets import token_hex
import stat
import sys
from tempfile import TemporaryDirectory
from typing import NamedTuple
import warnings

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..core.atmosphere import ATMOSPHERE_PRESETS
from ..core.glb import bounded_bytes
from ..core.paths import local_file, local_path
from ..core.style_spec import ALLOWED_LIGHTING_KEYS, BASE_STYLE_MATERIALS, _ID as THEME_ID, load_style_spec
from .color import (hex_to_linear_rgb, linear_f32_to_srgb_u8, linear_rgb_to_oklab,
                    oklab_to_linear_rgb, srgb_u8_to_linear_f32)


MAX_SPEC_BYTES = 256 << 10  # Same budget as load_style_spec.


def _lab(color):
    return linear_rgb_to_oklab(hex_to_linear_rgb(color))


def _hex(lab):
    return "#" + linear_f32_to_srgb_u8(oklab_to_linear_rgb(lab)).tobytes().hex()


def _oklab_mix(hex_a, hex_b, t):
    return _hex((1 - t) * _lab(hex_a) + t * _lab(hex_b))


def _ensure_oklab_L(hex_color, lo, hi):
    lab = _lab(hex_color)
    if lo <= lab[0] <= hi:
        return hex_color
    # Leave room for 8-bit rounding. Reduce chroma if gamut clipping moves L.
    lab[0] = np.clip(lab[0], lo + .004, hi - .004)
    for _ in range(20):
        hex_color = _hex(lab)
        if lo <= _lab(hex_color)[0] <= hi:
            return hex_color
        lab[1:] *= .8
    return hex_color


def _ensure_separation(hex_a, hex_b, min_dl):
    """Keep the second (recessed) surface darker than the first."""
    return _ensure_oklab_L(hex_b, .28, _lab(hex_a)[0] - min_dl)


def _pixels(path):
    p = Path(path)
    data = bounded_bytes(local_file(p.parent, p.name), 16 << 20)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
                if max(image.size) > 8192:
                    raise ValueError("Reference dimensions exceed 8192 pixels")
                if image.mode in {"I;16", "I;16L", "I;16B", "I;16N", "I"}:
                    gray = np.asarray(image, dtype=np.float32)
                    if image.mode == "I" and (gray.min() < 0 or gray.max() > 65535):
                        raise ValueError("Grayscale samples outside the unsigned 16-bit range")
                    transparent = image.info.get("transparency")
                    image = Image.fromarray(np.clip(np.rint(gray / 257.0), 0, 255).astype(np.uint8), mode="L")
                    if transparent is not None:
                        image.putalpha(Image.fromarray(np.where(gray == transparent, 0, 255).astype(np.uint8)))
                    image = image.convert("RGBA")
                # Palette and bilevel images otherwise force nearest-neighbor sampling.
                if image.mode in ("1", "P") or "transparency" in image.info:
                    image = image.convert("RGBA")
                image.thumbnail((256, 256), Image.Resampling.LANCZOS)
                rgba = image.convert("RGBA")
                rgb = Image.new("RGB", image.size, "#24262a")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                return linear_rgb_to_oklab(srgb_u8_to_linear_f32(np.asarray(rgb)))
    except (OSError, SyntaxError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise ValueError(f"Invalid PNG, JPEG or WEBP reference: {p.name}") from exc


def _swatches(pixels):
    def distances(center):
        return np.square(pixels - center).sum(axis=1)

    # argmax/argmin choose the first pixel/center on ties.
    centers = [pixels[distances(pixels.mean(axis=0, dtype=float)).argmax()]]
    nearest = distances(centers[0])
    while len(centers) < 8 and nearest.max() > 0:
        centers.append(pixels[nearest.argmax()])
        nearest = np.minimum(nearest, distances(centers[-1]))
    centers = np.array(centers)
    for _ in range(16):
        labels = np.stack([distances(c) for c in centers]).argmin(axis=0)
        updated = np.array([pixels[labels == i].mean(axis=0, dtype=float) if (labels == i).any() else c
                            for i, c in enumerate(centers)])
        if np.array_equal(updated, centers):
            break
        centers = updated

    def order(color):
        light, a, b = _lab(color)
        return light, np.arctan2(b, a), np.hypot(a, b)

    colors = sorted(map(_hex, centers), key=order)
    return [colors[i * len(colors) // 8] for i in range(8)]


_BANDS = {"sky_top": (0, .22), "sky_horizon": (.30, .55), "ground_horizon": (.75, 1)}


def extract_reference_profile(paths: Sequence[str | Path]) -> dict:
    """Return JSON-ready swatches, surface roles, sky bands and OKLab statistics."""
    if not 1 <= len(paths) <= 4:
        raise ValueError("Expected 1 to 4 reference images")
    images = [_pixels(path) for path in paths]
    pixels = np.concatenate([image.reshape(-1, 3) for image in images])
    if len(pixels) > 16384:
        pixels = pixels[np.linspace(0, len(pixels) - 1, 16384, dtype=int)]
    colors = _swatches(pixels)
    ab = np.array([_lab(c)[1:] for c in colors])
    chroma = np.linalg.norm(ab, axis=1)
    ranked = np.argsort(-chroma, kind="stable")
    primary = ranked[0]
    delta = np.linalg.norm(ab - ab[primary], axis=1)
    secondary = next((i for i in ranked if delta[i] >= .045), delta.argmax())
    pop = next((colors[i] for i in reversed(range(8)) if chroma[i] >= .10), colors[-1])
    light, a, b = pixels.mean(axis=0, dtype=float)
    low, high = np.percentile(pixels[:, 0], [15, 85])
    profile = dict(swatches=colors, deep_shadow=colors[0], primary_surface=colors[5],
                   secondary_surface=colors[2], mid_tone=colors[4], light_surface=colors[-1],
                   accent_primary=colors[primary], accent_secondary=colors[secondary], pop=pop,
                   mean_L=float(light), p15_L=float(low), p85_L=float(high), warmth=float(b + .2 * a))
    for key, (lo, hi) in _BANDS.items():
        bands = []
        for image in images:
            start = int(len(image) * lo)
            band = image[start:max(start + 1, round(len(image) * hi))]
            bands.append(band.mean(axis=(0, 1), dtype=float))
        profile[key] = _hex(np.mean(bands, axis=0))
    return profile


class _Archetype(NamedTuple):
    base: str
    mood: str
    preset: str
    shapes: str
    keywords: str
    palette: str


class _Mood(NamedTuple):
    keywords: str
    sun: str
    energy: float
    ambient: float
    sky_limits: tuple[float, float]


# Declaration order breaks ties, preferring specific settings over generic outposts or forests.
_ROLES = ("deep_shadow", "primary_surface", "secondary_surface", "mid_tone", "light_surface",
          "accent_primary", "accent_secondary", "pop", *_BANDS)
_ARCHETYPES = {
    "cyber_neon": _Archetype("endfield", "night", "cyber_rain", "stepped fins and narrow light tracks",
        "cyberpunk|赛博|neon|霓虹|synthwave|vaporwave|blade runner",
        "171632 696fa3 39395c 62578a aebce5 00e5fa ff398d b6ffff 111538 51356e 282340"),
    "arctic_outpost": _Archetype("endfield", "day", "sparks", "insulated ribs and chunky seals",
        "frost|arctic|glacier|ice|snow|frostpunk|冬|雪|冰|polar",
        "293d58 d6edf2 6385a0 8daeba effaff 38bee1 f98648 d8fcff 77acda e6faff a3bfd0"),
    "endfield_tactical": _Archetype("endfield", "day", "sparks", "chamfered panels and recessed pulls",
        "endfield|终末地|tactical|industrial|outpost|orbital|mecha|sci-fi|lab",
        "202d36 bcc7c8 455663 7a898f e2edef 52d9e8 ffb45b b0fbff 739cb9 d9e5e8 919b98"),
    "inazuma_sakura": _Archetype("genshin", "golden", "petals", "sweeping eaves and tapered posts",
        "inazuma|稻妻|sakura|樱花|shrine|神社|torii|kyoto",
        "3d274f f2dada 8e4761 a67999 fff2eb f487b3 975ada ffd3dd 917ac7 ffcace c994ac"),
    "astral_deco": _Archetype("genshin", "night", "dust_motes", "fan motifs and fluted edges",
        "star rail|星铁|astral|art deco|celestial|cosmic|palace|opulent|velvet|marble|fontaine|枫丹",
        "1f2441 bfc4de 474671 6d6e99 f4e8d2 eab966 7283ed ffe4aa 232650 7f78a5 41476a"),
    "gothic_hearth": _Archetype("genshin", "golden", "hearth_embers", "pointed arches and forged straps",
        "medieval|中世纪|tavern|酒馆|gothic|哥特|bloodborne|souls|dungeon|castle|candle|hearth|steampunk|蒸汽朋克|autumn|秋",
        "301f35 c59976 693f35 945b41 fbd697 ffad49 a83741 ffe197 49415b dd895b 684644"),
    "desert_oasis": _Archetype("genshin", "day", "dust_motes", "soft arches and stepped terracotta rims",
        "desert|沙漠|oasis|dune|sumeru|须弥|sandstone|terracotta|mediterranean",
        "523639 f0cb94 b76648 d0915d fff2c8 20b4ac d75838 ffde85 4ebdd9 ffe5b1 d39e67"),
    "ghibli_pastoral": _Archetype("genshin", "day", "fireflies", "rounded joinery and loose clusters of leaves",
        "ghibli|吉卜力|genshin|原神|meadow|solarpunk|cottage|pastoral|forest|spring|liyue|璃月",
        "384159 f4ead2 926640 baa473 fff5db 74b477 68c6cd ffe399 59aee7 ffe9bf bbd499"),
}
_MOODS = {
    "golden": _Mood("golden|sunset|夕阳|落日|amber dusk", "#ffbc74", 1.45, .39, (.42, .84)),
    "night": _Mood("night|夜|midnight|moonlit|月光|twilight|dusk|黄昏|evening", "#b6d5ff", .68, .58, (.18, .48)),
    "day": _Mood("morning|day|白天|dawn|晨光|bright|sunny|noon", "#fff0cf", 1.8, .32, (.65, .96)),
}
_SEASONS = {"golden": "autumn|秋", "day": "spring|春|winter|冬"}
_ACCENTS = {
    "#df2646": "crimson|scarlet|绯红|赤", "#3653cc": "sapphire|cobalt|blue|蓝|royal blue|宝蓝",
    "#16b578": "emerald|jade|翠绿|青绿", "#9850ea": "violet|purple|紫",
    "#ffb43a": "amber|gold|brass|金|琥珀", "#14deea": "cyan|teal|ice blue|sky blue|青|冰蓝|天蓝",
    "#ff98c1": "sakura|pink|rose|樱|粉|pale pink|浅粉", "#fff1cd": "ivory|cream|alabaster|象牙|暖白",
    "#e6a695": "rose gold|玫瑰金",
}
_COLOR_WORDS = {word: color for color, words in _ACCENTS.items() for word in words.split("|")}


def _pattern(word):
    return rf"(?<![a-z0-9]){word}(?![a-z0-9])" if word.isascii() else word


def _score(text, keywords):
    return sum(bool(re.search(_pattern(word), text)) for word in keywords.split("|"))


def _colors(text):
    # Longest alternatives consume the whole phrase, leaving later standalone colors visible.
    pattern = "|".join(map(_pattern, sorted(_COLOR_WORDS, key=len, reverse=True)))
    masked, accents = list(text), []
    for match in re.finditer(pattern, text):
        word = match.group()
        if " " in word or (not word.isascii() and len(word) > 1):
            masked[match.start():match.end()] = " " * len(word)
        accents.append(_COLOR_WORDS[word])
    return "".join(masked), list(dict.fromkeys(accents))


def _archetype(text, profile):
    scores = {k: _score(text, v.keywords) for k, v in _ARCHETYPES.items()}
    if any(scores.values()):
        return max(scores, key=scores.get)
    if profile:
        light, warmth = profile["mean_L"], profile["warmth"]
        if light < .38:
            if warmth > .02:
                return "gothic_hearth"
            return "arctic_outpost" if warmth < -.08 else "endfield_tactical"
        if light < .62:
            return "gothic_hearth" if warmth > .05 else "astral_deco"
    return "ghibli_pastoral"


def _materials(base, colors, name):
    wall, trim, floor = (colors[k] for k in ("primary_surface", "secondary_surface", "mid_tone"))
    accent, detail = colors["accent_primary"], colors["accent_secondary"]
    light = colors["light_surface"]
    foliage = (_oklab_mix("#dca0b8", accent, .12) if name == "inazuma_sakura" and base == "genshin"
               else _oklab_mix("#50865d", accent, .46))
    # Pair equivalent slots across bases so changing renderer preserves the surface hierarchy.
    rows = [
        ("warm_plaster", "modular_panel", wall, 1.05, 0),
        ("oak_planks", "ribbed_deck", floor, .86, .02),
        ("painted_wood", "anodized_slate", trim, .80, .04),
        ("brushed_brass", "brushed_titanium", _ensure_oklab_L(_oklab_mix(light, detail, .28), .78, .96), .48, .14),
        ("hearth_stone", "cast_concrete", _oklab_mix(floor, wall, .45), 1.12, -.05),
        ("woven_rug", "carbon_weave", _ensure_separation(wall, _oklab_mix(floor, detail, .45), .14), 1.18, -.1),
        ("linen_fabric", "technical_polymer", light, 1.02, -.04),
        ("foliage_cluster", "synthetic_moss", foliage, 1.16, -.08),
        ("glazed_ceramic", "ceramic_panel", _oklab_mix(light, accent, .5), .58, .02),
    ]
    materials = {(g if base == "genshin" else e): dict(tint_hex=tint, roughness_scale=r, metallic_bias=m)
                 for g, e, tint, r, m in rows}
    assert materials.keys() == BASE_STYLE_MATERIALS[base]
    return materials


def _lighting(base, mood, colors):
    _, sun, energy, ambient, limits = _MOODS[mood]
    sky = {k: _ensure_oklab_L(colors[k], *limits) for k in _BANDS}
    if mood == "golden":
        sky["sky_horizon"] = _oklab_mix(sky["sky_horizon"], sun, .38)
    shadow = _oklab_mix(colors["deep_shadow"], sky["sky_top"], .42)
    fill = _oklab_mix(sky["sky_horizon"], "#afc7fc", .35)
    lighting = dict(**sky, sun_color=sun, sun_energy=energy, sky_ground=colors["deep_shadow"],
                    ambient=max(.44 if base == "endfield" else .30, min(.80, ambient)),
                    ambient_color=_ensure_oklab_L(fill, .46, .92), shadow_tint=shadow,
                    outline_color=colors["deep_shadow"], bloom_intensity=.24 if mood == "night" else .14,
                    ink=.38 if base == "endfield" else .68)
    assert lighting.keys() <= ALLOWED_LIGHTING_KEYS
    return lighting


def compile_theme(prompt: str = "", refs: Sequence[str | Path] = (), *, base_style="auto",
                  theme_id=None, label=None, mood=None, atmosphere=None) -> dict:
    """Build a v1 document without writing files. Explicit options take precedence."""
    prompt = " ".join((prompt or "").split())
    if not prompt and not refs:
        raise ValueError("Provide --prompt or --ref")
    stem = Path(refs[0]).stem if refs else ""
    if label is None:
        label = (prompt or stem or "Custom theme")[:64]
    if not isinstance(label, str) or not label.strip() or len(label) > 64:
        raise ValueError("Expected a label of 1 to 64 characters")
    if theme_id is None:
        slugs = (re.sub("[^a-z0-9]+", "_", s.lower()).strip("_")[:40] for s in (prompt, label, stem))
        theme_id = next((s for s in slugs if len(s) >= 2), "custom_theme")
    if not isinstance(theme_id, str) or not THEME_ID.fullmatch(theme_id):
        raise ValueError("Invalid theme id")
    text, accents = _colors(prompt.lower())
    profile = extract_reference_profile(refs) if refs else {}
    name = _archetype(text, profile)
    theme = _ARCHETYPES[name]
    if base_style == "auto":
        base_style = theme.base
    if base_style not in BASE_STYLE_MATERIALS:
        raise ValueError("Expected auto, genshin or endfield base_style")
    if mood is None:
        mood = next((k for k, v in _MOODS.items() if _score(text, v.keywords)), None)
    if mood is None:
        mood = next((k for k, words in _SEASONS.items() if _score(text, words)), theme.mood)
    if mood not in _MOODS:
        raise ValueError("Expected day, golden or night mood")
    if atmosphere is None:
        atmosphere = theme.preset
    if atmosphere not in ATMOSPHERE_PRESETS:
        raise ValueError(f"Expected atmosphere preset from {sorted(ATMOSPHERE_PRESETS)}")

    pigments = ["#" + c for c in theme.palette.split()]
    colors = dict(zip(_ROLES, pigments, strict=True))
    if profile:
        colors = {k: _oklab_mix(c, profile[k], .65) for k, c in colors.items()}
    for key, color in zip(("accent_primary", "accent_secondary"), accents):
        colors[key] = _oklab_mix(colors[key], color, .84)
    for key, lo, hi in (("deep_shadow", .17, .31), ("secondary_surface", .37, .50),
                        ("mid_tone", .55, .66), ("primary_surface", .72, .85), ("light_surface", .90, .98),
                        ("accent_primary", .54, .95), ("accent_secondary", .50, .95), ("pop", .75, .98)):
        colors[key] = _ensure_oklab_L(colors[key], lo, hi)
    colors["mid_tone"] = _ensure_separation(colors["primary_surface"], colors["mid_tone"], .13)
    colors["secondary_surface"] = _ensure_separation(colors["mid_tone"], colors["secondary_surface"], .10)
    primary, secondary = colors["accent_primary"], colors["accent_secondary"]
    glow = _oklab_mix(primary, colors["pop"], .12 if accents else .32)
    lighting = _lighting(base_style, mood, colors)
    roles = {k: v for k, v in colors.items() if k not in _BANDS}
    roles.update(glass=lighting["sky_horizon"], leather=colors["secondary_surface"], warning=secondary)
    guidance = (f"Keep the original silhouette. Shape details with {theme.shapes}. "
                f"Build the palette around broad {colors['primary_surface']} planes, "
                f"{colors['mid_tone']} floors and darker {colors['secondary_surface']} trim. "
                f"Pick out hardware in {colors['light_surface']}. Reserve emissive {glow} and {secondary} "
                "for narrow insets at existing fixtures. Leave large surfaces matte and unlit by emission.")
    # Backfill any collisions after mixing and 8-bit rounding.
    palette = list(dict.fromkeys([*roles.values(), glow, *pigments]))[:8]
    return dict(version=1, id=theme_id, label=label, base_style=base_style,
                description=f"{mood.title()} lighting for {name.replace('_', ' ')} with {theme.shapes}.",
                guidance=guidance, palette=palette,
                role_colors=roles, materials=_materials(base_style, colors, name), lighting=lighting,
                emissive=dict(primary_hex=glow, secondary_hex=secondary, strength=1.4 if mood == "night" else .9),
                atmosphere=dict(preset=atmosphere, color=glow, secondary_color=secondary))


def render_theme_preview(spec_doc: dict, *, size: tuple[int, int] = (1024, 600)) -> bytes:
    """Render at a fixed design resolution, then scale the complete sheet."""
    image = Image.new("RGB", (1024, 600), "#11161e")
    draw = ImageDraw.Draw(image)
    muted = "#a7b5c8"

    def text(x, y, value, pt=15, color="#f3f6fb"):
        font = ImageFont.load_default(size=pt)
        if not value.isascii():
            for face in ("STHeiti Medium.ttc", "NotoSansCJK-Regular.ttc", "msyh.ttc"):
                try:
                    font = ImageFont.truetype(face, pt)
                    break
                except OSError:
                    continue
        draw.text((x, y), value, fill=color, font=font)

    doc = spec_doc
    light, emit = doc["lighting"], doc["emissive"]
    mood = next((k for k, v in _MOODS.items() if v.energy == light["sun_energy"]), "custom")
    text(32, 20, "SCENON    /    MATERIAL STUDY", 13, muted)
    text(32, 42, " ".join(doc["label"].split()), 20 if len(doc["label"]) <= 46 else 14)
    text(32, 75, f"{doc['base_style'].upper()}    /    {mood.upper()}    /    {doc['atmosphere']['preset'].upper()}", 14, muted)
    for i, color in enumerate(doc["palette"]):
        x = 32 + i * 960 // len(doc["palette"])
        draw.rectangle((x, 110, 31 + (i + 1) * 960 // len(doc["palette"]), 169), color)
        text(x, 178, color, 14)
    for i, (key, row) in enumerate(doc["materials"].items()):
        x, y = 32 + 324 * (i % 3), 222 + 82 * (i // 3)
        draw.rounded_rectangle((x, y, x + 311, y + 71), 7, "#1e2734")
        draw.rounded_rectangle((x+10, y+10, x+61, y+61), 5, row["tint_hex"])
        text(x+76, y+13, key.replace("_", " ").title(), 17)
        text(x+76, y+39, f"Roughness x{row['roughness_scale']:.2f}    Metal {row['metallic_bias']:+.2f}", 13, muted)
    stops = [light[k] for k in ("sky_top", "sky_horizon", "ambient_color", "sun_color", "shadow_tint")]
    stops.append(emit["primary_hex"])
    strip = Image.fromarray(np.array([[list(bytes.fromhex(c[1:])) for c in stops]], dtype=np.uint8))
    image.paste(strip.resize((960, 48), Image.Resampling.BILINEAR), (32, 490))
    for i, key in enumerate(("Sky", "Horizon", "Ambient", "Sun", "Shadow", "Emissive")):
        text(32 + i*160, 548, key, 14, muted)
    output = BytesIO()
    image.resize(size, Image.Resampling.LANCZOS).save(output, "PNG")
    return output.getvalue()


def _open_child(dfd, part, flags):
    try:
        return os.open(part, flags, dir_fd=dfd)
    except FileNotFoundError:
        with suppress(FileExistsError):
            os.mkdir(part, dir_fd=dfd)
        return os.open(part, flags, dir_fd=dfd)


@contextmanager
def _output_directory(root):
    """Open or create each component relative to its verified parent."""
    flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)
    dfd = os.open(root.anchor, flags)
    try:
        for part in root.parts[1:]:
            try:
                child = _open_child(dfd, part, flags)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(f"Unsafe path component in {root}") from exc
                raise
            os.close(dfd)
            dfd = child
        yield dfd
    finally:
        os.close(dfd)


def _info(dfd, name):
    try:
        info = os.stat(name, dir_fd=dfd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Unsafe path for theme output: {name}")
    return info


def _changed(dfd, name, original):
    current = _info(dfd, name)
    if original is None or current is None:
        return current is not original
    return not os.path.samestat(current, original)


def _snapshot(dfd, name, info, limit):
    if info is None:
        return None, None
    if info.st_size > limit:
        raise ValueError(f"File exceeds byte budget: {name}")
    flags = os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(name, flags, dir_fd=dfd)
    with os.fdopen(fd, "rb") as stream:
        if not os.path.samestat(info, os.fstat(fd)):
            raise ValueError(f"File changed before reading: {name}")
        data = stream.read(info.st_size + 1)
    if len(data) != info.st_size:
        raise ValueError(f"File changed while reading: {name}")
    return data, stat.S_IMODE(info.st_mode)


def _unlink(dfd, name):
    with suppress(FileNotFoundError):
        os.unlink(name, dir_fd=dfd)


def _cleanup_tmp(dfd, tmp):
    with suppress(OSError):
        os.unlink(tmp, dir_fd=dfd)


def _stage(cleanup, dfd, data, mode):
    if data is None:
        return None
    tmp = f".scenon-{token_hex(12)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp, flags, 0o600, dir_fd=dfd)
    cleanup.callback(_cleanup_tmp, dfd, tmp)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            if mode is not None:
                os.fchmod(fd, mode)
    finally:
        os.close(fd)
    return tmp


def _commit(dfd, tmp, target):
    if tmp is None:
        _unlink(dfd, target)
    else:
        os.replace(tmp, target, src_dir_fd=dfd, dst_dir_fd=dfd)


def write_theme_pack(dest: Path | str, doc: dict, *, preview: bool = False,
                     refs: Sequence[str | Path] = ()) -> dict:
    """Validate in isolation before publishing either file into a theme directory."""
    if isinstance(dest, str) and not dest.strip():
        raise ValueError("Destination must not be empty")
    # Keep the lexical path until the descriptor walk, including macOS temp aliases.
    root = Path(dest).absolute()
    if sys.platform == "darwin" and root.parts[1:2] in (("var",), ("tmp",)):
        root = Path("/private", *root.parts[1:])
    if ".." in root.parts:
        raise ValueError(f"Unsafe path component in {root}")
    style, sheet = "style.json", "preview.png"
    references = [local_path(ref) for ref in refs]
    for ref in references:
        if ref in (root / style, root / sheet):
            raise ValueError(f"Reference image conflicts with theme output: {ref}")
    serialized = (json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if len(serialized) > MAX_SPEC_BYTES:
        raise ValueError(f"StyleSpec exceeds byte budget of {MAX_SPEC_BYTES}")
    with TemporaryDirectory() as folder:
        staged = Path(folder) / "style.json"
        staged.write_bytes(serialized)
        spec = load_style_spec(staged)
    data = render_theme_preview(doc) if preview else None
    with _output_directory(root) as dfd, ExitStack() as cleanup:
        style_info, sheet_info = _info(dfd, style), _info(dfd, sheet)
        for ref in references:
            source = ref.stat()
            if any(info and os.path.samestat(source, info) for info in (style_info, sheet_info)):
                raise ValueError(f"Reference image conflicts with theme output: {ref}")
        old_style = _snapshot(dfd, style, style_info, MAX_SPEC_BYTES)
        old_sheet = _snapshot(dfd, sheet, sheet_info, 16 << 20)
        tmp_style = _stage(cleanup, dfd, serialized, old_style[1])
        tmp_sheet = _stage(cleanup, dfd, data, old_sheet[1])
        backup = _stage(cleanup, dfd, *old_style)
        if _changed(dfd, style, style_info) or _changed(dfd, sheet, sheet_info):
            raise ValueError("Theme outputs changed during staging")
        sheet_started = False
        try:
            _commit(dfd, tmp_style, style)
            if preview or sheet_info is not None:
                if _changed(dfd, sheet, sheet_info):
                    raise ValueError("Preview changed during publication")
                sheet_started = True
                _commit(dfd, tmp_sheet, sheet)
        except BaseException:
            if _info(dfd, tmp_style) is not None:
                raise
            _commit(dfd, backup, style)
            if sheet_started and _changed(dfd, sheet, sheet_info):
                _commit(dfd, _stage(cleanup, dfd, *old_sheet), sheet)
            raise
    return dict(path=str(root / style), id=spec.id, base_style=spec.base_style,
                spec_sha256=spec.spec_sha256, preview=str(root / sheet) if preview else None)
