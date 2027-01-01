"""Contract tests for local StyleSpec compilation, publication and command discovery."""
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from scenon.cli import main
from scenon.core.atmosphere import ATMOSPHERE_PRESETS
from scenon.core.style_spec import (ALLOWED_LIGHTING_KEYS, BASE_STYLE_MATERIALS, THEME_ROOT,
                                    list_builtin_themes, load_style_spec)
from scenon.create.looks import resolve_theme
from scenon.style.color import hex_to_linear_rgb, linear_rgb_to_oklab
from scenon.style.theme_compiler import (compile_theme, extract_reference_profile, render_theme_preview,
                                          write_theme_pack)


ROOT = Path(__file__).resolve().parents[2]
ARCHETYPES = [
    ("endfield_tactical", "Endfield tactical outpost", "终末地实验室", "endfield", "sparks"),
    ("cyber_neon", "CYBERPUNK neon", "赛博霓虹", "endfield", "cyber_rain"),
    ("arctic_outpost", "arctic outpost", "雪地冰川", "endfield", "sparks"),
    ("inazuma_sakura", "sakura shrine", "稻妻神社", "genshin", "petals"),
    ("astral_deco", "Star Rail art deco", "星铁枫丹", "genshin", "dust_motes"),
    ("ghibli_pastoral", "Ghibli meadow", "吉卜力森林", "genshin", "fireflies"),
    ("gothic_hearth", "medieval tavern", "哥特酒馆", "genshin", "hearth_embers"),
    ("desert_oasis", "Sumeru oasis", "须弥沙漠", "genshin", "dust_motes"),
]


def _lab(color):
    return linear_rgb_to_oklab(hex_to_linear_rgb(color))


def _image(path, color, size=(23, 19)):
    Image.new("RGB", size, color).save(path)
    return path


def _check_doc(doc, base):
    assert doc["version"] == 1
    assert doc["base_style"] == base
    assert re.fullmatch("[a-z0-9][a-z0-9_-]{1,39}", doc["id"])
    assert 1 <= len(doc["label"]) <= 64
    assert 0 < len(doc["description"]) <= 500
    assert 0 < len(doc["guidance"]) <= 2000
    assert all(word in doc["guidance"].lower() for word in ("silhouette", "palette", "emissive", "trim"))
    assert 6 <= len(set(doc["palette"])) == len(doc["palette"]) <= 8
    assert all(re.fullmatch("#[0-9a-f]{6}", c) for c in doc["palette"])
    assert doc["atmosphere"]["preset"] in ATMOSPHERE_PRESETS
    lighting = doc["lighting"]
    assert lighting.keys() <= ALLOWED_LIGHTING_KEYS
    assert (.44 if base == "endfield" else .30) <= lighting["ambient"] <= .8
    assert _lab(lighting["ambient_color"])[0] >= .46
    assert 0 <= lighting["sun_energy"] <= 2.2
    assert 0 <= lighting["bloom_intensity"] <= 1
    assert 0 <= lighting["ink"] <= 2
    materials = doc["materials"]
    assert materials.keys() == BASE_STYLE_MATERIALS[base]
    for row in materials.values():
        assert .35 <= row["roughness_scale"] <= 1.3
        assert -.2 <= row["metallic_bias"] <= .25
    slots = (("warm_plaster", "oak_planks", "painted_wood", "brushed_brass", "woven_rug")
             if base == "genshin" else
             ("modular_panel", "ribbed_deck", "anodized_slate", "brushed_titanium", "carbon_weave"))
    wall, floor, trim, hardware, rug = [_lab(materials[key]["tint_hex"])[0] for key in slots]
    assert wall - floor >= .12 and floor - trim >= .09 and wall - rug >= .13
    assert hardware - trim >= .25


@pytest.mark.parametrize("name,en,zh,base,preset", ARCHETYPES)
def test_bilingual_archetypes_and_night_contrast(tmp_path, name, en, zh, base, preset):
    for prompt in (en, zh):
        doc = compile_theme(prompt)
        assert name.replace("_", " ") in doc["description"]
        assert doc["atmosphere"]["preset"] == preset
        _check_doc(doc, base)
        assert doc == compile_theme(prompt)
        result = write_theme_pack(tmp_path, doc)
        spec = load_style_spec(tmp_path / "style.json")
        assert spec.id == doc["id"] and spec.spec_sha256 == result["spec_sha256"]
        assert set(spec.materials) == BASE_STYLE_MATERIALS[base]
        assert result["preview"] is None and not (tmp_path / "preview.png").exists()
    black = _image(tmp_path / "black.png", "black")
    for renderer in BASE_STYLE_MATERIALS:
        doc = compile_theme(en, [black], base_style=renderer, mood="night")
        _check_doc(doc, renderer)
        assert load_style_spec(write_theme_pack(tmp_path, doc)["path"]).base_style == renderer


def test_scoring_boundaries_slugs_and_precedence(tmp_path):
    assert "arctic outpost" in compile_theme("snow polar lab")["description"]
    assert "cyber neon" in compile_theme("neon lab")["description"]
    assert "ghibli pastoral" in compile_theme("lattice collaboration")["description"]
    assert compile_theme("   New   Garden!! ")["id"] == "new_garden"
    assert compile_theme("雪")["id"] == "custom_theme"
    assert compile_theme("雪", label="Frost station")["id"] == "frost_station"
    assert compile_theme("晴", [_image(tmp_path / "New Pier.png", "black")])["id"] == "new_pier"
    long = compile_theme("garden " * 500)
    _check_doc(long, "genshin")
    doc = compile_theme("cyberpunk night", theme_id="my-garden_01", label="晴", mood="day",
                        base_style="genshin", atmosphere="petals")
    assert (doc["id"], doc["label"], doc["base_style"]) == ("my-garden_01", "晴", "genshin")
    assert doc["atmosphere"]["preset"] == "petals"
    assert doc["lighting"] == compile_theme("cyberpunk day", base_style="genshin")["lighting"]
    assert not (tmp_path / "style.json").exists()


@pytest.mark.parametrize("bad", [
    {"theme_id": "X"}, {"theme_id": "x"}, {"theme_id": "a" * 41}, {"theme_id": "../unsafe"},
    {"theme_id": ""}, {"label": " \n "}, {"label": "x" * 65}, {"base_style": "voxel"},
    {"mood": "dawn"}, {"mood": ""}, {"atmosphere": "unknown"}, {"atmosphere": ""},
])
def test_invalid_options(bad):
    with pytest.raises(ValueError):
        compile_theme("meadow", **bad)


@pytest.mark.parametrize("mood,words", [
    ("day", ("morning", "晨光", "sunny", "noon")),
    ("golden", ("sunset", "落日", "夕阳", "amber dusk", "autumn")),
    ("night", ("twilight", "月光", "黄昏", "night", "dusk")),
])
def test_mood_words_and_overrides(mood, words):
    for word in words:
        prompt = f"cyberpunk neon {word}"
        assert compile_theme(prompt)["lighting"] == compile_theme(prompt, mood=mood)["lighting"]
    assert compile_theme("forest", mood="night")["lighting"]["sun_energy"] < (
        compile_theme("forest", mood="golden")["lighting"]["sun_energy"]
    ) < compile_theme("forest", mood="day")["lighting"]["sun_energy"]


@pytest.mark.parametrize("prompt", ["art deco", "art deco ice blue", "art deco 冰蓝"])
def test_color_phrases_preserve_art_deco(prompt):
    doc = compile_theme(prompt)
    assert doc["base_style"] == "genshin" and "astral deco" in doc["description"]
    if prompt != "art deco":
        assert doc["role_colors"] == compile_theme("art deco cyan")["role_colors"]


@pytest.mark.parametrize("prompt,expected", [
    ("冰蓝和蓝色", "cyan sapphire"), ("ice blue and blue", "cyan sapphire"),
    ("sky blue royal blue", "天蓝 宝蓝"), ("rose gold pale pink", "玫瑰金 浅粉"),
])
def test_compound_and_independent_accents(prompt, expected):
    roles = compile_theme(prompt)["role_colors"]
    assert roles == compile_theme(expected)["role_colors"]
    assert roles["accent_secondary"] != compile_theme("meadow")["role_colors"]["accent_secondary"]


@pytest.mark.parametrize("prompt,mood", [
    ("autumn night", "night"), ("秋夜", "night"), ("稻妻神社白天", "day"),
    ("spring sunset", "golden"), ("冬日月光", "night"),
])
def test_time_of_day_overrides_season_and_archetype(prompt, mood):
    assert compile_theme(prompt)["lighting"] == compile_theme(prompt, mood=mood)["lighting"]


def test_sakura_foliage_is_blush_and_lighter_than_wood():
    materials = compile_theme("稻妻神社 twilight")["materials"]
    tint = materials["foliage_cluster"]["tint_hex"]
    red, green, blue = bytes.fromhex(tint[1:])
    assert red > blue > green and red - green > 35
    assert np.linalg.norm(_lab(tint) - _lab("#dca0b8")) < .06
    assert _lab(tint)[0] - _lab(materials["painted_wood"]["tint_hex"])[0] > .2


@pytest.mark.parametrize("en,zh,target", [
    ("crimson", "绯红", "#df2646"), ("cobalt", "蓝", "#3653cc"),
    ("jade", "青绿", "#16b578"), ("purple", "紫", "#9850ea"),
    ("gold", "琥珀", "#ffb43a"), ("ice blue", "冰蓝", "#14deea"),
    ("pink", "粉", "#ff98c1"), ("cream", "象牙", "#fff1cd"),
])
def test_color_modifiers_override_reference(tmp_path, en, zh, target):
    refs = [_image(tmp_path / "neutral.png", "#736d69")]
    neutral = compile_theme("cyberpunk neon", refs)
    for word in (en, zh):
        result = compile_theme(f"cyberpunk neon {word}", refs)
        for key, slot in [("role_colors", "accent_primary"), ("emissive", "primary_hex")]:
            before = np.linalg.norm(_lab(neutral[key][slot]) - _lab(target))
            after = np.linalg.norm(_lab(result[key][slot]) - _lab(target))
            assert after < before
    pair = compile_theme("crimson and jade", refs)
    assert pair["role_colors"]["accent_secondary"] == pair["emissive"]["secondary_hex"]
    assert _lab(pair["emissive"]["secondary_hex"])[1] < 0


def test_reference_formats_determinism_and_swatches(tmp_path):
    y, x = np.indices((315, 450))
    pixels = np.stack((x % 256, y % 256, (x + y) % 256), axis=2).astype("uint8")
    refs = []
    for suffix in ("png", "jpg", "webp"):
        path = tmp_path / f"gradient.{suffix}"
        Image.fromarray(pixels).save(path)
        assert len(set(extract_reference_profile([path])["swatches"])) == 8
        refs.append(path)
    profile = extract_reference_profile(refs)
    assert json.dumps(profile).encode() == json.dumps(extract_reference_profile(refs)).encode()
    assert json.dumps(compile_theme(refs=refs)) == json.dumps(compile_theme(refs=refs))
    swatches = profile["swatches"]
    labs = np.array([_lab(c) for c in swatches])
    chroma = np.linalg.norm(labs[:, 1:], axis=1)
    assert np.all(np.diff(labs[:, 0]) >= 0)
    assert profile["deep_shadow"] == swatches[0] and profile["light_surface"] == swatches[-1]
    assert profile["accent_primary"] == swatches[chroma.argmax()]
    assert np.linalg.norm(_lab(profile["accent_secondary"])[1:] - labs[chroma.argmax(), 1:]) >= .045
    assert profile["pop"] == swatches[np.flatnonzero(chroma >= .1)[-1]]
    assert 0 < profile["p15_L"] < profile["mean_L"] < profile["p85_L"] < 1


def test_spatial_bands_transparency_and_padding(tmp_path):
    im = Image.new("RGBA", (100, 100), (255, 255, 255, 0))
    im.paste("#f08020", (0, 30, 100, 55))
    im.paste("#0080f0", (0, 75, 100, 100))
    im.save(tmp_path / "bands.png")
    profile = extract_reference_profile([tmp_path / "bands.png"])
    assert profile["sky_top"] == "#24262a"
    assert profile["sky_horizon"] == "#f08020"
    assert profile["ground_horizon"] == "#0080f0"
    assert len(set(profile["swatches"])) == 3
    tiny = _image(tmp_path / "single.png", "#ff2288", (1, 1))
    mono = extract_reference_profile([tiny] * 4)
    assert mono["swatches"] == ["#ff2288"] * 8
    assert mono["sky_top"] == mono["sky_horizon"] == mono["ground_horizon"] == "#ff2288"


@pytest.mark.parametrize("sample,expected", [
    (0, "#000000"), (16384, "#404040"), (32768, "#808080"), (65535, "#ffffff"),
])
def test_grayscale_16bit_png_scales_before_thumbnail(tmp_path, sample, expected):
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((16, 512), sample, dtype=np.uint16)).save(path)
    assert extract_reference_profile([path])["swatches"] == [expected] * 8


@pytest.mark.parametrize("sample", [-1, 65536])
def test_reject_out_of_range_integer_grayscale(tmp_path, monkeypatch, sample):
    path = _image(tmp_path / "gray.png", "black")
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: Image.new("I", (2, 2), sample))
    with pytest.raises(ValueError, match="unsigned 16-bit"):
        extract_reference_profile([path])


def test_indexed_image_uses_filtered_downsampling(tmp_path):
    # Alternating one-pixel stripes would collapse to a single extreme under nearest-neighbor.
    stripes = np.tile(np.array([0, 255], dtype="uint8"), (16, 256))
    path = tmp_path / "indexed.png"
    Image.fromarray(stripes).convert("P").save(path)
    profile = extract_reference_profile([path])
    assert .55 < profile["mean_L"] < .65


def test_reference_fusion_and_auto_base(tmp_path):
    warm = _image(tmp_path / "warm.png", "#e15928")
    cool = _image(tmp_path / "cool.png", "#2281de")
    assert extract_reference_profile([warm])["warmth"] > .10
    assert extract_reference_profile([cool])["warmth"] < -.10
    a, b = (compile_theme("meadow", [path]) for path in (warm, cool))
    for doc in (a, b):
        _check_doc(doc, "genshin")
    assert np.mean([np.linalg.norm(_lab(x) - _lab(y)) for x, y in zip(a["palette"], b["palette"])]) > .1
    for band in ("sky_top", "sky_horizon", "ground_horizon"):
        assert _lab(a["lighting"][band])[2] - _lab(b["lighting"][band])[2] > .12
    for slot in ("warm_plaster", "oak_planks"):
        assert _lab(a["materials"][slot]["tint_hex"])[2] - _lab(b["materials"][slot]["tint_hex"])[2] > .12
    for color, base in (("#112030", "endfield"), ("#511800", "genshin"), ("#bbbbbb", "genshin")):
        path = _image(tmp_path / "palette.png", color)
        doc = compile_theme(refs=[path])
        _check_doc(doc, base)
        assert doc["id"] == "palette"


def test_reject_unsafe_or_invalid_references(tmp_path, monkeypatch):
    good = _image(tmp_path / "good.png", "#acbdef")
    link = tmp_path / "link.png"
    link.symlink_to(good)
    folder = tmp_path / "sub"
    folder.mkdir()
    indirect = tmp_path / "indirect"
    indirect.symlink_to(tmp_path, target_is_directory=True)
    corrupt = tmp_path / "broken.png"
    corrupt.write_bytes(b"broken")
    oversized = tmp_path / "huge.png"
    with oversized.open("wb") as stream:
        stream.truncate((16 << 20) + 1)
    with pytest.raises(ValueError, match="byte budget"):
        extract_reference_profile([oversized])
    too_wide = _image(tmp_path / "wide.png", "white", (8193, 1))
    gif = _image(tmp_path / "animation.gif", "white")
    for path in (link, folder, indirect / good.name, folder / ".." / good.name,
                 corrupt, too_wide, gif, tmp_path / "missing.png"):
        with pytest.raises(ValueError):
            extract_reference_profile([path])
    for paths in ([], [good] * 5):
        with pytest.raises(ValueError, match="1 to 4"):
            extract_reference_profile(paths)
    for limit in (10, 300):  # Pillow bomb error and warning thresholds
        monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", limit)
        with pytest.raises(ValueError):
            extract_reference_profile([good])


def test_preview_and_atomic_replacement(tmp_path):
    dest = tmp_path / "packs" / "sky"
    doc = compile_theme("星铁 天穹宫殿")
    result = write_theme_pack(dest, doc, preview=True)
    style, sheet = dest / "style.json", dest / "preview.png"
    base, spec = resolve_theme(None, dest, infer=None)
    assert result == dict(id=spec.id, path=str(style.resolve()), preview=str(sheet.resolve()),
                          base_style=base, spec_sha256=spec.spec_sha256)
    assert json.loads(style.read_bytes()) == doc
    assert sheet.read_bytes() == render_theme_preview(doc)
    with Image.open(sheet) as image:
        assert image.format == "PNG" and image.size == (1024, 600)
        image.load()
        colors = {color for _, color in image.getcolors(maxcolors=image.width * image.height)}
        for color in doc["palette"] + [row["tint_hex"] for row in doc["materials"].values()]:
            assert tuple(bytes.fromhex(color[1:])) in colors
    with Image.open(BytesIO(render_theme_preview(doc, size=(512, 300)))) as small:
        assert small.size == (512, 300)
        small.verify()
    style.chmod(0o640)
    sheet.chmod(0o600)
    # Hard links retain the old inode only if publishing replaces the destination.
    originals = {}
    for path in (style, sheet):
        old = tmp_path / path.name
        os.link(path, old)
        originals[old] = path.read_bytes()
    new = write_theme_pack(dest, compile_theme("industrial lab"), preview=True)
    for old, data in originals.items():
        target = dest / old.name
        assert old.read_bytes() == data != target.read_bytes()
        assert stat.S_IMODE(target.stat().st_mode) == stat.S_IMODE(old.stat().st_mode)
    assert {style, sheet} == set(dest.iterdir())
    assert new["spec_sha256"] != result["spec_sha256"]
    assert load_style_spec(dest).spec_sha256 == new["spec_sha256"]


@pytest.mark.skipif(not hasattr(os, "fchmod"), reason="Requires descriptor-based chmod")
def test_staging_flushes_privately_before_preserving_modes(tmp_path, monkeypatch):
    style, sheet = tmp_path / "style.json", tmp_path / "preview.png"
    style.write_bytes(b"old style")
    sheet.write_bytes(b"old sheet")
    style.chmod(0o640)
    sheet.chmod(0o644)
    fchmod = os.fchmod
    observed = set()

    def fail_sheet_mode(fd, mode):
        info = os.fstat(fd)
        assert stat.S_IMODE(info.st_mode) == 0o600 and info.st_size > 0
        observed.add(mode)
        if mode == 0o644:
            raise PermissionError("preview mode")
        fchmod(fd, mode)

    monkeypatch.setattr(os, "fchmod", fail_sheet_mode)
    with pytest.raises(PermissionError, match="preview mode"):
        write_theme_pack(tmp_path, compile_theme("garden"), preview=True)
    assert observed == {0o640, 0o644}
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == {style: b"old style", sheet: b"old sheet"}


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("after_replace", [False, True])
@pytest.mark.parametrize("target", ["style.json", "preview.png"])
def test_replace_failure_restores_pack(tmp_path, monkeypatch, existing, after_replace, target):
    style, sheet = tmp_path / "style.json", tmp_path / "preview.png"
    if existing:
        write_theme_pack(tmp_path, compile_theme("lab"), preview=True)
        style.chmod(0o640)
        sheet.chmod(0o644)

    def snapshot():
        return {p.name: (p.read_bytes(), stat.S_IMODE(p.stat().st_mode)) for p in tmp_path.iterdir()}

    before = snapshot()
    replace = os.replace
    failed = False

    def fail_replace(src, dst, **kwargs):
        nonlocal failed
        assert kwargs["src_dir_fd"] == kwargs["dst_dir_fd"]
        assert os.path.samestat(os.fstat(kwargs["dst_dir_fd"]), tmp_path.stat())
        if dst == target and not failed:
            failed = True
            if dst == sheet.name:
                assert json.loads(style.read_bytes())["id"] == "garden"
            if after_replace:
                replace(src, dst, **kwargs)
            raise OSError("replacement failure")
        replace(src, dst, **kwargs)

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failure"):
        write_theme_pack(tmp_path, compile_theme("garden"), preview=True)
    assert snapshot() == before


def test_backup_unlink_failure_keeps_published_pack(tmp_path, monkeypatch):
    write_theme_pack(tmp_path, compile_theme("lab"), preview=True)
    style, sheet = tmp_path / "style.json", tmp_path / "preview.png"
    old_style = style.read_bytes()
    unlink = os.unlink
    failed = False

    def fail_backup_unlink(path, *args, **kwargs):
        nonlocal failed
        if str(path).endswith(".tmp") and (tmp_path / path).exists():
            assert os.path.samestat(os.fstat(kwargs["dir_fd"]), tmp_path.stat())
            assert (tmp_path / path).read_bytes() == old_style
            failed = True
            raise PermissionError("cannot delete backup")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", fail_backup_unlink)
    doc = compile_theme("garden")
    result = write_theme_pack(tmp_path, doc, preview=True)
    assert failed
    assert result["id"] == doc["id"]
    assert json.loads(style.read_bytes()) == doc
    assert sheet.read_bytes() == render_theme_preview(doc)


def test_stale_preview_unlink_failure_restores_pack(tmp_path, monkeypatch):
    write_theme_pack(tmp_path, compile_theme("lab"), preview=True)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    unlink = os.unlink

    def fail_unlink(path, *args, **kwargs):
        if path == "preview.png":
            assert os.path.samestat(os.fstat(kwargs["dir_fd"]), tmp_path.stat())
            raise PermissionError("cannot delete preview")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", fail_unlink)
    with pytest.raises(PermissionError, match="cannot delete preview"):
        write_theme_pack(tmp_path, compile_theme("garden"))
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("name,limit", [("style.json", 256 << 10), ("preview.png", 16 << 20)])
def test_oversize_snapshot_aborts_before_publication(tmp_path, name, limit):
    path = tmp_path / name
    with path.open("wb") as stream:
        stream.truncate(limit + 1)
    with pytest.raises(ValueError, match="byte budget"):
        write_theme_pack(tmp_path, compile_theme("garden"))
    assert list(tmp_path.iterdir()) == [path] and path.stat().st_size == limit + 1


def test_oversize_utf8_rejected_before_validation_file(tmp_path, monkeypatch):
    doc = compile_theme("garden")
    doc["description"] = "雪" * 90000
    monkeypatch.setattr("scenon.style.theme_compiler.TemporaryDirectory",
                        lambda: pytest.fail("Created a validation directory for an oversized spec"))
    with pytest.raises(ValueError, match="byte budget"):
        write_theme_pack(tmp_path, doc)
    assert not list(tmp_path.iterdir())


def test_invalid_pack_leaves_no_partial_files(tmp_path):
    dest = tmp_path / "child" / "theme"
    doc = compile_theme("lab")
    broken = dict(doc, lighting={"invented": .35})
    with pytest.raises(ValueError, match="Unknown lighting"):
        write_theme_pack(dest, broken, preview=True)
    assert not dest.parent.exists()
    write_theme_pack(dest, doc, preview=True)
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    with pytest.raises(ValueError, match="Unknown lighting"):
        write_theme_pack(dest, broken, preview=True)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("link", ["dest", "parent", "style.json", "preview.png"])
def test_reject_link_before_publishing(tmp_path, link, preview):
    dest = tmp_path / "dest"
    original = tmp_path / "original"
    original.mkdir()
    sentinel = original / "file"
    sentinel.write_bytes(b"unchanged")
    if link in ("dest", "parent"):
        dest.symlink_to(original, target_is_directory=True)
        if link == "parent":
            dest /= "child"
    else:
        dest.mkdir()
        (dest / link).symlink_to(sentinel)
    with pytest.raises(ValueError, match="Unsafe path"):
        write_theme_pack(dest, compile_theme("forest"), preview=preview)
    assert list(original.iterdir()) == [sentinel] and sentinel.read_bytes() == b"unchanged"
    if link not in ("dest", "parent"):
        assert list(dest.iterdir()) == [dest / link] and (dest / link).is_symlink()


@pytest.mark.parametrize("preview", [False, True])
def test_preview_swapped_after_style_commit_is_left_alone(tmp_path, monkeypatch, preview):
    dest = tmp_path / "pack"
    write_theme_pack(dest, compile_theme("lab"), preview=True)
    other = _image(tmp_path / "other.png", "orange")
    before = other.read_bytes()
    sheet = dest / "preview.png"
    replace = os.replace

    def swap_preview(src, dst, **kwargs):
        replace(src, dst, **kwargs)
        if dst == "style.json" and not sheet.is_symlink():
            sheet.unlink()
            sheet.symlink_to(other)

    monkeypatch.setattr(os, "replace", swap_preview)
    with pytest.raises(ValueError, match="Unsafe path"):
        write_theme_pack(dest, compile_theme("garden"), preview=preview)
    assert load_style_spec(dest).id == "lab"
    assert sheet.is_symlink() and other.read_bytes() == before
    assert set(dest.iterdir()) == {sheet, dest / "style.json"}


@pytest.mark.parametrize("preview", [False, True])
def test_directory_swap_cannot_redirect_publication(tmp_path, monkeypatch, preview):
    dest, moved, other = (tmp_path / name for name in ("dest", "moved", "other"))
    write_theme_pack(dest, compile_theme("lab"), preview=True)
    other.mkdir()
    (other / "preview.png").write_bytes(b"unrelated")
    open_file = os.open

    def swap_before_staging(name, flags, *args, **kwargs):
        if str(name).endswith(".tmp") and not moved.exists():
            dest.rename(moved)
            dest.symlink_to(other, target_is_directory=True)
        return open_file(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_before_staging)
    write_theme_pack(dest, compile_theme("garden"), preview=preview)
    assert load_style_spec(moved).id == "garden"
    assert {p.name for p in moved.iterdir()} == ({"style.json", "preview.png"} if preview else {"style.json"})
    assert {p.name: p.read_bytes() for p in other.iterdir()} == {"preview.png": b"unrelated"}


@pytest.mark.parametrize("options", [[], ["--preview"]])
def test_cli_does_not_replace_or_remove_reference_preview(tmp_path, capsys, options):
    sheet = _image(tmp_path / "preview.png", "orange")
    style = tmp_path / "style.json"
    style.write_bytes(b"old style")
    before = {p: (p.stat().st_ino, p.read_bytes()) for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit) as raised:
        main(["theme", "create", str(tmp_path), "--ref", str(sheet), *options])
    err = capsys.readouterr().err
    assert raised.value.code == 2 and "conflicts" in err and "Traceback" not in err
    assert {p: (p.stat().st_ino, p.read_bytes()) for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("target", ["style.json", "preview.png"])
def test_reference_hard_link_collision(tmp_path, target):
    refs = [_image(tmp_path / f"{c}.png", c) for c in ("blue", "orange")]
    output = tmp_path / target
    os.link(refs[1], output)
    with pytest.raises(ValueError, match="conflicts"):
        write_theme_pack(tmp_path, compile_theme(refs=refs), refs=refs)
    assert output.samefile(refs[1]) and set(tmp_path.iterdir()) == {*refs, output}


def test_cli_escapes_controls_in_text_and_diagnostics(tmp_path, capsys):
    label = "雪\x1b[31mred\r\n\x7f\x9b"
    assert main(["theme", "create", str(tmp_path), "--prompt", "lab", "--label", label]) == 0
    assert r"雪\x1b[31mred\x0d\x0a\x7f\x9b" in capsys.readouterr().out
    style = tmp_path / "style.json"
    doc = json.loads(style.read_bytes())
    doc["description"] = "text\x1b[2J\x00"
    style.write_text(json.dumps(doc))
    assert main(["theme", "inspect", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert r"text\x1b[2J\x00" in out and "\x1b" not in out
    assert main(["theme", "inspect", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["label"] == label
    with pytest.raises(SystemExit):
        main(["theme", "inspect", str(tmp_path / "bad\x1b[2J")])
    err = capsys.readouterr().err
    assert r"bad\x1b[2J" in err and "\x1b" not in err


def test_without_site_packages():
    for args in (["--help"], ["create", "--help"], ["inspect", "--help"], ["list"], ["list", "--json"]):
        run = subprocess.run([sys.executable, "-E", "-B", "-S", "-m", "scenon", "theme", *args],
                             cwd=ROOT, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr
        if args[0] == "list":
            names = json.loads(run.stdout) if "--json" in args else run.stdout.splitlines()
            assert tuple(names) == list_builtin_themes()
            assert all((THEME_ROOT / name / "style.json").is_file() for name in names)
        else:
            assert "usage:" in run.stdout


@pytest.mark.parametrize("dest", ["", "   "])
def test_blank_destination_publishes_nothing(tmp_path, monkeypatch, capsys, dest):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Destination must not be empty"):
        write_theme_pack(dest, compile_theme("garden"), preview=True)
    with pytest.raises(SystemExit) as raised:
        main(["theme", "create", dest, "--prompt", "garden", "--preview"])
    err = capsys.readouterr().err
    assert raised.value.code == 2 and "Destination must not be empty" in err and "Traceback" not in err
    assert not list(tmp_path.iterdir())


def test_cli_explicit_dot_removes_stale_preview(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["theme", "create", ".", "--prompt", "lab", "--preview"]) == 0
    assert (tmp_path / "preview.png").is_file()
    assert main(["theme", "create", ".", "--prompt", "garden"]) == 0
    assert load_style_spec(tmp_path).id == "garden"
    assert list(tmp_path.iterdir()) == [tmp_path / "style.json"]


def test_cli_create_inspect_and_restyle(tmp_path, capsys):
    dest = tmp_path / "custom pack"
    refs = [_image(tmp_path / f"{i}.png", c) for i, c in enumerate(("orange", "blue", "purple"))]
    assert main(["theme", "create", str(dest), "--prompt", "forest night", "--base-style", "endfield",
                 "--id", "frost_03", "--label", "黎明", "--atmosphere", "sparks", "--mood", "day",
                 "--ref", str(refs[0]), str(refs[1]), "--ref", str(refs[2]), "--preview", "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    base, spec = resolve_theme(None, dest, infer=None)
    assert base == "endfield" and spec.id == "frost_03" and spec.label == "黎明"
    assert spec.atmosphere.preset == "sparks"
    assert spec.lighting == compile_theme("forest night", refs, base_style=base, mood="day")["lighting"]
    assert result["spec_sha256"] == spec.spec_sha256
    assert Path(result["preview"]).is_file()
    for source in (str(dest), result["path"], *list_builtin_themes()):
        assert main(["theme", "inspect", source, "--json"]) == 0
        row = json.loads(capsys.readouterr().out)
        loaded = load_style_spec(source)
        assert row["spec_sha256"] == loaded.spec_sha256 and row["id"] == loaded.id
        assert row["palette"] == list(loaded.palette) and row["base_style"] == loaded.base_style
        assert main(["theme", "inspect", source]) == 0
        assert loaded.label in capsys.readouterr().out
    other = tmp_path / "reference_only"
    assert main(["theme", "create", str(other), "--ref", str(refs[0])]) == 0
    assert str(other.resolve() / "style.json") in capsys.readouterr().out


@pytest.mark.parametrize("options", [
    [], ["--prompt", " "], ["--prompt", "test", "--id", "bad.id"], ["--prompt", "test", "--label", ""],
    ["--prompt", "test", "--atmosphere", "fake"], ["--mood", "invalid"], ["--base-style", "fake"],
    ["--ref", "missing.png"], ["--ref", "a", "b", "c", "d", "e"],
])
def test_cli_validation_errors(tmp_path, capsys, options):
    dest = tmp_path / "bad"
    with pytest.raises(SystemExit) as raised:
        main(["theme", "create", str(dest), *options])
    assert raised.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err
    if not options:
        assert "--prompt" in err and "--ref" in err
    assert not dest.exists()


def test_empty_input_and_missing_inspect(tmp_path, capsys):
    with pytest.raises(ValueError, match="--prompt"):
        compile_theme()
    with pytest.raises(SystemExit) as raised:
        main(["theme", "inspect", str(tmp_path / "missing.json")])
    assert raised.value.code == 2
    assert "error:" in capsys.readouterr().err
