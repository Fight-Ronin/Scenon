"""External theme validation, immutable pack composition and opt-in pipeline replay."""
import asyncio
from hashlib import sha256
from io import BytesIO
import json
import sys
import warnings

import numpy as np
from PIL import Image
import pytest

from scenon.cli import main
from scenon.core import style_spec
from scenon.core.executables import godot_executable
from scenon.core.glb import embedded_image, load_glb
from scenon.core.json_io import read, write
from scenon.core.style_spec import (ALLOWED_LIGHTING_KEYS, THEME_ROOT, lighting_overrides,
                                    list_builtin_themes, load_style_spec)
from scenon.create.assets import BUNDLED, _canonical, procedural_plan, replay_asset_plan
from scenon.create.pipeline import create_world
from scenon.create.restyle import restyle_world
from scenon.creation.construct import World
from scenon.creation.hero import AssetPlan, fit_asset
from scenon.delivery.config import FIELDS
from scenon.delivery.textures import texture_manifest
from scenon.style.color import hex_to_linear_rgb, linear_albedo_mean
from scenon.style.packs import PACKS, active_style_spec, get_pack
from scenon.style.theme_pack import ThemeMaterialPack
from scenon.tests.test_batch_author import _binding, _group, _parallel
from scenon.tests.test_create import _make_synthetic_capture, _stub_runner
from scenon.tests.test_restyle import _fixture, _verified


def _document(root, **changes):
    path = root / "style.json"
    doc = dict(version=1, id="local_01", label="Local", description="", base_style="genshin",
               palette=["#FFFEEE", "#aAbBcC", "#001122"])
    # Include non-finite JSON literals in negative tests so the loader sees them.
    path.write_text(json.dumps(dict(doc, **changes)), encoding="utf-8")
    return path


@pytest.mark.parametrize("invalid", [
    {"version": 2}, {"version": True}, {"version": 1.0}, {"extra": {}}, {"base_style": "toon"},
    {"id": "bad role"}, {"label": " "}, {"description": "a"*501}, {"guidance": "a"*2001},
    {"palette": ["abc123", "#aa0000", "#000000"]}, {"palette": ["#000000"]*9},
    {"role_colors": {"Long name": "#abcdef"}}, {"role_colors": {"valid": "#fffffg"}},
    {"materials": {"a-b": {}}}, {"materials": {"oak_planks": {"tint_hex": "#bad"}}},
    {"lighting": {"lights": []}}, {"lighting": {"sun": [1, 2]}}, {"lighting": {"sun": [1, 2, float("inf")]}},
    {"lighting": {"sun_color": "abcdef"}}, {"lighting": {"ambient": .01}}, {"lighting": {"ink": True}},
    {"lighting": {"sun": [1e80, 0, 0]}}, {"lighting": {"sun": [0, -361, 0]}},
    {"lighting": {"bloom_intensity": 1.1}}, {"lighting": {"sun_energy": 2.3}},
    {"emissive": {"strength": 3.1}}, {"emissive": {"color": "#aa0000"}},
])
def test_reject_invalid_document(tmp_path, invalid):
    path = _document(tmp_path, **invalid)
    with pytest.raises(ValueError):
        load_style_spec(path)


@pytest.mark.parametrize("fields", [
    {"roughness_scale": .09}, {"roughness_scale": 3.01}, {"metallic_bias": -1.01},
    {"metallic_bias": 1.1}, {"normal_scale": 2.51}, {"normal_scale": False},
    {"tile_m": [0, 1]}, {"tile_m": [1e-50, 1]}, {"tile_m": [1, 21]}, {"normal": None}, {"roughness": .5},
    {"albedo": "../outside.png"}, {"normal": "C:tile.png"}, {"orm": "nested\\tile.png"},
])
def test_reject_invalid_material(tmp_path, fields):
    with pytest.raises(ValueError):
        load_style_spec(_document(tmp_path, materials={"oak_planks": fields}))


def test_vector_boundaries(tmp_path):
    path = _document(tmp_path, lighting={"sun": [-360, 0, 360]}, materials={"oak_planks": {"tile_m": [.05, 20]}})
    spec = load_style_spec(path)
    assert spec.lighting["sun"] == (-360., 0., 360.)
    assert spec.materials["oak_planks"].tile_m == (.05, 20.)


@pytest.mark.parametrize("style", ["genshin", "endfield"])
def test_material_registry(style):
    assert style_spec.BASE_STYLE_MATERIALS[style] == frozenset(PACKS[style].RECIPES)


@pytest.mark.parametrize("key", ["oak_plankz", "cast_concrete"])
def test_validate_all_material_ids_before_reading_tiles(tmp_path, monkeypatch, key):
    (tmp_path/"tile.png").touch()
    monkeypatch.setattr(style_spec, "_tile", lambda _: pytest.fail("Opened a tile before validating IDs"))
    path = _document(tmp_path, materials={"oak_planks": {"albedo": "tile.png"}, key: {}})
    with pytest.raises(ValueError, match=f"Unknown material ID '{key}' for genshin"):
        load_style_spec(path)


@pytest.mark.parametrize("limit, message", [("MAX_TILE_FILES", "Too many tile files"),
                                            ("MAX_TOTAL_TILE_BYTES", "Total tile bytes")])
def test_unique_tile_budget(tmp_path, monkeypatch, limit, message):
    tile = tmp_path/"tile.png"
    Image.new("RGB", (2, 2)).save(tile)
    (tmp_path/"other.png").write_bytes(tile.read_bytes())
    monkeypatch.setattr(style_spec, limit, 1 if limit == "MAX_TILE_FILES" else tile.stat().st_size)
    materials = {"oak_planks": {"albedo": tile.name}, "warm_plaster": {"normal": tile.name}}
    assert len(load_style_spec(_document(tmp_path, materials=materials)).tile_bytes) == 2
    materials["warm_plaster"]["orm"] = "other.png"
    with pytest.raises(ValueError, match=message):
        load_style_spec(_document(tmp_path, materials=materials))


@pytest.mark.parametrize("case", ["absolute", "symlink", "directory_link", "size", "dimensions", "gif", "truncated"])
def test_reject_unsafe_tile(tmp_path, case):
    tile = tmp_path/"tile.png"
    Image.new("RGB", (2049 if case == "dimensions" else 1, 1)).save(tile, "GIF" if case == "gif" else "PNG")
    name = tile.name
    if case == "absolute":
        name = str(tile)
    elif case == "symlink":
        (tmp_path/"link").symlink_to(tile)
        name = "link"
    elif case == "directory_link":
        (tmp_path/"link").symlink_to(tmp_path, target_is_directory=True)
        name = "link/tile.png"
    elif case == "size":
        with tile.open("ab") as stream:
            stream.truncate((8 << 20) + 1)
    elif case == "truncated":
        tile.write_bytes(tile.read_bytes()[:30])
    with pytest.raises(ValueError):
        load_style_spec(_document(tmp_path, materials={"oak_planks": {"albedo": name}}))


def test_reject_unsafe_style_file(tmp_path):
    path = _document(tmp_path)
    link = tmp_path/"alias.json"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        load_style_spec(link)
    path.write_bytes(path.read_bytes().ljust((256 << 10) + 1))
    with pytest.raises(ValueError):
        load_style_spec(path)


def _pixels(data):
    with Image.open(BytesIO(data), formats=["PNG"]) as im:
        assert im.mode == "RGB"
        return np.array(im)


def test_builtin_themes():
    assert ALLOWED_LIGHTING_KEYS <= FIELDS
    assert list_builtin_themes() == ("cyberpunk", "ghibli_meadow", "medieval_tavern")
    means = []
    for name in list_builtin_themes():
        spec = load_style_spec(name)
        assert spec.id == name and spec == load_style_spec(THEME_ROOT/name)
        assert spec.spec_sha256 == load_style_spec(THEME_ROOT/name/"style.json").spec_sha256
        stock = PACKS[spec.base_style]
        key = "ribbed_deck" if spec.base_style == "endfield" else "oak_planks"
        themed = ThemeMaterialPack(stock, spec)
        rgb = _pixels(themed.bake(key)["albedo"])
        assert rgb.std(axis=(0, 1)).max() > 1
        means.append(rgb.mean(axis=(0, 1)))
        assert np.linalg.norm(means[-1] - _pixels(stock.bake(key)["albedo"]).mean(axis=(0, 1))) > 50
        sun = spec.lighting["sun_color"][1:]
        assert lighting_overrides(spec)["sun_color"] == (sun.upper() if spec.base_style == "endfield" else sun)
    assert np.linalg.norm(means[1] - means[2]) > 100


@pytest.mark.parametrize("theme", ["ghibli_meadow", "medieval_tavern"])
@pytest.mark.parametrize("wall_color", ["#e8decb", "#d5cbb7"])
def test_tinted_plaster_preserves_artwork_contrast(theme, wall_color):
    pack = ThemeMaterialPack(PACKS["genshin"], load_style_spec(theme))

    def plaster_rgb(uid, color):
        mat = dict(name=f"{uid}_matte_0", extras=dict(family="matte"), pbrMetallicRoughness={})
        pack.finish(mat, "warm_plaster", color, None)
        return np.asarray(mat["pbrMetallicRoughness"]["baseColorFactor"][:3])

    stroke = plaster_rgb("BirdArtwork", "#534d41")
    wall = plaster_rgb("Walls", wall_color)
    assert np.all(stroke < .4 * wall)


def test_custom_albedo_preserves_artwork_strokes(tmp_path):
    Image.new("RGB", (2, 2), "#cdb089").save(tmp_path/"plaster.png")
    spec = load_style_spec(_document(tmp_path, materials={"warm_plaster": {"albedo": "plaster.png"}}))
    pack = ThemeMaterialPack(PACKS["genshin"], spec)

    def factor(uid, color):
        mat = dict(name=f"{uid}_matte_0", extras=dict(family="matte"),
                   pbrMetallicRoughness=dict(baseColorFactor=[1., 1., 1., .8]))
        pack.finish(mat, "warm_plaster", color, None)
        return mat["pbrMetallicRoughness"]["baseColorFactor"]

    for color in ("#302c28", "#efe6cb"):
        assert factor("BirdArtwork", color) == [*hex_to_linear_rgb(color).tolist(), .8]
    assert factor("Walls", "#302c28") == [1., 1., 1., .8]


def test_procedural_chair_color_independent_of_sofa_hero(tmp_path):
    spec = load_style_spec(_document(tmp_path, role_colors={"chair": "#623521"},
                                     materials={"painted_wood": {"tint_hex": "#bb9977"}}))
    entry = next(row for row in read(BUNDLED/"index.json")["assets"] if row["id"] == "sofa_plush_01")
    raw = (BUNDLED/entry["file"]).read_bytes()
    size = entry["span_xyz"]
    sofa = dict(source_sha256=entry["sha256"], normalization=fit_asset(raw, size, entry=entry))
    plan = AssetPlan.freeze({"assets": {"Sofa": sofa}}, {"Sofa": raw})
    world = World(style="genshin")
    with world.group("DiningChair"):
        world.box([0, 0, 0], [.5]*3, "917854", "wood")
    with world.group("Desk"):
        world.box([1, 0, 0], [.5]*3, "000000", "wood")
    with world.group("Sofa"):
        world.box([3, 0, 0], size, "bcac9c", "fabric")

    def export(asset_plan):
        with active_style_spec(spec):
            meta = world.save(tmp_path, asset_plan=asset_plan)
        imported = any(part["projection"] == "imported" for name, part in meta["parts"].items()
                       if name.startswith("Sofa_"))
        assert imported == (asset_plan is not None)
        doc, _ = load_glb(tmp_path/"world.glb")
        return {m["name"]: m["pbrMetallicRoughness"]["baseColorFactor"] for m in doc["materials"]}

    plain, substituted = export(None), export(plan)
    assert plain["DiningChair_wood_0"] == substituted["DiningChair_wood_0"]
    assert plain["Desk_wood_0"] == pytest.approx([.15, .15, .15, 1.])


def test_endfield_zero_channel_tint(tmp_path):
    key = "ribbed_deck"
    spec = load_style_spec(_document(tmp_path, base_style="endfield", materials={key: {"tint_hex": "#00f0ff"}}))
    pack = ThemeMaterialPack(PACKS["endfield"], spec)
    mat = dict(name="Floor_metal_0", extras=dict(family="metal"), normalTexture={}, pbrMetallicRoughness={})
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with Image.open(BytesIO(pack.bake(key)["albedo"])) as tile:
            mean = linear_albedo_mean(tile)
        assert mean[0] == 0.
        pack.finish(mat, key, "ffffff", mean)
    factor = np.asarray(mat["pbrMetallicRoughness"]["baseColorFactor"])
    assert np.isfinite(factor).all() and ((0 <= factor) & (factor <= 1)).all()


def test_art_role_requires_a_whole_token(tmp_path):
    spec = load_style_spec(_document(tmp_path, role_colors={"art": "#ff5533"}))
    pack = ThemeMaterialPack(PACKS["genshin"], spec)
    for uid in ("HearthLamp", "CartWheel"):
        assert pack.scalar_color("unlit", "302c28", uid) == "302c28"
    for uid in ("ArtFrame", "WallArt"):
        assert pack.scalar_color("unlit", "302c28", uid) == "ff5533"


@pytest.mark.parametrize("compound", ["dining_chair", "diningchair"])
def test_compound_role_beats_chair(tmp_path, compound):
    spec = load_style_spec(_document(tmp_path, role_colors={"chair": "#aaaaaa", compound: "#bb6611"}))
    pack = ThemeMaterialPack(PACKS["genshin"], spec)
    assert pack.scalar_color("wood", "000000", "DiningChair01") == "bb6611"
    assert pack.scalar_color("wood", "000000", "DiningSideChair01") == "aaaaaa"


def test_unlit_artwork_only_takes_specific_role_colors(tmp_path):
    spec = load_style_spec(_document(tmp_path, role_colors={"unlit": "#77eeff", "lamp": "#ff5533"}))
    pack = ThemeMaterialPack(PACKS["genshin"], spec)
    assert pack.scalar_color("unlit", "302c28", "BirdArtwork") == "302c28"
    assert pack.scalar_color("unlit", "292821", "UnlitHorseArtwork") == "292821"
    assert pack.scalar_color("unlit", "aaaaaa", "UnlitLamp") == "ff5533"


@pytest.mark.parametrize("theme", list_builtin_themes())
def test_artwork_batch_contrast(tmp_path, theme):
    spec = load_style_spec(theme)
    assert "unlit" not in spec.role_colors
    world = World(style=spec.base_style)
    colors = ["302c28", "d6844a", "efe6cb"]
    artwork = ("BirdArtwork", "HorseArtwork", "TableBooks", "Bookcase")
    furniture = ("BookcaseChair", "HearthChair", "DiningTable", "BuiltInCupboard", "Walls")
    for uid in artwork + furniture:
        with world.group(uid):
            for i, color in enumerate(colors):
                world.box([i, 0, 0], [.5]*3, color, "unlit")
                world.box([i, 1, 0], [.5]*3, color, "matte")
    with active_style_spec(spec):
        world.save(tmp_path)
    doc, _ = load_glb(tmp_path/"world.glb")
    expected = np.array([hex_to_linear_rgb(color) for color in colors])
    for uid in artwork + furniture:
        for family in ("unlit", "matte"):
            rgb = np.array([m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in doc["materials"]
                            if m["name"].startswith(f"{uid}_{family}_")])
            if family == "matte" and uid in furniture:
                assert np.all(rgb[0] > expected[0])
                continue
            assert np.allclose(rgb, expected)
            luminance = rgb @ [.2126, .7152, .0722]
            assert luminance[-1] > 20 * luminance[0]


def test_custom_tiles_are_immutable_snapshots(tmp_path):
    key = "oak_planks"
    original = get_pack("genshin")
    hashes = {k: sha256(v).digest() for k, v in original.bake(key).items()}
    tile = tmp_path/"oak.png"
    Image.new("RGB", (13, 9), (35, 105, 187)).save(tile)
    Image.new("RGB", (3, 3), (128, 128, 255)).save(tmp_path/"normal.jpg")
    Image.new("RGB", (2, 3), (92, 152, 230)).save(tmp_path/"orm.png")
    row = dict(albedo=tile.name, normal="normal.jpg", orm="orm.png", tile_m=[2, 1],
               roughness_scale=.5, metallic_bias=.2, normal_scale=1.75)
    path = _document(tmp_path, materials={key: row}, lighting={"sun": [-35, 40, 0]})
    spec = load_style_spec(path)
    write(path, dict(reversed(read(path).items())))
    assert load_style_spec(path).spec_sha256 == spec.spec_sha256
    Image.new("RGB", (3, 3)).save(tile)
    assert load_style_spec(path).spec_sha256 != spec.spec_sha256
    for p in tmp_path.iterdir():
        p.unlink()
    assert spec.palette[1] == "#aabbcc"
    lighting_overrides(spec)["sun"][0] = 99
    assert spec.lighting["sun"][0] == -35
    with active_style_spec(spec):
        pack = get_pack("genshin")
        assert get_pack("endfield") is PACKS["endfield"]
        assert pack.RECIPES[key][1] == (2, 1)
        baked = pack.bake(key)
        assert baked is get_pack("genshin").bake(key)
        with pytest.raises(TypeError):
            baked["normal"] = b""
        for name, expected in [("albedo", [35, 105, 187]), ("normal", [128, 128, 255]), ("orm", [92, 76, 255])]:
            pixels = _pixels(baked[name])
            assert pixels.shape == (pack.SIZE, pack.SIZE, 3)
            assert np.allclose(pixels, expected, atol=1 if name == "normal" else 0)
        mat = dict(name="Floor_wood_0", normalTexture={}, extras=dict(family="wood"), pbrMetallicRoughness={})
        pack.finish(mat, key, "ffffff", None)
        assert mat["normalTexture"]["scale"] == 1.75
    assert get_pack("genshin") is original
    assert {k: sha256(v).digest() for k, v in original.bake(key).items()} == hashes


@pytest.mark.parametrize("target", [None, "medieval_tavern", "ghibli_meadow"])
def test_same_style_replay_uses_target_palette(target):
    binding = _binding(1, "genshin")
    with active_style_spec(load_style_spec("ghibli_meadow")):
        source = procedural_plan(binding).data
    source["binding_sha256"] = sha256(_canonical(binding)).hexdigest()
    spec = load_style_spec(target) if target else None
    with active_style_spec(spec):
        result = replay_asset_plan(source, {}, binding, source_style="genshin", target_style="genshin").data
    palette = list(spec.palette) if spec else binding["mood"]["palette_hex"]
    assert result["palette_hex"] == result["assets"]["Prop0"]["palette_hex"] == palette
    if spec:
        assert result["style_spec_sha256"] == spec.spec_sha256
    else:
        assert "style_spec_sha256" not in result


def test_same_style_replay_preserves_custom_pixels(tmp_path, monkeypatch):
    work = _fixture(tmp_path/"input", "genshin")
    binding = read(work/"stage2_binding.json")
    plan = procedural_plan(binding).data
    plan["binding_sha256"] = sha256(_canonical(binding)).hexdigest()
    write(work/"asset_plan.json", plan)
    tile = tmp_path/"floor.png"
    Image.new("RGB", (5, 3), (28, 169, 173)).save(tile)
    path = _document(tmp_path, materials={"oak_planks": {"albedo": tile.name}})

    def inspect(scene, dest, style, engine, *, settings, render):
        dest.mkdir()
        doc, binary = load_glb(scene/"world.glb")
        index, = [i for i, row in enumerate(doc["images"]) if row["name"] == "oak_planks_albedo"]
        pixels = _pixels(embedded_image(doc, binary, index))
        assert pixels.shape == (512, 512, 3) and np.all(pixels == [28, 169, 173])
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    report = restyle_world(work, tmp_path/"out", style_spec=path)
    assert report["style_spec_sha256"] == load_style_spec(path).spec_sha256
    assert read(work/"asset_plan.json") == plan


def test_themed_hero_repeat_and_finish(tmp_path):
    override = dict(tile_m=[.5, 2.], tint_hex="#345678", normal_scale=.3)
    spec = load_style_spec(_document(tmp_path, base_style="endfield", materials={"anodized_slate": override},
                                     role_colors={"glass": "#bbccee", "window": "#ffaaaa"}))
    pack = ThemeMaterialPack(PACKS["endfield"], spec)
    assert pack.scalar_color("glass", "000000", "WindowPane") == "ffaaaa"
    assert pack.scalar_color("glass", "000000", "Vase") == "bbccee"
    mat = dict(name="Chair_wood_0", extras=dict(family="wood", tile_m=[1, 1]),
               normalTexture={}, pbrMetallicRoughness={})
    attrs = dict(POSITION=np.eye(3), TEXCOORD_0=np.ones((3, 2)), TEXCOORD_1=np.ones((3, 2)))
    imported = [(attrs, mat, PACKS["genshin"].bake("painted_wood"))]
    row = dict(industrial_override=True, normalization={"uniform_scale": 1.5}, warm_upholstery=False)
    pack.remap_hero(imported, row)
    assert imported[0][2] == pack.bake("anodized_slate")
    assert mat["extras"]["tile_m"] == [.5, 2.]
    for chart in ("TEXCOORD_0", "TEXCOORD_1"):
        assert np.allclose(attrs[chart], [3., .75])
    pack.harmonize_surfaces(imported, row, [(1.,)*3])
    assert mat["normalTexture"]["scale"] == .3


def test_async_nested_context_reset():
    async def use(name):
        with active_style_spec(load_style_spec(name)):
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError), active_style_spec(None):
                assert get_pack("genshin") is PACKS["genshin"]
                raise RuntimeError
            assert get_pack("genshin").spec.id == name

    async def run():
        await asyncio.gather(use("ghibli_meadow"), use("medieval_tavern"))
    asyncio.run(run())
    assert get_pack("genshin") is PACKS["genshin"]


@pytest.mark.parametrize("color,expected", [("52D9E8", "#00f0ff"), ("FFB45B", "#ff2e97")])
def test_emissive_hero_and_scalar(color, expected):
    pack = ThemeMaterialPack(PACKS["endfield"], load_style_spec("cyberpunk"))
    for hero in (True, False):
        mat = dict(name="Panel_emissive_1", extras=dict(family="emissive"),
                   pbrMetallicRoughness=dict(baseColorFactor=[*hex_to_linear_rgb(color), 1.]))
        if hero:
            pack.harmonize_surfaces([({}, mat, {})], {}, [(1.,)*3])
        else:
            pack.finish(mat, None, color, None)
        assert all(0. <= v <= 1. for v in mat["emissiveFactor"])
        strength = mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"]
        assert strength > 1.
        effective = np.asarray(mat["emissiveFactor"]) * strength
        assert np.allclose(effective, hex_to_linear_rgb(expected)*1.55)
        assert np.allclose(mat["pbrMetallicRoughness"]["baseColorFactor"][:3], effective.clip(0, 1))


@pytest.mark.parametrize("style", ["genshin", "endfield"])
@pytest.mark.parametrize("strength", [.5, 2.])
def test_effective_emission_matches_theme_strength(tmp_path, style, strength):
    emissive = dict(primary_hex="#ffb85d", strength=strength)
    spec = load_style_spec(_document(tmp_path, base_style=style, emissive=emissive, role_colors={"glass": "#aaaaff"}))
    pack = ThemeMaterialPack(PACKS[style], spec)
    mat = dict(name="Lamp_emissive_0", extras=dict(family="emissive"),
               pbrMetallicRoughness=dict(baseColorFactor=[1., 1., 1., .8]))
    pack.finish(mat, None, "ffffff", None)
    expected = hex_to_linear_rgb(emissive["primary_hex"]) * strength
    ext = mat.get("extensions", {}).get("KHR_materials_emissive_strength", {})
    emission = np.asarray(mat["emissiveFactor"]) * ext.get("emissiveStrength", 1.)
    factor = mat["pbrMetallicRoughness"]["baseColorFactor"]
    assert factor[3] == .8
    if style == "genshin":
        assert factor[:3] == [0., 0., 0.]
        emission += 1.85 * np.asarray(factor[:3])
    else:
        np.testing.assert_array_equal(factor[:3], expected.clip(0, 1))
    np.testing.assert_array_equal(emission, expected)


@pytest.mark.parametrize("existing", [None, {}, {"KHR_materials_unlit": {}}])
def test_dim_emission_needs_no_extension(existing):
    pack = ThemeMaterialPack(PACKS["genshin"], load_style_spec("ghibli_meadow"))
    mat = dict(name="Lamp_emissive_0", extras=dict(family="emissive"), pbrMetallicRoughness={})
    if existing is not None:
        mat["extensions"] = dict(existing, KHR_materials_emissive_strength={"emissiveStrength": 2.})
    pack.finish(mat, None, "ffffff", None)
    assert mat.get("extensions") == (existing or None)
    assert np.allclose(mat["emissiveFactor"], hex_to_linear_rgb("#ffe6a8") * .85)


def test_cyberpunk_emission_export(tmp_path):
    world = World(style="endfield")
    with world.group("Indicator"):
        world.box([0, 0, 0], [1]*3, "52D9E8", "emissive")
    with active_style_spec(load_style_spec("cyberpunk")):
        meta = world.save(tmp_path)
    doc, _ = load_glb(tmp_path/"world.glb")
    assert doc["extensionsUsed"] == ["KHR_materials_emissive_strength"]
    assert "extensionsRequired" not in doc
    row, = texture_manifest(tmp_path/"world.glb", meta).values()
    assert np.allclose(row["factors"]["emission"], hex_to_linear_rgb("#00f0ff") * 1.55)


def test_threaded_authoring_uses_the_same_theme():
    spec = load_style_spec("cyberpunk")
    binding = _binding(2, spec.base_style)

    def run(prompt, *_):
        assert get_pack(spec.base_style).spec is spec
        assert spec.guidance in prompt
        uid = "Prop1" if "Assigned anchors:" in prompt else "Prop0"
        return json.dumps(dict(groups=[_group(uid)]))

    with active_style_spec(spec):
        result = _parallel(binding, run, batches=[["Prop0"], ["Prop1"]])
        assert [g["uid"] for g in result["groups"]] == ["Prop0", "Prop1"]
    assert get_pack(spec.base_style) is PACKS[spec.base_style]


def test_hero_chart_scale_and_role_color(tmp_path):
    key = "painted_wood"
    spec = load_style_spec(_document(tmp_path, role_colors={"glass": "#F3FFDF", "lantern": "#ff5533"},
                                     materials={key: dict(tile_m=[.5, 2], tint_hex="#603215", normal_scale=.7)}))
    base = PACKS["genshin"]
    pack = ThemeMaterialPack(base, spec)
    assert pack.scalar_color("glass", "aaaaaa", "LANTERN01") == "ff5533"
    assert pack.scalar_color("glass", "aaaaaa", "Window") == "f3ffdf"
    assert pack.scalar_color("unlit", "aaaaaa", "Art") == base.scalar_color("unlit", "aaaaaa", "Art")
    attrs = {"TEXCOORD_0": np.ones((3, 2)), "TEXCOORD_1": np.ones((3, 2))}
    mat = dict(name="Chair_wood_0", extras=dict(family="wood", material_id=key, tile_m=[1., 1.]),
               normalTexture={}, pbrMetallicRoughness=dict(baseColorFactor=[.1, .2, .3, 1.]))
    imported = [(attrs, mat, base.bake(key))]
    pack.remap_hero(imported, {})
    assert imported[0][2] == pack.bake(key) != base.bake(key)
    assert mat["extras"]["tile_m"] == [.5, 2]
    assert all(np.allclose(uv, [2., .5]) for uv in attrs.values())
    pack.harmonize_surfaces(imported, {}, [[.1, .2, .3]])
    assert mat["normalTexture"]["scale"] == .7
    assert mat["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([.235, .32, .405, 1.])


def test_restyle_cli(tmp_path, monkeypatch, capsys):
    work = _fixture(tmp_path/"input")
    args = ["restyle", str(work), str(tmp_path/"out")]
    for flags in ([], ["--style", "genshin", "--style-spec", "cyberpunk"]):
        with pytest.raises(SystemExit) as err:
            main(args + flags)
        assert err.value.code == 2 and "--style-spec" in capsys.readouterr().err
    seen = {}

    def inspect(scene, dest, style, engine, *, settings, render):
        dest.mkdir()
        assert style == "endfield"
        assert texture_manifest(scene/"world.glb", read(scene/"world.json"))
        seen.update(read(settings))
        return {}
    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    main(args + ["--style-spec", "cyberpunk", "--mood", "night"])
    assert seen["mood"] == "night" and seen["ambient_color"] == "6C78B8"
    assert get_pack("endfield") is PACKS["endfield"]


def test_create_theme_and_resume(tmp_path):
    cap = _make_synthetic_capture(tmp_path/"capture")
    work = tmp_path/"work"
    opts = dict(skip_deliver=True, runner=_stub_runner("toon"), refine_rounds=0, work_dir=work)
    with pytest.raises(ValueError, match="--style"):
        create_world(cap, tmp_path/"out", "Room", style_spec="cyberpunk", style="genshin", **opts)
    for name in ("medieval_tavern", "ghibli_meadow"):
        spec = load_style_spec(name)
        report = create_world(cap, tmp_path/"out", "Room", style_spec=name, resume=True, **opts)
        assert report["style"] == spec.base_style
        assert read(work/"create_report.json")["style_spec_sha256"] == spec.spec_sha256
        assert report["style_spec_id"] == name
        assert read(work/"rounds/r0/meta.json")["style_spec_sha256"] == spec.spec_sha256
        assert lighting_overrides(spec).items() <= read(work/"delivery_settings.json").items()
        assert get_pack("genshin") is PACKS["genshin"]


@pytest.mark.parametrize("name", ["cyberpunk", "medieval_tavern"])
def test_gpu_forward_plus_restyle(tmp_path, name):
    try:
        godot = godot_executable(None)
    except ValueError as exc:
        pytest.skip(str(exc))
    dest = tmp_path/"out"
    result = restyle_world(_fixture(tmp_path/"input"), dest, style_spec=name, godot=godot, render=True)
    assert result["style_spec_id"] == name
    assert result["style_spec_sha256"] == load_style_spec(name).spec_sha256
    report = result["delivery"]
    _verified(report)
    assert "Using Device #" in report["rendering_device"] and "Forward+" in report["rendering_device"]
    if sys.platform == "darwin":
        assert "Metal" in report["rendering_device"]
    assert report["frames"]
    for frame in report["frames"]:
        with Image.open(dest/frame, formats=["PNG"]) as image:
            assert np.asarray(image.convert("RGB")).std(axis=(0, 1)).max() > 1
