"""Offline stock parity, semantic theme routing and checkpoint replay."""
import json
import shutil
from types import MappingProxyType

import numpy as np
from PIL import Image
import pytest

from scenon.core.glb import load_glb
from scenon.core.identifiers import sanitize_uid
from scenon.core.json_io import read, write
from scenon.core.style_spec import load_style_spec
from scenon.core.styles import runtime_profile
from scenon.create.author import author_and_compile, compile_anime_spec
from scenon.create.batch_author import compile_part_material, resolve_part_material, sanitize_spec_materials
from scenon.create.edit import _theme_contract, edit_world
from scenon.create.edit_io import _prior_theme
from scenon.create.looks import theme_guidance
from scenon.create.pipeline import create_world
from scenon.create.refine import apply_spec_edit
from scenon.create.restyle import restyle_world
from scenon.creation.restyle import translate_spec
from scenon.delivery.build import TEMPLATES, launch
from scenon.style import endfield, handpainted
from scenon.style.color import hex_to_linear_rgb, linear_rgb_to_oklab, oklab_to_linear_rgb
from scenon.style.packs import active_style_spec, get_pack
from scenon.style.semantic_rules import (is_preserved_pigment, match_role_mapping, normalize_role_token,
                                         role_spans, sort_role_entries, tokenize_role)
from scenon.style.theme_pack import ThemeMaterialPack, _is_artwork
from scenon.tests.test_batch_author import _binding, _observation
from scenon.tests.test_create import _make_synthetic_capture, _stub_runner
from scenon.tests.test_genshin_delivery import godot
from scenon.tests.test_outdoor_horizon import _project
from scenon.tests.test_restyle import _fixture


def _theme(root, **fields):
    path = root / "style.json"
    doc = dict(version=1, id="fantasy", label="Fantasy", description="", base_style="genshin",
               palette=["#112233", "#ABCDEF", "#012345"])
    write(path, dict(doc, **fields))
    return load_style_spec(path)


@pytest.mark.parametrize("style,model", [
    ("genshin", "additive"), ("endfield", "factor"), ("toon", "facet"), ("ink", "facet"),
])
def test_mood_emission_model(style, model):
    assert runtime_profile(style, mood_runtime=True)["emission_model"] == model
    assert "emission_model" not in runtime_profile(style)


@pytest.mark.parametrize("style,expected,lit,unlit", [
    ("genshin", "additive", 2.85, 1.85), ("endfield", "factor", 1., .85), ("toon", "facet", 1.55, 1.55),
])
def test_legacy_embedded_mood_profile(tmp_path, godot, style, expected, lit, unlit):
    game = _project(tmp_path)
    for name in ("walk.gd", "ink.gd", "mood.gd"):
        shutil.copyfile(TEMPLATES / name, game / name)
    legacy = runtime_profile(style, mood_runtime=True)
    del legacy["emission_model"]
    write(game / "world.json", dict(style=style, style_profile=legacy))
    (game / "probe.gd").write_text("""extends SceneTree
class Surface:
    var glow = Vector3.ONE
    func get_shader_parameter(key):
        return {"emission_factor": glow, "facet": Color.WHITE}.get(key)

func _initialize():
    var mood = preload("res://mood.gd").new()
    var mat = Surface.new()
    var result = [mood._emission_model(), mood._emission_rgb(mat, null, 0).x]
    mat.glow = Vector3.ZERO
    result.append(mood._emission_rgb(mat, null, 0).x)
    var project = mood.profile.duplicate()
    project.emission_model = "project"
    ProjectSettings.set_setting("scenon/style_profile", project)
    result.append(mood._emission_model())
    mood.profile.emission_model = "embedded"
    result.append(mood._emission_model())
    for node in [mood.cam, mood.sun, mood.overlay, mood.heading, mood.info, mood]:
        node.free()
    print("PROFILE PASS " + JSON.stringify(result))
    quit()
""")
    model, glow, base, project, embedded = launch(godot, game, "probe", [], "PROFILE PASS ")
    assert (model, project, embedded) == (expected, "project", "embedded")
    assert (glow, base) == pytest.approx((lit, unlit))


def test_long_raw_uid_spans_are_bounded():
    uid = "".join(f"A{i:03}" for i in range(500))
    spans = role_spans(uid)
    assert len(uid) == 2000 and max(map(len, spans)) == 32
    assert len(spans) <= 1000 * 32
    assert role_spans("A_LongWord_B", max_len=2) == {"a", "b"}
    assert max(map(len, role_spans("a_" * 200, max_len=300))) == 32
    assert role_spans(uid, max_len=0) == role_spans(uid, max_len=-1) == frozenset()
    mapping = {"a_499": "oak_planks", "499": "painted_wood"}
    assert match_role_mapping(sort_role_entries(mapping), "wood", uid, mapping) == "oak_planks"
    assert is_preserved_pigment(uid, "wood", ["a_499"])
    assert not is_preserved_pigment(uid, "wood", ["a_500"])


def test_role_words_spans_and_matching():
    assert endfield._tokens is tokenize_role
    assert tokenize_role.cache_info().maxsize == 512
    assert tokenize_role("LEDStrip_42-lamp") == frozenset({"led", "strip", "lamp"})
    assert role_spans("LEDStrip_42") == frozenset({"led", "strip", "42", "ledstrip", "strip42", "ledstrip42"})
    assert normalize_role_token("LED-Strip_42") == "ledstrip42"
    mapping = {"ledstrip": 1, "led_strip": 2, "strip": 3, "unlit": 4, "metal": 5}
    entries = sort_role_entries(mapping)
    assert entries[:2] == (("ledstrip", "led_strip", 2), ("ledstrip", "ledstrip", 1))
    assert match_role_mapping(entries, "metal", "LEDStrip42", mapping) == 2
    assert match_role_mapping(entries, "metal", "LEDTrimStrip", mapping) == 3
    assert match_role_mapping(entries, "metal", "Striped", mapping) == 5
    for uid, expected in [("Unlit", None), ("Panel", None), ("UnlitStrip", 3)]:
        assert match_role_mapping(entries, "unlit", uid, mapping, skip_families=("unlit",)) == expected
    assert match_role_mapping(entries, "unlit", "MetalStrip", mapping, skip_families=("unlit", "metal")) == 3


@pytest.mark.parametrize("family,role,key", [
    ("glass", "Fixture", None), ("unlit", "Deck", None), ("emissive", "Rug", None),
    ("ceramic", "Hardware", "ceramic_panel"), ("foliage", "Hinge", "synthetic_moss"),
    ("matte", "PosterHandle", "brushed_titanium"), ("matte", "poster", None),
    ("matte", "ArtPlant", None), ("matte", "graphic_rug", None), ("matte", "Graphics", None),
    ("matte", "MossSink", "synthetic_moss"), ("matte", "BasinRug", "ceramic_panel"),
    ("metal", "FloorCurtain", "carbon_weave"), ("wood", "Tapestry", "carbon_weave"),
    ("leather", "Ground", "ribbed_deck"), ("metal", "Deck", "ribbed_deck"),
    ("matte", "floor_lamp", "brushed_titanium"), ("wood", "FloorLight", "anodized_slate"),
    ("fabric", "DeckFan", "carbon_weave"), ("metal", "Cushion", "brushed_titanium"),
    ("matte", "Sconce", "brushed_titanium"), ("leather", "Brick", "technical_polymer"),
    ("wood", "Upholstered", "technical_polymer"), ("fabric", "Chair", "technical_polymer"),
    ("wood", "Chair", "anodized_slate"), ("wood", "BrickWall", "cast_concrete"),
    ("wood", "Partition", "modular_panel"), ("wood", "wall_clock", "anodized_slate"),
    ("wood", "WallArtwork", "anodized_slate"), ("wood", "WallArt", "anodized_slate"),
    ("wood", "WallLamp", "anodized_slate"), ("wood", "WallSconce", "anodized_slate"),
    ("matte", "Unmarked", "modular_panel"), ("wood", "Wallpaper", "anodized_slate"),
])
def test_endfield_material_order(family, role, key):
    assert endfield.resolve(None, family, role) == key
    if key:
        assert endfield.resolve(key, family, role) == key


@pytest.mark.parametrize("family,role,key", [
    ("matte", "Cobblestone", "hearth_stone"), ("matte", "Brickwork", "hearth_stone"),
    ("wood", "CLOAK", "oak_planks"), ("wood", "Flooring", "oak_planks"),
    ("fabric", "Rugged", "woven_rug"), ("fabric", "Carpeting", "woven_rug"),
    ("matte", "Floor", "warm_plaster"), ("wood", "Stone", "painted_wood"),
    ("fabric", "Beam", "linen_fabric"), ("metal", "Stone", "brushed_brass"),
    ("ceramic", "Cup", "glazed_ceramic"), ("foliage", "Bush", "foliage_cluster"),
    ("leather", "Rug", None), ("glass", "Floor", None),
])
def test_handpainted_substrings_and_family_defaults(family, role, key):
    assert handpainted.resolve(None, family, role) == key
    assert handpainted.scalar_color(family, "ab18ef", role) == "ab18ef"


@pytest.mark.parametrize("family,role,color,expected", [
    ("glass", "Nav", "123456", "57717e"), ("wood", "Warning", "abcdef", "abcdef"),
    ("emissive", "WindowWarning", endfield.CYAN, endfield.DIFFUSER),
    ("emissive", "WallLampAlert", "123456", endfield.AMBER),
    ("emissive", "FloorFixtureNav", "123456", endfield.CYAN),
    ("emissive", "CeilingSconce", endfield.AMBER.lower(), endfield.AMBER),
    ("emissive", "OperationStrip", "123456", endfield.AMBER),
    ("emissive", "Safety", endfield.CYAN.lower(), endfield.CYAN),
    ("emissive", "Navigation", endfield.DIFFUSER.lower(), endfield.DIFFUSER),
    ("emissive", "Indicator", "123456", endfield.CYAN),
    ("emissive", "Navbar", "123456", endfield.DIFFUSER),
])
def test_scalar_color(family, role, color, expected):
    assert endfield.scalar_color(family, color, role) == expected


@pytest.mark.parametrize("key,role,color,expected", [
    ("modular_panel", "WallClock", "123456", "prop"),
    ("carbon_weave", "PatternedRedRug", "123456", "prop"),
    ("carbon_weave", "patternedrug", "123456", "prop"),
    ("carbon_weave", "FloorPatternedRug", "123456", "687780"),
    ("carbon_weave", "Floor", "123456", "687780"),
    ("carbon_weave", "CarpetDrape", "123456", "687780"),
    ("carbon_weave", "Curtains", "123456", "435361"),
    ("carbon_weave", "Tablecloth", "123456", "596968"),
    ("carbon_weave", "Table_Cloth", "123456", "596968"),
    ("carbon_weave", "WorkSurface", "123456", "596968"),
    ("modular_panel", "WallsPicture", "123456", "palette"),
    ("brushed_titanium", "RoofJar", "123456", "palette"),
    ("brushed_titanium", "Yarn", "123456", "prop"),
    ("anodized_slate", "SewingBox", "123456", "prop"),
    ("technical_polymer", "WarmSeat", "123456", "warm"),
    ("technical_polymer", "Seat", "ad9270", "warm"),
    ("technical_polymer", "Cushion", "123456", "upholstery"),
    ("technical_polymer", "Chair", "123456", "upholstery"),
    ("anodized_slate", "Chair", "123456", "frame"),
    ("anodized_slate", "SecondaryChair", "123456", "secondary"),
    ("anodized_slate", "Seat", "60717b", "secondary"),
    ("technical_polymer", "Plain", "123456", "palette"),
])
def test_effective_color(key, role, color, expected):
    target = hex_to_linear_rgb(endfield.PALETTE[key])
    if expected == "prop":
        target = endfield._prop_color(color, target)
    elif expected in endfield.HERO_TARGETS:
        shade, strength = endfield.HERO_TARGETS[expected]
        lab = linear_rgb_to_oklab(hex_to_linear_rgb(color))
        target = oklab_to_linear_rgb(lab + strength * (linear_rgb_to_oklab(hex_to_linear_rgb(shade)) - lab))
    elif expected != "palette":
        target = hex_to_linear_rgb(expected)
    np.testing.assert_array_equal(endfield._effective_color(key, color, tokenize_role(role)), target)


@pytest.mark.parametrize("invalid", [
    {"role_materials": None}, {"role_materials": []}, {"role_materials": {"": "woven_rug"}},
    {"role_materials": {"Neon": "woven_rug"}}, {"role_materials": {"moss-rock": "woven_rug"}},
    {"role_materials": {"x" * 33: "woven_rug"}}, {"role_materials": {"x": ["woven_rug"]}},
    {"role_materials": {"x": "unknown"}}, {"role_materials": {"x": "cast_concrete"}},
    {"base_style": "endfield", "role_materials": {"x": "oak_planks"}},
    {"role_materials": {str(i): "oak_planks" for i in range(65)}},
    {"preserve_pigment_roles": None}, {"preserve_pigment_roles": "banner"},
    {"preserve_pigment_roles": {}}, {"preserve_pigment_roles": [42]},
    {"preserve_pigment_roles": [""]}, {"preserve_pigment_roles": ["guild banner"]},
    {"preserve_pigment_roles": ["Guild"]}, {"preserve_pigment_roles": ["x" * 33]},
    {"preserve_pigment_roles": ["flag", "flag"]}, {"preserve_pigment_roles": ["guild_banner", "guildbanner"]},
    {"preserve_pigment_roles": [str(i) for i in range(33)]},
])
def test_invalid_semantic_fields(tmp_path, invalid):
    with pytest.raises(ValueError):
        _theme(tmp_path, **invalid)


@pytest.mark.parametrize("token", ["_", "___"])
def test_empty_normalized_roles_only_allowed_in_v1_colors(tmp_path, token):
    with pytest.raises(ValueError, match="Invalid role token"):
        _theme(tmp_path, role_materials={token: "oak_planks"})
    with pytest.raises(ValueError, match="Invalid role token"):
        _theme(tmp_path, preserve_pigment_roles=[token])
    assert _theme(tmp_path, role_colors={token: "#112233"}).role_colors[token] == "#112233"


def test_semantic_limits_and_guidance(tmp_path):
    mapping = dict(cobblestone="hearth_stone", moss_rock="foliage_cluster", timber_beam="oak_planks",
                   neon_sign="glazed_ceramic", guild_banner="linen_fabric")
    mapping.update({str(i): "woven_rug" for i in range(59)})
    preserve = ["x" * 32, "guild_banner"] + [str(i) for i in range(30)]
    spec = _theme(tmp_path, role_materials=mapping, preserve_pigment_roles=preserve)
    assert spec.version == 1 and isinstance(spec.role_materials, MappingProxyType)
    assert spec.role_materials == mapping and spec.preserve_pigment_roles == tuple(preserve)
    with pytest.raises(TypeError):
        spec.role_materials["x"] = "painted_wood"
    for theme in (spec, _theme(tmp_path)):
        with active_style_spec(theme):
            data = json.loads(theme_guidance("genshin").split("requirements. ")[1])
            assert theme_guidance("endfield") == ""
        expected = dict(label=theme.label, description="", guidance="", palette_hex=list(theme.palette), role_colors={})
        if theme is spec:
            expected.update(role_materials=mapping, preserve_pigment_roles=preserve)
        assert data == expected
    assert all(field in _theme_contract() for field in (
        "role_materials", "preserve_pigment_roles", "longest normalized", "explicit IDs",
        "procedural", "glass, unlit and emissive", "Imported heroes"))


def test_v1_hashes(tmp_path):
    original = _theme(tmp_path)
    # Recorded with the v1 loader before semantic fields were introduced.
    assert original.spec_sha256 == original.legacy_sha256 == (
        "3d89a94b28c389a1e2745733ecda41d53a0553fff79a43855088fe2e016875b9")
    variants = [original, _theme(tmp_path, role_materials={}), _theme(tmp_path, preserve_pigment_roles=[]),
                _theme(tmp_path, role_materials={"path": "hearth_stone"}),
                _theme(tmp_path, role_materials={"path": "warm_plaster"}),
                _theme(tmp_path, preserve_pigment_roles=["flag"]),
                _theme(tmp_path, preserve_pigment_roles=["banner"])]
    assert len({s.spec_sha256 for s in variants}) == len(variants)
    assert all(s.spec_sha256 == s.legacy_sha256 for s in variants)


def test_material_specificity_family_and_explicit_precedence(tmp_path):
    mapping = dict(matte="warm_plaster", rock="hearth_stone", moss_rock="foliage_cluster",
                   mossrock="brushed_brass", moss_rock_2="glazed_ceramic", glass="oak_planks",
                   unlit="oak_planks", emissive="oak_planks")
    hashes = set()
    for entries in (mapping, dict(reversed(mapping.items()))):
        spec = _theme(tmp_path, role_materials=entries)
        hashes.add(spec.spec_sha256)
        pack = ThemeMaterialPack(handpainted, spec)
        assert pack.role_material("matte", "MossRock03") == "foliage_cluster"
        assert pack.role_material("glass", "MossRock03") is None
        assert pack.resolve(None, "matte", "OutcropMossRock2") == "glazed_ceramic"
        assert pack.resolve(None, "matte", "MossRock03") == "foliage_cluster"
        assert pack.resolve(None, "matte", "MossFlatRock") == "hearth_stone"
        assert pack.resolve(None, "matte", "Rocket") == "warm_plaster"
        assert pack.resolve(None, "matte", "Fireplace") == "warm_plaster"
        assert pack.resolve(None, "wood", "TimberBeam") == "oak_planks"
        assert pack.resolve("foliage_cluster", "matte", "MossRock") == "foliage_cluster"
        assert pack.resolve("hearth_stone", "matte", "MossRock") == "hearth_stone"
        for family in ("glass", "unlit", "emissive"):
            assert pack.resolve(None, family, "MossRock") is None
            with pytest.raises(ValueError, match="conflicts"):
                pack.resolve("foliage_cluster", family, "MossRock")
        with pytest.raises(ValueError, match="conflicts"):
            pack.resolve("foliage_cluster", "wood", "Plain")
        for invalid in ([], False, "fake"):
            with pytest.raises(ValueError, match="Unknown material_id"):
                pack.resolve(invalid, "matte", "MossRock")
    assert len(hashes) == 1
    theme = _theme(tmp_path, base_style="endfield", role_materials={"floor": "cast_concrete"})
    pack = ThemeMaterialPack(endfield, theme)
    assert pack.resolve(None, "wood", "Floor") == "cast_concrete"
    assert pack.resolve("ribbed_deck", "wood", "Floor") == "ribbed_deck"


@pytest.mark.parametrize("uid,family,expected", [
    ("Bookcase", "wood", False), ("Bookcase", "metal", False), ("BOOKCASE", "fabric", True),
    ("Bookcase", "matte", True), ("Bookcase", "leather", True), ("Frame", "wood", True),
    ("ChairFrame", "wood", False), ("ArtFrame", "wood", True), ("sketchbook", "wood", True),
    ("BooksShelf", "wood", True), ("LampPoster", "matte", False), ("Hearth", "matte", False),
])
def test_default_pigments(uid, family, expected):
    assert _is_artwork(uid, family) is is_preserved_pigment(uid, family) is expected
    assert is_preserved_pigment(uid, family, [uid])  # Explicit spans precede lamp and bookcase exceptions.


@pytest.mark.parametrize("style,base,key,floor", [
    ("genshin", handpainted, "linen_fabric", .15), ("endfield", endfield, "carbon_weave", .55),
])
@pytest.mark.parametrize("tinted", [False, True])
def test_preserve_contrast(tmp_path, style, base, key, floor, tinted):
    Image.new("RGB", (2, 2), "#cdb089").save(tmp_path / "banner.png")
    override = dict(tint_hex="#b97e62") if tinted else dict(albedo="banner.png")
    spec = _theme(tmp_path, base_style=style, materials={key: override},
                  preserve_pigment_roles=["guild_banner", "lantern_banner"])
    pack = ThemeMaterialPack(base, spec)
    assert pack.preserves_pigment("GuildBanner", "fabric")
    assert not pack.preserves_pigment("GuildTallBanner", "fabric")

    def factor(uid, color):
        mat = dict(name=f"{uid}_fabric_0", extras=dict(family="fabric"), normalTexture={}, pbrMetallicRoughness={})
        pack.finish(mat, key, color, np.ones(3))
        return mat["pbrMetallicRoughness"]["baseColorFactor"]

    for color in ("302c28", "efe6cb"):
        source = hex_to_linear_rgb(color)
        for uid in ("GuildBanner", "LampLanternBanner01", "lantern_banner_lamp"):
            assert factor(uid, color) == [*source, 1.]
        ordinary = floor + (1 - floor) * source if tinted else np.ones(3)
        for uid in ("GuildTallBanner", "LampPoster", "Banner"):
            assert factor(uid, color) == [*ordinary, 1.]


def test_outdoor_scene_through_author_and_construct(tmp_path):
    mapping = dict(cobblestone="hearth_stone", moss_boulder="foliage_cluster", guild_banner="linen_fabric",
                   street_lantern="brushed_brass")
    theme = _theme(tmp_path, role_materials=mapping, preserve_pigment_roles=["guild_banner"],
                   materials={"linen_fabric": {"tint_hex": "#ace0ba"}})
    expected = {"cobblestone_path": ("matte", "hearth_stone"), "moss_boulder": ("foliage", "foliage_cluster"),
                "guild_banner": ("fabric", "linen_fabric"), "street_lantern": ("metal", "brushed_brass")}
    groups = []
    for i, uid in enumerate(expected):
        part = dict(op="box", size=[.4, .2, .4], family="matte", color="#302c28")
        groups.append(dict(uid=uid, at=[i, 0, 0], parts=[part]))
    groups[1]["parts"][0].update(op="rock", material_id="foliage_cluster")
    groups[2]["parts"].append(dict(groups[2]["parts"][0], at=[0, .25, 0], color="#efe6cb"))
    groups[3]["parts"].append(dict(op="ball", at=[0, .25, 0], family="emissive", color="#ffffaa"))
    with active_style_spec(theme):
        boulder = groups[1]["parts"][0]
        assert resolve_part_material(boulder, "genshin", "moss_boulder", "moss_boulder") == (
            "matte", "matte", "foliage_cluster")
        assert resolve_part_material(boulder, "genshin", "Other", "moss_boulder") == (
            "matte", "matte", "foliage_cluster")
        saved = sanitize_spec_materials(dict(groups=groups), "genshin")
        assert saved == dict(groups=groups)
        meta = compile_anime_spec(saved, tmp_path, dict(objects=[], relations=[]), "genshin")
    assert get_pack("genshin") is handpainted
    doc, _ = load_glb(tmp_path / "world.glb")
    assert set(meta["texture_manifest"]["images"]) == set(mapping.values())
    assert len(doc["materials"]) == len(meta["parts"]) == 6
    for mat in doc["materials"]:
        name = mat["name"]
        uid, family, index = name.rsplit("_", 2)
        pair = ("emissive", None) if family == "emissive" else expected[uid]
        for row in (mat["extras"], meta["parts"][name]):
            assert (row["family"], row["material_id"]) == pair
        if uid == "guild_banner":
            source = hex_to_linear_rgb(("302c28", "efe6cb")[int(index)])
            assert mat["pbrMetallicRoughness"]["baseColorFactor"] == [*source, 1.]
    assert "street_lantern_emissive_1" in meta["parts"]


def test_translation_respects_both_themes(tmp_path):
    prior = _theme(tmp_path, role_materials={"moss_boulder": "foliage_cluster"})
    target = _theme(tmp_path, base_style="endfield", role_materials={"moss_boulder": "cast_concrete"})
    spec = dict(groups=[dict(uid="MossBoulder", parts=[
        dict(family="matte", material_id="foliage_cluster"), dict(family="matte"), dict(family="emissive")])])
    with active_style_spec(target):
        result = translate_spec(spec, "genshin", "endfield", dict(objects=[]), source_theme=prior)
        explicit, automatic, protected = result["groups"][0]["parts"]
        assert explicit == dict(family="foliage", material_id="synthetic_moss")
        assert automatic == dict(family="matte")
        assert get_pack("endfield").resolve(None, automatic["family"], "MossBoulder") == "cast_concrete"
        assert protected == dict(family="emissive")


@pytest.mark.parametrize("origin", ["endfield", "toon"])
@pytest.mark.parametrize("raw,canonical,expected,color", [
    ("2Box", "Obj_2Box", "linen_fabric", "#223344"),
    ("Prop" + "1" * 36 + " Banner", "Prop" + "1" * 36, "painted_wood", "#fefefe"),
])
def test_translation_matches_canonical_uid(tmp_path, origin, raw, canonical, expected, color):
    theme = _theme(tmp_path, role_materials={"obj_2": "linen_fabric", "banner": "linen_fabric"},
                   preserve_pigment_roles=["obj_2", "banner"])
    binding = dict(objects=[dict(uid=canonical, measured_color="#fefefe")], relations=[])
    part = dict(op="box", size=[.2] * 3, family="wood", color="#223344")
    spec = dict(groups=[dict(uid=raw, parts=[part])])
    with active_style_spec(theme):
        translated = translate_spec(spec, origin, "genshin", binding)
        saved = sanitize_spec_materials(translated, "genshin")
        group, = saved["groups"]
        assert group["uid"] == raw and group["parts"][0]["color"] == color
        saved_part = dict(part, color=color, material_id="painted_wood",
                          _translated_material=dict(style="genshin", material_id="painted_wood",
                                                    family="wood", source_family="wood"),
                          _translated_color=dict(style="genshin", color=color, source_color=part["color"]))
        if origin == "toon":
            saved_part["_translated_color"]["use_palette"] = False
        assert group["parts"] == [saved_part]
        compile_anime_spec(saved, tmp_path, binding, "genshin")
    doc, _ = load_glb(tmp_path / "world.glb")
    mat, = doc["materials"]
    assert mat["name"].rsplit("_", 2)[0] == canonical
    assert mat["extras"]["material_id"] == expected


def test_pigment_without_material_rule_and_explicit_precedence(tmp_path):
    binding = dict(objects=[], mood=dict(palette_hex=["#101010", "#fefefe"]))
    parts = [dict(family="wood", color="#223344"),
             dict(family="wood", color="#ddeeff", material_id="anodized_slate")]
    spec = dict(groups=[dict(uid="GuildBanner", parts=parts)])
    theme = _theme(tmp_path, preserve_pigment_roles=["guild_banner"])
    with active_style_spec(theme):
        translated = translate_spec(spec, "endfield", "genshin", binding)
    automatic, explicit = translated["groups"][0]["parts"]
    assert automatic == dict(parts[0], material_id="painted_wood",
                             _translated_material=dict(style="genshin", material_id="painted_wood",
                                                       family="wood", source_family="wood"),
                             _translated_color=dict(style="genshin", source_color="#223344", color="#223344"))
    assert explicit == dict(parts[1], material_id="painted_wood",
                            _translated_color=dict(style="genshin", source_color="#ddeeff", color="#ddeeff"))
    brass = _theme(tmp_path, role_materials={"guild_banner": "brushed_brass"})
    with active_style_spec(brass):
        updated = translate_spec(translated, "genshin", "genshin", binding, source_theme=theme)
        routed, retained = updated["groups"][0]["parts"]
        assert routed == dict(automatic, color="#fefefe", _translated_color=dict(
            automatic["_translated_color"], color="#fefefe"))
        assert retained == dict(explicit, color="#101010", _translated_color=dict(
            explicit["_translated_color"], color="#101010"))
        assert updated == translate_spec(spec, "endfield", "genshin", binding)
        pack = get_pack("genshin")
        for part, expected in ((routed, "brushed_brass"), (retained, "painted_wood")):
            family, key = compile_part_material(part, "genshin", "GuildBanner", "GuildBanner")
            assert pack.resolve(key, family, "GuildBanner") == expected


@pytest.mark.parametrize("origin,theme_name,uid,family,expected", [
    ("genshin", "cyberpunk", "Cabinet", "wood", "anodized_slate"),
    ("genshin", "cyberpunk", "Stone", "matte", "cast_concrete"),
    ("endfield", "medieval_tavern", "Ground", "wood", "oak_planks"),
])
def test_builtin_theme_keeps_translated_recipe(tmp_path, origin, theme_name, uid, family, expected):
    theme = load_style_spec(theme_name)
    binding = dict(objects=[], relations=[])
    spec = dict(groups=[dict(uid=uid, parts=[dict(op="box", size=[.2] * 3, family=family)])])
    with active_style_spec(theme):
        translated = translate_spec(spec, origin, theme.base_style, binding)
        saved = sanitize_spec_materials(translated, theme.base_style)
        part, = saved["groups"][0]["parts"]
        assert (part["material_id"], part["family"]) == (expected, family)
        compile_anime_spec(saved, tmp_path / "marked", binding, theme.base_style)
        marker = dict(style=theme.base_style, material_id=expected, family=family, source_family=family)
        if theme.base_style == "genshin":
            assert part.pop("_translated_color") == dict(style="genshin", source_color=None, color=None)
        assert part.pop("_translated_material") == marker
        compile_anime_spec(saved, tmp_path / "plain", binding, theme.base_style)
    for name in ("world.glb", "world.json"):
        assert (tmp_path / "marked" / name).read_bytes() == (tmp_path / "plain" / name).read_bytes()
    doc, _ = load_glb(tmp_path / "marked/world.glb")
    mat, = doc["materials"]
    assert (mat["extras"]["material_id"], mat["extras"]["family"]) == (expected, family)


def test_explicit_edit_clears_translation_provenance(tmp_path):
    part = dict(op="box", family="fabric", size=[.2] * 3)
    spec = dict(groups=[dict(uid="Banner", parts=[part])])
    translated = translate_spec(spec, "endfield", "genshin", dict(objects=[]))
    banner = translated["groups"][0]["parts"][0]
    assert "_translated_material" in banner
    # The theme keeps linen valid even when only the authored family changes.
    with active_style_spec(_theme(tmp_path, role_materials={"banner": "linen_fabric"})):
        for change in (dict(material_id="woven_rug"), dict(family="wood"), dict(color="#123456")):
            edit = dict(op="upsert", uid="Banner", group=dict(parts=[dict(banner, **change)]))
            result = apply_spec_edit(translated, edit, "genshin")
            updated = result["groups"][0]["parts"][0]
            assert updated["material_id"] == change.get("material_id", "linen_fabric")
            assert ("_translated_material" in updated) == ("color" in change)
            assert ("_translated_color" in updated) == ("color" not in change)


@pytest.mark.parametrize("repaint", [False, True])
def test_legacy_pigment_migrates_unless_repainted(tmp_path, repaint):
    finish = dict(style="genshin", family="wood", material_id="painted_wood", source_family="wood")
    pigment = dict(style="genshin", color="#101010", source_color="#223344")
    part = dict(family="wood", material_id="painted_wood", color="#123456" if repaint else "#101010",
                _translated_material={**finish, **pigment})
    spec = dict(groups=[dict(uid="GuildBanner", parts=[part])])
    expected = dict(part, _translated_material=finish)
    if not repaint:
        expected["_translated_color"] = pigment
    assert sanitize_spec_materials(spec, "genshin")["groups"][0]["parts"] == [expected]
    with active_style_spec(_theme(tmp_path, preserve_pigment_roles=["guild_banner"])):
        result = translate_spec(spec, "genshin", "genshin", dict(objects=[]))
    if not repaint:
        expected.update(color="#223344", _translated_color=dict(pigment, color="#223344"))
    assert result["groups"][0]["parts"] == [expected]


@pytest.mark.parametrize("uid,legacy", [("2Box", False), ("Obj_2Box", False), ("2Box", True)])
def test_canonical_cross_family_override_revalidated_on_switch(tmp_path, uid, legacy):
    part = dict(op="box", size=[.2] * 3, family="wood", material_id="linen_fabric")
    binding = dict(objects=[dict(uid="Obj_2Box")], relations=[])
    first = _theme(tmp_path, role_materials={"obj_2": "linen_fabric"})
    with active_style_spec(first):
        saved = sanitize_spec_materials(dict(groups=[dict(uid=uid, parts=[part])]), "genshin")
        assert saved["groups"][0]["parts"] == [part]
        if legacy:
            saved["groups"][0]["parts"][0].update(family="fabric", _compile_family=dict(style="genshin", family="wood"))
            assert sanitize_spec_materials(saved, "genshin")["groups"][0]["parts"] == [part]
        compile_anime_spec(saved, tmp_path / "first", binding, "genshin")
    second = _theme(tmp_path, role_materials={"obj_2": "brushed_brass"})
    with active_style_spec(second):
        updated = translate_spec(saved, "genshin", "genshin", binding, source_theme=first)
        assert updated["groups"][0]["parts"] == [dict(op="box", size=[.2] * 3, family="wood")]
        compile_anime_spec(updated, tmp_path / "second", binding, "genshin")
    for folder, key in (("first", "linen_fabric"), ("second", "brushed_brass")):
        doc, _ = load_glb(tmp_path / folder / "world.glb")
        mat, = doc["materials"]
        assert mat["name"].startswith("Obj_2Box_") and mat["extras"]["material_id"] == key


def _edit_finishes(source, out, uid, **options):
    edit_world(source, out.parent / "unused", "Keep the scene", out_work=out, skip_deliver=True,
               runner=lambda *args: '{"edits":[]}', **options)
    groups = read(out / "stage3_spec.json")["groups"]
    parts = next(g for g in groups if g["uid"] == uid)["parts"]
    return parts, _materials(out / "creation_build", sanitize_uid(uid))


def _edit_finish(source, out, uid, **options):
    (part,), (mat,) = _edit_finishes(source, out, uid, **options)
    return part, mat


def _materials(root, uid):
    doc, _ = load_glb(root / "world.glb")
    return [m for m in doc["materials"] if m["name"].startswith(uid + "_")]


def _material(root, uid):
    mat, = _materials(root, uid)
    return mat


def _endfield_part(root, raw_uid, family, theme=None):
    work = _fixture(root)
    binding = read(work / "stage2_binding.json")
    binding["style"] = "endfield"
    binding["objects"][0]["uid"] = sanitize_uid(raw_uid)
    write(work / "stage2_binding.json", binding)
    spec = read(work / "stage3_spec.json")
    group = next(g for g in spec["groups"] if g["uid"] == "Cabinet")
    group["uid"] = raw_uid
    group["parts"][0]["family"] = family
    with active_style_spec(theme):
        write(work / "stage3_spec.json", sanitize_spec_materials(spec, "endfield"))
    return work


def _check_replay(monkeypatch, work, out, uid, expected, *, expected_build=None, **options):
    def inspect(scene, dest, style, engine, *, settings, render):
        dest.mkdir()
        assert _materials(scene, uid) == expected
        if expected_build:
            _check_exports(scene, expected_build)
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    assert restyle_world(work, out, **options)["geometry_preserved"]


def _check_scalar_replay(monkeypatch, work, out, uid, theme, expected):
    _check_replay(monkeypatch, work, out, uid, [expected], style_spec=theme.source_path)
    with active_style_spec(theme):
        compile_anime_spec(read(work / "stage3_spec.json"), out / "compiled",
                           read(work / "stage2_binding.json"), theme.base_style)
    # Other groups can change the texture indices when compiled without translation.
    assert _material(out / "compiled", uid)["extras"] == expected["extras"]
    for name in ("world.glb", "world.json"):
        assert b"_translated_material" not in (out / "compiled" / name).read_bytes()


@pytest.mark.parametrize("uid,family", [("Chair", "fabric"), ("GuildBanner", "wood")])
def test_automatic_scalar_routes_by_source_family(tmp_path, monkeypatch, uid, family):
    work = _endfield_part(tmp_path / "original", uid, family)
    binding = read(work / "stage2_binding.json")
    binding["mood"] = dict(palette_hex=["#101010", "#888888", "#fefefe"])
    write(work / "stage2_binding.json", binding)
    first, stock = tmp_path / "industrial", tmp_path / "stock"
    if family == "wood":
        theme = _theme(tmp_path, base_style="endfield", role_materials={"banner": "technical_polymer"})
        part, mat = _edit_finish(work, first, uid, style_spec=theme.source_path)
    else:
        part, mat = _edit_finish(work, first, uid, style="endfield")
    assert "material_id" not in part and mat["extras"]["material_id"] == "technical_polymer"
    scalar, mat = _edit_finish(first, stock, uid, style="genshin")
    assert mat["extras"]["family"] == "leather" and mat["extras"]["material_id"] is None
    assert scalar["_translated_material"] == dict(style="genshin", family="leather",
                                                  material_id=None, source_family=family)
    assert scalar["_translated_color"] == dict(style="genshin", color="#101010", source_color=part["color"])
    assert "_explicit_scalar" not in scalar
    saved = read(stock / "stage3_spec.json")
    assert sanitize_spec_materials(saved, "genshin") == saved
    for name in ("world.glb", "world.json"):
        exported = (stock / "creation_build" / name).read_bytes()
        assert b"_translated_material" not in exported and b"source_color" not in exported

    for rule, preserve in (("fabric", []), ("wood", []), ("leather", []), (family, [uid.lower()])):
        case = "preserve" if preserve else rule
        target = _theme(tmp_path, role_materials={rule: "brushed_brass"}, preserve_pigment_roles=preserve)
        direct = _edit_finish(first, tmp_path / f"direct-{case}", uid, style_spec=target.source_path)
        assert direct[1]["extras"]["material_id"] == ("brushed_brass" if rule == family else None)
        color = "#fefefe" if rule == family else "#101010"
        if preserve:
            color = part["color"]
        assert direct[1]["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb(color), 1.])
        assert _edit_finish(stock, tmp_path / case, uid, style_spec=target.source_path) == direct
        _check_scalar_replay(monkeypatch, stock, tmp_path / f"replay-{case}", uid, target, direct[1])

    edited = tmp_path / "edited"
    group = next(g for g in saved["groups"] if g["uid"] == uid)
    edit = dict(op="upsert", uid=uid, group=dict(group, parts=[dict(scalar, color="#123456")]))
    edit_world(stock, tmp_path / "unused", "Repaint", out_work=edited, skip_deliver=True,
               runner=lambda *args: json.dumps(dict(edits=[edit])))
    brass = _theme(tmp_path, role_materials={family: "brushed_brass"})
    repainted, mat = _edit_finish(edited, tmp_path / "repainted", uid, style_spec=brass.source_path)
    assert repainted["color"] == "#123456" and mat["extras"]["material_id"] == "brushed_brass"
    assert mat["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb("#123456"), 1.])
    _check_scalar_replay(monkeypatch, edited, tmp_path / "replay-edited", uid, brass, mat)
    preserve = _theme(tmp_path, preserve_pigment_roles=[uid.lower()])
    preserved = tmp_path / "manual-preserved"
    manual, mat = _edit_finish(tmp_path / "repainted", preserved, uid, style_spec=preserve.source_path)
    assert manual["color"] == "#123456" and mat["extras"]["family"] == "leather"
    assert mat["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb("#123456"), 1.])
    _check_replay(monkeypatch, preserved, tmp_path / "manual-stock", uid, [mat], style="genshin")

    with active_style_spec(_theme(tmp_path, role_materials={"leather": "brushed_brass"})):
        for change in (dict(family="wood"), dict(material_id="brushed_brass"), dict(color="#123456")):
            edit = dict(op="upsert", uid=uid, group=dict(parts=[dict(scalar, **change)]))
            updated = apply_spec_edit(saved, edit, "genshin")
            group = next(g for g in updated["groups"] if g["uid"] == uid)
            result, = group["parts"]
            assert result.get("material_id") == change.get("material_id")
            assert ("_translated_material" in result) == ("color" in change)


def _two_color_checkpoint(tmp_path, uid, family, **finish):
    work = _endfield_part(tmp_path / "original", uid, family)
    binding = read(work / "stage2_binding.json")
    binding["mood"] = dict(palette_hex=["#101010", "#888888", "#fefefe"])
    write(work / "stage2_binding.json", binding)
    spec = read(work / "stage3_spec.json")
    group = next(g for g in spec["groups"] if g["uid"] == uid)
    colors = ["#223344", "#ddeeff"]
    group["parts"] = [dict(op="box", at=[0, .25 + i * .5, 0], size=[.8, .5, .1], family=family, color=color, **finish)
                      for i, color in enumerate(colors)]
    write(work / "stage3_spec.json", spec)
    sealed = tmp_path / "industrial"
    parts, _ = _edit_finishes(work, sealed, uid, style="endfield")
    assert parts == group["parts"]
    return sealed, colors


def _check_exports(build, expected):
    for name in ("world.glb", "world.json"):
        data = (build / name).read_bytes()
        assert b"_translated_color" not in data and b"source_color" not in data
        assert data == (expected / name).read_bytes()


@pytest.mark.parametrize("uid,family,finish,key,swatch", [
    ("GuildBanner", "wood", "anodized_slate", "painted_wood", "#101010"),
    ("Chair", "fabric", "carbon_weave", "linen_fabric", "#fefefe"),
    ("Chair", "leather", "technical_polymer", None, "#101010"),
])
def test_explicit_finish_pigment_replay(tmp_path, monkeypatch, uid, family, finish, key, swatch):
    work, colors = _two_color_checkpoint(tmp_path, uid, family, material_id=finish)
    stock = tmp_path / "stock"
    baseline = _edit_finishes(work, stock, uid, style="genshin")
    assert [p["color"] for p in baseline[0]] == [swatch, swatch]
    assert [p["_translated_color"]["source_color"] for p in baseline[0]] == colors
    assert len(baseline[1]) == 1
    role = uid.lower()
    matching = {"role_materials": {role: "brushed_brass"}}
    for case, rules in (("only", {}), ("unrelated", {"role_materials": {"floor": "hearth_stone"}}),
                        ("matching", matching)):
        theme = _theme(tmp_path, preserve_pigment_roles=[role], **rules)
        direct, chained = tmp_path / f"direct-{case}", tmp_path / f"chained-{case}"
        expected = _edit_finishes(work, direct, uid, style_spec=theme.source_path)
        assert _edit_finishes(stock, chained, uid, style_spec=theme.source_path) == expected
        _check_exports(chained / "creation_build", direct / "creation_build")
        _check_replay(monkeypatch, stock, tmp_path / f"replay-{case}", uid, expected[1],
                      expected_build=direct / "creation_build", style_spec=theme.source_path)
        for part, mat, color in zip(*expected, colors, strict=True):
            assert part["color"] == color
            assert part["_translated_color"] == dict(style="genshin", color=color, source_color=color)
            assert "_translated_material" not in part
            assert mat["extras"]["material_id"] == part.get("material_id") == key
            assert mat["extras"]["family"] == part["family"] == family
            if key is None:
                assert part["_explicit_scalar"] == dict(style="genshin", family="leather")
            assert mat["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb(color), 1.])
        back = tmp_path / f"back-{case}"
        assert _edit_finishes(chained, back, uid, style="genshin") == baseline
        _check_exports(back / "creation_build", stock / "creation_build")
        _check_replay(monkeypatch, chained, tmp_path / f"stock-{case}", uid, baseline[1],
                      expected_build=stock / "creation_build", style="genshin")

    # Repaint just one part. Its sibling must still recover the second authored color.
    group = next(g for g in read(stock / "stage3_spec.json")["groups"] if g["uid"] == uid)
    group["parts"][0]["color"] = "#123456"
    edit = dict(op="upsert", uid=uid, group=group)
    edited = tmp_path / "edited"
    report = edit_world(stock, tmp_path / "unused", "Repaint", out_work=edited, skip_deliver=True,
                        runner=lambda *args: json.dumps(dict(edits=[edit])))
    assert report["applied_edits"]
    theme = _theme(tmp_path, preserve_pigment_roles=[role], **matching)
    parts, mats = _edit_finishes(edited, tmp_path / "manual", uid, style_spec=theme.source_path)
    assert "_translated_color" not in parts[0]
    assert [p["color"] for p in parts] == ["#123456", colors[1]]
    assert [m["extras"]["material_id"] for m in mats] == [key, key]
    assert mats[0]["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb("#123456"), 1.])
    _check_replay(monkeypatch, edited, tmp_path / "manual-replay", uid, mats, style_spec=theme.source_path)
    back, _ = _edit_finishes(tmp_path / "manual", tmp_path / "manual-stock", uid, style="genshin")
    assert [p["color"] for p in back] == ["#123456", swatch]


@pytest.mark.parametrize("uid,family,role", [("GuildBanner", "wood", "guild_banner"), ("Chair", "fabric", "chair")])
@pytest.mark.parametrize("rules", [{}, {"role_materials": {"floor": "hearth_stone"}}])
def test_preserve_pigment_without_matching_finish(tmp_path, monkeypatch, uid, family, role, rules):
    work, colors = _two_color_checkpoint(tmp_path, uid, family)

    stock, preserved = tmp_path / "stock", tmp_path / "preserved"
    baseline = _edit_finishes(work, stock, uid, style="genshin")
    assert [p["color"] for p in baseline[0]] == ["#101010"] * 2
    assert len(baseline[1]) == 1
    theme = _theme(tmp_path, preserve_pigment_roles=[role], **rules)
    direct = _edit_finishes(work, tmp_path / "direct", uid, style_spec=theme.source_path)
    assert _edit_finishes(stock, preserved, uid, style_spec=theme.source_path) == direct
    _check_replay(monkeypatch, stock, tmp_path / "replay", uid, direct[1], style_spec=theme.source_path)
    for part, mat, color in zip(*direct, colors, strict=True):
        marker = part["_translated_color"]
        assert part["color"] == marker["color"] == marker["source_color"] == color
        assert mat["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb(color), 1.])

    _check_replay(monkeypatch, preserved, tmp_path / "replay-stock", uid, baseline[1], style="genshin")
    plain = _theme(tmp_path)
    assert _edit_finishes(preserved, tmp_path / "plain", uid, style_spec=plain.source_path) == baseline


@pytest.mark.parametrize("uid,family,stock_family,expected", [
    ("Chair", "fabric", "leather", "#456789"),
    ("GuildBanner", "wood", "leather", "#456789"),
    ("GraphicLamp", "matte", "unlit", "#fefefe"),
])
def test_reroute_unchanged_stock_pigment(tmp_path, monkeypatch, uid, family, stock_family, expected):
    work = _endfield_part(tmp_path / "original", uid, family)
    binding = read(work / "stage2_binding.json")
    if family == "matte":
        binding["mood"] = dict(palette_hex=["#101010", "#888888", "#fefefe"])
    else:
        binding["objects"][0].update(material="metal", measured_color="#456789")
    write(work / "stage2_binding.json", binding)
    spec = read(work / "stage3_spec.json")
    group = next(g for g in spec["groups"] if g["uid"] == uid)
    group["parts"][0]["color"] = "#223344"
    write(work / "stage3_spec.json", spec)
    if family == "wood":
        industrial = _theme(tmp_path, base_style="endfield", role_materials={"banner": "technical_polymer"})
        _edit_finish(work, tmp_path / "industrial", uid, style_spec=industrial.source_path)
        work = tmp_path / "industrial"

    stock = tmp_path / "stock"
    part, mat = _edit_finish(work, stock, uid, style="genshin")
    assert mat["extras"]["family"] == stock_family
    assert part["color"] == "#223344"
    target = _theme(tmp_path, role_materials={family: "brushed_brass"})
    direct = _edit_finish(work, tmp_path / "direct", uid, style_spec=target.source_path)
    assert direct[0]["color"] == expected and direct[1]["extras"]["material_id"] == "brushed_brass"
    assert direct[1]["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb(expected), 1.])
    assert _edit_finish(stock, tmp_path / "chained", uid, style_spec=target.source_path) == direct
    _check_replay(monkeypatch, stock, tmp_path / "replay", uid, [direct[1]], style_spec=target.source_path)
    marker = part["_translated_color"]
    assert marker["source_color"] == marker["color"] == "#223344"
    assert direct[0]["_translated_color"] == dict(marker, color=expected)
    _check_replay(monkeypatch, tmp_path / "chained", tmp_path / "back", uid, [mat], style="genshin")


@pytest.mark.parametrize("origin", ["toon", "ink"])
def test_untextured_source_keeps_measured_only_color_rule(tmp_path, origin):
    spec = dict(groups=[dict(uid="Chair", parts=[dict(family="fabric", color="#223344")])])
    binding = dict(objects=[], mood=dict(palette_hex=["#101010", "#888888", "#fefefe"]))
    stock = sanitize_spec_materials(translate_spec(spec, origin, "genshin", binding), "genshin")
    assert translate_spec(stock, "genshin", "genshin", binding) == stock
    with active_style_spec(_theme(tmp_path, role_materials={"chair": "brushed_brass"})):
        for objects, color in [([], "#223344"), ([dict(uid="Chair", material="metal", measured_color="#456789")],
                                               "#456789")]:
            binding["objects"] = objects
            direct = translate_spec(spec, origin, "genshin", binding)
            assert direct["groups"][0]["parts"][0]["color"] == color
            assert translate_spec(stock, "genshin", "genshin", binding) == direct


def test_default_artwork_preservation_on_theme_change(tmp_path):
    work = _endfield_part(tmp_path / "original", "Painting", "wood")
    binding = read(work / "stage2_binding.json")
    binding["mood"] = dict(palette_hex=["#101010", "#888888", "#fefefe"])
    write(work / "stage2_binding.json", binding)
    stock = tmp_path / "stock"
    part, _ = _edit_finish(work, stock, "Painting", style="genshin")
    assert part["color"] == "#101010"
    plain = _theme(tmp_path)
    direct = _edit_finish(work, tmp_path / "direct", "Painting", style_spec=plain.source_path)
    assert direct[0]["color"] == part["_translated_color"]["source_color"]
    assert _edit_finish(stock, tmp_path / "chained", "Painting", style_spec=plain.source_path) == direct


def test_reroute_rechecks_measured_color_against_resolved_family(tmp_path):
    spec = dict(groups=[dict(uid="Chair", parts=[dict(family="fabric", color="#223344")])])
    binding = dict(objects=[dict(uid="Chair", material="leather", measured_color="#456789")])
    stock = translate_spec(spec, "endfield", "genshin", binding)
    scalar, = stock["groups"][0]["parts"]
    assert scalar["color"] == "#456789"
    with active_style_spec(_theme(tmp_path, role_materials={"fabric": "brushed_brass"})):
        direct = translate_spec(spec, "endfield", "genshin", binding)
        assert direct["groups"][0]["parts"][0]["color"] == "#223344"
        assert translate_spec(stock, "genshin", "genshin", binding) == direct
        scalar["color"] = "#123456"
        edited = translate_spec(stock, "genshin", "genshin", binding)
        assert edited["groups"][0]["parts"][0]["color"] == "#123456"
        assert "_translated_color" not in edited["groups"][0]["parts"][0]


@pytest.mark.parametrize("suffix,family", [(" Fixture", "matte"), ("", "matte"), (" Fixture", "unlit")])
def test_matte_artwork_scalar_reroutes(tmp_path, monkeypatch, suffix, family):
    uid = "Art" + "1" * 37
    raw = uid + suffix
    first = _theme(tmp_path, base_style="endfield", role_materials={"wall": "modular_panel"})
    work = _endfield_part(tmp_path / "original", raw, family, first)
    checkpoint = tmp_path / "first"
    part, mat = _edit_finish(work, checkpoint, raw, style_spec=first.source_path)
    assert mat["extras"]["family"] == "unlit" and mat["extras"]["material_id"] is None
    if suffix and family == "matte":
        assert part["family"] == "unlit" and part["_compile_family"] == dict(style="endfield", family="matte")
        assert part["_translated_material"] == dict(style="endfield", family="unlit",
                                                     material_id=None, source_family="matte")
    else:
        assert part["family"] == family and "_translated_material" not in part
    target = _theme(tmp_path, base_style="endfield", role_materials={"art": "brushed_titanium"})
    updated, mat = _edit_finish(checkpoint, tmp_path / "second", raw, style_spec=target.source_path)
    assert updated["family"] == family
    assert mat["extras"]["material_id"] == ("brushed_titanium" if family == "matte" else None)
    assert mat["extras"]["family"] == ("metal" if family == "matte" else "unlit")
    _check_scalar_replay(monkeypatch, checkpoint, tmp_path / "replay", uid, target, mat)


def test_legacy_matte_hint_requires_stock_uid_rewrite(tmp_path):
    uid = "Art" + "1" * 37
    part = dict(family="unlit", _compile_family=dict(style="endfield", family="matte"))
    target = _theme(tmp_path, base_style="endfield", role_materials={"art": "brushed_titanium"})
    with active_style_spec(target):
        for suffix in (" Fixture", "", " Prop"):
            spec = dict(groups=[dict(uid=uid + suffix, parts=[part])])
            updated = translate_spec(spec, "endfield", "endfield", dict(objects=[]))
            assert updated["groups"][0]["parts"] == [dict(family="matte") if suffix == " Fixture" else part]


def test_replay_routes_by_pretranslation_family(tmp_path, monkeypatch):
    work = _fixture(tmp_path / "original", "endfield")
    assert _material(work / "creation_build", "Cabinet")["extras"]["material_id"] == "modular_panel"
    theme = _theme(tmp_path, role_materials={"matte": "brushed_brass"})
    first, repeat = tmp_path / "first", tmp_path / "repeat"
    part, mat = _edit_finish(work, first, "Cabinet", style_spec=theme.source_path)
    assert mat["extras"]["material_id"] == "warm_plaster"
    assert _edit_finish(first, repeat, "Cabinet", style_spec=theme.source_path) == (part, mat)

    def inspect(scene, dest, style, engine, *, settings, render):
        dest.mkdir()
        assert _material(scene, "Cabinet") == mat
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    assert restyle_world(repeat, tmp_path / "replay", style_spec=theme.source_path)["geometry_preserved"]
    extra = _theme(tmp_path, role_materials={"matte": "brushed_brass", "xyz": "woven_rug"})
    assert _edit_finish(repeat, tmp_path / "extra", "Cabinet", style_spec=extra.source_path) == (part, mat)
    assert part["family"] == "matte" and part["_translated_material"]["source_family"] == "wood"
    match = _theme(tmp_path, role_materials={"wood": "brushed_brass"})
    updated, routed = _edit_finish(first, tmp_path / "wood", "Cabinet", style_spec=match.source_path)
    assert updated == part and routed["extras"]["material_id"] == "brushed_brass"


@pytest.mark.parametrize("suffix,explicit", [(" Floor", False), ("", False), (" Floor", True)])
def test_author_uid_compatibility_id_reroutes(tmp_path, monkeypatch, suffix, explicit):
    monkeypatch.setattr("scenon.create.batch_author.author_images", lambda *_: [])
    uid = "Prop" + "1" * 36
    binding = _binding(1, "genshin")
    binding["objects"][0]["uid"] = uid
    part = dict(op="box", size=[.2] * 3, family="wood")
    if explicit:
        part["material_id"] = "painted_wood"
    spec = dict(groups=[dict(uid=uid + suffix, parts=[part])])
    first = _theme(tmp_path, role_materials={"wall": "warm_plaster"})
    with active_style_spec(first):
        folder, saved = author_and_compile(_observation(), binding, tmp_path, max_repairs=0,
                                           runner=lambda *args: json.dumps(spec))
        assert _material(folder, uid)["extras"]["material_id"] == "painted_wood"
        assert sanitize_spec_materials(saved, "genshin") == saved
    second = _theme(tmp_path, role_materials={"prop": "brushed_brass"})
    with active_style_spec(second):
        updated = translate_spec(saved, "genshin", "genshin", binding, source_theme=first)
        compile_anime_spec(updated, tmp_path / "second", binding, "genshin")
    expected = "painted_wood" if explicit else "brushed_brass"
    assert _material(tmp_path / "second", uid)["extras"]["material_id"] == expected
    saved_part, = saved["groups"][0]["parts"]
    assert ("_translated_material" in saved_part) == (bool(suffix) and not explicit)


def test_explicit_polymer_keeps_scalar_leather_across_themes(tmp_path):
    work = _fixture(tmp_path / "original")
    binding = read(work / "stage2_binding.json")
    binding["style"] = "endfield"
    binding["objects"][0]["uid"] = "GuildBanner"
    write(work / "stage2_binding.json", binding)
    spec = read(work / "stage3_spec.json")
    group = next(g for g in spec["groups"] if g["uid"] == "Cabinet")
    group["uid"] = "GuildBanner"
    group["parts"][0].update(family="leather", material_id="technical_polymer")
    write(work / "stage3_spec.json", spec)

    def edit(source, out, key, **options):
        part, mat = _edit_finish(source, out, "GuildBanner", **options)
        assert mat["extras"]["family"] == part["family"] == "leather"
        assert mat["extras"]["material_id"] == key
        if key:
            assert part["material_id"] == key and "_explicit_scalar" not in part
        else:
            assert "material_id" not in part
            for name in ("world.glb", "world.json"):
                assert b"_explicit_scalar" not in (out / "creation_build" / name).read_bytes()
        return part

    first, stock, brass = tmp_path / "industrial", tmp_path / "stock", tmp_path / "brass"
    theme = _theme(tmp_path, base_style="endfield", role_materials={"banner": "carbon_weave"})
    edit(work, first, "technical_polymer", style_spec=theme.source_path)
    scalar = edit(first, stock, None, style="genshin")
    second = _theme(tmp_path, role_materials={"banner": "brushed_brass"})
    assert edit(stock, brass, None, style_spec=second.source_path) == scalar
    assert edit(first, tmp_path / "direct", None, style_spec=second.source_path) == scalar
    edit(stock, tmp_path / "return", "technical_polymer", style_spec=first / "theme")
    edit(brass, tmp_path / "roundtrip", "technical_polymer", style_spec=first / "theme")
    assert scalar["_explicit_scalar"] == dict(style="genshin", family="leather")
    with active_style_spec(second):
        for change in (dict(family="wood"), dict(material_id="brushed_brass"), dict(color="#123456")):
            edit_part = dict(op="upsert", uid="GuildBanner", group=dict(parts=[dict(scalar, **change)]))
            updated = apply_spec_edit(read(stock / "stage3_spec.json"), edit_part, "genshin")
            banner = next(g for g in updated["groups"] if g["uid"] == "GuildBanner")
            assert ("_explicit_scalar" in banner["parts"][0]) == ("color" in change)


def test_stock_checkpoint_keeps_automatic_and_authored_finishes_distinct(tmp_path, monkeypatch):
    work = _fixture(tmp_path / "original")
    binding = read(work / "stage2_binding.json")
    binding["style"] = "endfield"
    binding["objects"][0]["uid"] = "GuildBanner"
    write(work / "stage2_binding.json", binding)
    spec = read(work / "stage3_spec.json")
    group = next(g for g in spec["groups"] if g["uid"] == "Cabinet")
    panel = dict(op="box", at=[0, .25, 0], size=[.8, .5, .1], family="wood", color="#223344")
    group.update(uid="GuildBanner", parts=[panel, dict(panel, at=[0, .75, 0], color="#ddeeff",
                                                       family="fabric", material_id="carbon_weave")])
    write(work / "stage3_spec.json", spec)

    def check_glb(root, expected):
        doc, _ = load_glb(root / "world.glb")
        assert [m["extras"]["material_id"] for m in doc["materials"]
                if m["name"].startswith("GuildBanner_")] == expected

    def edit(source, out, expected, **options):
        edit_world(source, tmp_path / "unused", "Keep the scene", out_work=out, skip_deliver=True,
                   runner=lambda *args: '{"edits":[]}', **options)
        check_glb(out / "creation_build", expected)
        groups = read(out / "stage3_spec.json")["groups"]
        return next(g for g in groups if g["uid"] == "GuildBanner")["parts"]

    first, stock = tmp_path / "industrial", tmp_path / "stock"
    theme = _theme(tmp_path, base_style="endfield", role_materials={"banner": "carbon_weave"})
    assert edit(work, first, ["carbon_weave"] * 2, style_spec=theme.source_path) == group["parts"]
    automatic, explicit = edit(first, stock, ["linen_fabric"] * 2, style="genshin")
    assert automatic["_translated_material"] == dict(style="genshin", family="fabric", material_id="linen_fabric",
                                                    source_family="wood")
    assert automatic["_translated_color"] == dict(style="genshin", source_color="#223344", color="#223344")
    assert explicit["material_id"] == "linen_fabric" and "_translated_material" not in explicit

    brass = _theme(tmp_path, role_materials={"banner": "brushed_brass"})
    expected = ["brushed_brass", "linen_fabric"]
    rerouted, retained = edit(stock, tmp_path / "brass", expected, style_spec=brass.source_path)
    assert rerouted == automatic
    assert retained == explicit

    def inspect(scene, dest, style, engine, *, settings, render):
        dest.mkdir()
        check_glb(scene, expected)
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    assert restyle_world(stock, tmp_path / "replay", style_spec=brass.source_path)["geometry_preserved"]


def test_cross_style_pigments_and_theme_switch(tmp_path, monkeypatch):
    work = _fixture(tmp_path / "original")
    binding = read(work / "stage2_binding.json")
    binding.update(style="endfield", mood=dict(palette_hex=["#101010", "#fefefe"]))
    binding["objects"][0].update(uid="GuildBanner", measured_color="#fefefe")
    write(work / "stage2_binding.json", binding)
    spec = read(work / "stage3_spec.json")
    group = next(g for g in spec["groups"] if g["uid"] == "Cabinet")
    colors = ["#223344", "#ddeeff"]
    group.update(uid="GuildBanner", parts=[
        dict(op="box", at=[0, .25 + i * .5, 0], size=[.8, .5, .1], family="wood", color=color)
        for i, color in enumerate(colors)])
    write(work / "stage3_spec.json", spec)
    tile = tmp_path / "banner.png"
    Image.new("RGB", (2, 2), "#cdb089").save(tile)
    linen = _theme(tmp_path, role_materials={"guild_banner": "linen_fabric"},
                   preserve_pigment_roles=["guild_banner"], materials={"linen_fabric": {"albedo": tile.name}})

    def check_glb(root, key, pigments):
        mats = _materials(root, "GuildBanner")
        for mat, color in zip(mats, dict.fromkeys(pigments), strict=True):
            assert mat["extras"]["material_id"] == key
            assert mat["pbrMetallicRoughness"]["baseColorFactor"] == pytest.approx([*hex_to_linear_rgb(color), 1.])

    def edit(source, name, theme, key, pigments):
        out = tmp_path / name
        edit_world(source, tmp_path / "unused", "Keep the scene", out_work=out, skip_deliver=True,
                   style_spec=theme and theme.source_path, runner=lambda *args: '{"edits":[]}')
        saved = read(out / "stage3_spec.json")
        banner = next(g for g in saved["groups"] if g["uid"] == "GuildBanner")
        for part, original, color in zip(banner["parts"], group["parts"], pigments, strict=True):
            assert part == dict(original, color=color, material_id="painted_wood",
                                _translated_material=dict(style="genshin", family="wood", source_family="wood",
                                                          material_id="painted_wood"),
                                _translated_color=dict(style="genshin", source_color=original["color"], color=color))
        check_glb(out / "creation_build", key, pigments)
        return out

    first = edit(work, "linen", linen, "linen_fabric", colors)
    tile.unlink()
    assert _prior_theme(first).spec_sha256 == linen.spec_sha256
    second = edit(first, "reloaded", None, "linen_fabric", colors)
    brass = _theme(tmp_path, role_materials={"guild_banner": "brushed_brass"})
    measured = ["#fefefe"] * 2
    edit(second, "brass", brass, "brushed_brass", measured)

    def inspect(scene, dest, style, engine, *, settings, render):
        dest.mkdir()
        check_glb(scene, "brushed_brass", measured)
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    result = restyle_world(second, tmp_path / "replay", style_spec=brass.source_path)
    assert result["geometry_preserved"] and result["style_spec_sha256"] == brass.spec_sha256


def test_create_edit_restyle_theme_round_trip(tmp_path, monkeypatch):
    work, edited = tmp_path / "created", tmp_path / "edited"
    tile = tmp_path / "custom.png"
    Image.new("RGB", (2, 2), "#996633").save(tile)
    spec = _theme(tmp_path, role_materials={"red_box": "linen_fabric"}, preserve_pigment_roles=["red_box"],
                  materials={"linen_fabric": {"albedo": tile.name}})
    assert spec.spec_sha256 != spec.legacy_sha256
    stub = _stub_runner("toon")

    def author(*args):
        doc = json.loads(stub(*args))
        for group in doc.get("groups", []):
            if group["uid"] == "RedBox":
                group["parts"][0]["material_id"] = "linen_fabric"
        return json.dumps(doc)

    create_world(_make_synthetic_capture(tmp_path / "capture"), tmp_path / "unused", "Room",
                 style_spec=spec.source_path, runner=author, skip_deliver=True, refine_rounds=0, work_dir=work)
    tile.unlink()
    (tmp_path / "style.json").unlink()
    edit_world(work, tmp_path / "unused", "Keep the theme", out_work=edited, skip_deliver=True,
               runner=lambda *args: '{"edits":[]}')
    for folder in (work, edited):
        staged = _prior_theme(folder)
        assert staged.spec_sha256 == spec.spec_sha256
        assert staged.role_materials == spec.role_materials
        assert staged.preserve_pigment_roles == spec.preserve_pigment_roles
        assert staged.tile_bytes == spec.tile_bytes
        group = next(g for g in read(folder / "stage3_spec.json")["groups"] if g["uid"] == "RedBox")
        assert group["parts"][0]["material_id"] == "linen_fabric"
        assert group["parts"][0]["family"] == "wood"

    def inspect(scene, dest, style, engine, *, settings, render):
        dest.mkdir()
        doc, _ = load_glb(scene / "world.glb")
        mats = [m for m in doc["materials"] if m["name"].startswith("RedBox_")]
        assert len(mats) == 2
        if style == "genshin":
            assert read(settings)["style_spec_sha256"] == spec.spec_sha256
            for mat, color in zip(mats, ("c84b3a", "a83a2c"), strict=True):
                assert mat["extras"]["material_id"] == "linen_fabric"
                assert mat["pbrMetallicRoughness"]["baseColorFactor"] == [*hex_to_linear_rgb(color), 1.]
        else:
            assert all(m["extras"]["material_id"] == "carbon_weave" for m in mats)
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    replay = restyle_world(edited, tmp_path / "replay", style_spec=edited / "theme")
    assert replay["style_spec_sha256"] == spec.spec_sha256
    assert restyle_world(edited, tmp_path / "industrial", style="endfield")["geometry_preserved"]

    changed = _theme(tmp_path, role_materials={"red_box": "brushed_brass"})
    updated = tmp_path / "updated"
    edit_world(edited, tmp_path / "unused", "Change the finish", style_spec=changed.source_path,
               out_work=updated, skip_deliver=True, runner=lambda *args: '{"edits":[]}')
    group = next(g for g in read(updated / "stage3_spec.json")["groups"] if g["uid"] == "RedBox")
    assert all("material_id" not in part for part in group["parts"])
    parts = read(updated / "creation_build/world.json")["parts"]
    assert parts["RedBox_metal_0"]["material_id"] == "brushed_brass"
