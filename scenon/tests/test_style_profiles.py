"""Cross-layer contracts for style metadata, material packs and shipping shaders."""
from dataclasses import FrozenInstanceError, replace
import json

import pytest

from scenon import delivery
from scenon.core.styles import (
    PROFILES, STYLES, WORLD_STYLE_MAP, get_profile, policy_version, runtime_profile, strict_style,
    style_excludes_shader, template_shaders, textured_style,
)
from scenon.create import STYLES as CREATE_STYLES
from scenon.create import assets, author, compile, looks, refine_gates
from scenon.creation import construct
from scenon.delivery.build import TEMPLATES, _resources
from scenon.delivery.config import WORLD
from scenon.style import endfield, handpainted, packs


LABELS = {
    "lowpoly": ("Low Poly", "LOW POLY"),
    "voxel": ("Voxel", "VOXEL"),
    "ink": ("Anime · Ink", "ANIME  /  INK"),
    "toon": ("Anime · Toon", "ANIME  /  TOON"),
    "genshin": ("Anime · Genshin", "ANIME  /  GENSHIN"),
    "endfield": ("Anime · Endfield", "ANIME  /  ENDFIELD"),
}
SHARED = {
    "facets.gdshader", "atelier.gdshader", "animation.gdshader",
    "genshin_stylized.gdshader", "genshin_contour.gdshader",
}
EXCLUSIVE = "endfield_pbr.gdshader"


def test_registry_and_compatibility_exports():
    assert tuple(PROFILES) == tuple(STYLES) == tuple(LABELS)
    assert CREATE_STYLES == ("auto", *LABELS)
    assert STYLES == {key: label for key, (label, _) in LABELS.items()}
    assert STYLES.keys() == looks.STYLE_GUIDANCE.keys()
    assert delivery.STYLES is STYLES
    assert delivery.textured_style is compile.textured_style is refine_gates.textured_style is textured_style
    assert WORLD_STYLE_MAP == {"lowpoly": "LowPoly", "voxel": "Voxel"}
    assert WORLD is author.WORLD_STYLE_MAP is compile.WORLD_STYLE_MAP is WORLD_STYLE_MAP
    assert looks.WORLD_PITCH_RULES.keys() == WORLD_STYLE_MAP.keys()
    for name in ("_world_author_prompt", "_anime_author_prompt", "_compact_anchors", "_grounded_context_lines"):
        assert getattr(author, name) is getattr(looks, name)
    with pytest.raises(FrozenInstanceError):
        get_profile("toon").label = "Changed"


@pytest.mark.parametrize("key", LABELS)
def test_profile(key):
    profile = get_profile(key)
    assert profile is PROFILES[key] and profile.key == key
    assert (profile.label, profile.hud_label) == LABELS[key]
    assert profile.world_style == WORLD_STYLE_MAP.get(key)
    assert textured_style(key) is profile.textured is (key in {"genshin", "endfield"})
    assert strict_style(key) is profile.strict_gates is (key in {"genshin", "endfield"})
    assert policy_version(key) == profile.policy_version == {"genshin": 4, "endfield": 5}.get(key, 3)
    assert profile.shadow_tint == {"genshin": "888ac8", "endfield": "758BA1"}.get(key)
    assert profile.style_only_shader is (key == "endfield")
    assert profile.cloud_heroes is (key in {"genshin", "endfield"})
    assert profile.bundled_hero_library == {"genshin": "hero_library", "endfield": "endfield_hero_library"}.get(key)
    assert profile.bundled_hero_style is None
    expected_ink = {"ink": .85, "genshin": .76, "endfield": .30}.get(key, .35)
    assert looks.lighting_defaults(key)["ink"] == looks.lighting_defaults(key, prompt=True)["ink"] == expected_ink


def test_unknown_and_automatic_styles():
    for style in (None, "auto", "unknown"):
        assert not textured_style(style)
        assert not strict_style(style)
        assert packs.get_pack(style) is None
    with pytest.raises(KeyError):
        get_profile("unknown")
    with pytest.raises(KeyError):
        runtime_profile("unknown")
    assert policy_version("unknown") == 3


@pytest.mark.parametrize("key,surface,contour", [
    ("lowpoly", "facets", None),
    ("voxel", "facets", None),
    ("ink", "atelier", "animation"),
    ("toon", "atelier", "animation"),
    ("genshin", "genshin_stylized", "genshin_contour"),
    ("endfield", "endfield_pbr", "genshin_contour"),
])
def test_template_and_archive_shaders(key, surface, contour):
    profile = get_profile(key)
    assert profile.surface_shader == surface + ".gdshader"
    assert profile.contour_shader == (contour + ".gdshader" if contour else None)
    for name in (profile.surface_shader, profile.contour_shader):
        if name is not None:
            assert (TEMPLATES / name).is_file()
    assert isinstance(template_shaders(), frozenset)
    assert template_shaders() == SHARED | {EXCLUSIVE}
    shipped = {path.name for path, _ in _resources(TEMPLATES)
               if path.suffix == ".gdshader" and not style_excludes_shader(key, path.name)}
    assert shipped == (SHARED | {EXCLUSIVE} if key == "endfield" else SHARED)
    assert not style_excludes_shader(key, "walk.gd")


def test_new_style_can_opt_into_exclusive_surface_and_independent_gates(monkeypatch):
    extra = replace(get_profile("toon"), key="extra", surface_shader="extra.gdshader",
                    style_only_shader=True, strict_gates=True)
    monkeypatch.setitem(PROFILES, extra.key, extra)
    assert strict_style(extra.key) and not textured_style(extra.key)
    assert extra.surface_shader in template_shaders()
    for style in PROFILES:
        assert style_excludes_shader(style, extra.surface_shader) is (style != extra.key)
        assert not style_excludes_shader(style, extra.contour_shader)


def test_pack_registry_and_private_plan_metadata():
    assert construct.PACKS is packs.PACKS
    assert assets.industrial_profile is construct.industrial_profile
    assert construct.endfield is endfield and construct.handpainted is handpainted
    assert packs.PACKS == {"genshin": handpainted, "endfield": endfield}
    assert packs.PACKS.keys() == {key for key, profile in PROFILES.items() if profile.textured}
    assert looks.MATERIAL_EXAMPLES.keys() == packs.PACKS.keys()
    for key, pack in packs.PACKS.items():
        assert packs.get_pack(key) is pack
        assert looks.lighting_defaults(key)["shadow_tint"] == {"genshin": "a39ed4", "endfield": "758BA1"}[key]
        for family, (material, _) in looks.MATERIAL_EXAMPLES[key].items():
            assert pack.RECIPES[material][0] == family
        for hook in ("resolve", "bake", "remap_hero", "harmonize_surfaces", "scalar_color", "finish"):
            assert callable(getattr(pack, hook))
    assert packs.pack_profile("genshin") == dict(material_version=3, harmonization_version=3)
    profile = packs.pack_profile("endfield")
    assert profile == construct.industrial_profile() == dict(
        material_version=endfield.VERSION, harmonization_version=endfield.HARMONIZATION_VERSION, style="endfield",
        palette_hex=list(endfield.PALETTE.values()), hero_targets=endfield.HERO_TARGETS,
    )
    profile["palette_hex"].clear()
    profile["hero_targets"].clear()
    assert construct.industrial_profile()["palette_hex"]
    assert construct.industrial_profile()["hero_targets"]


@pytest.mark.parametrize("style", LABELS)
def test_runtime_profile(style):
    profile = get_profile(style)
    runtime = runtime_profile(style)
    assert json.loads(json.dumps(runtime, allow_nan=False)) == runtime
    assert (runtime["label"], runtime["hud_label"]) == LABELS[style]
    assert runtime["surface_shader"] == "res://" + profile.surface_shader
    assert runtime["contour_shader"] == ("res://" + profile.contour_shader if profile.contour_shader else None)
    assert runtime["textured"] is runtime["requires_forward_plus"] is profile.textured
    assert runtime["world"] is (style in WORLD_STYLE_MAP)
    assert runtime["comic"] is (style == "ink")
    assert runtime["shadow_tint"] == profile.shadow_tint
    assert runtime["accent_color"] == profile.accent_color
    assert len(bytes.fromhex(runtime["accent_color"].removeprefix("#"))) == 3

    # These defaults are used when a scene has no authored lighting rig.
    env = runtime["env_defaults"]
    rig = (env["sun"], env["sun_color"], env["sun_energy"], env["ambient"], env["ambient_color"], env["ink"])
    assert rig == {
        "genshin": ([-33, 202, 0], "ffdfac", 1.70, .26, "c4cef9", 1.),
        "endfield": ([-38, 202, 0], "F1F4F6", 1.60, .38, "DCE5EA", .30),
    }.get(style, ([-51, 31, 0], "ffecd2", .92, .72, "d3defb", .9))
    settings = ("sky_curve", "ground_curve", "background_energy_multiplier", "tonemap_white",
                "tonemap_exposure", "ssao_radius", "ssao_intensity", "adjustment_contrast",
                "adjustment_saturation", "glow_hdr_threshold", "reflection_intensity")
    assert "reflection_intensity" not in env
    mood_env = runtime_profile(style, mood_runtime=True)["env_defaults"]
    assert tuple(mood_env.get(key) for key in settings) == {
        "genshin": (.15, .10, 1.05, 5.5, 1., .25, 2.05, 1.12, 1.22, 1.65, .65),
        "endfield": (.22, .16, .96, 5.8, 1.07, .20, 1.12, 1.025, .98, 1.80, .90),
    }.get(style, (None, None, None, 4.7, None, .43, 2.2, None, None, 1.35, None))
    env["sun"][0] = 0
    assert runtime_profile(style)["env_defaults"]["sun"][0] < 0


def test_delivery_scripts_do_not_dispatch_on_style_names():
    for script in ("bake", "walk", "ink", "verify", "mood"):
        text = (TEMPLATES / f"{script}.gd").read_text()
        for style in PROFILES:
            assert f'"{style}"' not in text or style == "ink"  # Also an authored numeric setting.
        assert ".gdshader" not in text
