"""Shared style metadata for authoring, validation and Godot delivery."""
from dataclasses import asdict, dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class EnvironmentDefaults:
    """Daylight fallback for missing scene settings, independent of authoring presets."""
    sun: tuple[int, int, int] = (-51, 31, 0)
    sun_color: str = "ffecd2"
    sun_energy: float = .92
    ambient: float = .72
    ambient_color: str = "d3defb"
    ink: float = .9
    ssao_radius: float = .43
    ssao_intensity: float = 2.2
    shadow_distance: float = 32.
    shadow_bias: float = .035
    shadow_normal_bias: float = .43
    light_angular_distance: float = .62
    shadow_blur: float | None = None
    # Non-textured scenes opt into these settings with the filmic flag.
    tonemap_white: float = 4.7
    bloom_intensity: float = .24
    glow_hdr_threshold: float = 1.35
    glow_bloom: float = .01
    sky_top: str | None = None
    sky_horizon: str | None = None
    ground_horizon: str | None = None
    sky_ground: str | None = None
    sky_curve: float | None = None
    ground_curve: float | None = None
    background_energy_multiplier: float | None = None
    tonemap_exposure: float | None = None
    adjustment_contrast: float | None = None
    adjustment_saturation: float | None = None
    glow_hdr_scale: float | None = None
    glow_hdr_luminance_cap: float | None = None
    outline_color: str | None = None
    reflect_sky: bool = False
    reflection_intensity: float | None = None
    tilt_shift_dof: bool = False


@dataclass(frozen=True)
class StyleProfile:
    key: str
    label: str
    hud_label: str
    accent_color: str
    world_style: str | None
    textured: bool
    strict_gates: bool
    policy_version: int
    surface_shader: str
    contour_shader: str | None
    shadow_tint: str | None  # Runtime fallback. An authored lighting rig can override it.
    env_defaults: EnvironmentDefaults = EnvironmentDefaults()
    comic: bool = False
    style_only_shader: bool = False
    default_pattern: int = 0
    default_ink: float = .35
    uppercase_lighting: bool = False
    bundled_hero_style: str | None = None
    cloud_heroes: bool = False
    bundled_hero_library: str | None = None
    emission_model: str = "facet"


# Declaration order is also the CLI choice order.
PROFILES: dict[str, StyleProfile] = {
    p.key: p for p in (
        StyleProfile(
            "lowpoly", "Low Poly", "LOW POLY", "#8fd4a4", world_style="LowPoly",
            textured=False, strict_gates=False, policy_version=3,
            surface_shader="facets.gdshader", contour_shader=None, shadow_tint=None, default_pattern=1,
            env_defaults=EnvironmentDefaults(tilt_shift_dof=True),
        ),
        StyleProfile(
            "voxel", "Voxel", "VOXEL", "#f2b35e", world_style="Voxel",
            textured=False, strict_gates=False, policy_version=3,
            surface_shader="facets.gdshader", contour_shader=None, shadow_tint=None, default_pattern=1,
        ),
        StyleProfile(
            "ink", "Anime · Ink", "ANIME  /  INK", "#f06a50", world_style=None,
            textured=False, strict_gates=False, policy_version=3,
            surface_shader="atelier.gdshader", contour_shader="animation.gdshader",
            shadow_tint=None, comic=True, default_pattern=1, default_ink=.85,
        ),
        StyleProfile(
            "toon", "Anime · Toon", "ANIME  /  TOON", "#69b8f5", world_style=None,
            textured=False, strict_gates=False, policy_version=3,
            surface_shader="atelier.gdshader", contour_shader="animation.gdshader", shadow_tint=None,
        ),
        StyleProfile(
            "genshin", "Anime · Genshin", "ANIME  /  GENSHIN", "#77d9e8", world_style=None,
            textured=True, strict_gates=True, policy_version=4,
            surface_shader="genshin_stylized.gdshader", contour_shader="genshin_contour.gdshader",
            emission_model="additive",
            shadow_tint="888ac8", default_ink=.76, cloud_heroes=True, bundled_hero_library="hero_library",
            env_defaults=EnvironmentDefaults(
                sun=(-33, 202, 0), sun_color="ffdfac", sun_energy=1.70, ambient=.26, ambient_color="c4cef9",
                ink=1., outline_color="302443", sky_top="4d99ed", sky_horizon="ffdfb1",
                ground_horizon="e1e8f3", sky_ground="769fc6", sky_curve=.15, ground_curve=.10,
                background_energy_multiplier=1.05, tonemap_white=5.5, tonemap_exposure=1.,
                ssao_radius=.25, ssao_intensity=2.05, adjustment_contrast=1.12, adjustment_saturation=1.22,
                glow_hdr_threshold=1.65, glow_bloom=0., bloom_intensity=.12, reflection_intensity=.65,
                light_angular_distance=.85, shadow_blur=.95, shadow_bias=.024, shadow_normal_bias=.24,
                shadow_distance=19.,
            ),
        ),
        StyleProfile(
            "endfield", "Anime · Endfield", "ANIME  /  ENDFIELD", "#b7cddd", world_style=None,
            textured=True, strict_gates=True, policy_version=5,
            surface_shader="endfield_pbr.gdshader", contour_shader="genshin_contour.gdshader",
            emission_model="factor",
            shadow_tint="758BA1", style_only_shader=True, default_ink=.30, uppercase_lighting=True,
            bundled_hero_library="endfield_hero_library", cloud_heroes=True,
            env_defaults=EnvironmentDefaults(
                sun=(-38, 202, 0), sun_color="F1F4F6", sun_energy=1.60, ambient=.38, ambient_color="DCE5EA",
                ink=.30, outline_color="1E2B36", sky_top="7796AF", sky_horizon="DCE6EB",
                ground_horizon="B6C3CC", sky_ground="82919A", sky_curve=.22, ground_curve=.16,
                background_energy_multiplier=.96, tonemap_white=5.8, tonemap_exposure=1.07,
                ssao_radius=.20, ssao_intensity=1.12, adjustment_contrast=1.025, adjustment_saturation=.98,
                glow_hdr_threshold=1.80, glow_bloom=0., bloom_intensity=.065, reflection_intensity=.90,
                reflect_sky=True, glow_hdr_scale=.55, glow_hdr_luminance_cap=4.,
                light_angular_distance=1.20, shadow_blur=.90, shadow_bias=.022, shadow_normal_bias=.22,
                shadow_distance=20.,
            ),
        ),
    )
}
STYLES: dict[str, str] = {k: p.label for k, p in PROFILES.items()}
WORLD_STYLE_MAP: dict[str, str] = {k: p.world_style for k, p in PROFILES.items() if p.world_style}


def get_profile(style: str) -> StyleProfile:
    return PROFILES[style]


def runtime_profile(style: str, *, mood_runtime: bool = False) -> dict:
    """Return an independent, JSON-ready snapshot for a single registered style."""
    p = get_profile(style)
    env = {name: value for name, value in asdict(p.env_defaults).items() if value is not None}
    if not p.env_defaults.tilt_shift_dof:
        env.pop("tilt_shift_dof", None)
    if not mood_runtime:
        env.pop("reflection_intensity", None)
    env["sun"] = list(p.env_defaults.sun)
    profile = dict(
        key=p.key, label=p.label, hud_label=p.hud_label, accent_color=p.accent_color,
        textured=p.textured, requires_forward_plus=p.textured, comic=p.comic,
        world=p.world_style is not None, shadow_tint=p.shadow_tint,
        surface_shader="res://" + p.surface_shader,
        contour_shader="res://" + p.contour_shader if p.contour_shader else None,
        env_defaults=env,
    )
    if mood_runtime:
        profile["emission_model"] = p.emission_model
    return profile


def textured_style(style: str | None) -> bool:
    return style in PROFILES and PROFILES[style].textured


def strict_style(style: str | None) -> bool:
    return style in PROFILES and PROFILES[style].strict_gates


def policy_version(style: str) -> int:
    """Keep the legacy draft version for unrecognized checkpoint styles."""
    return PROFILES[style].policy_version if style in PROFILES else 3


def template_shaders() -> frozenset[str]:
    return frozenset(name for p in PROFILES.values() for name in (p.surface_shader, p.contour_shader) if name)


def style_excludes_shader(style: str, shader_name: str) -> bool:
    """Archives share all shaders except explicitly style-only surface shaders."""
    return any(p.style_only_shader and p.surface_shader == shader_name and p.key != style
               for p in PROFILES.values())


@dataclass(frozen=True)
class MoodPreset:
    """Absolute rig overrides. An unset field inherits the authored daylight snapshot."""
    elevation: float | None = None
    sun_energy: float | None = None
    sun_color: str | None = None
    ambient: float | None = None
    ambient_color: str | None = None
    practical: float = 1.
    window: float = 1.
    emissive: float = 1.
    sky_top: str | None = None
    sky_horizon: str | None = None
    ground_horizon: str | None = None
    sky_ground: str | None = None
    background_energy: float | None = None
    bloom_intensity: float | None = None
    exposure: float | None = None
    background: str | None = None
    version: int = 1


def _moods(golden, night):
    return MappingProxyType(dict(day=MoodPreset(), golden=golden, night=night))


_ATELIER = _moods(
    MoodPreset(-15, .85, "FFBE7B", .30, "F0D2BE", 1.15, .75, background="F7C194"),
    MoodPreset(-24, .18, "96B9EC", .27, "A4B8E1", 1.45, .15, background="23395D"),
)
MOODS = MappingProxyType({
    "genshin": _moods(
        MoodPreset(-15, 1.62, "FFB36B", .34, "F1CCBE", 1.18, .72, 1.10,
                   "6E79C8", "FFAC69", "E5B598", "846C81", .92, .18, 1.00),
        MoodPreset(-24, .16, "91B6F4", .26, "9BB4EA", 1.65, .12, 1.35,
                   "101D43", "384F83", "354464", "18283F", .35, .21, 1.08),
    ),
    "endfield": _moods(
        MoodPreset(-17, 1.22, "FFC48B", .32, "DCCBC2", 1.15, .65, 1.10,
                   "74849D", "EFB183", "BEA89A", "695F63", .78, .085, .98),
        MoodPreset(-26, .12, "8BB8F2", .28, "94B1D5", 1.55, .10, 1.45,
                   "0D1A30", "304864", "273B50", "142334", .28, .12, 1.07),
    ),
    "toon": _ATELIER,
    "ink": _ATELIER,
})
