"""Material pack modules share a small interface for textured Creation exports."""
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

from ..core.style_spec import ExternalStyleSpec
from . import endfield, handpainted
from .theme_pack import ThemeMaterialPack


class MaterialPack(Protocol):
    VERSION: int
    HARMONIZATION_VERSION: int
    SIZE: int
    SEED: int
    RECIPES: dict
    PALETTE: dict | None
    HERO_TARGETS: dict
    NEEDS_ALBEDO_MEAN: bool

    def resolve(self, material_id, family, role): ...
    def bake(self, material_id): ...
    def remap_hero(self, imported, row): ...
    def harmonize_surfaces(self, imported, row, albedos): ...
    def scalar_color(self, family, color, uid): ...
    def finish(self, mat, key, color, mean): ...


PACKS: dict[str, MaterialPack] = {"genshin": handpainted, "endfield": endfield}
_ACTIVE_SPEC: ContextVar[ExternalStyleSpec | None] = ContextVar("scenon_active_style_spec", default=None)
_ACTIVE_PACK: ContextVar[ThemeMaterialPack | None] = ContextVar("scenon_theme_pack", default=None)


@contextmanager
def active_style_spec(spec: ExternalStyleSpec | None):
    """Share baked tiles across repeated compiles only within this build."""
    token = _ACTIVE_SPEC.set(spec)
    cache = _ACTIVE_PACK.set(None)
    try:
        yield
    finally:
        _ACTIVE_PACK.reset(cache)
        _ACTIVE_SPEC.reset(token)


def current_style_spec(style: str | None) -> ExternalStyleSpec | None:
    spec = _ACTIVE_SPEC.get()
    return spec if spec is not None and style == spec.base_style else None


def get_theme_pack(style: str | None) -> ThemeMaterialPack | None:
    """Return the active theme's rules only for its own base style."""
    if spec := current_style_spec(style):
        pack = _ACTIVE_PACK.get()
        if pack is None:
            pack = ThemeMaterialPack(PACKS[style], spec)
            _ACTIVE_PACK.set(pack)
        return pack
    return None


def get_pack(style: str | None) -> MaterialPack | None:
    if pack := get_theme_pack(style):
        return pack
    return PACKS.get(style) if style is not None else None


def pack_profile(style: str) -> dict:
    """Include the active theme in the plan digest used by refinement."""
    pack = PACKS[style]
    profile = dict(material_version=pack.VERSION, harmonization_version=pack.HARMONIZATION_VERSION)
    if pack.PALETTE is not None:
        profile.update(palette_hex=list(pack.PALETTE.values()), style=style, hero_targets=dict(pack.HERO_TARGETS))
    if spec := current_style_spec(style):
        # The handpainted exporter applies a global palette pass. Preserve
        # authored RGB pixels when the theme supplies its own albedo maps.
        custom = any(slot == "albedo" for _, slot in spec.tile_bytes)
        palette = [] if custom and pack.PALETTE is None else list(spec.palette)
        # For Endfield these fields capture the LLM palette and plan identity.
        # Offline PBR is driven by materials, role_colors, emissive and lighting.
        profile.update(palette_hex=palette, style_spec_sha256=spec.spec_sha256)
    return profile
