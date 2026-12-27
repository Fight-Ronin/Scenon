"""Material pack modules share a small interface for textured Creation exports."""
from typing import Protocol

from . import endfield, handpainted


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


def get_pack(style: str | None) -> MaterialPack | None:
    return PACKS.get(style) if style is not None else None


def pack_profile(style: str) -> dict:
    """Fresh private plan metadata. Dynamic palettes come from the binding."""
    pack = PACKS[style]
    profile = dict(material_version=pack.VERSION, harmonization_version=pack.HARMONIZATION_VERSION)
    if pack.PALETTE is not None:
        profile.update(palette_hex=list(pack.PALETTE.values()), style=style, hero_targets=dict(pack.HERO_TARGETS))
    return profile
