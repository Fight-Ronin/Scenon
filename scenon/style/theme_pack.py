"""Apply a verified theme to a stock material pack without mutating shared recipes."""
from io import BytesIO
from types import MappingProxyType

import numpy as np
from PIL import Image

from ..core.style_spec import ExternalStyleSpec
from .color import (harmonize_base_color, hex_to_linear_rgb, linear_f32_to_srgb_u8,
                    srgb_u8_to_linear_f32)
from .semantic_rules import (AMBER, is_preserved_pigment, match_role_mapping,
                             normalize_role_token, sort_role_entries)


def _is_artwork(uid, family):
    """Compatibility entry point for the v1 artwork rules without theme extensions."""
    return is_preserved_pigment(uid, family)


def _png(pixels):
    output = BytesIO()
    Image.fromarray(pixels).save(output, "PNG", compress_level=2)
    return output.getvalue()


def _pixels(data, size):
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as source:
        image = source.convert("RGB")
        if image.size != (size, size):
            image = image.resize((size, size), Image.Resampling.LANCZOS)
        return np.array(image)


def _tint(pixels, swatch):
    # Preserve relative luminance, including seams and highlights. Center each
    # channel on the requested pigment instead of multiplying two dark pigments.
    rgb = srgb_u8_to_linear_f32(pixels)
    light = rgb @ np.array([.2126, .7152, .0722], dtype="f4")
    relief = light / max(float(light.mean()), 1e-8)
    target = hex_to_linear_rgb(swatch)
    return linear_f32_to_srgb_u8(relief[..., None] * target)


class ThemeMaterialPack:
    def __init__(self, base, spec: ExternalStyleSpec):
        self.base, self.spec = base, spec
        self.VERSION = base.VERSION
        self.HARMONIZATION_VERSION = base.HARMONIZATION_VERSION
        self.SIZE, self.SEED = base.SIZE, base.SEED
        self.HERO_TARGETS = base.HERO_TARGETS
        self._base_needs_albedo_mean = bool(base.NEEDS_ALBEDO_MEAN)
        self.NEEDS_ALBEDO_MEAN = bool(base.NEEDS_ALBEDO_MEAN or spec.role_colors)
        # Endfield's palette guides LLM authoring and the plan digest. Offline PBR
        # uses materials, role_colors, emissive and lighting.
        self.PALETTE = ({f"swatch_{i}": color for i, color in enumerate(spec.palette)}
                        if isinstance(base.PALETTE, dict) else base.PALETTE)
        self.RECIPES = dict(base.RECIPES)
        for key, override in spec.materials.items():
            if override.tile_m and key in self.RECIPES:
                family, _, *finish = self.RECIPES[key]
                self.RECIPES[key] = (family, override.tile_m, *finish)
        self._tiles = {}
        self._roles = sort_role_entries(spec.role_colors)
        self._role_materials = sort_role_entries(spec.role_materials)
        self._preserve_pigment_tokens = frozenset(map(normalize_role_token, spec.preserve_pigment_roles))

    def role_material(self, family, role):
        """Return only the theme's automatic override for a procedural part."""
        if family in ("glass", "unlit", "emissive"):
            return None
        return match_role_mapping(self._role_materials, family, role, self.spec.role_materials)

    def preserves_pigment(self, uid, family):
        """Use the same artwork and theme exceptions during translation and finishing."""
        return is_preserved_pigment(uid, family, self._preserve_pigment_tokens)

    def resolve(self, material_id, family, role):
        if material_id is not None:
            if not isinstance(material_id, str) or material_id not in self.RECIPES:
                raise ValueError(f"Unknown material_id {material_id!r}")
            if self.RECIPES[material_id][0] == family or self.role_material(family, role) == material_id:
                return material_id
        elif (override := self.role_material(family, role)) is not None:
            return override
        return self.base.resolve(material_id, family, role)

    def bake(self, material_id):
        cache_key = self.spec.spec_sha256, material_id
        if cache_key in self._tiles:
            return self._tiles[cache_key]
        tiles = dict(self.base.bake(material_id))
        override = self.spec.materials.get(material_id)
        if override:
            for slot in ("albedo", "normal", "orm"):
                custom = self.spec.tile_bytes.get((material_id, slot))
                tint = slot == "albedo" and override.tint_hex
                adjust = slot == "orm" and (override.roughness_scale != 1 or override.metallic_bias != 0)
                if not (custom or tint or adjust):
                    continue
                pixels = _pixels(custom or tiles[slot], self.SIZE)
                if tint:
                    pixels = _tint(pixels, tint)
                if adjust:
                    pixels[..., 1] = np.rint(pixels[..., 1] * override.roughness_scale).clip(0, 255)
                    pixels[..., 2] = np.rint(pixels[..., 2] + 255 * override.metallic_bias).clip(0, 255)
                tiles[slot] = _png(pixels)
        return self._tiles.setdefault(cache_key, MappingProxyType(tiles))

    def _role(self, family, uid):
        return match_role_mapping(self._roles, family, uid, self.spec.role_colors, skip_families=("unlit",))

    def scalar_color(self, family, color, uid):
        role = self._role(family, uid)
        return role[1:] if role else self.base.scalar_color(family, color, uid)

    def _accent(self, mat, rgb, role):
        override = self.spec.emissive
        pbr = mat["pbrMetallicRoughness"]
        factor = pbr.get("baseColorFactor", [1.] * 4)
        amber = np.allclose(rgb, hex_to_linear_rgb(AMBER), atol=1e-5)
        hue = role or (override.secondary_hex if amber else override.primary_hex)
        pigment = hex_to_linear_rgb(hue) if hue else np.asarray(factor[:3])
        glow = pigment if hue else np.asarray(mat.get("emissiveFactor", pigment))
        raw_glow = glow * override.strength
        peak = float(np.max(raw_glow))
        if peak > 1.0:
            mat["emissiveFactor"] = (raw_glow / peak).clip(0., 1.).tolist()
            mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {"emissiveStrength": peak}
        else:
            mat["emissiveFactor"] = raw_glow.clip(0., 1.).tolist()
            if "extensions" in mat:
                mat["extensions"].pop("KHR_materials_emissive_strength", None)
                if not mat["extensions"]:
                    del mat["extensions"]
        if self._base_needs_albedo_mean:
            pbr["baseColorFactor"] = [*(pigment * override.strength).clip(0, 1).tolist(), factor[3]]
        else:
            # Genshin adds 1.85 times the pigment even when emission is present.
            pbr["baseColorFactor"] = [0., 0., 0., factor[3]]

    def _finish_surface(self, mat, key, mean, source):
        family = mat["extras"]["family"]
        uid = mat.get("name", "").rsplit("_", 2)[0]
        role = self._role(family, uid)
        if family == "emissive" and self.spec.emissive:
            self._accent(mat, source, role)
            return
        pbr = mat["pbrMetallicRoughness"]
        factor = pbr.get("baseColorFactor", [1.] * 4)
        override = self.spec.materials.get(key)
        if override:
            if override.normal_scale is not None and "normalTexture" in mat:
                mat["normalTexture"]["scale"] = override.normal_scale
            if override.albedo or override.tint_hex:
                rgb = np.asarray(source)
                if not self.preserves_pigment(uid, family):
                    if override.tint_hex:
                        floor = .55 if self._base_needs_albedo_mean else .15
                        rgb = floor + (1 - floor) * rgb
                    else:
                        rgb = np.ones(3)
                factor = [*rgb.tolist(), factor[3]]
                pbr["baseColorFactor"] = factor
        if role:
            pbr["baseColorFactor"] = harmonize_base_color(
                factor, mean if mean is not None else (1., 1., 1.), role, strength=.7)

    def finish(self, mat, key, color, mean):
        # Stock Endfield divides by reflectance. A custom or tinted map can have a
        # completely black channel, which no multiplier can brighten.
        if mean is not None and ((key, "albedo") in self.spec.tile_bytes or
                                 (key in self.spec.materials and self.spec.materials[key].tint_hex)):
            mean = np.maximum(mean, 1e-8)
        self.base.finish(mat, key, color, mean)
        self._finish_surface(mat, key, mean, hex_to_linear_rgb(color))

    def remap_hero(self, imported, row):
        self.base.remap_hero(imported, row)
        for i, (attrs, mat, tiles) in enumerate(imported):
            extras = mat.get("extras", {})
            key = extras.get("material_id")
            if not tiles or key not in self.RECIPES:
                continue
            override = self.spec.materials.get(key)
            if override and (tile := override.tile_m):
                ratio = np.asarray(extras.get("tile_m", self.base.RECIPES[key][1])) / tile
                for name in ("TEXCOORD_0", "TEXCOORD_1"):
                    if name in attrs:
                        attrs[name] = attrs[name] * ratio
                extras["tile_m"] = list(tile)
            imported[i] = attrs, mat, self.bake(key)

    def harmonize_surfaces(self, imported, row, albedos):
        # Industrial conversion can replace indicator colors with a diffuser.
        pigments = [mat["pbrMetallicRoughness"].get("baseColorFactor", [1.] * 4)[:3]
                    for _, mat, _ in imported]
        self.base.harmonize_surfaces(imported, row, albedos)
        for i, (_, mat, _) in enumerate(imported):
            self._finish_surface(mat, mat["extras"].get("material_id"), albedos[i], pigments[i])
