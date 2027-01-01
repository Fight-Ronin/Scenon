"""Material-only translation and winding-sensitive checks for accepted Creation meshes."""
from copy import deepcopy
import re

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from ..core.identifiers import sanitize_uid
from ..core.scene import Scene
from ..core.styles import get_profile
from ..style.color import hex_to_linear_rgb
from ..style.packs import PACKS, active_style_spec, current_style_spec, get_pack, get_theme_pack
from .construct import FAMILIES, is_explicit_scalar, part_family


TO_ENDFIELD = {
    "oak_planks": "ribbed_deck", "warm_plaster": "modular_panel",
    "hearth_stone": "cast_concrete", "woven_rug": "carbon_weave",
    "linen_fabric": "carbon_weave", "painted_wood": "anodized_slate",
    "foliage_cluster": "synthetic_moss", "glazed_ceramic": "ceramic_panel",
    "brushed_brass": "brushed_titanium",
}
TO_GENSHIN = {
    "cast_concrete": "hearth_stone", "modular_panel": "warm_plaster",
    "ribbed_deck": "oak_planks", "carbon_weave": "linen_fabric",
    "brushed_titanium": "brushed_brass", "anodized_slate": "painted_wood",
    "technical_polymer": None, "ceramic_panel": "glazed_ceramic",
    "synthetic_moss": "foliage_cluster",
}


def active_theme_pack(spec):
    return active_style_spec(spec)


def _translate(key, family, uid, obj, target):
    role = uid.lower()
    if key is None:
        return "technical_polymer" if family == "leather" and target == "endfield" else None
    if target == "endfield":
        if family == "fabric" and re.fullmatch(r"(floor|floorslab|ground)_?\d*", role):
            return "ribbed_deck"
        if key == "oak_planks" and re.search(
                "furniture|beam|trim|table|chair|cabinet|mantel|case|stand|sideboard|chest|shelf|desk|bench|sofa", role):
            return "anodized_slate"
        if key == "warm_plaster" and re.search("ceiling|masonry|brick|fireplace|hearth|stone", role):
            return "cast_concrete"
        if (key == "linen_fabric" and re.search("sofa|couch|chair|cushion|seat|upholster|bench", role)
                and not re.search("rug|carpet|curtain|cloth|drape", role)):
            return "technical_polymer"
        return TO_ENDFIELD[key]
    if key == "carbon_weave" and re.search("rug|carpet|tapestr", role):
        return "woven_rug"
    if key == "cast_concrete" and re.search("ceiling|wall", role) and not re.search("stone|brick|masonry", role):
        return "warm_plaster"
    if key == "technical_polymer" and obj.get("material") in ("fabric", "upholstery"):
        return "linen_fabric"
    return TO_GENSHIN[key]


def _surface(pack, material_id, family, uid):
    """Resolve the recipe and effective family as the procedural exporter does."""
    if pack is None:
        if material_id is not None:
            raise ValueError(f"Unknown material_id {material_id!r} on {uid}")
        return None, family
    key = pack.resolve(material_id, family, uid)
    if key:
        return key, pack.RECIPES[key][0]
    return None, "unlit" if family == "matte" else family


def theme_part_family(part, theme, raw_uid, uid):
    """Recover a legacy family rewrite only if the theme authorized it for the canonical UID alone."""
    family = part_family(part)
    hint = part.get("_compile_family")
    if (not theme or raw_uid == uid or not isinstance(hint, dict) or len(hint) != 2
            or hint.get("style") != theme.spec.base_style):
        return family
    original, key = hint.get("family"), part.get("material_id")
    if (isinstance(original, str) and original in FAMILIES and isinstance(key, str)
            and key in theme.RECIPES and theme.RECIPES[key][0] == family
            and theme.role_material(original, uid) == key):
        try:
            theme.resolve(key, original, raw_uid)
        except ValueError:
            return original
    return family


def matte_rewrite(style, raw_uid, uid):
    """Check the stock UID discrepancy independently of the incoming theme's rules."""
    pack = PACKS.get(style)
    return (pack is not None and raw_uid != uid and pack.resolve(None, "matte", uid) is None
            and pack.resolve(None, "matte", raw_uid) is not None)


def translated_source_family(part, style, raw_uid=None, uid=None):
    """Only trust automatic provenance while the saved finish is unchanged."""
    key, family = part.get("material_id"), part_family(part)
    marker = part.get("_translated_material")
    if key is None:
        if is_explicit_scalar(part, style):
            return None
        # Older matte graphics have only the compatibility hint.
        if (raw_uid is not None and family == "unlit"
                and part.get("_compile_family") == dict(style=style, family="matte")):
            return "matte" if matte_rewrite(style, raw_uid, uid) else None
    elif not isinstance(key, str):
        return None
    if not isinstance(marker, dict) or "material_id" not in marker:
        return None
    # Only older named recipes can omit the source family.
    original = marker.get("source_family", family if key else None)
    if (isinstance(original, str) and original in FAMILIES and marker.get("style") == style
            and marker.get("material_id") == key and marker.get("family") == family):
        return original
    return None


def translated_pigment(part):
    """Keep automatic pigment provenance until the part is repainted."""
    # Older checkpoints stored the pigment on the automatic finish.
    marker = part.get("_translated_color", part.get("_translated_material"))
    if (not isinstance(marker, dict) or marker.get("style") != "genshin"
            or "source_color" not in marker or "color" not in marker):
        return {}
    color, source = marker["color"], marker["source_color"]
    for value in (color, source):
        if value is not None and not (isinstance(value, str) and re.fullmatch("#?[a-fA-F0-9]{6}", value)):
            return {}
    if part.get("color") != color:
        return {}
    pigment = dict(style="genshin", color=color, source_color=source)
    if marker.get("use_palette") is False:
        pigment["use_palette"] = False
    return pigment


def _take_pigment(part):
    """Consume both checkpoint formats so a repaint cannot revive stale color history."""
    pigment = translated_pigment(part)
    part.pop("_translated_color", None)
    marker = part.get("_translated_material")
    if isinstance(marker, dict) and "source_color" in marker:
        part["_translated_material"] = {k: v for k, v in marker.items()
                                        if k not in ("color", "source_color", "use_palette")}
    return pigment


def _genshin_color(key, family, uid, obj, theme, palette):
    if family in ("unlit", "emissive", "glass") or (theme and theme.preserves_pigment(uid, family)):
        return None
    shade = obj.get("measured_color") if obj.get("material") in (None, family) else None
    if not shade and palette:
        # Keep plaster and glazed finishes light even when the second binding swatch is dark wood.
        if key in ("warm_plaster", "glazed_ceramic", "brushed_brass", "linen_fabric"):
            return palette[-1]
        return palette[0] if family in ("wood", "leather") else palette[len(palette)//2]
    if isinstance(shade, str) and re.fullmatch("#?[a-fA-F0-9]{6}", shade):
        return shade
    return None


def _apply_genshin_pigment(part, pigment, source_family, uid, obj, theme, palette):
    """Select from the effective finish, always starting with the authored pigment."""
    key, family = part.get("material_id"), part_family(part)
    if source_family and theme and (override := theme.role_material(source_family, uid)):
        key, family = override, theme.RECIPES[override][0]
    if pigment.get("use_palette") is False:
        palette = None
    color = _genshin_color(key, family, uid, obj, theme, palette) or pigment["source_color"]
    if color is None:
        part.pop("color", None)
    else:
        part["color"] = color
    part["_translated_color"] = dict(pigment, color=color)


def translate_spec(spec: dict, source_style: str, target_style: str, binding: dict, *, source_theme=None) -> dict:
    """Keep stock Genshin translations as the fallback for reversible theme overrides."""
    source, target = get_pack(source_style), get_pack(target_style)
    theme = get_theme_pack(target_style)
    # A saved cross-family ID can be valid only under the checkpoint's rules.
    prior = None
    if source_theme and source_theme.role_materials:
        with active_style_spec(source_theme):
            prior = get_theme_pack(source_style)
            source = prior or source
    result = deepcopy(spec)
    objects = {sanitize_uid(o["uid"]): o for o in binding["objects"]}
    swatches = (binding.get("mood") or {}).get("palette_hex") or []
    palette = sorted((s for s in swatches if isinstance(s, str) and re.fullmatch("#?[a-fA-F0-9]{6}", s)),
                     key=lambda s: hex_to_linear_rgb(s) @ [.2126, .7152, .0722])
    for group in result["groups"]:
        uid = sanitize_uid(group["uid"])
        obj = objects.get(uid, {})
        if source_style != target_style:
            group.setdefault("pattern", get_profile(source_style).default_pattern)
        for part in group["parts"]:
            authored = theme_part_family(part, prior, group["uid"], uid)
            if authored != part_family(part):
                part["family"] = authored
                part.pop("_compile_family")
            explicit = part.get("material_id")
            scalar = is_explicit_scalar(part, source_style)
            original = translated_source_family(part, source_style, group["uid"], uid)
            if not scalar or source_style != target_style:
                part.pop("_explicit_scalar", None)
            routing_family = original or authored
            if source_style == target_style == "genshin":
                if pigment := _take_pigment(part):
                    _apply_genshin_pigment(part, pigment, original, uid, obj, theme, palette)
                if original:
                    continue
            else:
                part.pop("_translated_color", None)
            # A saved scalar has already been resolved by the source pack.
            if original and prior and prior.role_material(original, uid):
                key, family = _surface(prior, None, original, uid)
            elif scalar or (original and explicit is None):
                key, family = None, authored
            else:
                key, family = _surface(source, explicit, authored, uid)
            automatic = not scalar and (explicit is None or original is not None)
            # Genshin keeps the translated finish. The compiler applies any role override.
            routed = (target_style == "endfield" and automatic and theme
                      and (not source or theme.role_material(routing_family, uid)))
            if not original or routed or source_style != target_style:
                part.pop("_translated_material", None)
            if source_style == target_style:
                if routed:
                    part.pop("material_id", None)
                    if original:
                        part["family"] = routing_family
                        part.pop("_compile_family", None)
                elif explicit is not None and prior:
                    # A cross-family ID may have been valid only under the old theme.
                    try:
                        target.resolve(explicit, authored, uid)
                    except ValueError:
                        part.pop("material_id")
                continue
            part.pop("material_id", None)
            if routed:
                family = routing_family
            elif target:
                key = (_translate(key, family, uid, obj, target_style) if source
                       else PACKS[target_style].resolve(None, family, uid))
                if key:
                    family = target.RECIPES[key][0]
                    part["material_id"] = target.resolve(key, family, uid)
                # Authored glass, emissive and unlit pass through without translation.
                if automatic and routing_family not in ("glass", "emissive", "unlit"):
                    part["_translated_material"] = dict(style=target_style, material_id=key, family=family,
                                                        source_family=routing_family)
                elif not automatic and not key:
                    part["_explicit_scalar"] = dict(style=target_style, family=family)
            part["family"] = family
            if target_style == "genshin":
                pigment = dict(style="genshin", source_color=part.get("color"))
                # Untextured sources use measured colors but never the binding palette.
                if not source:
                    pigment["use_palette"] = False
                _apply_genshin_pigment(part, pigment, routing_family if automatic else None, uid, obj, theme, palette)
    return result


def _canonical(triangles):
    # Cyclic rotations preserve the front face. Reflections do not.
    start = np.lexsort(triangles.transpose(2, 0, 1)[::-1])[:, 0]
    rows = triangles[np.arange(len(start))[:, None], (start[:, None] + np.arange(3)) % 3].reshape(-1, 9)
    return rows[np.lexsort(rows.T[::-1])]


def _same_triangles(a, b, atol):
    if a.shape != b.shape:
        return False
    if np.allclose(_canonical(a), _canonical(b), rtol=0, atol=atol):
        return True
    # A tiny perturbation can change sort order. Match one-to-one, including duplicates.
    tree = cKDTree(b.reshape(-1, 9))
    edges = 0
    for i in range(3):
        rotated = cKDTree(np.roll(a, i, axis=1).reshape(-1, 9))
        matches = rotated.sparse_distance_matrix(tree, atol, p=np.inf, output_type="coo_matrix")
        matches.data[:] = 1
        edges = edges + matches.tocsr()
    return np.all(maximum_bipartite_matching(edges) >= 0)


def assert_geometry_preserved(source: Scene, target: Scene, *, atol: float = 1e-6) -> None:
    if source.instances.keys() != target.instances.keys():
        raise ValueError("Changed Creation group IDs")
    for uid, a in source.instances.items():
        b = target.instances[uid]
        if ((a.collision, a.shadow) != (b.collision, b.shadow)
                or not np.allclose(a.transform, b.transform, rtol=0, atol=atol)
                or not np.allclose(a.mesh_transform, b.mesh_transform, rtol=0, atol=atol)):
            raise ValueError(f"Changed transform, pivot or flags on {uid}")
        left, right = a.world_mesh(), b.world_mesh()
        if (not np.allclose(left.bounds, right.bounds, rtol=0, atol=atol)
                or not _same_triangles(left.triangles, right.triangles, atol)):
            raise ValueError(f"Changed geometry on {uid}")
