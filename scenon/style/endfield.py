"""Industrial PBR finishes on periodic, metre-scaled charts."""
from functools import lru_cache
import re
from types import MappingProxyType

import cv2
import numpy as np

from .color import harmonize_base_color, hex_to_linear_rgb, linear_rgb_to_oklab, oklab_to_linear_rgb

VERSION = 2
HARMONIZATION_VERSION = 2
NEEDS_ALBEDO_MEAN = True
SEED = 8511
SIZE = 512

# Source family, repeat in metres, roughness interval, metallic interval.
RECIPES = {
    "cast_concrete": ("matte", (2.4, 2.4), (.77, .90), (0., 0.)),
    "modular_panel": ("matte", (1.2, 2.4), (.43, .58), (0., .05)),
    "ribbed_deck": ("metal", (1.2, .6), (.47, .62), (.68, .82)),
    "carbon_weave": ("fabric", (.4, .4), (.59, .74), (0., 0.)),
    "brushed_titanium": ("metal", (.6, .6), (.24, .39), (.88, 1.)),
    "anodized_slate": ("wood", (1., 1.), (.30, .43), (.58, .74)),
    "technical_polymer": ("leather", (.5, .5), (.44, .61), (0., 0.)),
    "ceramic_panel": ("ceramic", (.6, .6), (.20, .34), (0., 0.)),
    "synthetic_moss": ("foliage", (.6, .6), (.72, .90), (0., 0.)),
}
PALETTE = {
    "cast_concrete": "#B4B8B8",
    "modular_panel": "#D0D5D5",
    "ribbed_deck": "#84919A",
    "carbon_weave": "#64717A",
    "brushed_titanium": "#A8B2B9",
    "anodized_slate": "#465560",
    "technical_polymer": "#78858B",
    "ceramic_panel": "#DCE2E1",
    "synthetic_moss": "#718970",
}
HERO_TARGETS = {
    "frame": ("#40505C", .94),
    "secondary": ("#60717B", .90),
    "upholstery": ("#697E89", .88),
    "warm": ("#B69A75", .85),
    "metal": ("#A8B2B9", .95),
    "ceramic": ("#DCE2E1", .90),
    "foliage": ("#718970", .78),
    "matte": ("#B4B8B8", .90),
}
HERO_MAPS = {
    "wood": "anodized_slate",
    "metal": "brushed_titanium",
    "fabric": "technical_polymer",
    "leather": "technical_polymer",
    "ceramic": "ceramic_panel",
    "foliage": "synthetic_moss",
    "matte": "cast_concrete",
}
CYAN, AMBER, DIFFUSER = "52D9E8", "FFB45B", "DCEAF0"
_DEFAULT = {row[0]: key for key, row in RECIPES.items()}


def resolve(material_id, family, role):
    """Resolve a source semantic before the exporter assigns the final family."""
    if material_id is not None:
        if not isinstance(material_id, str) or material_id not in RECIPES:
            raise ValueError(f"Unknown material_id {material_id!r}")
        if RECIPES[material_id][0] != family and _automatic(family, role) != material_id:
            raise ValueError(f"material_id {material_id!r} conflicts with family {family!r}")
        return material_id
    return _automatic(family, role)


@lru_cache(maxsize=512)
def _tokens(role):
    """Split CamelCase, acronyms, digits and separators without matching word fragments."""
    words = re.findall(r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+", role)
    return frozenset(word.lower() for word in words)


_CURTAINS = {"curtain", "curtains", "drape", "drapes"}
_CARPETS = {"carpet", "carpets", "rug", "rugs"}
_SEATS = {"sofa", "chair", "chairs", "armchair", "seat", "couch", "bench"}
_PROPS = {"thread", "threads", "spool", "spools", "yarn", "swatch", "swatches", "book", "books",
          "notions", "jar", "bag", "fabrics", "tray", "prop", "props", "mug", "vase", "pencil", "notebook"}
_STRUCTURE = {"wall", "walls", "floor", "ground", "ceiling", "roof", "shell", "partition", "deck", "platform"}
_DETAILS = {"bookcase", "clock", "picture", "pictures", "artwork", "patternedrug"}


def _automatic(family, role):
    if family in ("glass", "unlit", "emissive", "ceramic", "foliage"):
        return _DEFAULT.get(family)
    words = _tokens(role)
    if words & {"handle", "fixture", "rail", "hardware", "pull", "hinge"}:
        return "brushed_titanium"
    if family == "matte":
        if words & {"art", "graphic", "graphics", "poster"}:
            return None
        if words & {"plant", "foliage", "moss", "fern"}:
            return "synthetic_moss"
        if words & {"ceramic", "sanitary", "basin", "sink", "toilet"}:
            return "ceramic_panel"
    if words & (_CARPETS | _CURTAINS | {"cloth", "tablecloth", "tapestry"}):
        return "carbon_weave"
    if words & {"floor", "ground", "deck", "platform"} and not words & {"lamp", "light", "fan"}:
        return "ribbed_deck"
    if family == "metal" or (family == "matte" and words & {"lamp", "sconce"}):
        return "brushed_titanium"
    if family == "leather" or words & {"upholstery", "upholstered", "cushion", "cushions"}:
        return "technical_polymer"
    if family == "fabric" and words & _SEATS:
        return "technical_polymer"
    if words & {"ceiling", "fireplace", "masonry", "brick", "hearth", "concrete"}:
        return "cast_concrete"
    if words & {"wall", "walls", "partition", "cabinet"} and not words & {"clock", "art", "artwork", "lamp", "sconce"}:
        return "modular_panel"
    return _DEFAULT.get(family)


def scalar_color(family, color, uid):
    if family == "glass":
        return "57717e"
    if family != "emissive":
        return color
    words = _tokens(uid)
    if words & {"window", "floor", "wall", "walls", "ceiling"} and not words & {"lamp", "fixture", "sconce"}:
        return DIFFUSER
    if color.upper() in (CYAN, AMBER, DIFFUSER):
        return color.upper()
    if words & {"safety", "warning", "amber", "alert", "operation"}:
        return AMBER
    if words & {"status", "nav", "navigation", "cyan", "indicator", "strip"}:
        return CYAN
    return DIFFUSER


def _prop_color(color, target):
    lab = .65*linear_rgb_to_oklab(hex_to_linear_rgb(color)) + .35*linear_rgb_to_oklab(target)
    lab[0] = np.clip(lab[0], .42, .79)
    lab[1:] *= .13 / max(.13, np.linalg.norm(lab[1:]))
    return oklab_to_linear_rgb(lab)


def _effective_color(key, color, words):
    target = hex_to_linear_rgb(PALETTE[key])
    # Wall-mounted graphics and patterned textiles carry pigment in the individual batches.
    if (RECIPES[key][0] in ("matte", "fabric") and not words & (_STRUCTURE - {"wall"})
            and (words & _DETAILS or {"patterned", "rug"} <= words)):
        return _prop_color(color, target)
    if key == "carbon_weave":
        if "floor" in words or words & _CARPETS:
            return hex_to_linear_rgb("687780")
        if words & _CURTAINS:
            return hex_to_linear_rgb("435361")
        if words & {"tablecloth", "worksurface"} or {"table", "cloth"} <= words or {"work", "surface"} <= words:
            return hex_to_linear_rgb("596968")
    if words & _STRUCTURE:
        return target
    if words & _PROPS or {"sewing", "box"} <= words:
        return _prop_color(color, target)
    slot = None
    if key == "technical_polymer":
        if color.upper() in ("AD9270", "B69A75") or "warm" in words:
            slot = "warm"
        elif words & (_SEATS | {"upholstery", "cushion"}):
            slot = "upholstery"
    elif key == "anodized_slate" and words & _SEATS:
        slot = "secondary" if "secondary" in words or color.upper() == "60717B" else "frame"
    if slot:
        shade, strength = HERO_TARGETS[slot]
        source = linear_rgb_to_oklab(hex_to_linear_rgb(color))
        return oklab_to_linear_rgb(source + strength*(linear_rgb_to_oklab(hex_to_linear_rgb(shade))-source))
    return target


def finish(mat, key, color, mean):
    """Set glTF factors in linear light, compensating for the tile's reflectance."""
    pbr = mat["pbrMetallicRoughness"]
    if not key:
        if mat["extras"]["family"] == "glass":
            pbr.update(roughnessFactor=.16, metallicFactor=.05)
        return
    # Procedural material names are <uid>_<family>_<batch>.
    uid = mat["name"].rsplit("_", 2)[0]
    factor = np.clip(_effective_color(key, color, _tokens(uid)) / mean, 0., 1.)
    pbr["baseColorFactor"] = [*factor.tolist(), 1.]
    mat["normalTexture"]["scale"] = normal_scale(key)


def normal_scale(key):
    if key == "cast_concrete":
        return .45
    if key in ("ribbed_deck", "brushed_titanium", "anodized_slate"):
        return .82
    return .65


def remap_hero(imported, row):
    """The bundled charts are in units of the original procedural repeat."""
    if not row.get("industrial_override"):
        return
    scale = row["normalization"]["uniform_scale"]
    for i, (attrs, mat, tiles) in enumerate(imported):
        if not tiles:
            continue
        extras = mat["extras"]
        key = HERO_MAPS[extras["family"]]
        family, tile, *_ = RECIPES[key]
        ratio = scale * np.asarray(extras["tile_m"]) / tile
        for chart in ("TEXCOORD_0", "TEXCOORD_1"):
            if chart in attrs:
                attrs[chart] = attrs[chart] * ratio
        extras.update(material_id=key, family=family, tile_m=list(tile))
        mat["normalTexture"]["scale"] = normal_scale(key)
        mat["pbrMetallicRoughness"].update(metallicFactor=1., roughnessFactor=1.)
        imported[i] = attrs, mat, bake(key)


def harmonize_surfaces(imported, row, albedos):
    if row.get("industrial_override"):
        harmonize_hero(imported, albedos, row["warm_upholstery"])


def harmonize_hero(imported, albedos, warm):
    """Preserve local lightness relief on the converted placement only."""
    primary = {}
    for i, (attrs, mat, _) in enumerate(imported):
        family = mat["extras"]["family"]
        a, b, c = attrs["POSITION"].reshape(-1, 3, 3).transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()
        if family not in primary or area > primary[family][0]:
            primary[family] = area, i
    for i, (_, mat, _) in enumerate(imported):
        family = mat["extras"]["family"]
        pbr = mat["pbrMetallicRoughness"]
        factor = pbr.get("baseColorFactor", [1.] * 4)
        if family == "emissive":
            mat.pop("emissiveFactor", None)
            pbr["baseColorFactor"] = [*hex_to_linear_rgb(DIFFUSER).tolist(), factor[3]]
            continue
        if family not in HERO_MAPS:
            continue
        main = primary[family][1]
        slot = family
        if family == "wood":
            slot = "frame" if i == main else "secondary"
        if family in ("leather", "fabric"):
            slot = "warm" if warm and i == main else "upholstery"
        target, strength = HERO_TARGETS[slot]
        pbr["baseColorFactor"] = harmonize_base_color(factor, albedos[i], target, strength=strength)


def _distance(t):
    return abs(t - np.floor(t + .5))


def _groove(distance, width):
    return np.exp(-np.square(distance / width))


def _png(rgb):
    pixels = np.rint(rgb).clip(0, 255).astype("u1")
    return cv2.imencode(".png", pixels[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])[1].tobytes()


def _range(interval, pattern):
    # Round inwards so quantization cannot exceed the physical interval.
    lo, hi = np.ceil(interval[0]*255), np.floor(interval[1]*255)
    return lo + (hi-lo)*np.clip(.5 + .5*pattern, 0., 1.)


def bake(material_id, seed=SEED):
    """Immutable RGB PNGs. Only the albedo is sRGB."""
    if not isinstance(material_id, str) or material_id not in RECIPES:
        raise ValueError(f"Unknown material_id {material_id!r}")
    return _bake(VERSION, material_id, seed)


@lru_cache(maxsize=27)
def _bake(version, key, seed):
    rng = np.random.default_rng([seed, version, *key.encode()])
    _, (width, height), rough, metal = RECIPES[key]
    y, x = np.indices((SIZE, SIZE), dtype="f4") / SIZE

    def noise(w, h=None):
        values = rng.uniform(-1, 1, (h or w, w)).astype("f4")
        return cv2.remap(values, x*w, y*(h or w), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)

    broad, fine, grit = noise(5), noise(54), noise(435)
    tone = 4*broad + 2*fine + 2*grit
    relief = .024*grit
    finish_noise = .36*broad + .38*fine + .45*grit
    edge = np.minimum(width*_distance(x), height*_distance(y))

    if key == "cast_concrete":
        aggregate = noise(193)
        seam = _groove(np.minimum(_distance(x*2), _distance(y*2)), .005)
        radius = np.hypot(_distance(2*x-.5), _distance(2*y-.5))
        ties = _groove(radius, .014)
        pores = np.clip((aggregate + .5*grit - .82)*2, 0, 1)
        tone += 4*aggregate - 12*seam - 39*ties - 16*pores
        relief += .08*aggregate - .27*seam - .89*ties - .16*pores
        finish_noise += .48*pores
    elif key == "modular_panel":
        # A narrow reveal surrounded by a softer beveled shoulder.
        gap = _groove(edge, .0024)
        lip = _groove(edge, .006)
        radius = np.hypot(_distance(x)*width-.032, _distance(y)*height-.032)
        ring = _groove(radius-.009, .0028)
        socket = _groove(radius, .004)
        tone -= 62*gap + 11*lip + 30*ring + 46*socket
        relief -= .78*gap + .42*lip + .27*ring + .45*socket
        finish_noise += .8*gap - .35*ring
    elif key == "ribbed_deck":
        # Sixteen ribs per 600 mm, cut by a transverse drainage channel.
        rib = _groove(_distance(y*16), .16)
        drain = _groove(_distance(x*2), .012)
        joint = _groove(edge, .003)
        tread = rib*(1-drain)
        tone += 5*tread - 37*drain - 30*joint
        relief += .87*tread - .71*drain - .48*joint
        finish_noise += .65*drain - .48*tread
    elif key == "carbon_weave":
        u, v = x*64, y*64
        warp = np.cos(2*np.pi*u)
        weft = np.cos(2*np.pi*v)
        # Two over, two under, offset by one yarn per row.
        over = (np.floor(u+.5) - np.floor(v+.5)) % 4 < 2
        yarn = np.where(over, warp, weft)
        backing = _groove(edge, .0018)
        tone += 9*yarn - 20*backing
        relief += .13*yarn - .1*backing
        finish_noise -= .46*yarn
    elif key == "brushed_titanium":
        brush = noise(6, 483)
        drag = noise(3, 148)
        tone += 2*brush + drag
        relief = .13*brush + .045*drag
        finish_noise = .82*brush + .38*drag + .17*grit
    elif key == "anodized_slate":
        satin = noise(23, 327)
        tone += 2*satin
        relief += .049*satin
        finish_noise += .48*satin
    elif key == "technical_polymer":
        grain = noise(266)
        lip = _groove(edge, .003)
        relief += .095*grain - .1*lip
        tone += 3*grain
        finish_noise += .33*grain - .53*lip
    elif key == "ceramic_panel":
        joint = _groove(edge, .0015)
        glaze = noise(11)
        tone += 2*glaze - 36*joint
        relief = .033*glaze + .01*grit - .58*joint
        finish_noise += .25*glaze + .75*joint
    elif key == "synthetic_moss":
        tuft = noise(105)
        fibers = noise(302, 131)
        tone += 7*tuft + 4*fibers
        relief += .19*tuft + .09*fibers
        finish_noise -= .48*tuft

    # Wrapped central differences and a local cavity estimate use the same height field.
    dx, dy = [np.roll(relief, 1, k) - np.roll(relief, -1, k) for k in (1, 0)]
    normal = np.dstack((dx, dy*width/height, np.ones_like(dx)))
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    smooth = cv2.GaussianBlur(np.pad(relief, 6, mode="wrap"), (13, 13), 3)[6:-6, 6:-6]
    ao = np.clip(1 - .52*np.maximum(smooth-relief, 0.), .48, 1.)
    orm = np.dstack((255*ao, _range(rough, finish_noise), _range(metal, .56*fine-.37*finish_noise)))
    rgb = np.repeat((235 + tone)[:, :, None], 3, axis=2)

    def encode(field):
        return _png(np.roll(field, (73, 113), axis=(0, 1)))

    return MappingProxyType(dict(albedo=encode(rgb), normal=encode(127.5*(1+normal)), orm=encode(orm)))
