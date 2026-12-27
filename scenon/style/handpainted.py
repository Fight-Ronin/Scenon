"""Offline, tintable gouache tiles. All fields live on a periodic unit square."""
from functools import lru_cache
from types import MappingProxyType

import cv2
import numpy as np

from .color import harmonize_base_color

VERSION = 3
HARMONIZATION_VERSION = 3
PALETTE = None
HERO_TARGETS = {}
NEEDS_ALBEDO_MEAN = False
_BRUSH_SEQUENCE = 2  # Preserve the positions of the existing brush marks across tonal adjustments.
SEED = 8501
SIZE = 512
# family, physical repeat, roughness, metallic
RECIPES = {
    "oak_planks": ("wood", (2.4, 1.2), .55, 0),
    "warm_plaster": ("matte", (2., 2.), .89, 0),
    "hearth_stone": ("matte", (1.6, 1.6), .82, 0),
    "woven_rug": ("fabric", (1.2, 1.2), .94, 0),
    "linen_fabric": ("fabric", (.5, .5), .86, 0),
    "painted_wood": ("wood", (1., 1.), .51, 0),
    "foliage_cluster": ("foliage", (.6, .6), .64, 0),
    "glazed_ceramic": ("ceramic", (.4, .4), .16, 0),
    "brushed_brass": ("metal", (.4, .4), .24, .96),
}


def resolve(material_id, family, role):
    if material_id is not None:
        if not isinstance(material_id, str) or material_id not in RECIPES:
            raise ValueError(f"Unknown material_id {material_id!r}")
        if RECIPES[material_id][0] != family:
            raise ValueError(f"material_id {material_id!r} conflicts with family {family!r}")
        return material_id
    role = role.lower()
    if family == "matte" and any(s in role for s in ("stone", "hearth", "fireplace", "brick")):
        return "hearth_stone"
    if family == "wood" and any(s in role for s in ("floor", "plank", "oak", "deck", "beam")):
        return "oak_planks"
    if family == "fabric" and any(s in role for s in ("rug", "carpet", "tapestry")):
        return "woven_rug"
    return {row[0]: key for key, row in RECIPES.items() if key != "hearth_stone"}.get(family)


def scalar_color(family, color, uid):
    return color


def finish(mat, key, color, mean):
    """Keep the authored pigment factor and scalar roughness."""


def remap_hero(imported, row):
    """Keep the original hero charts and tiles."""


def harmonize_surfaces(imported, row, albedos):
    """Tint every wood finish relative to the largest, and only the main upholstery."""
    targets = row.get("color_targets", {})
    primary, slots = {}, {}
    for i, (attrs, mat, _) in enumerate(imported):
        family = mat.get("extras", {}).get("family")
        key = "fabric" if family == "leather" else family
        if key not in ("fabric", "wood") or key not in targets:
            continue
        slots[i] = key
        a, b, c = attrs["POSITION"].reshape(-1, 3, 3).transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b-a, c-a), axis=1).sum()
        if key not in primary or area > primary[key][0]:
            primary[key] = area, i
    wood = None
    if "wood" in primary:
        i = primary["wood"][1]
        factor = imported[i][1]["pbrMetallicRoughness"].get("baseColorFactor", [1.] * 4)
        wood = np.asarray(factor[:3]) * albedos[i]
    for i, key in slots.items():
        if key == "fabric" and i != primary[key][1]:
            continue
        pbr = imported[i][1]["pbrMetallicRoughness"]
        factor = pbr.get("baseColorFactor", [1.] * 4)
        pbr["baseColorFactor"] = harmonize_base_color(
            factor, albedos[i], targets[key], primary_rgb=wood if key == "wood" else None)


def _png(rgb):
    return cv2.imencode(".png", np.rint(rgb).clip(0, 255).astype("u1")[:, :, ::-1],
                        [cv2.IMWRITE_PNG_COMPRESSION, 2])[1].tobytes()


def _delta(a):
    return a - np.floor(a + .5)


def _brushes(rng, count, length, width, angle, spread):
    """Dry brush dabs with a loaded edge and broken bristle trails."""
    field = np.zeros((SIZE, SIZE), np.float32)
    for _ in range(count):
        center = rng.uniform(0, SIZE, 2)
        a = angle + rng.uniform(-spread, spread)
        along = np.array([np.cos(a), np.sin(a)]) * rng.uniform(.48, 1.3) * length
        across = np.array([-np.sin(a), np.cos(a)]) * rng.uniform(.4, 1.) * width
        value = float(rng.uniform(-1, 1))
        points = np.array([center-along, center-.6*along-across, center+along-.7*across,
                           center+.84*along+.45*across, center+.38*along+across, center-.75*along+.69*across])
        lo, hi = points.min(0), points.max(0)
        for dx in range(-int(hi[0] >= SIZE-1), int(lo[0] < 1)+1):
            for dy in range(-int(hi[1] >= SIZE-1), int(lo[1] < 1)+1):
                poly = np.rint(points + [dx*SIZE, dy*SIZE]).astype("i4")
                cv2.fillConvexPoly(field, poly, value)
                cv2.line(field, poly[1], poly[2], value*1.4)
                cv2.line(field, poly[5], poly[3], value*.54)
    return cv2.GaussianBlur(np.pad(field, 3, mode="wrap"), (7, 7), .93)[3:-3, 3:-3]


def bake(material_id, seed=SEED):
    """Return immutable PNG bytes. Albedo is sRGB, normal and ORM are data."""
    if material_id not in RECIPES:
        raise ValueError(f"Unknown material_id {material_id!r}")
    return _bake(VERSION, material_id, seed)


@lru_cache(maxsize=36)
def _bake(version, key, seed):
    _, _, rough, metal = RECIPES[key]
    rng = np.random.default_rng([seed, _BRUSH_SEQUENCE, *key.encode()])
    y, x = np.indices((SIZE, SIZE), dtype="f4") / SIZE

    def noise(w, h=None):
        h = h or w
        return cv2.remap(rng.uniform(-1, 1, (h, w)).astype("f4"), x*w, y*h,
                         cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)

    def wave(t):
        return np.cos(t * (2*np.pi))

    wash, tooth, dust = noise(5), noise(37), noise(256)
    stroke = _brushes(rng, 360, 42, 9, -.45, .62)
    tone = 12*wash + 6*tooth + 3*dust + 8*stroke
    hue = wash*6 + stroke*3
    relief = .11*tooth + .035*dust + .09*stroke

    if key in ("oak_planks", "painted_wood", "brushed_brass"):
        flow = noise(4, 22)
        v = y + .007*flow + .003*wash
        streak = noise(6, 140)
        if key == "oak_planks":
            row = np.floor(y*6).astype(int)
            u = x + np.array([0, .37, .69, .18, .54, .82], "f4")[row]
            joints = np.minimum(abs(_delta(y*6))/6, abs(_delta(u))*2)
            gap = np.exp(-np.square(joints/.004))
            ring = np.zeros_like(x)
            for i in (0, 2, 3, 5):
                dx = _delta(x-rng.random())/.067
                dy = _delta(y-(i+.52)/6)/.031
                d = dx*dx+dy*dy
                v += .033*dy*np.exp(-.46*d)
                ring += (25*wave(np.sqrt(d)*2.3) - 36)*np.exp(-1.6*d)
            grain = wave(v*59+streak*.12) + .57*wave(v*113)
            tone += np.array([9, -14, 4, -5, 13, -9])[row] + ring + 6*grain + 7*streak - 52*gap
            hue += 19 + 3*flow + rng.uniform(-4, 4, 6)[row]
            relief += .09*grain + .16*streak - 1.05*gap
        elif key == "painted_wood":
            drag = _brushes(rng, 570, 67, 4, 0, .043)
            tone += 10*drag + 7*streak + 3*wave(76*v)
            hue += 6
            relief += .09*drag + .08*streak
        else:
            scratches = noise(3, 436)
            tarnish = np.maximum(.0, wash + .33*tooth - .32)
            tone += 11*scratches + 6*streak - 34*tarnish
            hue += 15-16*tarnish
            rough += .28*tarnish
            relief = .13*scratches + .034*streak
    elif key == "warm_plaster":
        skim = _brushes(rng, 90, 90, 34, -.6, 1.55)
        skim = cv2.GaussianBlur(np.pad(skim, 8, mode='wrap'), (17, 17), 2.4)[8:-8, 8:-8]
        tone = 5 + .61*(tone - 9*wash + 9*noise(9)) + 3*skim
        hue = .78*hue + 5 + 3*skim
        relief = .75*relief + .04*skim
    elif key == "hearth_stone":
        v = 5*y + .065*wash + .024*tooth + .015*dust
        j = np.floor(v).astype(int) % 5
        u = 3*x + .046*noise(9) + .022*tooth + .012*dust + rng.random(5)[j]
        planes = rng.uniform(-29, 26, (5, 3))[j, np.floor(u).astype(int) % 3]
        edge = np.minimum(np.minimum(u % 1, 1-u % 1), np.minimum(v % 1, 1-v % 1)*.6)
        chip = np.clip((.071-edge+.042*tooth)*21, 0, 1)
        mortar = np.clip((.029-edge)*65, 0, 1)
        breaks = noise(7)
        mortar *= np.clip((breaks - np.quantile(breaks, .2))*6 + .5, 0, 1)
        tone = 8 + .8*tone + .58*planes + 4*stroke - 8*chip - 17*mortar
        hue += 6 - planes*.12
        relief += .09*stroke - .26*chip - .38*mortar
    elif key in ("woven_rug", "linen_fabric"):
        warp = wave(x*134+.13*noise(47, 9))
        weft = wave(y*108+.11*noise(9, 47))
        thread = warp+weft + .63*wave(x*67+y*54)
        tone += (6 if key == "woven_rug" else 4.5)*thread + 9*noise(138, 7)
        if key == "linen_fabric":
            tone += 5*noise(23, 3)
        relief += .13*thread
        if key == "woven_rug":
            u, v = x*3+.012*tooth, y*3+.012*tooth
            diamond = abs(_delta(u))+abs(_delta(v))
            star = np.minimum(abs(_delta(u)), abs(_delta(v))) + .36*diamond
            braid = (abs(diamond-.48)<.048) | (abs(diamond-.62)<.022) | ((star<.153) & (diamond<.33))
            tone = .63*tone + np.where(braid, 8, -7) + 2*weft
            hue = .6*hue + np.where(braid, 4, -2)
            relief = .6*relief + .045*braid
    elif key == "foliage_cluster":
        # Opposing fans of tapered leaves, painted over a dark undercoat.
        leaves = np.full_like(x, -29)
        for j, i in np.ndindex(3, 3):
            root = (np.array([i, j])+rng.uniform(.17, .83, 2))*SIZE/3
            base = rng.uniform(0, 2*np.pi)
            for a in base + np.arange(3)*(2*np.pi/3):
                mid = np.array([np.cos(a), np.sin(a)])*rng.uniform(49, 86)
                side = np.array([-mid[1], mid[0]])
                blade = root + np.array([mid*t+side*s for t,s in
                    [(0,0),(.26,-.24),(.61,-.22),(1,0),(.53,.27),(.21,.19)]])
                val = rng.uniform(-37, 17)
                for dx, dy in np.ndindex(3, 3):
                    p = np.rint(blade+np.array([dx-1,dy-1])*SIZE).astype("i4")
                    cv2.fillConvexPoly(leaves, p, val)
                    cv2.fillConvexPoly(leaves, p[:4], val-7)
                    cv2.line(leaves, p[0], p[3], val+13, 2)
        tone += leaves
        hue += leaves*.28
        relief += leaves*.006
    else:  # translucent pools of glaze and pin-size mineral flecks
        pool = np.clip((wash+.41*noise(12)-.08)*1.7, 0, 1)
        fleck = dust > .97
        tone += 6*pool-26*fleck
        hue -= 8*pool
        rough += .04*pool
        relief = .13*wash+.04*tooth-.12*fleck

    # Phase the repeat through the middle of a course, away from the mortar/join.
    rgb = 211 + tone[..., None] + hue[..., None]*np.array([1., .03, -1.28], "f4")
    dx, dy = [np.roll(relief, 1, k)-np.roll(relief, -1, k) for k in (1, 0)]
    n = np.dstack((dx, dy, np.full_like(dx, 1.6)))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    local = cv2.GaussianBlur(np.pad(relief, 6, mode="wrap"), (13, 13), 3)[6:-6, 6:-6]
    ao = np.clip(1-.48*np.maximum(local-relief, 0), .42, 1)
    orm = np.dstack((ao, rough+.052*tooth-.002*(tone-10*wash), np.full_like(x, metal)))
    def encode(field):
        return _png(np.roll(field, (43, 61), axis=(0, 1)))

    return MappingProxyType(dict(albedo=encode(rgb.clip(55, 250)), normal=encode(127.5*(1+n)),
                                 orm=encode(255*orm)))
