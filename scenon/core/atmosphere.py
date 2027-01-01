"""Deterministic ambient and playable settings derived from compiled objects."""
import math
import re

ATMOSPHERE_PRESETS = frozenset({"dust_motes", "petals", "fireflies", "cyber_rain", "hearth_embers", "sparks"})
INTERACTION_KINDS = frozenset({"lamp", "seat", "door", "inspect"})

_FIELDS = ("preset", "color", "secondary_color", "density", "wind", "flicker")
_THEMES = {
    "cyberpunk": ("cyber_rain", "#00f0ff", "#8ab4f8", 1.15, .25, .35),
    "medieval_tavern": ("hearth_embers", "#ffb85d", "#ff6b2b", 1.10, .15, .70),
    "ghibli_meadow": ("petals", "#fff6e0", "#ffd6a5", 1.15, .55, 0.),
}
_INDOOR = ("dust_motes", "#fff3d4", "#ffd99a")
_OUTDOOR = ("petals", "#fff8e8", "#ffd8b0")
_LAMP = {"lamp", "light", "sconce", "chandelier", "lantern", "torch", "candle", "pendant", "fixture",
         "lamps", "lights", "sconces", "lanterns"}
_DOOR = {"door", "cabinet", "wardrobe", "cupboard", "closet", "locker", "fridge", "armoire"}
_BENCH = {"bench", "benches"}
_SEAT = {"chair", "chairs", "sofa", "couch", "stool", "stools", "armchair", "lounger", "settee"} | _BENCH
_INSPECT = {"artwork", "painting", "poster", "bookcase", "bookshelf", "sewing", "terminal", "console",
            "piano", "globe", "hearth", "fireplace", "sculpture", "statue", "paintings", "posters",
            "sculptures", "statues", "vase", "planter", "planters", "fountain", "well"} | _BENCH


def _tokens(uid: str) -> tuple[str, ...]:
    return tuple(s.lower() for chunk in re.split(r"[^A-Za-z0-9]+", uid)
                 for s in re.findall(r"[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+", chunk))


def _box(bounds):
    """Accept axis pairs or the two XYZ corners returned by a mesh."""
    try:
        if len(bounds) == 2 and all(len(point) == 3 for point in bounds):
            bounds = [v for pair in zip(*bounds) for v in pair]
        if len(bounds) != 6 or any(isinstance(v, (bool, str)) or not math.isfinite(v) for v in bounds):
            return None
        if all(a <= b for a, b in zip(bounds[::2], bounds[1::2])):
            return list(map(float, bounds))
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def _volume(bounds):
    default = [-4., 4., 0., 3.2, -4., 4.]
    box = _box(bounds)
    if box is None:
        return default
    for i, minimum, maximum in ((0, 1., 200.), (2, 1.5, 40.), (4, 1., 200.)):
        a, b = box[i:i+2]
        if minimum <= b-a <= maximum:
            continue
        mid = a*.5 + b*.5
        half = max(minimum, min(maximum, b-a))*.5
        lo, hi = mid-half, mid+half
        # Keep the clamped span valid even when rounding crosses a limit.
        if hi-lo < minimum:
            hi = math.nextafter(hi, math.inf)
        if hi-lo > maximum:
            hi = math.nextafter(hi, -math.inf)
        if not minimum <= hi-lo <= maximum:
            return default
        box[i:i+2] = lo, hi
    return box


def infer_atmosphere(style, *, theme_id=None, theme_atmosphere=None, bounds=None, outdoor=False, mood=None) -> dict:
    if theme_id in _THEMES:
        values = _THEMES[theme_id]
    elif style == "genshin" and mood == "night":
        values = ("fireflies", "#ffe47a", "#c6f68d", 1., .35, 0.)
    elif style == "genshin":
        values = (*_OUTDOOR, 1., .55, 0.) if outdoor else (*_INDOOR, .9, .25, 0.)
    elif style == "endfield":
        values = ("sparks", "#6ee7f5", "#ffb45b", .9, .15, .20)
    else:
        values = (*(_OUTDOOR if outdoor else _INDOOR), .85, .30, 0.)
    result = dict(zip(_FIELDS, values))
    for key in _FIELDS:
        value = (theme_atmosphere.get(key) if isinstance(theme_atmosphere, dict)
                 else getattr(theme_atmosphere, key, None))
        if value is not None:
            result[key] = value
    if not outdoor and result["preset"] == "cyber_rain":
        result["preset"] = "sparks"
    return dict(result, bounds=_volume(bounds), audio=False, outdoor=bool(outdoor))


def _caption(label, theme_id):
    detail = {
        "cyberpunk": "A ribbon of neon slides across the surface with each passing train.",
        "medieval_tavern": "A trace of woodsmoke lingers here, even after the fire dies down.",
        "ghibli_meadow": "A pale petal has caught on the edge, trembling in the breeze.",
    }.get(theme_id, "The edges are worn smooth where hands have brushed past.")
    return f"{label} — {detail}"


def infer_interactions(objects: dict, lights: list[dict], *, locked=(), theme_id=None, bounds_by_uid=None,
                       outdoor=False, emissive_uids: set[str] | frozenset[str] | None = None) -> list[dict]:
    locked_set = set(locked or ())
    boxes = {uid: _box(box) for uid, box in (bounds_by_uid or {}).items()}
    centers = {}
    for uid in sorted(objects):
        box = boxes.get(uid)
        center = objects[uid].get("center")
        if center is None:
            center = [(a+b)*.5 for a, b in zip(box[::2], box[1::2])] if box else [0., 0., 0.]
        centers[uid] = list(map(float, center))
    mean_x, mean_z = (math.fsum(p[i] for p in centers.values()) / max(1, len(centers)) for i in (0, 2))
    rows = []
    for uid, center in centers.items():
        if uid in locked_set:
            continue
        tokens = _tokens(uid)
        words = set(tokens)
        label = str(objects[uid].get("label") or "").strip() or " ".join(tokens).title()
        row = dict(uid=uid, label=label[:80].rstrip())
        box = boxes.get(uid)
        if words & _LAMP:
            indices = [i for i, light in enumerate(lights)
                       if "at" in light and math.dist(light["at"], center) <= 1.5]
            if emissive_uids is not None and not indices and uid not in emissive_uids:
                row.update(kind="inspect", caption=_caption(row["label"], theme_id))
            else:
                row.update(kind="lamp", light_indices=indices)
        elif words & _DOOR:
            half = (box[1]-box[0])*.5 if box else .35
            row.update(kind="door", hinge_offset=[-half, 0., 0.], open_deg=55.)
        elif words & _SEAT and "folding" not in words and not (outdoor and words & _BENCH):
            x, y, z = center
            if box:
                y = box[2] + min(.48, (box[3]-box[2])*.52)
            dx, dz = mean_x-x, mean_z-z
            length = math.hypot(dx, dz)
            face = [dx/length, 0., dz/length] if length > 1e-10 else [0., 0., 1.]
            row.update(kind="seat", seat_pos=[x, y, z], face_dir=face)
        elif words & _INSPECT:
            row.update(kind="inspect", caption=_caption(row["label"], theme_id))
        else:
            continue
        rows.append(row)
    return rows


def build_alive_settings(objects, bounds_by_uid, scene_bounds, lights, *, style, locked=(), theme_id=None,
                         theme_atmosphere=None, outdoor=False, mood=None, emissive_uids=None):
    return dict(
        atmosphere=infer_atmosphere(style, bounds=scene_bounds, theme_id=theme_id,
                                    theme_atmosphere=theme_atmosphere, outdoor=outdoor, mood=mood),
        interactions=infer_interactions(objects, lights, locked=locked, theme_id=theme_id,
                                        bounds_by_uid=bounds_by_uid, outdoor=outdoor, emissive_uids=emissive_uids),
    )
