"""Style selection, prompt construction and object rules for intent binding."""
from collections import deque
import json
import math
import re
import unicodedata

import numpy as np

from ..core.styles import STYLES, textured_style

STYLE_KEYS = tuple(STYLES)
_AUTO_STYLES = tuple(key for key in STYLES if not textured_style(key))
ENDFIELD_HINT = re.compile(
    r"\bend[\s-]?field\b"
    r"|\bindustrial[\s-]+sci[\s-]?fi\b"
    r"|\bsci[\s-]?fi[\s-]+industrial\b"
    r"|\bindustrial[\s-]+anime\b"
    r"|[终終]末地|工[业業]科幻|科幻工[业業][风風]",
    re.I | re.ASCII,  # Treat adjacent CJK as a boundary for Latin keywords.
)
_NEGATED = re.compile(
    r"(?:\b(?:no|not|avoid|without|exclude|never|do[n’']t want)\b"
    r"(?:\s+(?:an?|the|use|using|want|like|anime|arknights))*|不要|不用|避免|不是|别用|別用|非)"
    r"[\s:‘’“”\"'-]*$",
    re.I | re.ASCII,
)
VALID_ROLES = frozenset({"locked", "editable", "static"})
VALID_MOUNTS = frozenset({"floor", "object", "wall", "ceiling"})
_FLOOR_UID_RE = re.compile(r"^(?:floor|floorslab|ground)\d*(?:_\d+)*$", re.I)
VALID_RELATIONS = frozenset({"support", "contact", "attach"})


def _is_floor_uid(uid: str) -> bool:
    return bool(_FLOOR_UID_RE.fullmatch(str(uid or "").strip()))


def sanitize_uid(raw: str, fallback: str = "Obj") -> str:
    """Coerce any label into a valid Scenon identifier [A-Za-z][A-Za-z0-9_]{0,40}."""
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", str(raw or "").strip()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    cleaned = cleaned[:40]
    if cleaned.lower() in {"world", "room", "entry", "lightandair"}:
        cleaned = f"Item_{cleaned}"
    return cleaned


def _is_finite_num(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(float(value))


def _wants_endfield(intent):
    normalized = unicodedata.normalize("NFKC", intent or "")
    text = "".join("-" if unicodedata.category(c) == "Pd" or c == "−" else
                   " " if c.isspace() else c for c in normalized)
    return any(not _NEGATED.search(text[:m.start()]) for m in ENDFIELD_HINT.finditer(text))


def effective_style(style, intent):
    """Force only high-confidence Endfield requests ahead of visual binding."""
    return "endfield" if style == "auto" and _wants_endfield(intent) else style


def infer_style_hint(intent: str) -> str | None:
    """Extract an explicit style choice from user prose when clearly stated."""
    low = (intent or "").lower()
    if _wants_endfield(intent):
        return "endfield"
    if re.search(r"\bvoxel\b", low) or any(k in low for k in ("体素", "方块风", "像素风")):
        return "voxel"
    if re.search(r"\blow[- ]?poly\b", low) or any(k in low for k in ("低多边形", "低模")):
        return "lowpoly"
    if re.search(r"\b(ink|comic|borderlands)\b", low) or any(k in low for k in ("漫画", "无主之地", "美漫", "线稿")):
        return "ink"
    if re.search(r"\b(toon|anime|genshin|cel)\b", low) or any(k in low for k in ("动画", "二次元", "卡通", "原神")):
        return "toon"
    return None


def _bind_prompt(observation: dict, intent: str, forced_style: str | None) -> str:
    views_desc = [
        {
            "image_index": i + 1,
            "frame": v["frame"],
            "width": v["width"],
            "height": v["height"],
            "eye": v["eye"],
            "at": v["at"],
            "up": v["up"],
        }
        for i, v in enumerate(observation["key_views"])
    ]
    style_rule = (
        f'The visual style is FIXED to "{forced_style}". Set "style": "{forced_style}".'
        if forced_style
        else f'Choose the best peer style from {json.dumps(_AUTO_STYLES)} matching the user intent '
             '("ink" = comic/Borderlands ink linework; "toon" = anime/Genshin soft cel shading; '
             '"lowpoly" = crisp faceted low-poly; "voxel" = stepped voxel grid). Never default blindly.'
    )
    is_outdoor = observation.get("has_ceiling") is False
    identify_objects = (
        "1. Identify EVERY object explicitly mentioned in the user intent PLUS 4 to 10 major real furniture, architectural or natural landmark objects (trees, hedges, planters, rocks, flower clusters, tables, exterior facades) visible across the keyframes (skip ground/floor/interior walls/ceiling)."
        if is_outdoor
        else "1. Identify EVERY object explicitly mentioned in the user intent PLUS 4 to 10 major real furniture/landmark objects visible across the keyframes (skip floor/walls/ceiling; those are architecture)."
    )
    return f"""You are Scenon's visual scene analyst.
The attached images are calibrated keyframes from one static real-world video.
Each image has a dark coordinate ruler OUTSIDE the top and left edges showing exact original pixel coordinates (u across, v down) and its frame number F<frame> in the top-left corner.

User intent:
{intent}

{"Scene" if is_outdoor else "Room"} measurements (canonical metres, Y-up, floor y=0):
- floor_bounds [xmin, xmax, zmin, zmax]: {observation["floor_bounds"]}
- ceiling_y: {observation["ceiling_y"]} (has_ceiling={observation.get("has_ceiling", True)})
- Each camera looks from eye toward at, with up pointing toward the image top in canonical XYZ.
- key_views: {json.dumps(views_desc)}

{style_rule}

Task:
{identify_objects}
2. For each object, pick 1 to 3 pixel anchors (frame, u, v) directly ON that object in the keyframes where it is clearest. Read (u, v) from the top/left pixel rulers (0 <= u < width, 0 <= v < height). Prefer center + base/top/edge picks when visible.
3. Assign each object a role:
   - "locked": explicitly requested to stay fixed / in place by the user.
   - "editable": explicitly requested to be movable/editable by the user, OR a distinct movable furniture/prop object.
   - "static": large fixed fixture (built-in counter, permanent shelf, architectural window/door frame) that shouldn't be moved.
   Set "mount" to "floor" if the object rests on the ground/floor (even when its base is occluded or distant, including ground-reaching exterior walls, hedges, or doors), "object" if it rests on or attaches above another listed object, "wall" if mounted above the floor on a wall, or "ceiling" if suspended overhead.
4. Record physical relations between listed objects ("support": parent holds child from below; "attach": fixed together; "contact": resting against each other).
   For each contact include normal, a nonzero XYZ vector from parent toward child in canonical world coordinates.
5. Pick walk_task start and end points as floor pixel anchors (frame, u, v) matching the user's requested path (or the clearest walkable span across the room if not specified).
6. Pick one unlocked "editable" object as "probe" (prefer one explicitly named as movable by the user) whose relations do NOT couple it to any "locked" object.

Return ONLY one strict JSON object matching this exact schema (no prose, no markdown):
{{
  "style": "{forced_style or '|'.join(_AUTO_STYLES)}",
  "style_reason": "one short sentence",
  "mood": {{"tone": "warm|cool|natural", "palette_hex": ["#rrggbb", "#rrggbb", "#rrggbb"], "summary": "short mood"}},
  "objects": [
    {{
      "uid": "SimpleIdentifier",
      "label": "short name matching user intent when applicable",
      "role": "locked|editable|static",
      "mount": "floor|object|wall|ceiling",
      "material": "matte|wood|fabric|metal|ceramic|foliage|glass|emissive|leather",
      "approx_size": [0.8, 0.8, 0.8],
      "anchors": [{{"frame": 0, "u": 320, "v": 240, "part": "center"}}],
      "notes": "brief shape and color description"
    }}
  ],
  "relations": [{{"parent": "UidA", "child": "UidB", "kind": "support|contact|attach", "normal": [1,0,0]}}],
  "walk_task": {{
    "description": "short route summary",
    "start": {{"frame": 0, "u": 320, "v": 420}},
    "end": {{"frame": 2, "u": 400, "v": 380}}
  }},
  "probe": {{"uid": "SimpleIdentifier", "shift_hint": [0.1, 0, 0]}}
}}"""


_ARCH_EXACT = frozenset({
    "floor", "floorslab", "ground", "wall", "walls", "ceiling", "roof", "shell", "envelope", "roomshell",
})
_ARCH_PATTERN = re.compile(
    r"^(floor|ground|ceiling|roof|shell|envelope|walls?"
    r"|wall_?(north|south|east|west|front|back|left|right|main|outer|inner|shell|divider|trim|baseboard))"
    r"(_?\d+)?$"
)


def _is_arch_uid(uid: str) -> bool:
    """Match architectural shell IDs without accidentally catching furniture like FloorLamp or WallClock."""
    low = str(uid or "").strip().lower()
    return low in _ARCH_EXACT or _is_floor_uid(low) or bool(_ARCH_PATTERN.fullmatch(low))


def _dependent_closure(uid: str, relations: list[dict]) -> set[str]:
    """Compute all groups moved when `uid` moves (matching Godot walk.gd attach/support rules)."""
    visited = {uid}
    queue = deque([uid])
    while queue:
        cur = queue.popleft()
        for rel in relations:
            kind, parent, child = rel["kind"], rel["parent"], rel["child"]
            nxt = None
            if kind == "attach":
                if cur == parent:
                    nxt = child
                elif cur == child:
                    nxt = parent
            elif kind == "support" and cur == parent:
                nxt = child
            if nxt and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return visited


def _is_finite_vec3(v) -> bool:
    if not isinstance(v, list) or len(v) != 3:
        return False
    try:
        return all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x) for x in v)
    except OverflowError:  # An integer outside the float range cannot be a mesh coordinate.
        return False


def _valid_contact_normal(edge: dict) -> bool:
    nrm = edge.get("normal")
    if not _is_finite_vec3(nrm):
        return False
    return math.hypot(float(nrm[0]), float(nrm[1]), float(nrm[2])) > 1e-6


def _contact_normal(rel):
    v = rel.get("normal")
    if not isinstance(v, list) or len(v) != 3 or not all(map(_is_finite_num, v)) or not any(v):
        raise ValueError("Invalid contact normal")
    scaled = np.asarray(v, float) / max(map(abs, v))
    return (scaled / np.linalg.norm(scaled)).tolist()


def validate_contacts(binding, ids):
    seen = {}
    for edge in binding.get("relations", []):
        if edge["kind"] != "contact":
            continue
        p, c = edge["parent"], edge["child"]
        if p == c or p not in ids or c not in ids:
            raise ValueError("Missing contact endpoint")
        n = _contact_normal(edge)
        if not np.allclose(n, edge["normal"]) or not np.allclose(seen.get((p, c), n), n):
            raise ValueError("Conflicting or non-unit contact normal")
        seen[p, c], seen[c, p] = n, -np.array(n)
