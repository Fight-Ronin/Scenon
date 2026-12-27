"""One image, one reusable furniture design. No room data is sent to the model."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scenon.core.json_io import parse
from . import author
from .mixer import _assign_variants
from .validation import validate
from .world import solid


def slot(doc, uid):
    if not isinstance(uid, str) or uid not in doc["items"]:
        raise ValueError("Select one movable furniture instance")
    room = doc["room"]
    node = next(n for n in room["instances"] if n["id"] == uid)
    return room["assets"][node["asset"]]


def adapt(candidate, target, *, strict=False):
    """Keep reusable parts at authored size. The compiler fits each instance's slot."""
    if (not isinstance(candidate, dict) or set(candidate) != {"parts", "roughness"}
            or type(candidate["roughness"]) not in (int,float) or not 0 <= candidate["roughness"] <= 1
            or not isinstance(candidate["parts"], list) or not 1 <= len(candidate["parts"]) <= 96):
        raise ValueError("Expected furniture parts and roughness")
    for p in candidate["parts"]:
        if (not isinstance(p, dict) or p.get("op") not in ("box", "revolve", "rod", "loft", "extrude")
                or "cut" in p or type(p.get("segments", 8)) is not int or p.get("segments", 8) > 48):
            raise ValueError("Unsupported replacement primitive")
    source = target.get("fit_to", target)
    expected = solid(source, None, False).extents
    mesh = solid({"parts": candidate["parts"]}, None, False)
    if np.any(expected <= 0) or np.any(mesh.extents <= 0):
        raise ValueError("Degenerate furniture dimensions")
    scale = mesh.extents / expected
    if strict and (np.any(scale < .60) or np.any(scale > 1.45)):
        raise ValueError("Shape does not fit the requested dimensions")
    return candidate


def infer(path: Path, target, usage, model=None):
    """Infer from one reference, retrying invalid geometry once."""
    size = solid(target.get("fit_to", target), None, False).extents.round(4).tolist()
    prompt = f"""Look at the image and construct the dominant piece of furniture as an original,
editable stylized low-poly asset. Return only a strict JSON object with keys "parts" (array)
and "roughness" (number 0..1). Return {{}} for a non-furniture image. Ignore text, floor,
people, staging, props, and cast shadows. Capture defining silhouette, frame construction,
negative space, cushions, characteristic joinery, divisions and material colors. Think in 3D.
Fit this replacement into width, height, depth {size} metres (+/-5%), local axes X right,
Y up from ground y=0, Z toward viewer. Center X,Z at zero. For seats the backrest is at
negative Z, the sitter faces +Z. Respect the floor, connect all supports, use small overlaps.
Avoid isolated or coplanar pieces. Use about 10-30 parts, repeat for rhythm. Make structural
details thicker than {round(target['pitch']*1.3,4)} metres so they survive voxelization.
Bake NO shadows. Prefer shaped lofts, angled members and distinctive profiles where visible.
All numbers literal, decimal with leading zero. No cuts. Allowed shapes:
box: size [width,height,depth], centered at origin.
rod: a and b are distinct local XYZ endpoints, radius positive.
loft: rings [[rx,rz,y,offsetX,offsetZ,exponent],...] ascending levels, radii positive,
exponent 1 elliptical, 0.25 rounded rectangle, 0.1 nearly square. Use segments 12 or 16.
extrude: points [[x,y],...] simple outline extruded from z=0 to positive depth.
revolve: profile [[radius,y],...] simple outline revolved about Y, radius >=0.
Each part requires op and color "#rrggbb". Optional rot [x,y,z] in degrees then at [x,y,z].
Optional repeat {{"count":3,"step":[0.2,0,0]}} includes original. No other fields except
optional segments integer 6..24 for round forms. Example part:
{{"op":"box","size":[0.6,0.04,0.45],"at":[0,0.45,0],"color":"#227687"}}."""
    with TemporaryDirectory() as tmp:
        ref = Path(tmp)/"furniture.jpg"
        author.evidence(path, ref)
        for attempt in range(2):
            text = author.request(prompt, [ref], model, usage)
            try:
                candidate = parse(text)
                if candidate == {}:
                    break
                return adapt(candidate, target, strict=True)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                if attempt:
                    raise ValueError(f"Invalid replacement geometry: {exc}") from exc
                prompt += "\nRegenerate valid geometry. Previous geometry error: " + str(exc)[:250]
    raise ValueError("No clear furniture detected. Choose an isolated product image.")


def apply(doc, assignments, locked):
    if not isinstance(assignments, dict):
        raise ValueError("Expected furniture assignments")
    edits = {}
    for uid, candidate in assignments.items():
        current = slot(doc, uid)
        original = current.get("fit_to", current)
        imported = isinstance(candidate, dict) and "blender" in candidate
        if imported:
            if (set(candidate) != {"blender", "source"} or not isinstance(candidate["blender"], dict)
                    or not candidate["blender"]):
                raise ValueError("Invalid Blender replacement")
            source = candidate["source"]
        else:
            source = candidate
        if imported and source is None:
            asset = dict(current, fit_to=original)
        else:
            adapt(source, current)
            surface = dict(original.get("surface", {}), roughness=source["roughness"])
            asset = dict(parts=source["parts"], pitch=original["pitch"], surface=surface, fit_to=original)
        if imported:
            asset["blender"] = {**asset.get("blender", {}), **candidate["blender"]}
        if uid in locked:
            if imported:
                from .blender.roundtrip import validate_edits
                validate_edits(candidate["blender"])
            continue
        edits[uid] = asset
    result = deepcopy(doc)
    _assign_variants(result["room"], edits)
    validate(result)
    return result
