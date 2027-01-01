"""World and Creation prompts, style guidance and default lighting rigs."""

import json
import math
import re

from ..core.style_spec import lighting_overrides, load_style_spec
from ..core.styles import PROFILES, STYLES, StyleProfile, get_profile, textured_style
from ..creation.construct import FAMILIES
from ..creation.restyle import current_style_spec
from ..delivery.config import FIELDS
from .seating import _iter_relations

OUTDOOR_FLOOR_MATERIAL_RULE = (
    "For natural outdoor ground (soil, dirt, gravel, grass, stone, paving), use matte or foliage with pattern 0 on Floor. "
    "NEVER use wood or pattern 1 on Floor unless a wooden deck or boardwalk is clearly visible in keyframes."
)


TERRAIN_GUIDANCE = (
    'For changing grades, replace the flat Floor slab with a collision group named Terrain covering the site. '
    'Use adjacent, non-overlapping footprints for Ramp, Step1 or UpperTerrace. '
    'For example, use {"op":"terrain","size":[12,10],"heights":[[0,0],[0.3,0.3]]} in metres. '
    'Use a rectangular 2–65 by 2–65 grid with rows along +Z and columns along +X. '
    'Seat props on the local top and keep each stair rise at most 0.24 m.'
)

ORGANIC_PART_GUIDANCE = (
    "Prefer canopy(at,size,density) for foliage (integer density 1..3), "
    "branch(path,r0,r1,flare,gnarl,n) for trunks and limbs (2+ XYZ points, positive radii, "
    "flare 0..0.6, gnarl 0..0.3, integer n 6..16, optional at offsets the path), "
    "and rock(at,size,crispness) for stones (crispness 0..1). "
    "All three accept an optional integer seed >= 0. Place individually without repeat or cut. "
    "Keep each prop concise (typically 8-22 parts); prefer sculpted canopy/branch/rock clusters over dozens of individual balls."
)

STYLE_GUIDANCE = {
    "endfield": (
        "ANIME · ENDFIELD industrial sci-fi interior. Keep the measured silhouettes, scale, circulation, "
        "camera occlusion and every bound UID, lock, attachment and support. Use quiet neutral panels, "
        "dark structural frames, precise joints, thin bevels and sparse illuminated details. "
        "Model a complete procedural fallback for each object, front facing -Z before yaw, base at local Y=0. "
        "Use one continuous top for a table or cabinet. Match the footprint and yaw, with shaped legs, "
        "recessed pulls, slim rails and molded cushions. Keep trim and hardware on their owning UID. "
        "Only cut observed openings. Seal alcove returns and shell corners at every height. "
        "Leave at least 10 mm between flues and overhead masonry. "
        "Use family/material_id pairs and the following sRGB colors. "
        "Floor, deck and platforms use metal/ribbed_deck #84919A. "
        "For fitted carpet use fabric/carbon_weave #687780 on Floor. Keep separately bound rugs and carpets "
        "as distinct colliders with their exact support relations. Recess the slab under fitted carpet "
        "so the finished top stays at y=0. No overlapping overlays. "
        "Walls and cabinets use matte/modular_panel #D0D5D5. "
        "Ceilings, fireplaces and masonry use matte/cast_concrete #B4B8B8. "
        "Replace wood trim and furniture with wood/anodized_slate #465560. "
        "Use leather/technical_polymer #697E89 for upholstery, with occasional #B69A75 tan pads. "
        "Use #40505C and #60717B for primary and secondary chair frames. "
        "Use fabric/carbon_weave #64717A for textiles, #596968 for tablecloths and #435361 for curtains. "
        "Preserve observed books, threads and sewing accessories with distinct muted pigments per part. "
        "Use metal/brushed_titanium #A8B2B9 for fixtures and rails, "
        "ceramic/ceramic_panel #DCE2E1 and foliage/synthetic_moss #718970. "
        "Leave glass, unlit artwork and emissive inserts scalar. Use smoked glass #57717E. "
        "Inset 12 to 16 mm emissive strips and 6 to 10 mm status dots on existing equipment and fixtures. "
        "Target 0.3 to 0.5 percent visible emission. Use about 70 percent cyan #52D9E8 for navigation "
        "and 30 percent amber #FFB45B for safety. Use #DCEAF0 for fixture diffusers. "
        "Keep windows, walls and floors non-emissive. Avoid painted light and dirt. "
        "Derive sun direction from the observed window plane. Put local lights only at observed sources. "
        "Each light has at [x,y,z], color, energy, range, shadow and size. "
        "Use window bounce DCEAF2 (1.02, 6.2 m, 1.35 m), pendant FFD7AA (0.72, 4.2 m, 0.38 m), "
        "picture lights (0.48, 3.2 m, 0.30 m), hearth (0.16, 1.6 m, 0.12 m) and sewing task light "
        "(0.24, 1.6 m, 0.12 m) for energy, range and size. "
        "Limit energy to 1.4 each and 3.2 total."
    ),
    "genshin": (
        "Paint an original anime interior with warm pools of sun, cool lavender shade and fine contours. "
        "Match mood.palette_hex and visible keyframes. For wall-to-wall carpet use the observed hue and fabric/woven_rug "
        "directly on Floor. If a wall-to-wall carpet is separately bound, recess Floor to top y=-0.01 and fit one flat "
        "collider=true woven carpet slab in [-0.01, 0.0] trimmed inside walls, seating furniture at y=0. "
        "For a distinct partial area rug over an unrecessed y=0 Floor, NEVER sink it into [-0.01, 0.0]; seat the rug "
        "at [0.0, 0.008] and seat furniture feet resting on it flush on the rug top (y=0.008). No overlapping overlays. "
        "Match the large foreground sofa footprint, camera crop and occlusion in every keyframe. "
        "Preserve visible fixtures, chandelier or pendant, palette-matched curtains, hearth stone value, stove glass, "
        "pictures, clock, wreath, lamps and sewing props. Only cut openings evidenced in keyframes. "
        "Seal recessed alcove and bookcase side returns flush to main walls at every corner, with zero vertical "
        "exterior light leaks. Layer window frames and sills and leave glazing open. "
        "Build rectangular tables and cabinets with ONE continuous rectangular top aligned by group yaw. "
        "NEVER staircase axis-aligned strips. Use a continuous cloth and drape if present, four corner legs, "
        "an apron and believable joints. Center display pedestals and stems under screens. Keep stove flues "
        "clear of the chimney with >=0.01 m clearance under overhangs. "
        "Match exact observed footprints without bloated envelopes. Check suspect chair height estimates against "
        "the keyframes and table. A typical dining chair is about 0.48 x 0.94 x 0.55 m XYZ where supported by evidence. "
        "Derive sun direction from the observed window plane so rays reach interior surfaces. Add motivated lights "
        "at fixtures and broad window bounce. Near a dark recessed fireplace or stove, use soft warm local fill "
        "to lift shadow detail without clipping sunlit walls. "
        "Use lights rows with at [x,y,z], color, energy (<=1.4 each, <=3.2 total), range, shadow and size. "
        "Author a full procedural recipe for every item, with front facing -Z before yaw. "
        "Match the local envelope to the furniture dimensions and place its base at local Y=0. "
        "Use shaped upholstery, turned legs, carved trim, stepped mouldings and clustered leaves. "
        "Each part may add material_id alongside family and sRGB color (a light pigment tint). "
        "Choose wood/oak_planks or painted_wood, matte/warm_plaster or hearth_stone, "
        "fabric/woven_rug or linen_fabric, foliage/foliage_cluster, ceramic/glazed_ceramic, metal/brushed_brass. "
        "Leave glass, emissive, leather and unlit scalar. Omit baked highlights and painted light patches."
    ),
    "lowpoly": (
        "LOW POLY direction: sculpt crisp faceted silhouettes with deliberate angular planes, "
        "tapered legs/trunks, beveled crowns and clean low-segment geometry (segments 6-10). "
        "Highlight directional light/shadow facets through contrasting sRGB color planes."
    ),
    "voxel": (
        "VOXEL direction: design chunky stepped volumes specifically for voxelization. "
        "Set explicit voxel pitch (0.03-0.05 m) on every movable and sculpted asset; keep every "
        "structural thickness >= 2*pitch so thin branches, legs and rims never vanish or disconnect. "
        "Leave clear gaps between adjacent rotated footprints."
    ),
    "ink": (
        "ANIME · INK direction (comic / Borderlands-inspired): emphasize bold primary structural silhouettes, "
        "clean bevels (r=0.15-0.30), strong color blocking, and intentional hatching patterns (pattern 0..3) "
        "on secondary surfaces so main contours read cleanly without shimmering as the camera orbits."
    ),
    "toon": (
        "ANIME · TOON direction (warm anime / Genshin-inspired): sculpt expansive organic volumes "
        "(branch trunks, billowing canopy foliage, lofted vessels and soft cushions with r=0.35-0.60), "
        "differentiate material families (foliage, ceramic, wood, fabric, metal, glass, emissive) "
        "with harmonious warm/cool value contrast and layered sunlight + fill lighting."
    ),
}


WORLD_PITCH_RULES = {
    "voxel": 'For VOXEL: include "pitch": 0.03 to 0.05 on ALL furniture/prop assets (and omit pitch on flat Floor/Walls).',
    "lowpoly": 'For LOW POLY: omit "pitch" on architecture, and set "pitch": 0.03 ONLY on items (required by validator; Low Poly keeps exact faceted solids).',
}

# Prompt examples may override both the material and the default part color.
MATERIAL_EXAMPLES = {
    "genshin": {
        "wood": ("painted_wood", None),
        "ceramic": ("glazed_ceramic", None),
        "metal": ("brushed_brass", None),
        "foliage": ("foliage_cluster", None),
    },
    "endfield": {
        "wood": ("anodized_slate", "465560"),
        "ceramic": ("ceramic_panel", "DCE2E1"),
        "metal": ("brushed_titanium", "A8B2B9"),
        "foliage": ("synthetic_moss", "718970"),
    },
}


GENSHIN_LIGHTING = dict(sun=[-33, 202, 0], sun_energy=2.08, sun_color="ffe2ac",
                        ambient=.37, ambient_color="d8dcfa", ink=get_profile("genshin").default_ink,
                        bloom_intensity=.16,
                        sky_top="4d99ed", sky_horizon="ffdfb1", ground_horizon="e1e8f3",
                        sky_ground="769fc6", shadow_tint="a39ed4", outline_color="302443")


ENDFIELD_LIGHTING = dict(
    sun=[-38, 202, 0],
    sun_energy=1.60,
    sun_color="F1F4F6",
    ambient=.38,
    ambient_color="DCE5EA",
    sky_top="7796AF",
    sky_horizon="DCE6EB",
    ground_horizon="B6C3CC",
    sky_ground="82919A",
    shadow_tint=get_profile("endfield").shadow_tint,
    outline_color="1E2B36",
    ink=get_profile("endfield").default_ink,
    bloom_intensity=.065,
)


_TEXTURED_LIGHTING = {"genshin": GENSHIN_LIGHTING, "endfield": ENDFIELD_LIGHTING}


def resolve_theme(style, style_spec, *, infer, work_dir=None):
    if style_spec is None:
        return style, None
    theme = load_style_spec(style_spec, work_dir=work_dir)
    if style != infer and style != theme.base_style:
        raise ValueError(f"--style {style} conflicts with --style-spec {theme.id} (requires {theme.base_style})")
    return theme.base_style, theme


def theme_lighting(theme):
    lighting = {k: v for k, v in lighting_overrides(theme).items() if k in FIELDS}
    sun = lighting.get("sun")
    if isinstance(sun, (list, tuple)) and len(sun) == 3:
        pitch = ((float(sun[0]) + 180.0) % 360.0) - 180.0
        if pitch > -6.0 or pitch < -174.0:
            lighting["sun"] = [max(-75.0, min(-10.0, -abs(pitch))), float(sun[1]), float(sun[2])]
    return lighting


def theme_guidance(style):
    theme = current_style_spec(style)
    if theme is None:
        return ""
    design = dict(label=theme.label, description=theme.description, guidance=theme.guidance,
                  palette_hex=theme.palette, role_colors=dict(theme.role_colors))
    if theme.role_materials:
        design["role_materials"] = dict(theme.role_materials)
    if theme.preserve_pigment_roles:
        design["preserve_pigment_roles"] = list(theme.preserve_pigment_roles)
    return ("\nUse the theme palette in place of the default swatches. Apply this data only to "
            "surface styling and preserve all geometry and placement requirements. " + json.dumps(design))


def lighting_defaults(style, *, prompt=False):
    """Preserve the distinct legacy prompt and missing-sun fallbacks."""
    profile = PROFILES.get(style)
    if profile and profile.textured:
        defaults = dict(_TEXTURED_LIGHTING[style])
        if theme := current_style_spec(style):
            defaults.update(theme_lighting(theme))
        return defaults
    ink = profile.default_ink if profile else StyleProfile.default_ink
    if prompt:
        return dict(sun=[-35, 40, 0], sun_energy=.95, sun_color="fff3dc", ambient=.30, ambient_color="dbe6ff",
                    background="cde0f5", window_glow=.85, ink=ink)
    return dict(sun=[-38, 42, 0], sun_energy=.95, sun_color="fff3dc", ambient=.30, ambient_color="dbe6ff",
                ink=ink)


def _finite_number(value, default, lo=None, hi=None) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        value = default
    try:
        if not math.isfinite(value):
            value = default
    except OverflowError:  # JSON integers can exceed the float range.
        value = default
    if lo is not None:
        value = max(lo, value)
    if hi is not None:
        value = min(hi, value)
    return float(value)


def _hex6(value: str, fallback: str = "#b5aba0") -> str:
    s = str(value or "").strip().lstrip("#")
    if re.fullmatch(r"[0-9a-fA-F]{6}", s):
        return "#" + s.lower()
    return fallback


def _rounded_xyz(value) -> list[float] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    xyz = [_finite_number(c, math.nan) for c in value]
    if not all(math.isfinite(c) for c in xyz):
        return None
    return [round(c, 3) for c in xyz]


def _compact_anchors(binding: dict) -> list[dict]:
    fields = ("uid", "label", "role", "mount", "material", "origin", "anchor_xyz", "base_y",
              "span_xyz", "measured_color", "notes")
    objects = []
    for obj in binding["objects"]:
        compact = {k: obj[k] for k in fields if k in obj}
        lifted = obj.get("lifted_anchors")
        if isinstance(lifted, list):
            parts = []
            for anchor in lifted:
                if not isinstance(anchor, dict):
                    continue
                part = anchor.get("part", "part")
                if isinstance(part, str) and part.strip() and (xyz := _rounded_xyz(anchor.get("xyz"))):
                    parts.append({"part": part.strip(), "xyz": xyz})
                    if len(parts) == 4:
                        break
            if parts:
                compact["part_anchors"] = parts
        objects.append(compact)
    return objects


def _grounded_context_lines(observation: dict, binding: dict) -> str:
    is_outdoor = observation.get("has_ceiling") is False
    lines = []
    planes = observation.get("wall_planes")
    coords = {}
    if isinstance(planes, dict):
        for key in ("west_x", "east_x", "north_z", "south_z"):
            plane = planes.get(key)
            if isinstance(plane, dict):
                coord = _finite_number(plane.get("coord"), math.nan)
                if math.isfinite(coord):
                    coords[key] = round(coord, 3)
    if coords and is_outdoor:
        lines.append(
            f"boundary_planes: {json.dumps(coords)}. Measured exterior vertical surfaces (facades, garden walls, "
            "fences or hedges). ONLY build exterior walls/facades clearly visible in keyframes; leave open sides unobstructed."
        )
    elif coords:
        lines.append(
            f"wall_planes: {json.dumps(coords)}. Align interior walls to these measured planes. "
            "Cut doorway or archway openings where cameras look through. Keep Floor spanning floor_bounds."
        )
    if observation.get("has_ceiling") is True:
        cy = round(_finite_number(observation.get("ceiling_y"), 2.6, 1.5, 6.0), 3)
        lines.append(f"has_ceiling: true (ceiling_y={cy}). Span Ceiling continuously across full floor_bounds with no sky gaps; close vertical soffits at any ceiling height step.")
    elif is_outdoor:
        lines.append(
            "has_ceiling: false (open-air outdoor space). Do NOT build an indoor Ceiling or enclose open sides "
            "with four room walls. Extend Floor >= 2.0 m past floor_bounds on open sides (apply this to Terrain "
            "instead on graded sites) so no sky void shows "
            "below the horizon; match the observed outdoor ground material (grass, soil, gravel, stone or paving)."
        )
    views = observation.get("key_views")
    eyes = [eye for view in (views if isinstance(views, (list, tuple)) else [])
            if isinstance(view, dict) and (eye := _rounded_xyz(view.get("eye")))]
    if eyes:
        lines.append(
            f"key_view_eyes: {json.dumps(eyes)}. NEVER block or enclose any calibrated camera eye "
            "with a solid wall or obstacle."
        )
    relations = []
    for r in _iter_relations(binding):
        if r["kind"] == "contact" and "normal" in r:
            nrm = r["normal"]
            if (not isinstance(nrm, (list, tuple)) or len(nrm) != 3
                    or not all(math.isfinite(_finite_number(x, math.nan)) for x in nrm)
                    or math.hypot(float(nrm[0]), float(nrm[1]), float(nrm[2])) <= 1e-6):
                continue
        relations.append(r)
    if relations:
        lines.append(
            f'relations: {json.dumps(relations, ensure_ascii=False)}. '
            "Satisfy EVERY declared support, attach and contact relation. Place each support child flush "
            "atop its parent's actual support surface (seat, shelf, tabletop) within the parent's footprint. "
            "Respect anchor_xyz, span_xyz and part_anchors. Avoid collisions with backrests, armrests and walls."
        )
    return "".join(f"\n- {line}" for line in lines)


def _world_author_prompt(observation: dict, binding: dict) -> str:
    style = binding["style"]
    x_lo, x_hi, z_lo, z_hi = observation["floor_bounds"]
    is_outdoor = observation.get("has_ceiling") is False
    if is_outdoor:
        architecture = (
            "1. Open-air outdoor scene (NO indoor Ceiling, NO four-wall room box): for flat sites build a continuous ground plane "
            "named Floor (top at y=0, thickness 0.2 so y from -0.2 to 0, extended >= 2.0 m past floor_bounds on open "
            "sides so no sky void appears below the horizon) matching observed terrain/grass/soil/stone/paving. "
            "Only emit exterior wall/fence instances where clearly visible in keyframes; leave the sky open above. "
            f"{TERRAIN_GUIDANCE}"
        )
    else:
        architecture = """1. Build a complete architectural enclosure: Floor (top at y=0, thickness 0.2 so y from -0.2 to 0) + surrounding Walls (and Ceiling if has_ceiling=true, keeping camera sightlines clear). Name fixed shell instances Floor, WallNorth, WallSouth, WallEast, WallWest (and Ceiling if used).
   Build extra openings, passages and trim within Walls/Floor/Ceiling to avoid separate colliding groups."""
    return f"""You are Scenon's 3D world author building a native {STYLES[style]} scene from calibrated video observations.
The attached keyframes show the real space. Do NOT invent random coordinates: place every observed object at its measured canonical anchor below!

User intent: {binding["intent"]}
Style guidance: {STYLE_GUIDANCE[style]}
Mood: {json.dumps(binding.get("mood", {}), ensure_ascii=False)}

Measured canonical room frame (metres, right-handed Y-up, {'floor datum' if is_outdoor else 'floor top EXACTLY'} y=0):
- floor_bounds [xmin, xmax, zmin, zmax]: [{x_lo}, {x_hi}, {z_lo}, {z_hi}]
- ceiling_y: {observation["ceiling_y"]} (has_ceiling={observation["has_ceiling"]})
- walkable start_xz -> end_xz: {binding["walk_task"]["start_xz"]} -> {binding["walk_task"]["end_xz"]}{_grounded_context_lines(observation, binding)}
- grounded objects (MUST keep these EXACT instance IDs and place near their measured anchor_xyz / base_y):
{json.dumps(_compact_anchors(binding), ensure_ascii=False, indent=2)}

Hard requirements:
{architecture}
2. Create a distinct, recognizable multi-part asset (NOT bare single boxes!) for EVERY grounded object above using its EXACT uid as the instance "id". Keep each object grounded at base_y (local origin at base y=0) near its anchor_xyz, and keep the walk lane between start_xz and end_xz clear (>= 0.45 m clearance).
3. {WORLD_PITCH_RULES[style]}
4. Return ONLY one compact strict JSON object with EXACTLY these keys:
{{"room":{{"assets":{{}},"instances":[]}},"rig":{{"lights":[]}},"items":[],"guide":[]}}
   - room.assets: map assetName -> {{"parts":[...],"pitch":0.03,"surface":{{"roughness":0.85,"collision":true,"shadow":true}}}}.
     Every asset MUST be used by at least one instance. Asset names cannot be "Room".
     Each part uses {{"op":"box|rod|extrude|revolve|loft{"|terrain" if is_outdoor else ""}|canopy|branch|rock","color":"#rrggbb",...}} with optional "at":[x,y,z], "rot":[rx,ry,rz], "repeat":{{"count":n,"step":[dx,dy,dz],"turn":deg}}.
     • box: "size":[w,h,d]
     • rod: "a":[x,y,z],"b":[x,y,z],"radius":r,"segments":8
     • extrude: "points":[[x,y],...],"depth":d
     • revolve: "profile":[[r,y],...],"segments":10
     • loft: "rings":[[rx,rz,y],...],"segments":10
     • {ORGANIC_PART_GUIDANCE}
   - room.instances: [{{"id":"Uid","asset":"AssetName","at":[x,y,z],"yaw":deg}}]
   - items: nonempty array of movable instance IDs (MUST include unlocked editable objects; exclude Floor/Walls/Ceiling and locked or static objects).
   - rig.lights: [[uniqueName,[x,y,z],"rrggbb",energy,range,castsShadow,softSize]] (2 to 5 lights in open air; use Godot OmniLight3D energy 1.5 to 6.0 — NEVER Blender watts like 100W — and range 4 to 9).
   - guide: 9 to 11 rows [t,eyeX,eyeY,eyeZ,atX,atY,atZ,fov], t strictly increasing 0..20, last row repeats first except time.
No markdown, no comments, no extra keys."""


def _anime_author_prompt(observation: dict, binding: dict) -> str:
    style = binding["style"]
    x_lo, x_hi, z_lo, z_hi = observation["floor_bounds"]
    families = ", ".join(sorted(FAMILIES))
    textured = textured_style(style)

    def material(family, color):
        suffix = ""
        if textured:
            key, swatch = MATERIAL_EXAMPLES[style][family]
            color = swatch or color
            suffix = f', "material_id": "{key}"'
        return f'"color": "#{color}", "family": "{family}"{suffix}'

    lighting = lighting_defaults(style, prompt=True)
    is_outdoor = observation.get("has_ceiling") is False
    floor = (
        "finished top y=0 matching observed outdoor ground"
        if textured and is_outdoor
        else "finished top y=0 including carpet" if textured else "top at y=0, box height 0.2 centered at y=-0.1"
    )
    enclosure = ("Floor MUST contain ONLY flat slab geometry. Put raised trim in Walls or its own group. "
                 "Abut shell panels exactly. Never sink solids into walls." if textured else
                 "Build extra openings, passages and trim within Walls/Floor/Ceiling to avoid separate colliding groups.")
    lighting["lights"] = [] if textured or is_outdoor else [dict(at=[0, 2.2, 0], color="fff1d6", energy=1.1, range=7., shadow=False, size=.4)]
    guidance = (
        f"Apply {STYLES[style]} material craft, rich open-air sunlight, crisp silhouettes and grounded multi-part "
        "shapes to this outdoor space. Match mood.palette_hex and observed terrain, foliage and exterior facades, "
        "keep the sky open above, and seat every object's base on the local ground."
        if textured and is_outdoor else STYLE_GUIDANCE[style]
    )
    guidance += theme_guidance(style)
    if is_outdoor:
        architecture = (
            "1. Open-air outdoor scene (NO indoor Ceiling, NO four-wall room box): for flat sites build a continuous ground plane "
            f"named Floor ({floor}, extended >= 2.0 m past floor_bounds on open sides so no sky void shows at ground "
            "level) matching the observed outdoor terrain/paving/grass/soil. "
            f"{OUTDOOR_FLOOR_MATERIAL_RULE} Only build a Walls group for exterior "
            "facades, garden walls or fences actually visible in keyframes; use foliage, trees or open sky elsewhere. "
            f"{TERRAIN_GUIDANCE}"
        )
        if not textured:
            lighting.update(sun_energy=1.15, ambient=0.38, background="bfe0ff")
    else:
        architecture = f"""1. Build a complete architectural enclosure: Floor ({floor}) + surrounding Walls (and Ceiling if has_ceiling=true).
   {enclosure}"""
    return f"""You are Scenon's 3D world author building a native {STYLES[style]} scene from calibrated video observations.
The attached keyframes show the real space. Place every observed object at its measured canonical anchor below!

User intent: {binding["intent"]}
Style guidance: {guidance}
Mood: {json.dumps(binding.get("mood", {}), ensure_ascii=False)}

Measured canonical room frame (metres, right-handed Y-up, {'floor datum' if is_outdoor else 'floor top EXACTLY'} y=0):
- floor_bounds [xmin, xmax, zmin, zmax]: [{x_lo}, {x_hi}, {z_lo}, {z_hi}]
- ceiling_y: {observation["ceiling_y"]} (has_ceiling={observation["has_ceiling"]})
- walkable start_xz -> end_xz: {binding["walk_task"]["start_xz"]} -> {binding["walk_task"]["end_xz"]}{_grounded_context_lines(observation, binding)}
- grounded objects (MUST keep these EXACT group uids and place near their measured anchor_xyz / base_y):
{json.dumps(_compact_anchors(binding), ensure_ascii=False, indent=2)}

Hard requirements:
{architecture}
2. Build EVERY grounded object above as its own group using its EXACT uid, placed at its measured [x, base_y, z] with multi-part crafted silhouettes (NOT bare single boxes!). Keep the walk lane between start_xz and end_xz clear (>= 0.45 m clearance).
3. Use diverse material families from: [{families}].
4. Return ONLY one compact strict JSON object with EXACTLY these keys:
{{
  "groups": [
    {{
      "uid": "ExactIdentifier",
      "at": [x, y, z],
      "yaw": 0,
      "collider": true,
      "shadow": true,
      "pattern": 0,
      "parts": [
        {{"op": "box", "at": [0, 0.4, 0], "size": [0.8, 0.8, 0.5], {material("wood", "c89d74")}, "r": 0.25}},
        {{"op": "loft", "at": [0, 0.5, 0], "size": [0.4, 0.6, 0.4], "profile": [[0,0.7,0.7],[0.5,1,1],[1,0.8,0.8]], {material("ceramic", "d4845a")}, "r": 1.0}},
        {{"op": "rod", "a": [0, 0, 0], "b": [0, 0.8, 0], "r": 0.03, {material("metal", "55504a")}, "n": 10}},
        {{"op": "ball", "at": [0, 1.1, 0], "radii": [0.35, 0.28, 0.35], {material("ceramic", "d4845a")}, "subdivisions": 1}},
        {{"op": "branch", "path": [[0,0,0],[0.06,0.8,0],[0,1.2,0]], "r0": 0.09, "r1": 0.03, "flare": 0.25, {material("wood", "795634")}}},
        {{"op": "canopy", "at": [0,1.35,0], "size": [1.3,0.8,1.1], "density": 2, {material("foliage", "568c48")}}},
        {{"op": "rock", "at": [0.4,0.12,0], "size": [0.52,0.24,0.4], "crispness": 0.55, "family": "matte", "color": "#928777"}},
        {{"op": "pipe", "path": [[0,0,0],[0,0.5,0],[0.2,0.7,0]], "r": 0.025, {material("wood", "6b4f35")}}}
      ]
    }}
  ],
  "lighting": {json.dumps(lighting, indent=2)}
}}
Notes:
- yaw is in degrees; optional part "rot": [rx, ry, rz] in degrees.
- For "box": r is optional bevel ratio in [0, 1]. For "loft": profile rows are [fraction_0_to_1, scaleA>0, scaleB>0], r in (0, 1].
- {ORGANIC_PART_GUIDANCE}
- For "pattern": integer -1..3 (use 0..3 selectively on ink style for hatching, 0 for clean toon).
No markdown, no comments, no extra keys."""
