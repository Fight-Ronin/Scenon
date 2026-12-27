"""Read a portable art direction from one image. No scene data goes to the model."""
from pathlib import Path
import re
import tempfile

from scenon.core.json_io import parse, read
from . import author

PROMPT = """Act as a game environment art director. Read this one visual reference.
Return one strict JSON object only, no markdown. Describe general design language; ignore
frames, text, scan marks, depicted objects, characters and architecture. Use exactly these fields:
- palette: array of 6 to 8 #RRGGBB strings, the signature dominant paints FIRST, then shadow
  and highlights, small accents last. Preserve strong hue and value differences.
- key, fill, glow: three #RRGGBB light source colors for the main, bounce and emissive accents.
  Keep at least one channel >= 200 in each and use purposeful warm/cool separation if appropriate.
- roughness: 0..1 surface finish (polished enamel=0.1, chalk or bark=0.95).
- energy: 0.4..1.6 lamp multiplier (1=normal daylight interior).
- contrast: 0.6..1.4 (1=moderate).
- form: choose "square" for strong straight lines/rectangular graphics, "round" for supple
  organic contours and soft upholstery, "bevel" for cut edges, geometric ornament or facets.
- detail: 0..1, how much surface articulation.
- tile: design ONE striking repeating abstract ornament inspired by the picture for a
  2 metre architectural panel. Represent it in 6-24 strokes. Each stroke is a six-element
  array [x1,y1,x2,y2,width,ink] describing a straight line with round ends on a 100 x 100 grid.
  All coordinates integer 0..100, y down, width integer 1..24. ink 0 for dark cut, 1 for
  bright inlay. Coincident endpoints make dots. Use rhythm and distinctive geometry at a
  readable scale with negative space. The tile repeats in both axes. No text, figures or logos.
- rationale: one short sentence in English describing dominant shape, finish and lighting.
No other keys. Decimal numbers require leading zeros. Do not copy any symbols or specific assets."""


def validate_tile(tile):
    if not isinstance(tile, list) or not 1 <= len(tile) <= 24:
        raise ValueError("Expected 1–24 pattern strokes")
    for line in tile:
        if not (isinstance(line, list) and len(line)==6 and all(type(x) is int for x in line)
                and all(0<=x<=100 for x in line[:4]) and 1<=line[4]<=24 and line[5] in (0,1)):
            raise ValueError("Invalid pattern stroke")


def checked(profile):
    ranges = {"energy":(.4,1.6), "roughness":(0,1), "detail":(0,1), "contrast":(.6,1.4)}
    if not isinstance(profile,dict) or set(profile)!=set(ranges)|{"palette","form","key","glow","fill","tile","rationale"}:
        raise ValueError("Expected an art direction profile")
    for key, (lo,hi) in ranges.items():
        if type(profile[key]) not in (float,int) or not lo<=profile[key]<=hi:
            raise ValueError(f"Invalid {key}")
    if profile["form"] not in ("square","bevel","round") or not isinstance(profile["rationale"],str):
        raise ValueError("Invalid shape or rationale")
    if not isinstance(profile["palette"],list) or not 5<=len(profile["palette"])<=8:
        raise ValueError("Invalid palette")
    for c in profile["palette"]+[profile[k] for k in ("key","fill","glow")]:
        if not isinstance(c,str) or not re.fullmatch("#[a-fA-F0-9]{6}",c):
            raise ValueError("Expected RGB hex")
    validate_tile(profile["tile"])
    return profile


def infer(source, model, usage):
    path=Path(source)
    if path.suffix.lower()=='.json':
        return checked(read(path))
    with tempfile.TemporaryDirectory() as tmp:
        image=Path(tmp)/"art.jpg"
        author.evidence(path, image)
        return checked(parse(author.request(PROMPT,[image],model,usage)))


def direct(doc, profile, strength):
    """Apply one interpretation without changing the scene graph or camera path."""
    from .form import adapt
    from .look import apply

    controls = dict(checked(profile), strength=strength)
    room, form = adapt(doc["room"], doc["items"], controls)
    room, rig, look = apply(room, doc["rig"], controls)
    if room["instances"] != doc["room"]["instances"]:
        raise ValueError("Art direction changed placements")
    if strength:
        rig.pop("local_ornaments", None)
        rig["ornament"] = {"tile":profile["tile"], "strength":strength,
                            "tint":profile["glow"], "fill":profile["fill"]}
    return dict(doc, room=room, rig=rig), {"shape":form, "appearance":look, "strength":strength}


def textures(settings, project, *, suffix=""):
    """One seamless pair of masks per pattern, embedded in the native materials."""
    from PIL import Image, ImageDraw
    validate_tile(settings['tile'])
    size=800
    ink=Image.new("L",(size,size),128)
    draw=ImageDraw.Draw(ink)
    for x,y,u,v,width,bright in settings["tile"]:
        color=255 if bright else 0
        for dx in (-size,0,size):
            for dy in (-size,0,size):
                pts=[(x*8+dx,y*8+dy),(u*8+dx,v*8+dy)]
                draw.line(pts,fill=color,width=width*8)
                r=width*4
                for i,j in pts:
                    draw.ellipse((i-r,j-r,i+r-1,j+r-1),fill=color)
    stamp=ink.resize((256,256), Image.Resampling.LANCZOS)
    amount=settings["strength"]
    stamp.point(lambda c:255-amount*max(0,128-c)*.49).convert("RGB").save(project/f"paint{suffix}.png")
    stamp.point(lambda c:max(0,c-128)*2).convert("RGB").save(project/f"inlay{suffix}.png")
