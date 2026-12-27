"""Rebuild with python -m scenon.creation.hero_library.build. Dimensions are metres."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh as tm

from ...core.glb import array, digest, load_glb, save_glb
from ...core.json_io import write
from ..construct import World

OAK = "cb8650"
EDGE = "f0b971"
WALNUT = "7a4236"
GOLD = "ffca70"
TEAL = "53aaa7"
CREAM = "ffe5b9"
SIDES = (-1, 1)


def turned(w, x, z, base, height, diameter, profile, color=OAK, family="wood"):
    w.loft((x, base+height/2, z), (diameter, height, diameter),
           [(t, r, r) for t, r in profile], color, family)


def cushion(w, at, size, color, axis="y"):
    profile = [(0, .71), (.07, .91), (.21, .984), (.47, 1), (.71, .986), (.9, .89), (1, .61)]
    w.loft(at, size, [(t, r, r) for t, r in profile], color, "fabric", .32, axis)
    # Contrasting welt follows the widest section, including rounded corners.
    seam = np.array(size)
    seam["xyz".index(axis)] = .012
    w.box(at, seam*1.009, CREAM, "fabric", .32, axis)


def lounge(w, seats):
    sofa = seats > 1
    width = {1: .84, 2: 1.383, 3: 2.06}[seats]
    w.box((0, .211, 0), (width, .16, .816), WALNUT, "wood", .15)
    w.box((0, .25, 0), (width+.009, .026, .834), EDGE, "wood", .15)
    for side in SIDES:
        x = side*(width/2-.088)
        for z in (-.317, .317):
            turned(w, x, z, 0, .162, .115,
                   [(0,.68), (.1,.73), (.23,.51), (.55,.98), (.74,1), (.86,.8), (1,.81)], OAK)
            turned(w, x, z, 0, .029, .084, [(0,.92), (1,1)], GOLD, "metal")
        if sofa:
            w.loft((x,.445,0), (.206,.42,.831), [(0,.72,.88), (.74,1,1), (.93,1,.96),
                   (1,.75,.88)], TEAL, "fabric", .45)
            cushion(w, (x,.642,-.015), (.241,.104,.832), TEAL)
        else:
            for z in (-.297,.275):
                w.loft((x,.442,z), (.057,.332,.069), [(0,.8,.8),(1,1,1)], OAK, "wood", .28,
                       shift=(.036*side,-.038))
            w.box((x+.025*side,.613,-.02), (.112,.057,.762), EDGE, "wood", .45)
    back_y, back_h = (.533,.549) if seats == 2 else (.554,.591)
    w.loft((0,back_y,.323), (width-.055,back_h,.13),
           [(0,1,1),(.92,.96,1),(1,.91,.85)], WALNUT, "wood", .36, shift=(0,.112))
    pitch = (width-(.402 if sofa else .255))/seats
    pad_y, pad_h = (.616,.44) if seats == 2 else (.66,.545)
    for i in range(seats):
        x = (i-(seats-1)/2)*pitch
        hue = TEAL if sofa else "df764a"
        cushion(w, (x,.375,-.062), (pitch-.006,.208,.707), hue)
        with w.local((x,pad_y,.205), (.194,0,0)):
            cushion(w, (0,0,0), (pitch-.007,pad_h,.233), hue, "z")
            for dx in (-.115,.115):
                w.ball((dx,.055,-.115), (.021,.021,.013), CREAM, "fabric")
    if sofa:
        pillow_x = .325 if seats == 2 else .655
        for side in SIDES:
            with w.local((side*pillow_x,.594,-.047), (.18,side*.31,-side*.26)):
                cushion(w, (0,0,0), (.325,.33,.16), "ec9158", "z")


def dining(w, chair):
    width, depth, deck = (.48,.465,.406) if chair else (1.62,.87,.697)
    for i in SIDES:
        x = i*(width/2-.066)
        for j in SIDES:
            z = j*(depth/2-.069)
            d = .048 if chair else .094
            w.loft((x,deck/2,z), (d,deck,d), [(0,.57,.57),(.81,.96,.96),(1,1,1)],
                   OAK, "wood", .22, shift=(-.048*i,-.055*j))
            if not chair:
                w.box((x,deck-.062,z), (.104,.094,.104), GOLD, "metal", .18)
                w.ball((x,deck-.06,z+.052*j), (.011,.011,.009), WALNUT, "wood")
        z = i*(depth/2-.069)
        h = .062 if chair else .093
        w.box((0,deck-h/2,z), (width-.113,h,.032), WALNUT, "wood", .08)
        w.box((x,deck-h/2,0), (.032,h,depth-.12), WALNUT, "wood", .08)
        w.box((0,deck-h,z), (width-.129,.012,.041), EDGE, "wood", .08)
    thick = .034 if chair else .068
    w.loft((0,deck+thick/2,0), (width,thick,depth),
           [(0,.95,.92),(.29,.996,.99),(.75,1,1),(1,.99,.98)], EDGE, "wood", .11,
           material_id="oak_planks")
    if chair:
        cushion(w, (0,.463,-.019), (.46,.092,.41), TEAL)
        for i in range(-2,3):
            x = i*.092
            z = .204-.038*(i/2)**2
            w.pipe([(x,.387,z), (x,.63,z+.035), (x,.787,z+.03), (x,.928,z+.073)],
                   .023 if abs(i)==2 else .014, OAK, "wood", .078, 8)
        for y, r in ((.898,.041),(.756,.018)):
            w.pipe([(x,y,.277-.046*(x/.194)**2-(.038 if y<.8 else 0))
                    for x in np.linspace(-.194,.194,11)], r, EDGE, "wood", 0, 10)


def pedestal(w):
    turned(w, 0, 0, 0, .507, .377, [(0,.96),(.038,1),(.078,.93),(.124,.58),(.16,.45),
           (.19,.34),(.31,.46),(.4,.4),(.445,.29),(.5,.23),(.74,.18),(.85,.27),
           (.89,.41),(.93,.41),(1,.62)], OAK)
    for y, d in [(.07,.207),(.23,.129),(.446,.16)]:
        turned(w, 0, 0, y, .017, d, [(0,.92),(.5,1),(1,.92)], GOLD, "metal")
    turned(w, 0, 0, .49, .065, .547, [(0,.86),(.17,.9),(.37,.91),(.41,.98),
           (.51,1),(.84,1),(1,.96)], EDGE)
    w.pipe([(np.cos(t)*.225,.554,np.sin(t)*.225) for t in np.linspace(0,2*np.pi,33)],
           .004, GOLD, "metal", 0, 6)


def oak_frame(w, width, height, depth, leg_height, leg_width):
    w.loft((0,height-.023,0), (width,.046,depth),
           [(0,.95,.91),(.28,.982,.96),(.43,1,1),(.8,1,1),(1,.985,.967)],
           OAK, "wood", .09, material_id="oak_planks")
    w.box((0,height-.044,0), (width*.965,.012,depth*.94), EDGE, "wood", .1)
    for i in SIDES:
        for j in SIDES:
            x, z = i*(width/2-.066), j*(depth/2-.061)
            w.loft((x,leg_height/2,z), (leg_width,leg_height,leg_width),
                   [(0,.58,.58),(.1,.63,.63),(.8,.96,.96),(1,1,1)], OAK, "wood", .23,
                   shift=(-i*.023,-j*.023))
            d = leg_width*.68
            w.box((x+i*.01,.017,z+j*.01), (d,.015,d), GOLD, "metal", .24)


def panel(w, x, y, z, width, height, pull_x):
    w.box((x,y,z), (width,height,.034), OAK, "wood", .09, "z")
    w.box((x,y,z-.018), (width-.034,height-.03,.008), WALNUT, "wood", .14, "z")
    w.loft((x,y,z-.024), (width-.046,height-.042,.01),
           [(0,.91,.82),(.8,1,1),(1,1,1)], "d78b4d", "wood", .16, "z")
    w.pipe([(pull_x-.042,y,z-.026),(pull_x-.042,y,z-.049),
            (pull_x+.042,y,z-.049),(pull_x+.042,y,z-.026)], .007, GOLD, "metal", .014)


def sideboard(w):
    oak_frame(w, 1.40, .58, .44, .14, .079)
    w.box((0,.137,0), (1.35,.048,.397), OAK, "wood", .08)
    w.box((0,.344,.178), (1.3,.381,.024), WALNUT, "wood", .05)
    for side in SIDES:
        for x in (.295,.645):
            w.box((side*x,.346,0), (.036,.376,.386), WALNUT, "wood", .1)
        panel(w, side*.469, .345, -.162, .305, .36, side*.389)
    # Leave the center bay open on both levels.
    w.box((0,.333,0), (.56,.025,.361), OAK, "wood", .06)
    w.box((0,.333,-.18), (.554,.018,.012), EDGE, "wood", .12)


def end_table(w):
    oak_frame(w, .55, .54, .45, .489, .052)
    w.box((0,.428,.01), (.462,.134,.334), WALNUT, "wood", .12)
    panel(w, 0, .428, -.165, .34, .114, 0)
    w.box((0,.117,0), (.473,.029,.388), OAK, "wood", .14)
    w.box((0,.101,0), (.45,.012,.37), EDGE, "wood", .12)


def casework(w, tall):
    width, height, depth = (.96,1.84,.493) if tall else (.55,.36,.34)
    z = -depth/2
    w.box((0,height*.47,0), (width*.94,height*.88,depth*.9), WALNUT, "wood", .1)
    for i in SIDES:
        w.box((i*width*.438,height*.456,0), (width*.071,height*.91,depth*.984), OAK, "wood", .16)
    for y in (.055,.879):
        w.box((0,y*height,0), (width*.967,height*.056,depth*.97), EDGE, "wood", .09)
    w.loft((0,height*.947,0), (width,height*.106,depth),
           [(0,.94,.94),(.27,1,1),(.72,1,1),(1,.95,.91)], OAK, "wood", .099)
    if tall:
        for i in SIDES:
            x = i*.196
            w.box((x,1.071,z+.016), (.382, .96,.055), OAK, "wood", .096, "z")
            w.box((x,1.071,z-.012), (.294, .81,.009), WALNUT, "wood", .13, "z")
            w.box((x,1.071,z-.018), (.268, .78,.012), "ae6242", "wood", .15, "z")
            w.pipe([(x+.108*j,1.343+.079*(1-abs(j)),z-.026) for j in (-1,0,1)],
                   .009, EDGE, "wood", .025)
            w.ball((i*.056,1.026,z-.029), (.027,.027,.035), GOLD, "metal")
        for y in (.255,.469):
            w.box((0,y,z+.008), (.767,.194,.053), OAK, "wood", .135, "z")
            for i in SIDES:
                x = .22*i
                w.pipe([(x-.049,y,z),(x-.049,y,z-.059),(x+.049,y,z-.059),(x+.049,y,z)],
                       .009, GOLD, "metal", .026)
        w.box((0,1.722,0), (.957,.029,.495), EDGE, "wood", .1)
    else:
        for i in (-1,0,1):
            w.box((i*.146,.165,z+.008), (.141,.262,.021), OAK, "wood", .08, "z")
        for i in SIDES:
            x = .17*i
            w.box((x,.18,0), (.032,.357,.349), WALNUT, "wood", .065)
            w.box((x,.281,z-.008), (.055,.092,.018), GOLD, "metal", .28, "z")
            w.box((x,.268,z-.019), (.025,.04,.009), WALNUT, "wood", .24, "z")
            w.pipe([(i*.24,.221,-.062),(i*.294,.183,-.062),(i*.294,.156,.062),
                    (i*.24,.221,.062)], .009, GOLD, "metal", .025)


def lamp(w):
    turned(w, 0, 0, 0, .122, .326, [(0,.94),(.19,1),(.37,.93),(.5,.7),(.84,.31),(1,.19)], GOLD, "metal")
    w.rod((0,.098,0), (0,1.603,0), .016, GOLD)
    for y in (.145,1.135,1.586):
        turned(w, 0, 0, y, .094, .065, [(0,.51),(.24,1),(.65,.81),(1,.52)], GOLD, "metal")
    w.ball((0,1.339,0), (.091,.127,.091), "ffcf79", "emissive", 2)
    # Open double shell with alternating valley/crest vertices.
    n = 48
    t = np.arange(n)*2*np.pi/n
    radius = np.where(np.arange(n)%2, .932, 1.)
    rings = [np.c_[r*radius*np.cos(t),np.full(n,y),r*radius*np.sin(t)]
             for y,r in [(1.224,.23),(1.577,.138),(1.577,.134),(1.224,.226)]]
    faces = []
    for i in range(n*4):
        j = i//n*n+(i+1)%n
        a,b = (i+n)%(4*n),(j+n)%(4*n)
        faces.extend([(i,a,b),(i,b,j)])
    w.put(tm.Trimesh(np.vstack(rings),faces,process=False), CREAM, "fabric")
    for y, r in ((1.224,.222),(1.577,.134)):
        w.pipe([(r*np.cos(a),y,r*np.sin(a)) for a in np.linspace(0,2*np.pi,33)], .009, GOLD, "metal", 0, 8)


def plant(w):
    turned(w, 0, 0, 0, .321, .331, [(0,.57),(.045,.62),(.12,.62),(.31,.79),(.79,.966),
           (.85,.94),(.89,1),(.98,1),(1,.94),(.988,.87),(.834,.84)], TEAL, "ceramic")
    turned(w, 0, 0, .248, .042, .29, [(0,.89),(1,1)], "583833", "matte")
    turned(w, 0, 0, .243, .013, .322, [(0,.99),(1,1)], CREAM, "ceramic")
    for i in range(15):
        h = .59+.031*i
        reach = .138+.224*(1-i/15)
        with w.local(rotate=(0,i*2.39996,0)):
            w.pipe([(0,.28,0),(.025,h*.75,0),(.121,h,0)], .006, "78943d", "foliage", .12, 7)
            t = np.linspace(0,1,11)
            vein = np.c_[.121+reach*t, h+.13*np.sin(t*np.pi)-(.21-i*.019)*t, .029*t**2]
            # Fold each lance-shaped blade along a raised midrib.
            width = .086*np.sin(np.pi*t)**.79+.001
            verts = np.vstack([p + [0,-abs(j)*r*.36,j*r] for p,r in zip(vein,width) for j in (-1,0,1)])
            faces = []
            for k in range(len(verts)-3):
                if k%3 < 2:
                    faces.extend([(k,k+1,k+4),(k,k+4,k+3)])
            blade = tm.Trimesh(verts,faces,process=False)
            w.put(blade, ("398064","71ab54","99c957")[i%3], "foliage")
            w.pipe(vein, .0029, "d4df72", "foliage", 0, 5)


DESIGNS = [
    ("sofa_plush_01", "sofa", lounge, 3), ("armchair_oak_01", "armchair", lounge, 1),
    ("dining_chair_01", "chair", dining, True), ("dining_table_01", "table", dining, False),
    ("side_table_01", "side_table", pedestal), ("chest_wood_01", "chest", casework, False),
    ("cabinet_tall_01", "cabinet", casework, True), ("lamp_floor_01", "lamp", lamp),
    ("plant_potted_01", "plant", plant),
    ("sideboard_low_01", "cabinet", sideboard), ("sofa_compact_01", "sofa", lounge, 2),
    ("side_table_rect_01", "side_table", end_table),
]


def build(folder=Path(__file__).parent):
    entries = []
    for name, kind, sculpt, *args in DESIGNS:
        world = World("genshin")
        with world.group(name):
            sculpt(world, *args)
        with TemporaryDirectory() as tmp:
            metadata = world.save(tmp)
            doc, binary = load_glb(Path(tmp)/"world.glb")
        points = np.vstack([array(doc, binary, mesh["primitives"][0]["attributes"]["POSITION"])
                            for mesh in doc["meshes"]]).astype(float)
        lo, hi = points.min(0), points.max(0)
        doc["nodes"][0]["translation"] = [0., -lo[1], 0.]
        doc["asset"]["extras"] = dict(up="+Y", front="-Z", creation=metadata)
        for mat in doc["materials"]:
            if mat["extras"]["family"] == "emissive":
                mat["emissiveFactor"] = [1., .55, .177]
            if mat["extras"]["family"] == "foliage":
                mat["doubleSided"] = True
        path = folder/(name+".glb")
        save_glb(path, doc, binary)
        path.chmod(0o644)
        entries.append({"id": name, "class": kind, "styles": ["genshin"], "file": path.name,
                        "span_xyz": (hi-lo).tolist(), "up": "+Y", "front": "-Z", "sha256": digest(path)})
    write(folder/"index.json", dict(version=1, assets=entries))


if __name__ == "__main__":
    build()
