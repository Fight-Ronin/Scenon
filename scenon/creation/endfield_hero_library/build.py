"""Rebuild with python -m scenon.creation.endfield_hero_library.build. Dimensions in metres."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import trimesh as tm

from ...core.glb import array, digest, load_glb, save_glb
from ...core.json_io import write
from ..construct import World
from ..hero import fit_asset

SIDES = (-1, 1)
FRAME, SLATE, RAIL = "40505C", "60717B", "A8B2B9"
PANEL, PAD, TAN, CERAMIC = "D0D5D5", "697E89", "B69A75", "DCE2E1"
MOSS, CYAN, AMBER, LIGHT = "718970", "52D9E8", "FFB45B", "DCEAF0"
# The pack uses the wood semantic for anodized structural members.
FINISH = {
    FRAME: ("wood", "anodized_slate"), SLATE: ("wood", "anodized_slate"),
    RAIL: ("metal", "brushed_titanium"), PANEL: ("matte", "modular_panel"),
    PAD: ("leather", "technical_polymer"), TAN: ("leather", "technical_polymer"),
    CERAMIC: ("ceramic", "ceramic_panel"), MOSS: ("foliage", "synthetic_moss"),
    CYAN: ("emissive", None), AMBER: ("emissive", None), LIGHT: ("emissive", None),
}


def plate(w, at, size, color=FRAME, axis="y", r=.06):
    family, key = FINISH[color]
    w.box(at, size, color, family, r, axis, material_id=key)


def strut(w, at, size, shift, color=FRAME):
    family, key = FINISH[color]
    w.loft(at, size, [(0,.86,.86), (.08,.86,.86), (.94,1,1), (1,.94,.94)],
           color, family, .07, shift=shift, material_id=key)


def octagon(w, y, height, radius, color):
    family, key = FINISH[color]
    w.rod((0,y,0), (0,y+height,0), radius, color, family, 8, material_id=key)


def stud(w, x, y, z, color=RAIL, radius=.009):
    family, key = FINISH[color]
    w.rod((x,y,z), (x,y,z-.005), radius, color, family, 6, material_id=key)


def handle(w, x, y, z, width):
    for side in SIDES:
        plate(w, (x+side*(width/2-.011),y,z-.015), (.022,.029,.038))
    plate(w, (x,y,z-.035), (width,.021,.018), RAIL, "x")


def lounge(w, seats):
    width, height, depth = {1:(.85,.92,.85), 2:(1.45,.86,.85), 3:(2.12,.92,.87)}[seats]
    plate(w, (0,.237,0), (width-.06,.118,depth-.045))
    plate(w, (0,.294,0), (width-.09,.024,depth-.025), RAIL)
    for side in SIDES:
        x = side*(width/2-.063)
        plate(w, (x,.028,0), (.084,.056,.75))
        for end in SIDES:
            strut(w, (x,.33,end*.298), (.072,.58,.082), (0,-end*.13), SLATE)
            stud(w, x,.23,end*.356)
        plate(w, (x,.607,0), (.126,.076,.76), PANEL)
        plate(w, (x,.655,-.035), (.107,.034,.61), PAD, r=.10)
        plate(w, (x,.604,-.381), (.068,.009,.005), CYAN, "z")
        if seats > 1:
            plate(w, (x,.425,.012), (.043,.271,.471), SLATE, "x")
            plate(w, (x+side*.023,.436,.014), (.009,.213,.417), PANEL, "x")
    pitch = (width-.262)/seats
    for i in range(seats):
        x = (i-(seats-1)/2)*pitch
        plate(w, (x,.376,-.09), (pitch-.012,.151,depth-.18), PAD, r=.10)
        back = height-.44
        with w.local((x,.44,.22), (.185,0,0)):
            plate(w, (0,back/2-.037,.007), (pitch-.015,back,.163), PAD, "z", .10)
            plate(w, (0,back/2-.051,.101), (pitch-.025,back+.015,.052), PANEL, "z")
            plate(w, (0,.075,-.078), (pitch-.068,.079,.027), SLATE, "z")
        plate(w, (x,height-.044,depth/2-.08), (pitch-.054,.088,.16), TAN if seats == 1 else PAD)
        plate(w, (x,.237,-depth/2+.021), (pitch-.057,.044,.012), SLATE, "z")


def dining(w, chair):
    width, depth, deck = (.48,.46,.406) if chair else (1.62,.87,.69)
    for side in SIDES:
        x = side*(width/2-(.047 if chair else .13))
        length = depth-(.10 if chair else .20)
        for end in SIDES:
            z = end*length/2
            leg = .041 if chair else .083
            strut(w, (x,deck/2,z), (leg,deck,leg), (-side*leg,-end*leg*1.4))
            plate(w, (x+side*leg/2,.024,z+end*leg*.7), (leg,.028,leg), RAIL)
        plate(w, (x,deck-.046,0), (.046,.09,length), SLATE, "x")
        plate(w, (0,deck-.037,side*(length/2-.028)), (2*abs(x),.066,.038), FRAME, "x")
        if chair:
            strut(w, (side*.21,.657,.214), (.041,.566,.044), (side*.008,.087))
            stud(w, side*.21,.89,.231)
        else:
            plate(w, (x,.037,0), (.091,.056,.824), SLATE)
            plate(w, (0,.641,side*.329), (1.334,.013,.025), RAIL, "x")
    if chair:
        plate(w, (0,.414,-.032), (.48,.036,.48), SLATE)
        plate(w, (0,.462,-.031), (.461,.074,.434), PAD, r=.10)
        for i in range(4):
            plate(w, (0,.658+i*.079,.187+i*.013), (.397,.068,.042), PAD if i < 3 else PANEL, "z")
        plate(w, (0,.895,.204), (.069,.009,.007), CYAN, "z")
    else:
        plate(w, (0,.705,0), (width,.044,depth))
        for i in (-1,0,1):
            plate(w, (i*.53,.742,0), (.526,.036,.849), CERAMIC, r=.04)
        plate(w, (-.65,.707,-.432), (.132,.009,.006), AMBER, "z")


def pedestal(w):
    for section in [(0,.044,.213,FRAME), (.044,.012,.196,RAIL), (.056,.412,.103,SLATE),
                    (.468,.028,.145,RAIL), (.496,.036,.275,FRAME), (.532,.028,.265,CERAMIC)]:
        octagon(w, *section)
    for i in range(8):
        with w.local(rotate=(0,(i+.5)*np.pi/4,0)):
            plate(w, (0,.26,-.096), (.036,.382,.012), PANEL, "z")
            plate(w, (0,.415,-.103), (.016,.041,.004), CYAN, "z")


def utility(w):
    plate(w, (0,.245,.014), (.509,.45,.409))
    plate(w, (0,.477,0), (.55,.048,.45), SLATE)
    # Flush work surface with a separate recessed cable tray along the back.
    plate(w, (0,.52,-.044), (.484,.04,.299), CERAMIC, r=.04)
    plate(w, (0,.502,.15), (.478,.012,.085), PAD)
    for side in SIDES:
        plate(w, (.259*side,.52,0), (.031,.04,.45), PANEL)
        plate(w, (0,.52,.21*side), (.486,.04,.03), PANEL)
        plate(w, (.216*side,.038,0), (.071,.076,.403), SLATE)
    for y in (.155,.351):
        plate(w, (0,y,-.189), (.47,.186,.024), PANEL, "z")
        plate(w, (0,y+.02,-.202), (.261,.072,.007), FRAME, "z")
        handle(w, 0,y+.02,-.19,.196)
    stud(w, .196,.392,-.201,CYAN)


def chest(w):
    plate(w, (0,.153,0), (.535,.269,.331), SLATE)
    plate(w, (0,.269,0), (.544,.022,.342))
    plate(w, (0,.31,0), (.538,.066,.338), PANEL)
    for side in SIDES:
        for end in SIDES:
            for y in (.04,.32):
                plate(w, (side*.235,y,end*.15), (.082,.08,.07))
            plate(w, (side*.247,.18,end*.154), (.051,.245,.048), FRAME)
            plate(w, (side*.28,.195,end*.081), (.046,.027,.024), RAIL)
        plate(w, (side*.292,.194,0), (.021,.032,.179), RAIL, "z")
        x = side*.157
        plate(w, (x,.248,-.168), (.076,.125,.016), FRAME, "z")
        plate(w, (x,.249,-.179), (.047,.089,.012), RAIL, "z")
        plate(w, (x,.241,-.186), (.026,.034,.005), SLATE, "z")
        plate(w, (x,.346,0), (.044,.018,.305), SLATE)
        stud(w, x,.215,-.185)
    plate(w, (0,.159,-.166), (.154,.062,.012), FRAME, "z")
    for i in range(3):
        stud(w, -.043+.032*i,.159,-.172,AMBER if i == 0 else CYAN,.007)


def storage(w, tall):
    width, h, d = (.96,1.84,.56) if tall else (1.4,.58,.44)
    z = -d/2
    plate(w, (0,h/2,-z-.038), (width-.062,h-.057,.064))
    for y in (.074,h-.038):
        plate(w, (0,y,0), (width,.076,d), SLATE)
    for side in SIDES:
        x = side*(width/2-.047)
        plate(w, (x,h/2,0), (.077,h-.115,d-.015))
        plate(w, (x,.035,0), (.087,.07,d-.067))
        plate(w, (x,h/2,z+.009), (.018,h-.224,.01), RAIL, "z")
        dx = .196 if tall else .438
        if not tall:
            plate(w, (side*.235,.306,0), (.036,.405,.416))
        for y, height in ([(.289,.34),(1.111,1.28)] if tall else [(.308,.378)]):
            plate(w, (side*dx,y,.004), (2*dx-.012 if tall else .36,height,d-.118), PANEL, "z")
            handle(w, side*dx,y+height*.25,z+.063,.167)
            for i in range(4):
                plate(w, (side*dx,y-height*.32+.019*i,z+.062), (.206,.009,.006), SLATE, "z")
        stud(w, x,h-.173,z+.005,CYAN,.012)
    if tall:
        plate(w, (0,1.087,z+.051), (.142,.458,.035), FRAME, "z")
        plate(w, (0,1.21,z+.031), (.096,.105,.01), CERAMIC, "z")
        plate(w, (0,1.129,z+.03), (.085,.01,.008), AMBER, "z")
    else:
        plate(w, (0,.313,0), (.45,.023,.41), RAIL)
        # Embed the panel 5 mm into each divider and the studs 1 mm into its face.
        plate(w, (0,.142,-.186), (.444,.041,.039))
        for i in range(5):
            stud(w, -.172+.032*i,.142,-.2045,CYAN if i < 4 else AMBER,.006)


def lamp(w):
    octagon(w, 0,.046,.192,FRAME)
    octagon(w, .046,.012,.158,RAIL)
    plate(w, (0,.73,0), (.074,1.36,.077))
    for side in SIDES:
        plate(w, (side*.04,.73,0), (.013,1.35,.043), RAIL)
    plate(w, (0,1.12,-.042), (.031,.104,.016), SLATE, "z")
    stud(w, 0,1.15,-.05,CYAN)
    octagon(w, 1.34,.044,.194,FRAME)
    octagon(w, 1.384,.211,.203,LIGHT)
    octagon(w, 1.595,.049,.23,SLATE)
    octagon(w, 1.644,.036,.174,PANEL)
    for i in range(8):
        with w.local(rotate=(0,np.pi*i/4,0)):
            strut(w, (0,1.488,.201), (.017,.225,.024), (0,.035))


def planter(w):
    octagon(w, 0,.044,.169,FRAME)
    strut(w, (0,.207,0), (.348,.34,.348), (0,0), PANEL)
    plate(w, (0,.358,0), (.365,.04,.365))
    plate(w, (0,.378,0), (.323,.027,.323), MOSS)
    plate(w, (0,.193,-.165), (.152,.042,.022), SLATE, "z")
    plate(w, (0,.193,-.177), (.098,.008,.006), CYAN, "z")
    # Folded spear leaves with a central ridge and two sharply tapered facets per side.
    for i in range(16):
        reach = (.455,.425)[i%2] if i < 4 else .368-.021*(i-4)
        h = .72 if i < 4 else .74+.04*(i-4)
        with w.local(rotate=(0,i*np.pi/2 if i < 4 else i*2.4,0)):
            x, y = reach*.53, .39+(h-.39)*.78
            blade = tm.Trimesh([[.047,.382,0], [x,y,-.053], [x,y+.047,0], [x,y,.053], [reach,h,0]],
                               [[0,1,2], [0,2,3], [1,4,2], [2,4,3]], process=False)
            w.put(blade, MOSS, "foliage")


DESIGNS = [
    ("ef_sofa_modular_01", "sofa", lounge, 3),
    ("ef_sofa_compact_01", "sofa", lounge, 2),
    ("ef_armchair_frame_01", "armchair", lounge, 1),
    ("ef_dining_chair_01", "chair", dining, True),
    ("ef_dining_table_01", "table", dining, False),
    ("ef_side_table_01", "side_table", pedestal),
    ("ef_side_table_rect_01", "side_table", utility),
    ("ef_chest_case_01", "chest", chest),
    ("ef_cabinet_tall_01", "cabinet", storage, True),
    ("ef_sideboard_low_01", "cabinet", storage, False),
    ("ef_lamp_floor_01", "lamp", lamp),
    ("ef_plant_planter_01", "plant", planter),
]


def build(folder=Path(__file__).parent):
    entries = []
    for name, kind, sculpt, *args in DESIGNS:
        world = World("endfield")
        with world.group(name):
            sculpt(world, *args)
        with TemporaryDirectory() as tmp:
            metadata = world.save(tmp)
            doc, binary = load_glb(Path(tmp)/"world.glb")
        points = np.vstack([array(doc, binary, p["attributes"]["POSITION"])
                            for m in doc["meshes"] for p in m["primitives"]]).astype(float)
        lo, hi = points.min(0), points.max(0)
        doc["nodes"][0]["translation"] = [0., -lo[1], 0.]
        doc["asset"]["extras"] = dict(up="+Y", front="-Z", creation=metadata)
        for mat in doc["materials"]:
            family = mat["extras"]["family"]
            if family == "emissive":
                mat["emissiveFactor"] = mat["pbrMetallicRoughness"]["baseColorFactor"][:3]
            if family == "foliage":
                mat["doubleSided"] = True
        path = folder/(name+".glb")
        save_glb(path, doc, binary)
        path.chmod(0o644)
        entry = {"id": name, "class": kind, "styles": ["endfield"], "file": path.name,
                 "span_xyz": (hi-lo).tolist(), "up": "+Y", "front": "-Z", "sha256": digest(path)}
        fit_asset(path.read_bytes(), hi-lo, entry=entry)
        entries.append(entry)
    write(folder/"index.json", dict(version=1, assets=entries))


if __name__ == "__main__":
    build()
