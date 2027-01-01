"""Validate data before it becomes engine paths or scene nodes."""
import json
import re
import numpy as np

from scenon.core.collision import collisions, intersects
from scenon.core.scene import Scene
from scenon.core.terrain import validate_instance
from .ops import _part_transforms
from .primitives import ident, STYLES


def require(valid, message):
    if not valid:
        raise ValueError(message)


def _validate_ornament(obj, *, local=False):
    from .direction import validate_tile

    colors = {"tint"} if local else {"tint", "fill"}
    optional = set() if local else {"exclude"}
    require(isinstance(obj, dict) and set(obj) - optional == {"tile", "strength"} | colors,
            "Invalid ornament")
    validate_tile(obj["tile"])
    require(type(obj["strength"]) in (float, int) and 0 <= obj["strength"] <= 1, "Invalid strength")
    for key in colors:
        require(isinstance(obj[key], str) and re.fullmatch('#[0-9a-fA-F]{6}', obj[key]), "Invalid ornament color")


def _validate_solid(name, a):
    require(isinstance(a, dict) and set(a) <= {'pitch', 'surface', 'parts'}
            and isinstance(a.get('parts'), list) and 1 <= len(a['parts']) <= 512,
            f'{name}: invalid asset fields')
    require(all(isinstance(p, dict) and p.get('op') in ('box', 'rod', 'loft', 'revolve', 'extrude', 'terrain')
                for p in a['parts']), f'{name}: only solid primitives supported')
    pending = list(a["parts"])
    while pending:
        part = pending.pop()
        if part.get("op") == "terrain":
            _part_transforms(part)
        elif isinstance(part.get("cut"), list):
            pending.extend(cut for cut in part["cut"] if isinstance(cut, dict))
    surface = a.get('surface', {})
    require(isinstance(surface, dict) and set(surface) <= {'emission', 'unlit', 'shadow', 'roughness', 'collision'},
            f'{name}: invalid surface')
    for k in ('shadow', 'collision', 'unlit'):
        require(type(surface.get(k, True)) is bool, f'{name}: {k} must be boolean')
    roughness = surface.get('roughness', .85)
    require(type(roughness) in (float, int) and 0 <= roughness <= 1, f'{name}: invalid roughness')
    if 'emission' in surface:
        require(isinstance(surface['emission'], str) and re.fullmatch('#?[0-9a-fA-F]{6}', surface['emission']),
                f'{name}: invalid emission')
    if 'pitch' in a:
        require(type(a['pitch']) in (float, int) and .0001 <= a['pitch'] <= 10, f'{name}: invalid pitch')


def validate_asset(name, asset):
    if isinstance(asset, dict) and "blender" in asset:
        from .blender.roundtrip import validate_edits
        validate_edits(asset["blender"])
        asset = {k: v for k,v in asset.items() if k != "blender"}
    if not isinstance(asset, dict) or 'fit_to' not in asset:
        return _validate_solid(name, asset)
    # Both sides are self-contained solids. In particular the original cannot
    # reference a file, another asset, or an earlier replacement.
    for label, obj in ((name, {k: v for k, v in asset.items() if k not in ("fit_to", "blender")}),
                       (name + '.fit_to', asset['fit_to'])):
        _validate_solid(label, obj)
        require('pitch' in obj and obj.get('surface', {}).get('collision', True),
                f'{label}: fitted assets need collision and pitch')


def validate(doc):
    json.dumps(doc,allow_nan=False)
    require(isinstance(doc, dict) and set(doc)=={"room","items","rig","guide"}, "Expected room, items, rig and guide")
    room = doc['room']
    require(isinstance(room, dict) and set(room)=={"assets","instances"}, "Expected room.assets and room.instances")
    rig = doc["rig"]
    require(isinstance(rig, dict) and "lights" in rig and set(rig) <= {"lights", "ornament", "ambient", "local_ornaments"},
            "Expected rig.lights")
    if "ambient" in rig:
        obj = rig["ambient"]
        require(isinstance(obj, dict) and set(obj) == {"fill", "strength"}, "Invalid ambient settings")
        require(isinstance(obj["fill"], str) and re.fullmatch('#[0-9a-fA-F]{6}', obj["fill"]), "Invalid ambient color")
        require(type(obj["strength"]) in (float, int) and 0 <= obj["strength"] <= 1, "Invalid ambient strength")
    if "ornament" in rig:
        _validate_ornament(rig["ornament"])
    assets = room['assets']
    require(isinstance(assets,dict) and 0<len(assets)<=256,"Expected 1–256 assets")
    for name,a in assets.items():
        ident(name)
        validate_asset(name, a)
    nodes = room['instances']
    require(0<len(nodes)<=2048, 'Expected 1–2048 instances')
    mapping = {}
    reserved = {'Entry','LightAndAir','world'}
    for row in nodes:
        uid = ident(row['id'])
        require(set(row)<={'id','asset','at','yaw'} and uid not in reserved and uid not in mapping,
                f'{uid}: invalid instance fields, reserved or repeated ID')
        at = row.get('at',[0,0,0])
        require(isinstance(at, list) and len(at)==3 and all(type(x) in (int,float) for x in at)
                and type(row.get('yaw',0)) in (int,float) and row['asset'] in assets, f'{uid}: invalid position or asset')
        if any(p["op"] == "terrain" for p in assets[row["asset"]]["parts"]):
            validate_instance(row)
        mapping[uid]=row['asset']
    excluded = rig.get("ornament", {}).get("exclude", [])
    require(isinstance(excluded, list) and all(isinstance(uid, str) and uid in mapping for uid in excluded)
            and len(excluded) == len(set(excluded)), "Invalid ornament exclusions")
    items=doc['items']
    require(isinstance(items,list) and 0<len(items)==len(set(items)) and set(items)<=mapping.keys(),
            'items must list unique existing movable IDs')
    movable = set(items)
    for uid, name in mapping.items():
        require(uid in movable or 'fit_to' not in assets[name],
                f'{uid}: only movable instances can use fit_to')
    local = rig.get("local_ornaments", {})
    require(isinstance(local, dict) and local.keys() <= mapping.keys() - set(items),
            "Local ornaments require existing fixed instances")
    for obj in local.values():
        if obj is not None:
            _validate_ornament(obj, local=True)
    for uid in items:
        asset=assets[mapping[uid]]
        require(asset.get('surface',{}).get('collision',True) and 'pitch' in asset,
                f'{uid}: movable assets need collision and pitch')
    lights=doc['rig']['lights']
    require(isinstance(lights,list) and len(lights)<=128, 'Invalid lights list')
    for name,at,tint,energy,radius,shadow,size in lights:
        require(ident(name) not in mapping and name not in reserved, f'Light name collision: {name}')
        reserved.add(name)
        require(len(at)==3 and all(type(v) in (float,int) for v in at)
                and re.fullmatch('#?[0-9a-fA-F]{6}',tint) and 0<=energy<=1000
                and 0<radius<=1000 and type(shadow) is bool and 0<=size<=100, f'Invalid light {name}')


class Intersection(ValueError):
    def __init__(self, style, pairs):
        self.affected = {uid for pair in pairs for uid in pair}
        super().__init__(f'{style} movable meshes intersect: {pairs}. Separate their footprints.')


def walk_clearance(route):
    """Conservative boxes for the walker and camera in templates/verify.gd."""
    route = np.asarray(route, dtype=float)
    if route.ndim != 2 or not len(route) or route.shape[1] < 3 or not np.isfinite(route).all():
        raise ValueError("expected a finite route of eye positions")
    eyes = route[:, :3]
    bodies = eyes.copy()
    bodies[:, 1] = .79
    radius = np.array([.16, 1.43/2, .16])
    def swept(points, half):
        # One box describes a straight, axis-aligned walk exactly.
        if np.count_nonzero(np.ptp(points, axis=0)) <= 1:
            return [[points.min(0)-half, points.max(0)+half]]
        lo = np.minimum(points[:-1], points[1:]) - half
        hi = np.maximum(points[:-1], points[1:]) + half
        return np.stack((lo, hi), axis=1)
    return np.concatenate((swept(bodies, radius), swept(eyes, .055)))


def inspect_meshes(root, doc):
    result={}
    for style in STYLES:
        scene = Scene.load(root / style)
        meshes = {uid: scene.instances[uid].world_mesh() for uid in doc["items"]}
        contacts = collisions(meshes)
        if contacts:
            raise Intersection(style, contacts[:15])
        result[style] = dict(nodes=len(scene.instances), assets=len(doc["room"]["assets"]),
                             items=len(meshes), triangles=scene.triangles)
    return result
