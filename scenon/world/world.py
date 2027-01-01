"""Static-world compiler. Input: descriptions, image evidence and a destination."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import trimesh as tm

from scenon.core.json_io import read
from scenon.core.scene import Scene
from scenon.core.terrain import check_precision, map_painted_terrain, validate_instance
from scenon.style.color import hex_to_linear_rgb
from .ops import expand
from .primitives import _bounds, ident, STYLES
from .voxel import blocks
from .surface import trace, pattern

DESIGN_KEYS = ("room", "rig", "guide", "items")


def read_effective(folder):
    return {key: read(folder / f"{key}.json") for key in DESIGN_KEYS}


def paint(parts):
    painted=[]
    for _,source,hexval in parts:
        if not re.fullmatch('#[0-9a-fA-F]{6}',hexval):raise ValueError('Invalid color')
        if source.metadata.get("terrain"):
            check_precision(source.triangles)
        m=source.copy()
        m.unmerge_vertices()
        m.visual.vertex_colors = np.r_[np.rint(hex_to_linear_rgb(hexval) * 255), 255].astype("u1")
        painted.append(m)
    mesh=tm.util.concatenate(painted)
    mesh.vertex_normals=np.repeat(mesh.face_normals,3,axis=0)
    if not np.isfinite(mesh.vertices).all() or np.any(mesh.area_faces<=0):
        raise ValueError('Degenerate output triangles')
    return mesh


def voxelize_solids(parts, pitch, voxelize):
    """Preserve continuous slopes and exact terrain collisions in Voxel scenes."""
    ground = [p for p in parts if p[1].metadata.get("terrain")]
    solids = [p for p in parts if not p[1].metadata.get("terrain")]
    return (voxelize(solids, pitch) if solids else []) + ground


def _geometry(asset, images, voxel, voxelize, target=None):
    if 'pattern' in asset:
        if 'parts' in asset: raise ValueError('A pattern is a separate surface')
        return pattern(asset['pattern'],voxel)
    rows=[]
    for p in asset['parts']:
        if p['op']=='trace':
            rows.extend(trace(p,images))
        else:
            rows.append(p)
    parts=expand(rows)
    if voxel and 'pitch' in asset:
        if target is not None:
            lo, hi = _bounds(parts)
            # A library asset can be much larger or smaller than this slot.
            # Sample it at the room's pitch. Ignore snapping noise of one
            # cell at each end to preserve same-size replays.
            if np.any(np.abs((hi - lo) - target.extents) > 2 * asset['pitch']):
                for _, mesh, _ in parts:
                    mesh.vertices = (mesh.vertices - lo) / (hi - lo) * target.extents + target.bounds[0]
        parts = voxelize_solids(parts, asset['pitch'], voxelize)
    return parts

def _parts_and_collision(asset, images, voxel, voxelize=blocks):
    original = None
    if 'fit_to' in asset:
        from .validation import validate_asset
        validate_asset('replacement', asset)
        original = paint(_geometry(asset['fit_to'], images, voxel, voxelize))

    style = "Voxel" if voxel else "LowPoly"
    if style in asset.get("blender", {}):
        from .blender.roundtrip import unpack
        pieces = unpack(asset["blender"][style])
    else:
        pieces = _geometry(asset, images, voxel, voxelize, original)
    if original is None:
        return pieces, None

    # Grid snapping can alter both ends of every axis. Fit after voxelization,
    # in local space, so the instance's transform and original shape stay intact.
    lo, hi = _bounds(pieces)
    target_lo, target_hi = original.bounds
    if any(np.any(a.astype('f4') >= b.astype('f4')) for a, b in ((lo, hi), (target_lo, target_hi))):
        raise ValueError('Degenerate fit bounds')
    for _, mesh, _ in pieces:
        unit = (mesh.vertices - lo) / (hi - lo)
        mesh.vertices = np.where(unit == 1, target_hi, target_lo + unit * (target_hi - target_lo))
        # The GLB position accessor stores float32. Catch triangles that would
        # disappear on export even if the double-precision mesh still has area.
        triangles = mesh.triangles.astype('f4').astype(float)
        if not np.isfinite(triangles).all() or np.any(tm.triangles.area(triangles) <= 0):
            raise ValueError('Degenerate fitted triangles')
    return pieces, original


def parts(asset, images, voxel, *, voxelize=blocks):
    """Expose the same fitted (name, mesh, hex) patches as the combined GLB."""
    return _parts_and_collision(asset, images, voxel, voxelize)[0]


def solid(asset, images, voxel, *, voxelize=blocks):
    return paint(parts(asset, images, voxel, voxelize=voxelize))


def assemble(out, assets, instances, meshes, collisions=None):
    scene = Scene()
    for instance in instances:
        uid = ident(instance["id"])
        name = instance["asset"]
        has_terrain = any(p["op"] == "terrain" for p in assets[name].get("parts", []))
        if has_terrain:
            validate_instance(instance)
        pose = tm.transformations.rotation_matrix(np.deg2rad(instance.get("yaw", 0)), [0, 1, 0])
        pose[:3, 3] = instance.get("at", [0, 0, 0])
        mesh = meshes[name]
        if has_terrain:
            mesh = mesh.copy()
            map_painted_terrain(mesh, tm.transform_points(mesh.vertices, pose))
        scene.add_world(uid, name, pose, mesh, assets[name].get("surface", {}),
                        (collisions or {}).get(name))
    return scene.save(out)


def compile_world(recipe,libraries,images,out, *, voxelize=blocks, optimize=True, styles=STYLES):
    spec=read(recipe)
    assets=spec['assets'].copy()
    for lib in libraries:
        data=read(lib)
        if assets.keys() & data.keys(): raise ValueError('Duplicate asset')
        assets.update(data)
    if set(assets)!=set(i['asset'] for i in spec['instances']):raise ValueError('Asset assignment mismatch')
    # Asset filenames must coexist with Room.glb even on case-insensitive volumes.
    names = {ident(key).lower() for key in assets}
    if "room" in names or len(names) != len(assets):
        raise ValueError("Asset filename collision")
    selected = tuple(styles)
    if not selected or set(selected) - set(STYLES):
        raise ValueError(f"Unknown world styles: {selected}")
    for style in selected:
        dest=out/style
        dest.mkdir(exist_ok=True,parents=True)
        meshes,collisions={},{}
        reductions = {}
        for key,a in assets.items():
            try:
                pieces, original = _parts_and_collision(a, images, style == 'Voxel', voxelize)
                if optimize and style in a.get("blender", {}) and "pitch" in a:
                    from .runtime_mesh import optimize as reduce_mesh
                    before = sum(len(m.faces) for _, m, _ in pieces)
                    pieces = reduce_mesh(pieces, style == 'Voxel')
                    reductions[key] = dict(source=before, runtime=sum(len(m.faces) for _, m, _ in pieces))
                m = paint(pieces)
            except Exception as e:raise ValueError(key+' '+str(e)) from e
            meshes[key]=m
            if original is not None:
                collisions[key]=original
            local=tm.Scene()
            local.add_geometry(m,node_name=key,geom_name=key)
            local.export(dest/(key+'.glb'),include_normals=True)
        if reductions:
            (dest/'geometry.json').write_text(json.dumps(reductions, indent=2))
        else:
            (dest/"geometry.json").unlink(missing_ok=True)
        manifest=assemble(dest,assets,spec['instances'],meshes,collisions)
        print(style,len(manifest),sum(x['triangles'] for x in manifest.values()),flush=True)
    return spec

def main(voxelize=blocks):
    parser=argparse.ArgumentParser()
    parser.add_argument('recipe',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--library',type=Path,action='append',default=[])
    parser.add_argument('--images',type=Path,default=Path('.'))
    args=parser.parse_args()
    compile_world(args.recipe,args.library,args.images,args.out,voxelize=voxelize)

if __name__=='__main__':
    main()
