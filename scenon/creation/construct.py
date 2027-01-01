"""Construct editable Y-up assets with local modelling transforms.

Input colours are sRGB. Splitting creases and painting gradients happens once at
export. A GLB parent is the smallest movable object. Children are materials.
"""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
import trimesh as tm
from PIL import Image

from ..core.glb import append_array, append_bytes, array, load_glb, save_glb, srgb_to_linear
from ..core.scene import Scene, merge_geometry
from ..core.terrain import check_precision, map_painted_terrain, terrain_uv, validate_transform
from ..style.color import harmonize_png, linear_albedo_mean
from ..style.packs import MaterialPack, get_pack, pack_profile
from . import organic
from .uv_charts import _arc_uv, _check_uv_chart_budget, _planar, _tangents
from .hero import placed_surfaces
from .primitive_meshes import (
    _terrain as _terrain,
    _topology as _topology,
    _ring as _ring,
    _loft as _loft,
    _vec as _vec,
    _unit as _unit,
    _tube as _tube,
)

# Preserve the original construction module's material exports.
from ..style.color import harmonize_base_color
from ..style.packs import PACKS, endfield, handpainted


def industrial_profile():
    """Private plan metadata without exposing a style dependency to the author."""
    return pack_profile("endfield")


FAMILIES = frozenset("matte wood fabric metal ceramic foliage glass emissive leather unlit".split())
# In memory only. A resolved scalar must bypass the pack's automatic family fallback.
SCALAR_FINISH = object()


def is_explicit_scalar(part, style):
    """Only Genshin leather has an explicit recipe counterpart in the other pack."""
    return (style == "genshin" and part.get("family") == "leather" and "material_id" not in part
            and part.get("_explicit_scalar") == dict(style=style, family="leather"))


def part_family(part):
    default = {"canopy": "foliage", "branch": "wood"}.get(str(part.get("op")).lower(), "matte")
    family = str(part.get("family", default)).lower()
    return family if family in FAMILIES else "matte"


def normals(mesh):
    # Area-independent smoothing only across shallow joins. Protect caps and creases.
    face=np.repeat(mesh.face_normals,3,axis=0)
    v=mesh.faces.ravel()
    normal=np.zeros_like(mesh.vertices)
    np.add.at(normal,v,face*mesh.face_angles.ravel()[:,None])
    soft=tm.unitize(normal)[v]
    good=(soft*face).sum(1)>np.cos(np.deg2rad(36))
    return np.where(good[:,None],soft,face)


def _corner_normals(mesh, imported=False):
    if "corner_normals" in mesh.metadata:
        return mesh.metadata["corner_normals"]
    if imported or mesh.metadata.get("custom_normals"):
        return mesh.vertex_normals[mesh.faces.ravel()]
    return normals(mesh)


def _paint(meshes, color, flat, center):
    # Preserve custom corners and isolate organics within a shared colour batch.
    mesh = merge_geometry(meshes)
    custom = any(m.metadata.get("custom_normals") for m in meshes)
    normal = np.vstack([_corner_normals(m) for m in meshes]) if custom else normals(mesh)
    mesh.unmerge_vertices()
    mesh.apply_translation(-center)
    organic_parts = [m.metadata.get("organic", False) for m in meshes]
    if any(organic_parts):
        mask = np.repeat(organic_parts, [m.faces.size for m in meshes])
        normal[mask] = organic.finalize_normals(mesh.vertices[mask], normal[mask])
    rgb=np.array(list(bytes.fromhex(color)))/255.
    # Cool foot, warm crest and small value shift across bevels. Local paint
    # travels with the part. No room light or source-camera colors baked in.
    y=mesh.vertices[:,1]
    h=((y-y.min())/max(np.ptp(y),.0001)-.5)*min(1.,np.ptp(y)/.065)
    relief=(1.-np.max(abs(normal),axis=1))[:,None]
    painted=rgb*(1.+h[:,None]*[.16,.12,.055])+relief*[.102,.081,.046]
    painted+=np.maximum(-h[:,None],0.)*[.008,.014,.049]
    p=np.broadcast_to(rgb, painted.shape) if flat else painted.clip(0,1)
    lin=np.where(p<=.04045,p/12.92,((p+.055)/1.055)**2.4)
    mesh.visual.vertex_colors=np.column_stack([np.rint(lin*255),np.full(len(y),255)]).astype('u1')
    mesh.vertex_normals=normal
    return mesh


class World:
    """Build independent groups. Euler angles use radians in X,Y,Z order."""

    def __init__(self, style=None):
        self.style = style
        self._charts = {}
        self._branch_budget = organic.MAX_SCENE_BRANCH_TRIANGLES
        self.objects = {}
        self._pieces = {}
        self._matrix = np.eye(4)
        self._frames = []
        self._active = None

    @contextmanager
    def local(self, at=(0,0,0), rotate=(0,0,0), scale=(1,1,1)):
        previous = self._matrix
        angles = _vec(rotate)
        t = tm.transformations.euler_matrix(*angles)
        t[:3, :3] *= _vec(scale, True)
        t[:3, 3] = _vec(at)
        self._matrix = previous @ t
        self._frames.append((t[:3, 3], angles))
        try:
            yield
        finally:
            self._frames.pop()
            self._matrix = previous

    @contextmanager
    def group(self, uid, at=(0,0,0), yaw=0, *, origin="invented", evidence=(),
              prototype=None, params=None, collider=True, shadow=True, pattern=-1):
        if (self._active is not None or uid in self.objects or uid == "world"
                or not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", uid)):
            raise ValueError(f"invalid, nested or repeated group {uid}")
        if origin not in {"observed","inferred","extended","invented"}:
            raise ValueError(origin)
        refs = list(evidence)
        if isinstance(evidence, str) or (origin == "observed" and not refs):
            raise ValueError("provide evidence references for observed groups")
        pieces = defaultdict(list)
        with self.local(at, (0,yaw,0)):
            self._active = pieces
            try:
                yield
                if not pieces:
                    raise ValueError("empty group")
                obj = dict(label=uid, origin=origin, evidence=refs, prototype=prototype,
                           params=params or {}, collider=collider, shadow=shadow,
                           pattern=pattern, transform=self._matrix.tolist())
                json.dumps(obj, allow_nan=False)
                self.objects[uid] = obj
                self._pieces[uid] = pieces
            finally:
                self._active = None

    def put(self, mesh, color, family="matte", *, material_id=None, uv1=None, uv_sets=None, _curve=None):
        if self._active is None:
            raise ValueError("geometry outside group")
        if family not in FAMILIES or not re.fullmatch("#?[0-9a-fA-F]{6}", color):
            raise ValueError((color, family))
        if (not len(mesh.faces) or not np.isfinite(mesh.vertices).all()
                or mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices)):
            raise ValueError("invalid mesh")
        m = mesh.copy().apply_transform(self._matrix)
        # Imported TextureVisuals use bottom-left UVs. uv1 follows the same convention.
        uv = getattr(mesh.visual, "uv", None)
        if mesh.metadata.get("terrain"):
            for at, angles in self._frames:
                validate_transform(at.tolist(), np.degrees(angles).tolist())
            check_precision(m.triangles)
            m.visual.uv = m.vertices[:, ::2]
            uv = None  # Project corners in world space after every group transform.
        if uv is not None or mesh.metadata.get("custom_normals"):
            # Transform the original chart normals by the inverse transpose for nonuniform scale.
            m.vertex_normals = tm.unitize(mesh.vertex_normals @ np.linalg.inv(self._matrix[:3, :3]))
        if mesh.metadata.get("custom_normals"):
            m.metadata["corner_normals"] = organic.safe_normals(m, m.vertex_normals[m.faces.ravel()])
        elif mesh.metadata.get("organic"):
            organic.check_precision(m)
        self._charts[id(m)] = (material_id, self._matrix.copy(), _curve, uv, uv1, uv_sets)
        self._active[family].append((m, color.lstrip("#").lower()))

    def loft(self, p, size, profile, c, f="matte", r=1., axis="y", shift=(0,0), *, material_id=None):
        """Rings of (fraction along axis, transverse scale A, transverse scale B)."""
        q = np.asarray(profile, float)
        if (axis not in ("x","y","z") or not 0 < r <= 1 or q.ndim != 2 or
                len(q) < 2 or q.shape[1] != 3 or q[:,1:].min() <= 0 or
                (axis != "y" and tuple(shift) != (0,0))):
            raise ValueError("invalid loft")
        self.put(_loft(_vec(p), _vec(size, True), q, r, axis, shift), c, f,
                 material_id=material_id, _curve=("rings", len(_ring(r))))

    def box(self, p, size, c, f="matte", r=0, axis="y", *, material_id=None):
        if r:
            self.loft(p, size, [(0,.98,.98),(.025,1,1),(.975,1,1),(1,.98,.98)], c,f,r,axis, material_id=material_id)
        else:
            self.put(tm.creation.box(_vec(size, True)).apply_translation(_vec(p)), c, f, material_id=material_id)

    def rod(self, a, b, r, c, f="metal", n=12, *, material_id=None):
        if r <= 0 or n < 3 or np.linalg.norm(_vec(a)-_vec(b)) < 1e-9:
            raise ValueError("invalid rod")
        self.put(tm.creation.cylinder(radius=r, segment=[a,b], sections=n), c, f,
                 material_id=material_id, _curve=("cylinder", n))

    def ball(self, p, radii, c, f="matte", subdivisions=1, *, material_id=None):
        m = tm.creation.icosphere(subdivisions=subdivisions)
        # The base icosahedron has no polar vertices. Use face charts
        # instead of collapsing both ends of each highest edge to a pole.
        curve = ("sphere", None) if subdivisions else None
        self.put(m.apply_scale(_vec(radii, True)).apply_translation(_vec(p)), c, f,
                 material_id=material_id, _curve=curve)

    def pipe(self, path, r, c, f="metal", corners=.06, n=10, *, material_id=None):
        self.put(_tube(path, r, n, corners), c, f, material_id=material_id, _curve=("rings", n))

    def terrain(self, p, size, heights, c, f="matte", *, material_id=None):
        self.put(_terrain(p, size, heights), c, f, material_id=material_id)

    def canopy(self, p, size, c, f="foliage", density=2, seed=0, *, material_id=None):
        self.put(organic.canopy(p, size, density=density, seed=seed), c, f, material_id=material_id)

    def branch(self, path, r0, r1, c, f="wood", flare=.25, n=10, gnarl=.10, seed=0, *, material_id=None):
        mesh = organic.branch(path, r0, r1, flare=flare, n=n, gnarl=gnarl, seed=seed,
                              triangle_budget=self._branch_budget)
        self.put(mesh, c, f, material_id=material_id, _curve=("rings", n))
        self._branch_budget -= len(mesh.faces)

    def rock(self, p, size, c, f="matte", crispness=.55, seed=0, *, material_id=None):
        self.put(organic.rock(p, size, crispness=crispness, seed=seed), c, f, material_id=material_id)

    def save(self, folder, *, style=None, asset_plan=None, **settings):
        """Return metadata and write GLB + runtime JSON. Can export repeatedly."""
        if not self.objects or self._active is not None:
            raise ValueError("finish groups before exporting")
        folder = Path(folder)
        style = style or self.style
        pack = get_pack(style)
        if pack:
            return _save_textured(self, folder, settings, asset_plan, pack, style)
        scene = tm.Scene()
        parts = {}
        count = 0
        ids = set(self.objects)
        for uid, families in self._pieces.items():
            if asset_plan and uid in asset_plan.sources:
                count += _paint_hero(scene, uid, self.objects[uid], asset_plan, ids, parts)
                continue
            bounds = np.vstack([m.bounds for items in families.values() for m,_ in items])
            center = (bounds.min(0)+bounds.max(0))*.5
            scene.graph.update(frame_to=uid, translation=center)
            for family, items in families.items():
                tag = uid+"_"+family
                if tag in ids:
                    raise ValueError(f"node name collision {tag}")
                ids.add(tag)
                colors = defaultdict(list)
                for m, c in items:
                    colors[c].append(m)
                painted = [_paint(ms, c, family == "unlit", center) for c, ms in colors.items()]
                merged = tm.util.concatenate(painted)
                merged.vertex_normals = np.vstack([m.vertex_normals for m in painted])
                if any(m.metadata.get("terrain") for m, _ in items):
                    map_painted_terrain(merged, merged.vertices + center)
                count += len(merged.faces)
                scene.add_geometry(merged, parent_node_name=uid, node_name=tag, geom_name=tag)
                parts[tag] = dict(family=family, pattern=self.objects[uid]["pattern"])
        meta = dict(settings, objects=self.objects, parts=parts, triangles=count)
        data = json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)
        glb = tm.exchange.gltf.export_glb(scene, include_normals=True)
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"world.glb").write_bytes(glb)
        (folder/"world.json").write_text(data+"\n", encoding="utf-8")
        return meta


def _paint_hero(scene, uid, obj, plan, ids, parts):
    """Flatten an approved glTF placement into linear vertex colors for Atelier."""
    row = plan.data["assets"][uid]
    surfaces = placed_surfaces(plan.sources[uid], row["normalization"], np.asarray(obj["transform"]))
    points = np.vstack([attrs["POSITION"] for attrs, _, _ in surfaces])
    center = (points.min(0) + points.max(0)) * .5
    scene.graph.update(frame_to=uid, translation=center)
    samples, means = [], []
    for attrs, mat, tiles in surfaces:
        if "albedo" not in tiles:
            samples.append(1.)
            means.append(np.ones(3))
            continue
        slot = mat["pbrMetallicRoughness"]["baseColorTexture"].get("texCoord", 0)
        uv = attrs[f"TEXCOORD_{slot}"] % 1.
        with Image.open(BytesIO(tiles["albedo"])) as image:
            x, y = ((uv * image.size).astype(int) % image.size).T
            samples.append(srgb_to_linear(np.asarray(image.convert("RGB"))[y, x]))
            means.append(linear_albedo_mean(image))
    handpainted.harmonize_surfaces(surfaces, row, means)
    for i, (attrs, mat, _) in enumerate(surfaces):
        family = mat.get("extras", {}).get("family", "matte")
        tag = f"{uid}_{family}_{i}"
        if family not in FAMILIES or tag in ids:
            raise ValueError(f"Invalid hero part {tag}")
        ids.add(tag)
        factor = mat["pbrMetallicRoughness"].get("baseColorFactor", [1.] * 4)
        n = len(attrs["POSITION"])
        rgb = np.broadcast_to(np.asarray(factor[:3]) * samples[i], (n, 3))
        colors = np.column_stack((np.rint(rgb.clip(0, 1) * 255), np.full(n, 255))).astype("u1")
        mesh = tm.Trimesh(vertices=attrs["POSITION"] - center, faces=np.arange(n).reshape(-1, 3),
                          vertex_normals=attrs["NORMAL"], vertex_colors=colors, process=False)
        scene.add_geometry(mesh, parent_node_name=uid, node_name=tag, geom_name=tag)
        parts[tag] = dict(family=family, pattern=obj["pattern"])
    return len(points) // 3


def _attributes(mesh, chart, family, architecture, tile, selectors, center):
    _, matrix, curve, uv0, uv1, _ = chart
    basis = np.eye(3) if architecture else tm.unitize(matrix[:3, :3].T).T
    indices = mesh.faces.ravel()
    normal = _corner_normals(mesh, uv0 is not None)
    attrs = {"POSITION": mesh.vertices[indices]-center, "NORMAL": normal}
    if mesh.metadata.get("terrain"):
        attrs["TEXCOORD_0"] = terrain_uv(mesh.vertices[indices])/tile
    elif uv0 is None:
        grain = family in ("wood", "metal") and not architecture
        uv = _planar(mesh, basis, grain, 0 if architecture else matrix[:3, 3])
        if curve:
            _arc_uv(mesh, uv, curve, basis, grain)
        attrs["TEXCOORD_0"] = uv.reshape(-1, 2)/tile
    for k, chart_uv in enumerate((uv0, uv1)):
        if chart_uv is not None:
            if np.shape(chart_uv) != (len(mesh.vertices), 2):
                raise ValueError("Invalid UV chart")
            attrs[f"TEXCOORD_{k}"] = np.asarray(chart_uv)[indices]*[1, -1]+[0, 1]
    if 1 in selectors.values() and uv1 is None:
        raise ValueError("Missing TEXCOORD_1")
    attrs = {k: np.asarray(a, "<f4") for k, a in attrs.items()}
    if mesh.metadata.get("organic"):
        attrs["NORMAL"] = organic.finalize_normals(attrs["POSITION"], attrs["NORMAL"])
    for uv_idx in set(selectors.values()):
        _check_uv_chart_budget(attrs[f"TEXCOORD_{uv_idx}"], max_degenerate_ratio=0.0)
    attrs["TANGENT"] = _tangents(attrs["POSITION"], attrs["NORMAL"].astype(float),
                                  attrs[f"TEXCOORD_{selectors.get('normal', 0)}"]).astype("<f4")
    if not all(np.isfinite(a).all() for a in attrs.values()):
        raise ValueError("Nonfinite vertex attribute")
    return attrs


def _save_textured(world, folder, settings, asset_plan, pack: MaterialPack, style: str):
    doc = dict(asset={"version": "2.0"}, scene=0, scenes=[dict(nodes=[])], nodes=[],
               meshes=[], materials=[], buffers=[{}], bufferViews=[], accessors=[], images=[], textures=[])
    binary = bytearray()
    parts, expected, images, summary = {}, {}, {}, {}
    dimensions, means = {}, {}
    count = 0
    plan = asset_plan.data if asset_plan else {}
    palette = tuple(plan.get("palette_hex", ())) if pack.PALETTE is None else ()
    measure_albedo = pack.NEEDS_ALBEDO_MEAN or bool(asset_plan and asset_plan.sources)

    def bind_maps(mat, key, tiles, selectors):
        if key not in images:
            images[key], summary[key] = {}, {}
            for role, data in tiles.items():
                if role == "albedo" and palette:
                    data = harmonize_png(data, palette)
                view = append_bytes(doc, binary, data)
                images[key][role] = len(doc["textures"])
                doc["textures"].append(dict(source=len(doc["images"])))
                doc["images"].append(dict(name=key+"_"+role, mimeType="image/png", bufferView=view))
                summary[key][role] = hashlib.sha256(data).hexdigest()
                with Image.open(BytesIO(data)) as image:
                    dimensions.setdefault(key, {})[role] = list(image.size)
                    if role == "albedo" and measure_albedo:
                        means[key] = linear_albedo_mean(image)
        pbr = mat["pbrMetallicRoughness"]
        for role, dest, field in [("albedo", pbr, "baseColorTexture"), ("normal", mat, "normalTexture"),
                                  ("mr", pbr, "metallicRoughnessTexture"), ("ao", mat, "occlusionTexture"),
                                  ("emission", mat, "emissiveTexture")]:
            if role in ("mr", "ao") and "orm" in tiles:
                role = "orm"
            if role in tiles:
                dest.setdefault(field, {}).update(index=images[key][role], texCoord=selectors[role])

    def emit(tag, attrs, mat):
        nonlocal count
        expected[tag] = attrs
        access = {k: append_array(doc, binary, a, f"VEC{a.shape[1]}", 5126, 34962) for k, a in attrs.items()}
        points = attrs["POSITION"]
        doc["accessors"][access["POSITION"]].update(min=points.min(0).tolist(), max=points.max(0).tolist())
        indices = append_array(doc, binary, np.arange(len(points), dtype="<u4"), "SCALAR", 5125, 34963)
        prim = dict(attributes=access, indices=indices, material=len(doc["materials"]))
        doc["materials"].append(mat)
        parent["children"].append(len(doc["nodes"]))
        doc["nodes"].append(dict(name=tag, mesh=len(doc["meshes"])))
        doc["meshes"].append(dict(name=tag, primitives=[prim]))
        count += len(points)//3

    for uid, families in world._pieces.items():
        bounds = np.vstack([m.bounds for items in families.values() for m, _ in items])
        imported = []
        if asset_plan and uid in asset_plan.sources:
            row = plan["assets"][uid]
            imported = placed_surfaces(asset_plan.sources[uid], row["normalization"],
                                       np.asarray(world.objects[uid]["transform"]))
            pack.remap_hero(imported, row)
            albedos = []
            bounds = np.vstack([attrs["POSITION"] for attrs, _, _ in imported])
        center = (bounds.min(0)+bounds.max(0))*.5
        parent = dict(name=uid, children=[], translation=center.tolist())
        doc["scenes"][0]["nodes"].append(len(doc["nodes"]))
        doc["nodes"].append(parent)
        for i, (attrs, mat, tiles) in enumerate(imported):
            extras = mat.get("extras", {})
            family = extras.get("family", "matte")
            if family not in FAMILIES:
                raise ValueError("Invalid hero family")
            tag = f"{uid}_{family}_{i}"
            if tag in world.objects or tag in parts:
                raise ValueError(f"node name collision {tag}")
            tile = extras.get("tile_m", [1., 1.])
            key = extras.get("material_id")
            if tiles and (key not in pack.RECIPES or tiles != pack.bake(key)):
                key = "hero_" + row["source_sha256"][:16] + "_" + str(i)
            if not tiles:
                key = None
            mat.update(name=tag, extras=dict(family=family, material_id=key, tile_m=tile))
            pbr = mat["pbrMetallicRoughness"]
            infos = dict(albedo=pbr.get("baseColorTexture"), normal=mat.get("normalTexture"),
                         emission=mat.get("emissiveTexture"), ao=mat.get("occlusionTexture"),
                         mr=pbr.get("metallicRoughnessTexture"), orm=pbr.get("metallicRoughnessTexture"))
            selectors = {role: infos[role].get("texCoord", 0) for role in tiles}
            parts[tag] = dict(mat["extras"], pattern=world.objects[uid]["pattern"],
                              projection="imported", uv_sets=selectors)
            if tiles:
                bind_maps(mat, key, tiles, selectors)
            albedos.append(means.get(key, (1.,)*3))
            attrs["POSITION"] -= center
            attrs = {k: np.asarray(a, "<f4") for k, a in attrs.items()}
            for uv_idx in set(selectors.values()):
                _check_uv_chart_budget(attrs[f"TEXCOORD_{uv_idx}"])
            uv = attrs[f"TEXCOORD_{selectors.get('normal', selectors.get('albedo', 0))}"]
            attrs["TANGENT"] = _tangents(attrs["POSITION"], attrs["NORMAL"].astype(float), uv,
                                         allow_fallback=True).astype("<f4")
            emit(tag, attrs, mat)
        if imported:
            pack.harmonize_surfaces(imported, row, albedos)
            continue
        batches = defaultdict(list)
        architecture = bool(re.search("floor|ground|wall|ceiling|shell|roof", uid, re.I)
                            and not re.search("lamp|clock|rug|art|sconce", uid, re.I))
        for source_family, items in families.items():
            for mesh, color in items:
                family = source_family
                chart = world._charts[id(mesh)]
                explicit, _, curve, uv0, uv1, policy = chart
                key = None if explicit is SCALAR_FINISH else pack.resolve(explicit, family, uid)
                if key:
                    family, tile = pack.RECIPES[key][:2]
                else:
                    tile = (1., 1.)
                    if family == "matte":  # A scalar graphic selected by the pack.
                        family = "unlit"
                    color = pack.scalar_color(family, color, uid)
                selectors = dict(albedo=0, normal=0, orm=0) if key else {}
                if policy is not None:
                    if set(policy)-selectors.keys() or any(type(i) is not int or i not in (0, 1) for i in policy.values()):
                        raise ValueError("Invalid UV policy")
                    selectors.update(policy)
                planar = "world" if architecture or mesh.metadata.get("terrain") else "local"
                mapping = "imported" if uv0 is not None else curve[0] if curve else planar
                batch = (family, color, key, tile, mapping, uv1 is not None, tuple(selectors.items()))
                batches[batch].append(_attributes(mesh, chart, family, architecture, tile, selectors, center))

        for i, ((family, color, key, tile, mapping, _, sets), pieces) in enumerate(batches.items()):
            tag = f"{uid}_{family}_{i}"
            if tag in world.objects or tag in parts:
                raise ValueError(f"node name collision {tag}")
            selectors = dict(sets)
            parts[tag] = dict(family=family, pattern=world.objects[uid]["pattern"], material_id=key,
                              tile_m=list(tile), uv_sets=selectors, projection=mapping)
            factor = srgb_to_linear(np.frombuffer(bytes.fromhex(color), dtype="u1")).tolist()
            pbr = dict(baseColorFactor=factor+[1.], metallicFactor=1. if key else 0., roughnessFactor=1. if key else .66)
            mat = dict(name=tag, pbrMetallicRoughness=pbr,
                       extras=dict(material_id=key, family=family, tile_m=list(tile)))
            if key:
                bind_maps(mat, key, pack.bake(key), selectors)
            pack.finish(mat, key, color, means.get(key))
            attrs = {k: np.vstack([p[k] for p in pieces]) for k in pieces[0]}
            emit(tag, attrs, mat)
    if not images:
        del doc["images"], doc["textures"]
    meta = dict(settings, style=style, objects=world.objects, parts=parts, triangles=count,
                texture_manifest=dict(style=style, version=pack.VERSION, seed=pack.SEED, size=pack.SIZE,
                                      dimensions=dimensions, images=summary))
    exts = sorted({ext for m in doc.get("materials", []) for ext in m.get("extensions", {})})
    if exts:
        doc["extensionsUsed"] = exts
    save_glb(folder/"world.glb", doc, binary)
    (folder/"world.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    _readback(folder, doc, expected)
    return meta


def _readback(folder, authored, expected):
    doc, binary = load_glb(folder/"world.glb")
    if doc != authored:
        raise ValueError("GLB graph, material or attribute declaration changed")
    scene = Scene.load(folder)
    if set(scene.instances) != {doc["nodes"][i]["name"] for i in doc["scenes"][0]["nodes"]}:
        raise ValueError("GLB ownership mismatch")
    for parent in (doc["nodes"][i] for i in doc["scenes"][0]["nodes"]):
        obj = scene.instances[parent["name"]]
        if not np.allclose(obj.mesh_transform, tm.transformations.translation_matrix(parent["translation"])):
            raise ValueError("GLB pivot mismatch")
        for i in parent["children"]:
            node = doc["nodes"][i]
            tag = node["name"]
            prim, = doc["meshes"][node["mesh"]]["primitives"]
            for k, a in expected[tag].items():
                if not np.array_equal(a, array(doc, binary, prim["attributes"][k])):
                    raise ValueError(f"GLB {tag} {k} changed")
            pos = expected[tag]["POSITION"]
            if (not np.array_equal(array(doc, binary, prim["indices"]).ravel(), np.arange(len(pos))) or
                    not np.allclose(obj.parts[tag].mesh.bounds, [pos.min(0), pos.max(0)])):
                raise ValueError("GLB index or bounds mismatch")
