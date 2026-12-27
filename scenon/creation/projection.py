"""Planar charts on compiled Creation geometry and offline sRGB texture export."""
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO

import cv2
import numpy as np
from PIL import Image
import trimesh as tm

from ..core.glb import append_array, append_bytes, array, load_glb, save_glb
from ..core.json_io import read, write
from ..style.color import (harmonize_texture_oklab, hex_to_linear_rgb, linear_f32_to_srgb_u8,
                           linear_rgb_to_oklab, oklab_to_linear_rgb, srgb_u8_to_linear_f32)


RECIPE_VERSION = 1
UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


def bilinear(corners, u, v):
    return (1-v)*((1-u)*corners[0]+u*corners[1]) + v*((1-u)*corners[3]+u*corners[2])


@dataclass
class Panel:
    rug: bool
    normal: np.ndarray
    axes: np.ndarray
    corners: np.ndarray
    size: np.ndarray
    masks: dict
    inset: float = 0.
    obstacles: list[np.ndarray] = field(default_factory=list)
    frame: list[np.ndarray] = field(default_factory=list)

    def occluders(self, corners):
        """Only attached perimeter rails follow the field during photo registration."""
        triangles = list(self.obstacles)
        for rail in self.frame:
            local = rail - self.corners[0]
            uv = local @ self.axes.T / self.size
            plane = bilinear(corners, uv[..., :1], uv[..., 1:])
            triangles.append(plane + (local @ self.normal)[..., None] * self.normal)
        return np.concatenate(triangles) if triangles else np.empty((0, 3, 3))


def components(instance):
    """Undo material batching for classification, retaining original triangle indices."""
    for name, part in instance.parts.items():
        mesh = part.mesh.copy().apply_transform(instance.mesh_transform)
        mesh.merge_vertices(merge_tex=True, merge_norm=True)
        for faces in tm.graph.connected_components(mesh.face_adjacency, nodes=np.arange(len(mesh.faces))):
            yield name, faces, mesh.triangles[faces], mesh.face_normals[faces], part.material["family"]


def rectangle(piece, direction, right, rug):
    """Measure the actual planar cap of a thin component, including rounded rug footprints."""
    name, indices, tri, normals, family = piece
    if family in ("metal", "glass", "emissive", "wood") or len(tri) < 2:
        return
    facing = normals @ direction
    valid = (facing >= .995) if rug else ((np.abs(normals[:, 1]) <= .15) & (facing >= .985))
    if not valid.any():
        return
    areas = tm.triangles.area(tri)
    n = normals[np.argmax(areas * valid)]
    cap = valid & (normals @ n > .99999)
    points = tri[cap].reshape(-1, 3)
    heights = points @ n
    if np.ptp(tri @ n) > .050001 or np.ptp(heights) > .002:
        return
    u = right - n * (right @ n) if rug else np.cross([0, 1, 0], n)
    u /= np.linalg.norm(u)
    axes = np.array([u, np.cross(u, n)])
    xy = (tri.reshape(-1, 3) if rug else points) @ axes.T
    size = np.ptp(xy, axis=0)
    if size.min() < (.30 if rug else .15) - 1e-6:
        return
    coverage = areas[cap].sum() / size.prod()
    if not (0.95 if rug else .999) <= coverage <= 1.0001:
        return
    corners = (xy.min(0) + UNIT * size) @ axes + heights.mean() * n
    return Panel(rug, n, axes, corners, size, {name: indices[cap]})


def _panel_perimeters(panel, pieces):
    """Include the perimeters of solid backing sheets connected to the picture."""
    yield panel.corners
    sheets = []
    for _, _, tri, normals, _ in pieces:
        local = tri.reshape(-1, 3) - panel.corners[0]
        height = local @ panel.normal
        if height.max() > .0001 or height.min() < -.05:
            continue
        xy = local @ panel.axes.T
        lo, hi = xy.min(0), xy.max(0)
        if (lo > .0001).any() or (hi < panel.size - .0001).any():
            continue
        # An open frame's bounding box can also enclose the whole picture.
        cap = tri[normals @ panel.normal > .995]
        if tm.triangles.area(cap).sum() >= .95 * (hi - lo).prod():
            sheets.append((height.max(), height.min(), lo, hi))
    back = 0.
    for front, rear, lo, hi in sorted(sheets, key=lambda sheet: -sheet[0]):
        if front < back - .0001:
            break
        if front < -.0001:
            yield panel.corners[0] + (lo + UNIT * (hi - lo)) @ panel.axes + front * panel.normal
        back = min(back, rear)


def _touches_edge(tri, perimeters):
    # A full-length rail must meet an edge at its midpoint. Test the actual
    # surface so a detached or angled bar cannot qualify by bounds alone.
    for corners in perimeters:
        for point in .5 * (corners + np.roll(corners, 1, axis=0)):
            nearest = tm.triangles.closest_point(tri, np.broadcast_to(point, (len(tri), 3)))
            if np.any(np.linalg.norm(nearest - point, axis=1) <= .002):
                return True
    return False


def include_relief(panel, pieces):
    """Share the base plane chart with shallow, wholly contained illustration details."""
    perimeters = list(_panel_perimeters(panel, pieces)) if panel.inset else []
    for name, ids, tri, normals, family in pieces:
        local = tri.reshape(-1, 3) - panel.corners[0]
        height = local @ panel.normal
        if height.max() <= .0001 or height.min() > .015:
            panel.obstacles.append(tri[~np.isin(ids, panel.masks.get(name, []))])
            continue
        xy = local @ panel.axes.T
        lo, hi = xy.min(0), xy.max(0)
        faces = xy.reshape(-1, 3, 2)
        exterior = not ((faces.max(1) > .002) & (faces.min(1) < panel.size - .002)).all(1).any()
        if family in ("wood", "metal"):
            # A flush perimeter rail moves with the registered photo field. Inset
            # trim and detached geometry stay in world space for both ray tests.
            if (panel.inset and exterior and -.03 <= height.min() <= 0 and height.max() <= .03
                    and (lo >= -panel.inset * panel.size * 2).all()
                    and (hi <= (1 + 2 * panel.inset) * panel.size).all()
                    and np.any(hi-lo >= panel.size * .95)
                    and _touches_edge(tri, perimeters)):
                panel.frame.append(tri)
            else:
                panel.obstacles.append(tri)
            continue
        if exterior:
            panel.obstacles.append(tri)
            continue
        if (lo.min() < -.0001 or (hi - panel.size).max() > .0001
                or height.max() > .03 or height.min() < -.03
                or family not in ("matte", "unlit", "leather", "fabric") or (panel.rug and family != "fabric")):
            raise ValueError("ambiguous_relief")
        if panel.rug:
            # The sides belong to the same shallow relief, but only its cap takes UVs.
            ids = ids[normals[:, 1] >= .995]
        if len(ids):
            panel.masks[name] = np.union1d(panel.masks.get(name, ids), ids)
        else:
            panel.obstacles.append(tri)


def rectify(rgb, quad, size):
    dst = UNIT * (np.asarray(size, np.float32) - 1)
    matrix = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)
    return cv2.warpPerspective(rgb, matrix, tuple(map(int, size)), flags=cv2.INTER_LINEAR)


def stylize(rgb, style, palette):
    original = linear_rgb_to_oklab(srgb_u8_to_linear_f32(rgb))[..., 0]
    if style == "genshin":
        smooth = cv2.bilateralFilter(rgb, 7, 24, 4)
        paint = cv2.addWeighted(smooth, .8, rgb, .2, 0)
        if palette:
            rgba = cv2.cvtColor(paint, cv2.COLOR_RGB2RGBA)
            paint = harmonize_texture_oklab(rgba, palette, strength=.18)[..., :3]
        contrast = 1.04
    elif style == "endfield":
        paint = cv2.bilateralFilter(rgb, 5, 12, 2)
        contrast = 1.16
    else:
        raise ValueError("unsupported_style")
    lab = linear_rgb_to_oklab(srgb_u8_to_linear_f32(paint))
    light = lab[..., 0]
    if style == "endfield":
        low, high = linear_rgb_to_oklab([hex_to_linear_rgb(c) for c in ("35434E", "CCDCEA")])[:, 1:]
        lab[..., 1:] = .35 * lab[..., 1:] + .22 * (low + light[..., None] * (high - low))
    light += (contrast - 1) * (light - np.median(light))
    edge = np.clip(8 * (cv2.dilate(original, np.ones((3, 3), np.uint8)) - original), 0, 1)
    light += edge * np.minimum(0, original - light)
    return linear_f32_to_srgb_u8(oklab_to_linear_rgb(lab))


def texture(rgb, quad, physical, style, palette):
    edges = np.linalg.norm(np.roll(quad, -1, 0) - quad, axis=1)
    density = edges / np.tile(physical, 2)
    scale = min(504 / physical.max(), 2 * density.min(),
                max(64 / physical.min(), np.sqrt(cv2.contourArea(quad.astype('f')) / physical.prod())))
    size = np.rint(physical * scale).astype(int)
    if size.min() < 64:
        raise ValueError("insufficient_resolution")
    paint = stylize(rectify(rgb, quad, size), style, palette)
    stream = BytesIO()
    Image.fromarray(np.pad(paint, ((4, 4), (4, 4), (0, 0)), mode="edge")).save(stream, format="PNG")
    return stream.getvalue(), size


def _primitive(doc, binary, attrs, material):
    access = {k: append_array(doc, binary, a, f"VEC{a.shape[1]}", 5126, 34962) for k, a in attrs.items()}
    points = attrs["POSITION"]
    doc["accessors"][access["POSITION"]].update(min=points.min(0).tolist(), max=points.max(0).tolist())
    indices = append_array(doc, binary, np.arange(len(points), dtype="<u4"), "SCALAR", 5125, 34963)
    return dict(attributes=access, indices=indices, material=material)


def _split(doc, binary, parts, parent, node, transform, panel, key, texture_id, size):
    name = node["name"]
    mesh = doc["meshes"][node["mesh"]]
    prim, = mesh["primitives"]
    mat_id = prim["material"]
    original = doc["materials"][mat_id]
    indices = array(doc, binary, prim["indices"]).reshape(-1, 3)
    selected = np.zeros(len(indices), bool)
    selected[panel.masks[name]] = True
    attrs = {k: array(doc, binary, i) for k, i in prim["attributes"].items()}
    if any(a.dtype != np.dtype("<f4") for a in attrs.values()):
        raise ValueError("unexpected attribute format")
    if not selected.all():
        keep = {k: a[indices[~selected].ravel()] for k, a in attrs.items()}
        mesh["primitives"] = [_primitive(doc, binary, keep, mat_id)]
        name += "_projected"
        if name in parts:
            raise ValueError("projection name collision")
        parent["children"].append(len(doc["nodes"]))
        doc["nodes"].append(dict(name=name, mesh=len(doc["meshes"])))
        mesh = dict(name=name)
        doc["meshes"].append(mesh)
        mat_id = len(doc["materials"])
        doc["materials"].append({})
    attrs = {k: a[indices[selected].ravel()] for k, a in attrs.items()}
    world = attrs["POSITION"] @ transform[:3, :3].T + transform[:3, 3]
    uv = (world - panel.corners[0]) @ panel.axes.T / panel.size
    if not np.isfinite(uv).all() or uv.min() < -.001 or uv.max() > 1.001:
        raise ValueError("invalid projection chart")
    attrs["TEXCOORD_1"] = ((4.5 + uv.clip(0, 1) * (size - 1)) / (size + 8)).astype("<f4")
    mesh["primitives"] = [_primitive(doc, binary, attrs, mat_id)]
    extras = dict(original["extras"], family="fabric" if panel.rug else "unlit",
                  material_id=key, tile_m=panel.size.tolist())
    parts[name] = dict(extras, projection="source_planar", pattern=0, uv_sets={"albedo": 1})
    pbr = dict(baseColorFactor=[1., 1., 1., 1.], baseColorTexture=dict(index=texture_id, texCoord=1),
               roughnessFactor=.88 if panel.rug else .66, metallicFactor=0.)
    doc["materials"][mat_id] = dict(name=name, extras=extras, pbrMetallicRoughness=pbr)


def rewrite(source, destination, scene, jobs):
    """Only write the private candidate. The caller checks both delivery and geometry contracts."""
    doc, binary = load_glb(source / "world.glb")
    meta = read(source / "world.json")
    manifest = meta["texture_manifest"]
    parts = meta["parts"]
    nodes = {node["name"]: node for node in doc["nodes"]}
    for uid, panel, png, size in jobs:
        digest = sha256(png).hexdigest()
        key = "projected_" + digest[:24]
        textures = doc.setdefault("textures", [])
        images = doc.setdefault("images", [])
        textures.append(dict(source=len(images)))
        images.append(dict(name=key+"_albedo", mimeType="image/png", bufferView=append_bytes(doc, binary, png)))
        manifest["images"][key] = dict(albedo=digest)
        manifest["dimensions"][key] = dict(albedo=(size+8).tolist())
        transform = scene.instances[uid].mesh_transform
        for name in panel.masks:
            _split(doc, binary, parts, nodes[uid], nodes[name], transform, panel, key, len(textures)-1, size)
    used = {p["material_id"] for p in parts.values() if p["uv_sets"]}
    for field in ("images", "dimensions"):
        manifest[field] = {k: v for k, v in manifest[field].items() if k in used}
    save_glb(destination / "world.glb", doc, binary)
    write(destination / "world.json", meta)
    return meta
