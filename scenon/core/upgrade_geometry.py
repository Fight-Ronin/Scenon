"""Candidate GLB loading, parametric 3D primitives, and external candidate alignment."""
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .capture import CaptureSource
from .glb import load_glb
from .scene_transfer import _transform, mesh_nodes, project_scene


@dataclass
class UpgradeCandidate:
    recipe: str
    triangles: np.ndarray  # (F, 3, 3) capture-world metres
    rgb: tuple[int, int, int] | np.ndarray  # (3,) or (F, 3) uint8 sRGB
    is_floor_standing: bool = False
    is_completed_3d: bool = False
    metadata: dict | None = None


def _srgb_bytes(linear):
    linear = np.clip(linear, 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return np.rint(srgb * 255).astype(np.uint8)


def _accessor_rows(doc, binary, accessor, count, width, dtype):
    view = doc["bufferViews"][accessor["bufferView"]]
    return np.ndarray((count, width), dtype, buffer=binary,
                      offset=view.get("byteOffset", 0) + accessor.get("byteOffset", 0),
                      strides=(view.get("byteStride", width * dtype.itemsize), dtype.itemsize))


def _candidate_array(doc, binary, index):
    """Read a mesh accessor, including interleaved base data and sparse overrides."""
    acc = doc["accessors"][index]
    dtype = np.dtype({5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2",
                      5125: "<u4", 5126: "<f4"}[acc["componentType"]])
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
    if "bufferView" in acc:
        values = _accessor_rows(doc, binary, acc, acc["count"], width, dtype)
    else:
        values = np.zeros((acc["count"], width), dtype)
    if "sparse" in acc:
        sparse = acc["sparse"]
        indices = sparse["indices"]
        index_type = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4"}[indices["componentType"]])
        rows = _accessor_rows(doc, binary, indices, sparse["count"], 1, index_type).ravel()
        values = values.copy()
        values[rows] = _accessor_rows(doc, binary, sparse["values"], sparse["count"], width, dtype)
    if acc.get("normalized"):
        values = np.maximum(values.astype(float) / np.iinfo(dtype).max, -1.)
    return values


def _candidate_primitives(doc, binary):
    """Use mesh_nodes' active-scene, physical-node and node-index ordering for both passes."""
    instances = []

    def visit(index, parent):
        node = doc["nodes"][index]
        extras = node.get("extras")
        if isinstance(extras, dict) and extras.get("visual_only") is True:
            return
        world = parent @ _transform(node)
        if "mesh" in node:
            instances.append((index, world, node["mesh"]))
        for child in node.get("children", []):
            visit(child, world)

    for root in doc["scenes"][doc.get("scene", 0)].get("nodes", []):
        visit(root, np.eye(4))
    for _, world, mesh in sorted(instances, key=lambda item: item[0]):
        for prim in doc["meshes"][mesh]["primitives"]:
            mode = prim.get("mode", 4)
            if mode < 4:
                continue
            positions = _candidate_array(doc, binary, prim["attributes"]["POSITION"])
            indices = (_candidate_array(doc, binary, prim["indices"]).ravel()
                       if "indices" in prim else np.arange(len(positions)))
            if mode == 4:
                faces = indices.reshape(-1, 3)
            elif mode == 5:
                faces = np.column_stack((indices[:-2], indices[1:-1], indices[2:]))
                faces[1::2] = faces[1::2, [1, 0, 2]]
            elif mode == 6:
                faces = np.column_stack((np.full_like(indices[2:], indices[0]), indices[1:-1], indices[2:]))
            else:
                raise ValueError(f"Unsupported primitive mode {mode}")
            if len(faces):
                yield world, prim, positions, faces


def _primitive_colors(doc, binary, prim, faces, default_rgb):
    attrs = prim["attributes"]
    if "COLOR_0" in attrs:
        colors = _candidate_array(doc, binary, attrs["COLOR_0"])
        if colors.dtype.kind != "f":
            raise ValueError("Integer vertex colors must be normalized")
        return _srgb_bytes(colors[faces, :3].mean(axis=1))

    rgb = default_rgb
    if "material" in prim:
        mat = doc["materials"][prim["material"]]
        factor = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor")
        if factor is not None:
            rgb = _srgb_bytes(factor[:3])
    return np.tile(np.asarray(rgb, np.uint8), (len(faces), 1))


def load_candidate_glb(path, capture_to_gltf, *, recipe=None, default_rgb=(205, 198, 188),
                       is_floor_standing=True, is_completed_3d=True):
    """Load an external GLB (from Blender bpy, an agent, or a 3D model) as an UpgradeCandidate."""
    path = Path(path)
    doc, binary = load_glb(path)
    tris, colors = [], []
    to_capture = np.linalg.inv(capture_to_gltf)
    for world, prim, positions, faces in _candidate_primitives(doc, binary):
        transform = to_capture @ world
        vertices = positions @ transform[:3, :3].T + transform[:3, 3]
        tris.append(vertices[faces])
        colors.append(_primitive_colors(doc, binary, prim, faces, default_rgb))
    if not tris:
        raise ValueError(f"External candidate GLB contains no physical triangles: {path}")
    return UpgradeCandidate(
        recipe=recipe or f"external:{path.stem}",
        triangles=np.concatenate(tris),
        rgb=np.concatenate(colors),
        is_floor_standing=is_floor_standing,
        is_completed_3d=is_completed_3d,
        metadata=dict(source_glb=str(path)),
    )


def _up_basis(capture_to_gltf):
    """Build an orthonormal (u, v, up) basis in capture-world where up maps to glTF +Y."""
    to_capture = np.linalg.inv(np.asarray(capture_to_gltf, float))[:3, :3]
    up = to_capture @ np.array([0.0, 1.0, 0.0])
    up = up / np.linalg.norm(up)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(ref, up)
    u = u / np.linalg.norm(u)
    v = np.cross(up, u)
    v = v / np.linalg.norm(v)
    return np.stack([u, v, up], axis=0)  # rows are capture-world unit vectors


def _to_local(points, basis):
    return np.asarray(points, float) @ basis.T


def _to_world(points_local, basis):
    return np.asarray(points_local, float) @ basis


def _fit_circle_2d(xy):
    a = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(len(xy))])
    b = (xy[:, 0] ** 2) + (xy[:, 1] ** 2)
    sol, *_ = np.linalg.lstsq(a, b, rcond=None)
    cx, cy, c = sol
    r = float(np.sqrt(max(1e-6, c + cx * cx + cy * cy)))
    return float(cx), float(cy), r


def _fit_obb_2d(xy, trim_pct=2.0):
    """Minimum-area 2D oriented bounding box with optional percentile trimming against scan outliers."""
    pts = np.asarray(xy, np.float32).reshape(-1, 1, 2)
    (cx, cy), (w, h), angle_deg = cv2.minAreaRect(pts)
    rad = np.deg2rad(angle_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    axis_x = np.array([c, s], float)
    axis_y = np.array([-s, c], float)
    if w < h:
        w, h = h, w
        axis_x, axis_y = axis_y, -axis_x
    if trim_pct > 0 and len(xy) >= 24:
        proj_x = xy @ axis_x
        proj_y = xy @ axis_y
        x0, x1 = np.percentile(proj_x, [trim_pct, 100.0 - trim_pct])
        y0, y1 = np.percentile(proj_y, [trim_pct, 100.0 - trim_pct])
        w = max(float(x1 - x0), 1e-3)
        h = max(float(y1 - y0), 1e-3)
        center = 0.5 * (x0 + x1) * axis_x + 0.5 * (y0 + y1) * axis_y
        return center, w, h, axis_x, axis_y
    return np.array([cx, cy], float), float(max(w, 1e-3)), float(max(h, 1e-3)), axis_x, axis_y


def _orient_outward(tris):
    """Ensure closed/convex-ish triangle soup has consistent outward winding from its centroid."""
    center = tris.reshape(-1, 3).mean(axis=0)
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    normals = np.cross(b - a, c - a)
    mids = tris.mean(axis=1) - center
    flip = (normals * mids).sum(axis=1) < 0
    out = tris.copy()
    out[flip] = out[flip, ::-1]
    return out


def _make_frustum_local(cx, cy, z0, z1, r0, r1, segments=28, cap_bottom=True, cap_top=True):
    """Outward-facing vertical cylinder/frustum in (u, v, up) local coordinates."""
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)
    bot = np.column_stack([cx + r0 * cos_a, cy + r0 * sin_a, np.full(segments, z0)])
    top = np.column_stack([cx + r1 * cos_a, cy + r1 * sin_a, np.full(segments, z1)])
    verts = [bot, top]
    faces = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append([i, j, segments + j])
        faces.append([i, segments + j, segments + i])
    offset = 2 * segments
    if cap_bottom:
        verts.append(np.array([[cx, cy, z0]]))
        for i in range(segments):
            j = (i + 1) % segments
            faces.append([offset, j, i])
        offset += 1
    if cap_top:
        verts.append(np.array([[cx, cy, z1]]))
        for i in range(segments):
            j = (i + 1) % segments
            faces.append([offset, segments + i, segments + j])
    return np.vstack(verts)[np.asarray(faces, np.int32)]


def _make_box_local(center_xy, w, h, axis_x, axis_y, z0, z1, taper_top=1.0):
    """Outward-facing oriented rectangular box or tapered frustum in (u, v, up) coords."""
    signs = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    bot_xy = center_xy + signs[:, 0:1] * w * axis_x + signs[:, 1:2] * h * axis_y
    top_xy = center_xy + signs[:, 0:1] * (w * taper_top) * axis_x + signs[:, 1:2] * (h * taper_top) * axis_y
    v = np.vstack([
        np.column_stack([bot_xy, np.full(4, z0)]),
        np.column_stack([top_xy, np.full(4, z1)]),
    ])
    faces = np.array([
        [0, 3, 2], [0, 2, 1],  # bottom (-z)
        [4, 5, 6], [4, 6, 7],  # top (+z)
        [0, 1, 5], [0, 5, 4],  # -y side
        [1, 2, 6], [1, 6, 5],  # +x side
        [2, 3, 7], [2, 7, 6],  # +y side
        [3, 0, 4], [3, 4, 7],  # -x side
    ], np.int32)
    return v[faces]


def _make_hollow_bin_local(center_xy, w, h, axis_x, axis_y, z0, z1, wall=0.028, bottom_t=0.025,
                           bot_w=None, bot_h=None, bot_center_xy=None):
    """Watertight open-top tapered rectangular basket/bin in (u, v, up) coords."""
    signs = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    ow_top, oh_top = w, h
    ow_bot = w * 0.85 if bot_w is None else bot_w
    oh_bot = h * 0.85 if bot_h is None else bot_h
    c_bot = center_xy if bot_center_xy is None else bot_center_xy
    iw_top, ih_top = max(0.04, ow_top - 2 * wall), max(0.04, oh_top - 2 * wall)
    iw_bot, ih_bot = max(0.04, ow_bot - 2 * wall), max(0.04, oh_bot - 2 * wall)
    z_in = min(z0 + bottom_t, z1 - 0.02)

    def ring(c_xy, rw, rh, z):
        xy = c_xy + signs[:, 0:1] * rw * axis_x + signs[:, 1:2] * rh * axis_y
        return np.column_stack([xy, np.full(4, z)])

    ob = ring(c_bot, ow_bot, oh_bot, z0)    # 0..3
    ot = ring(center_xy, ow_top, oh_top, z1)    # 4..7
    it = ring(center_xy, iw_top, ih_top, z1)    # 8..11
    ib = ring(c_bot, iw_bot, ih_bot, z_in)  # 12..15
    v = np.vstack([ob, ot, it, ib])
    faces = [
        [0, 3, 2], [0, 2, 1],        # outer bottom (-z)
        [12, 13, 14], [12, 14, 15],  # inner bottom (+z)
    ]
    for i in range(4):
        j = (i + 1) % 4
        # Outer walls (facing outward)
        faces.extend([[i, j, 4 + j], [i, 4 + j, 4 + i]])
        # Top rim (facing +z)
        faces.extend([[4 + i, 4 + j, 8 + j], [4 + i, 8 + j, 8 + i]])
        # Inner walls (facing inward)
        faces.extend([[8 + i, 8 + j, 12 + j], [8 + i, 12 + j, 12 + i]])
    return v[np.asarray(faces, np.int32)]


def _estimate_local_floor(shell_local, center_xy, lateral_span, z_low, *, allow_contact=False):
    """Estimate the local supporting floor height beneath a part from RoomShell vertices."""
    if not len(shell_local):
        return None
    dist = np.linalg.norm(shell_local[:, :2] - center_xy, axis=1)
    nearby = dist < max(0.9, 0.9 * lateral_span)
    if allow_contact:
        # Volumetric references may already include or hover slightly above the base (e.g.
        # partial-leg furniture scans). Pick the dominant (largest-area) horizontal shell
        # plane in [z_low - 0.35, z_low + 0.08] so leftover rim fragments cannot override
        # the surrounding floor plane.
        tris = shell_local.reshape(-1, 3, 3)
        a, b, c = tris.transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        areas = 0.5 * np.linalg.norm(normals, axis=1)
        horizontal = (areas > 1e-6) & (np.abs(normals[:, 2]) > 0.9 * (2.0 * areas))
        tri_center = tris.mean(axis=1)
        tri_near = np.linalg.norm(tri_center[:, :2] - center_xy, axis=1) < max(1.1, 1.1 * lateral_span)
        band = horizontal & tri_near & (tri_center[:, 2] >= z_low - 0.35) & (tri_center[:, 2] <= z_low + 0.08)
        if band.any():
            bz = tri_center[band, 2]
            ba = areas[band]
            # If a substantial horizontal supporting plane (>= 0.25 m^2, e.g. a real floor or
            # tabletop) already exists right at z_low, prefer it so small objects on low tables
            # do not snap down to the floor below. Otherwise pick the largest-area plane in band
            # so tiny leftover furniture-rim fragments cannot override the surrounding floor.
            at_z_low = np.abs(bz - z_low) <= 0.05
            if at_z_low.any() and float(ba[at_z_low].sum()) >= 0.25:
                return float(np.median(bz[at_z_low]))
            best_z, best_area = float(bz[0]), -1.0
            for zc in np.unique(np.round(bz, 2)):
                in_plane = np.abs(bz - zc) <= 0.035
                a_sum = float(ba[in_plane].sum())
                if a_sum > best_area:
                    best_area = a_sum
                    best_z = float(np.median(bz[in_plane]))
            return best_z
    near = shell_local[nearby]
    below = near[(near[:, 2] < z_low - 0.35) & (near[:, 2] > z_low - 1.25)]
    if len(below) < 25:
        below = shell_local[(shell_local[:, 2] < z_low - 0.35) & (shell_local[:, 2] > z_low - 1.25)]
    if len(below) < 25:
        return None
    return float(np.percentile(below[:, 2], 15))


def _yaw_matrix(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _refine_horizontal(tree, measured, yaw, scale, shift):
    """Fit measured points to the candidate surface without pulling unseen supports toward the scan."""
    rotation = _yaw_matrix(yaw)
    for _ in range(10):
        query = (measured - shift) / scale
        query[:, :2] = query[:, :2] @ rotation
        distance, index = tree.query(query)
        keep = distance <= np.percentile(distance, 80)
        source = tree.data[index[keep], :2] * scale
        target = measured[keep, :2]
        a = source - source.mean(axis=0)
        b = target - target.mean(axis=0)
        dot = (a * b).sum()
        cross = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
        if abs(dot) + abs(cross) < 1e-12:
            break
        new_yaw = np.arctan2(cross, dot)
        rotation = _yaw_matrix(new_yaw)
        new_xy = target.mean(axis=0) - source.mean(axis=0) @ rotation.T
        converged = np.linalg.norm(new_xy - shift[:2]) < 1e-5 and abs(new_yaw - yaw) < 1e-5
        yaw, shift[:2] = new_yaw, new_xy
        if converged:
            break
    return yaw, shift


def align_external_candidate(candidate, v1_node, shell_node, part, capture_to_gltf) -> list[UpgradeCandidate]:
    """Register an upright asset against a partial observation in capture-world metres."""
    basis = _up_basis(capture_to_gltf)
    ref = v1_node.triangles.reshape(-1, 3)
    src = candidate.triangles.reshape(-1, 3)
    ref_diag = np.linalg.norm(np.ptp(ref, axis=0))
    src_diag = np.linalg.norm(np.ptp(src, axis=0))
    delta = (src.min(0) + src.max(0) - ref.min(0) - ref.max(0)) / 2
    measured = _to_local(ref, basis)
    local = _to_local(src, basis)
    center, w, h, axis, _ = _fit_obb_2d(measured[:, :2])
    origin, sw, sh, src_axis, _ = _fit_obb_2d(local[:, :2], trim_pct=0)
    z0, top = np.percentile(measured[:, 2], [4, 96])
    bottom = local[:, 2].min()
    height = np.ptp(local[:, 2])
    floor = None
    if shell_node is not None and candidate.is_floor_standing:
        shell = _to_local(shell_node.triangles.reshape(-1, 3), basis)
        floor = _estimate_local_floor(shell, center, w, z0, allow_contact=(top - z0 >= .25 * w))

    candidates = []
    transforms = []
    if ref_diag > 0 and 0.45 <= src_diag / ref_diag <= 2.2 and np.linalg.norm(delta) <= 0.6 * ref_diag:
        orig_grounded = bool(candidate.is_floor_standing and floor is not None and abs(bottom - floor) <= 0.12)
        identity = dict(mode="original", scale=1., yaw_deg=0., translation_m=[0., 0., 0.],
                        grounded=orig_grounded, M_gltf=np.eye(4).tolist())
        candidates.append(replace(
            candidate, is_floor_standing=orig_grounded,
            metadata={**(candidate.metadata or {}), "alignment": identity},
        ))
        transforms.append(np.array([1., 1., 0., 0., 0., 0.]))
    footprint_scale = np.hypot(w, h) / np.hypot(sw, sh)
    # A tabletop-only asset should stay at the observed top even if a floor is visible below.
    grounded = floor is not None and height * footprint_scale >= 0.5 * (top - floor)
    scales = [("footprint", footprint_scale)]
    target_height = top - (floor if grounded else z0)
    if height > 1e-6 and target_height > 1e-6:
        height_scale = target_height / height
        if not np.isclose(height_scale, footprint_scale, rtol=0.01):
            scales.append(("height", height_scale))

    # Bound nearest-neighbor work independently of mesh resolution. Include face
    # interiors and edge midpoints so coarse assets also offer correspondence points.
    triangles = local.reshape(-1, 3, 3)
    triangles = triangles[::max(1, int(np.ceil(len(triangles) / 2048)))]
    samples = np.vstack((triangles.reshape(-1, 3), triangles.mean(axis=1),
                         ((triangles + np.roll(triangles, 1, axis=1)) / 2).reshape(-1, 3)))
    tree = cKDTree(samples)
    measured = measured[::max(1, int(np.ceil(len(measured) / 2048)))]
    base_yaw = np.arctan2(axis[1], axis[0]) - np.arctan2(src_axis[1], src_axis[0])
    obb_rot = np.column_stack((axis, np.array([-axis[1], axis[0]])))

    def _emit_candidate(tag, lin_local, shift_vec, scale_val, yaw_val, extra_meta=None):
        sim3 = np.eye(4)
        sim3[:3, :3] = basis.T @ lin_local @ basis
        sim3[:3, 3] = _to_world(shift_vec, basis)
        world = candidate.triangles @ sim3[:3, :3].T + sim3[:3, 3]
        aligned_gltf = capture_to_gltf @ sim3 @ np.linalg.inv(capture_to_gltf)
        alignment = dict(mode="auto_sim3", scale=float(scale_val), yaw_deg=float(np.rad2deg(yaw_val)),
                         translation_m=sim3[:3, 3].tolist(), grounded=bool(grounded),
                         M_gltf=aligned_gltf.tolist())
        if extra_meta:
            alignment.update(extra_meta)
        candidates.append(replace(candidate, recipe=f"{candidate.recipe}@{tag}",
                                  triangles=world, is_floor_standing=grounded,
                                  metadata={**(candidate.metadata or {}), "alignment": alignment}))

    # Search 8 evenly spaced yaw angles (every 45 deg) + bounded anisotropic box-fit
    # so image-to-3D assets with mild aspect-ratio drift align tightly without free-space spill.
    aniso_added = 0
    for step_idx in range(8):
        deg = step_idx * 45
        initial = base_yaw + step_idx * (np.pi / 4.0)
        for fit, scale in scales:
            if fit == "height" and (step_idx % 2 == 1):
                continue
            xy = center - origin @ _yaw_matrix(initial).T * scale
            dz = floor - bottom * scale if grounded else top - local[:, 2].max() * scale
            yaw, shift = _refine_horizontal(tree, measured, initial, scale, np.array([*xy, dz]))
            key = np.array([scale, np.cos(yaw), np.sin(yaw), *shift])
            if any(np.allclose(key, old, rtol=0, atol=1e-4) for old in transforms):
                continue
            transforms.append(key)
            local_rotation = np.eye(3)
            local_rotation[:2, :2] = _yaw_matrix(yaw)
            _emit_candidate(f"yaw{deg}-{fit}", local_rotation * scale, shift, scale, yaw)

            if fit == "footprint" and height > 1e-6 and target_height > 1e-6 and aniso_added < 8:
                rot_xy = local[:, :2] @ _yaw_matrix(yaw).T
                proj_obb = rot_xy @ obb_rot
                sw_r = float(np.ptp(proj_obb[:, 0]))
                sh_r = float(np.ptp(proj_obb[:, 1]))
                if sw_r > 1e-5 and sh_r > 1e-5:
                    s_x = float(np.clip(w / sw_r, 0.72 * scale, 1.32 * scale))
                    s_y = float(np.clip(h / sh_r, 0.72 * scale, 1.32 * scale))
                    s_z = float(np.clip(target_height / height, 0.72 * scale, 1.32 * scale))
                    if max(abs(s_x / scale - 1.0), abs(s_y / scale - 1.0), abs(s_z / scale - 1.0)) >= 0.04:
                        aniso_2d = obb_rot @ np.diag([s_x, s_y]) @ obb_rot.T
                        lin_loc = np.eye(3)
                        lin_loc[:2, :2] = aniso_2d @ _yaw_matrix(yaw)
                        lin_loc[2, 2] = s_z
                        scaled_loc = local @ lin_loc.T
                        c_xy = 0.5 * (scaled_loc[:, :2].min(axis=0) + scaled_loc[:, :2].max(axis=0))
                        shift_a = np.array([
                            center[0] - c_xy[0],
                            center[1] - c_xy[1],
                            (floor - scaled_loc[:, 2].min()) if grounded else (top - scaled_loc[:, 2].max()),
                        ])
                        _emit_candidate(
                            f"yaw{deg}-aniso", lin_loc, shift_a, float(np.cbrt(s_x * s_y * s_z)), yaw,
                            extra_meta=dict(mode="auto_aniso", scale_xyz=[round(s_x, 4), round(s_y, 4), round(s_z, 4)]),
                        )
                        aniso_added += 1
    return candidates


def _sample_part_color(node, part, source: CaptureSource):
    """Sample median sRGB color of a v1 part from its primary calibrated RGB-D view."""
    obs = source.observation(part["fit_stamp"])
    depth, face, owners = project_scene([node], obs.k, obs.world_to_cam, obs.depth_m.shape)
    z = obs.depth_m
    valid = (face >= 0) & (z > 0) & (np.abs(z - depth) <= 0.08)
    if valid.sum() < 16:
        valid = face >= 0
    if valid.sum() == 0:
        return (215, 212, 206)
    median = np.median(obs.rgb[valid], axis=0)
    return tuple(int(np.clip(round(c), 0, 255)) for c in median)


def generate_parametric_candidates(v1_node, shell_node, part, source: CaptureSource, capture_to_gltf):
    """Generate clean, scene-agnostic low-poly geometric candidates for a selected v1 part."""
    basis = _up_basis(capture_to_gltf)
    pts_local = _to_local(v1_node.triangles.reshape(-1, 3), basis)
    shell_local = _to_local(shell_node.triangles.reshape(-1, 3), basis) if shell_node is not None else np.empty((0, 3))

    rgb = _sample_part_color(v1_node, part, source)
    xy = pts_local[:, :2]
    z_min = float(np.percentile(pts_local[:, 2], 5))
    z_top = float(np.percentile(pts_local[:, 2], 80))
    z_extent = float(pts_local[:, 2].max() - pts_local[:, 2].min())

    obb_center, obb_w, obb_h, ax_x, ax_y = _fit_obb_2d(xy)
    lateral_span = max(obb_w, obb_h)

    # Outer rim circle fit
    c0 = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    d0 = np.linalg.norm(xy - c0, axis=1)
    rim = xy[d0 >= np.percentile(d0, 65)]
    cx, cy, _ = _fit_circle_2d(rim if len(rim) >= 6 else xy)
    radius = float(np.percentile(np.linalg.norm(xy - np.array([cx, cy]), axis=1), 98))

    candidates = []
    is_thin_surface = z_extent < 0.25 * lateral_span

    if is_thin_surface:
        slab_t = float(np.clip(max(z_extent, 0.032), 0.030, 0.055))
        z_bot = z_top - slab_t
        z_floor = _estimate_local_floor(shell_local, obb_center, lateral_span, z_bot)

        # 1. Clean circular slab
        round_slab = _make_frustum_local(cx, cy, z_bot, z_top, radius, radius, segments=32)
        candidates.append(UpgradeCandidate(
            recipe="round_slab",
            triangles=_to_world(round_slab, basis),
            rgb=rgb,
            is_floor_standing=False,
            is_completed_3d=False,
            metadata=dict(shape="round", radius_m=round(radius, 4), thickness_m=round(slab_t, 4)),
        ))

        # 2. Clean rectangular slab
        rect_slab = _make_box_local(obb_center, obb_w, obb_h, ax_x, ax_y, z_bot, z_top)
        candidates.append(UpgradeCandidate(
            recipe="rect_slab",
            triangles=_to_world(rect_slab, basis),
            rgb=rgb,
            is_floor_standing=False,
            is_completed_3d=False,
            metadata=dict(shape="rect", width_m=round(obb_w, 4), length_m=round(obb_h, 4), thickness_m=round(slab_t, 4)),
        ))

        if z_floor is not None and (z_bot - z_floor) >= 0.35:
            height = z_top - z_floor
            # 3. Completed round pedestal table
            r_col = float(np.clip(0.095 * radius, 0.032, 0.065))
            r_base = float(np.clip(0.55 * radius, 0.16, 0.30))
            ped_parts = [
                round_slab,
                _make_frustum_local(cx, cy, z_bot - 0.025, z_bot, r_col * 2.2, r_col * 3.4, segments=16, cap_top=False),
                _make_frustum_local(cx, cy, z_floor + 0.08, z_bot - 0.025, r_col, r_col, segments=16, cap_top=False, cap_bottom=False),
                _make_frustum_local(cx, cy, z_floor + 0.02, z_floor + 0.08, r_base * 0.95, r_col * 1.4, segments=24, cap_top=False, cap_bottom=False),
                _make_frustum_local(cx, cy, z_floor, z_floor + 0.02, r_base, r_base * 0.95, segments=24, cap_top=False),
            ]
            candidates.append(UpgradeCandidate(
                recipe="round_pedestal_table",
                triangles=_to_world(np.concatenate(ped_parts), basis),
                rgb=rgb,
                is_floor_standing=True,
                is_completed_3d=True,
                metadata=dict(shape="round_pedestal", radius_m=round(radius, 4), height_m=round(height, 4), z_floor=round(z_floor, 4)),
            ))

            # 4. Completed rectangular 4-legged table (slab + recessed apron + 4 tapered legs)
            inset_x = min(0.11, 0.14 * obb_w)
            inset_y = min(0.11, 0.14 * obb_h)
            apron_h = min(0.065, 0.10 * height)
            leg_w = float(np.clip(0.055 * min(obb_w, obb_h), 0.04, 0.065))
            apron = _make_box_local(
                obb_center, max(0.1, obb_w - 1.6 * inset_x), max(0.1, obb_h - 1.6 * inset_y),
                ax_x, ax_y, z_bot - apron_h, z_bot,
            )
            legs = []
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    leg_xy = obb_center + sx * (0.5 * obb_w - inset_x) * ax_x + sy * (0.5 * obb_h - inset_y) * ax_y
                    legs.append(_make_box_local(leg_xy, leg_w * 0.85, leg_w * 0.85, ax_x, ax_y, z_floor, z_bot, taper_top=1.18))
            candidates.append(UpgradeCandidate(
                recipe="rect_four_leg_table",
                triangles=_to_world(np.concatenate([rect_slab, apron, *legs]), basis),
                rgb=rgb,
                is_floor_standing=True,
                is_completed_3d=True,
                metadata=dict(shape="rect_four_leg", width_m=round(obb_w, 4), length_m=round(obb_h, 4),
                              height_m=round(height, 4), z_floor=round(z_floor, 4)),
            ))
    else:
        # Volumetric 3D part (basket, bin, cabinet, ottoman, etc.)
        z0 = float(np.percentile(pts_local[:, 2], 4))
        z1 = float(np.percentile(pts_local[:, 2], 96))
        z_mid = 0.5 * (z0 + z1)
        upper = pts_local[pts_local[:, 2] >= z_mid, :2]
        lower = pts_local[pts_local[:, 2] < z_mid, :2]
        if len(upper) >= 16 and len(lower) >= 16:
            ux, uy = upper @ ax_x, upper @ ax_y
            lx, ly = lower @ ax_x, lower @ ax_y
            ux0, ux1 = np.percentile(ux, [4, 96])
            uy0, uy1 = np.percentile(uy, [4, 96])
            lx0, lx1 = np.percentile(lx, [4, 96])
            ly0, ly1 = np.percentile(ly, [4, 96])
            top_w, top_h = max(0.08, float(ux1 - ux0)), max(0.08, float(uy1 - uy0))
            bot_w, bot_h = max(0.06, float(lx1 - lx0)), max(0.06, float(ly1 - ly0))
            top_c = 0.5 * (ux0 + ux1) * ax_x + 0.5 * (uy0 + uy1) * ax_y
            bot_c = 0.5 * (lx0 + lx1) * ax_x + 0.5 * (ly0 + ly1) * ax_y
        else:
            top_w, top_h, top_c = obb_w, obb_h, obb_center
            bot_w, bot_h, bot_c = obb_w * 0.85, obb_h * 0.85, obb_center
        # 1. Open-top hollow tapered rectangular bin/basket
        hollow = _make_hollow_bin_local(top_c, top_w, top_h, ax_x, ax_y, z0, z1,
                                        bot_w=bot_w, bot_h=bot_h, bot_center_xy=bot_c)
        candidates.append(UpgradeCandidate(
            recipe="hollow_tapered_bin",
            triangles=_to_world(hollow, basis),
            rgb=rgb,
            is_floor_standing=False,
            is_completed_3d=True,
            metadata=dict(shape="hollow_bin", width_m=round(top_w, 4), length_m=round(top_h, 4),
                          bot_width_m=round(bot_w, 4), bot_length_m=round(bot_h, 4), height_m=round(z1 - z0, 4)),
        ))
        # 2. Solid oriented box
        box = _make_box_local(obb_center, obb_w, obb_h, ax_x, ax_y, z0, z1)
        candidates.append(UpgradeCandidate(
            recipe="oriented_box",
            triangles=_to_world(box, basis),
            rgb=rgb,
            is_floor_standing=False,
            is_completed_3d=True,
            metadata=dict(shape="box", width_m=round(obb_w, 4), length_m=round(obb_h, 4), height_m=round(z1 - z0, 4)),
        ))
        # 3. Tapered cylinder
        cyl = _make_frustum_local(cx, cy, z0, z1, radius * 0.88, radius, segments=24)
        candidates.append(UpgradeCandidate(
            recipe="tapered_cylinder",
            triangles=_to_world(cyl, basis),
            rgb=rgb,
            is_floor_standing=False,
            is_completed_3d=True,
            metadata=dict(shape="cylinder", radius_m=round(radius, 4), height_m=round(z1 - z0, 4)),
        ))

    return candidates
