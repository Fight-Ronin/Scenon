"""Shell carving, footprint/floor healing, and candidate GLB material/mesh merging."""
import copy
from dataclasses import replace
from functools import cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from .glb import append_array, append_bytes, load_glb, srgb_to_linear
from .scene_transfer import _transform, project_scene
from .upgrade_geometry import (
    _candidate_array,
    _candidate_primitives,
    _fit_obb_2d,
    _make_box_local,
    _to_local,
    _to_world,
    _up_basis,
)


def _bottom_center(triangles):
    lo, hi = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
    return np.array([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2])


def _triangles_to_gltf_buffers(tris_capture, rgb_u8, capture_to_gltf, pivot_gltf=None):
    """Convert capture-world (F, 3, 3) triangles into glTF flat-shaded buffers + optional local pivot."""
    tf = np.asarray(capture_to_gltf, float)
    rot, trans = tf[:3, :3], tf[:3, 3]
    tris_gltf = tris_capture @ rot.T + trans
    if pivot_gltf is None:
        pivot_gltf = _bottom_center(tris_gltf)
    local_tris = tris_gltf - pivot_gltf
    a, b, c = local_tris[:, 0], local_tris[:, 1], local_tris[:, 2]
    normals = np.cross(b - a, c - a)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(lens, 1e-12))
    pos = local_tris.reshape(-1, 3).astype("<f4")
    norm = np.repeat(normals, 3, axis=0).astype("<f4")
    rgb_arr = np.asarray(rgb_u8, dtype=np.uint8)
    if rgb_arr.ndim == 2 and len(rgb_arr) == len(local_tris):
        lin = srgb_to_linear(rgb_arr)
        rgba = np.column_stack([lin, np.ones(len(lin), dtype=float)]).astype("<f4")
        col = np.repeat(rgba, 3, axis=0)
    else:
        lin = srgb_to_linear(rgb_arr.reshape(3))
        col = np.tile(np.append(lin, 1.0).astype("<f4"), (len(pos), 1))
    idx = np.arange(len(pos), dtype="<u4")
    return pos, norm, col, idx, pivot_gltf


def _carve_shell_leftovers(out_doc, out_binary, shell_node, upgraded_3d_tris, capture_to_gltf,
                           *, carve_radius=0.14):
    """Remove occluded back-shell fragments of upgraded 3D parts left inside RoomShell.

    Preserves all floor triangles, all neighboring geometry, and all existing vertex/UV/material
    buffers on RoomShell by filtering only primitive triangle indices.
    """
    if not upgraded_3d_tris or shell_node is None:
        return 0
    basis = _up_basis(capture_to_gltf)
    tf = np.asarray(capture_to_gltf, float)
    inv_tf = np.linalg.inv(tf)

    # Precompute KD-trees, per-part carve radius, and local Z bounds for each upgraded 3D candidate.
    carvers = []
    for item in upgraded_3d_tris:
        if isinstance(item, tuple):
            cand_tris, rad = item
        else:
            cand_tris, rad = item, float(carve_radius)
        if rad <= 0.0:
            continue
        pts_cap = cand_tris.reshape(-1, 3)
        centers_cap = cand_tris.mean(axis=1)
        mids_cap = 0.5 * (cand_tris + np.roll(cand_tris, -1, axis=1)).reshape(-1, 3)
        samples = np.vstack((pts_cap, centers_cap, mids_cap))
        loc = _to_local(pts_cap, basis)
        z_bot = float(loc[:, 2].min())
        z_top = float(loc[:, 2].max())
        xy_lo = loc[:, :2].min(axis=0) - rad
        xy_hi = loc[:, :2].max(axis=0) + rad
        carvers.append((cKDTree(samples), z_bot, z_top, xy_lo, xy_hi, rad))
    if not carvers:
        return 0

    shell_mesh_idx = out_doc["nodes"][shell_node.index]["mesh"]
    # Compute RoomShell's world transform in glTF space.
    world_mats = {}

    def _walk(idx, parent):
        w = parent @ _transform(out_doc["nodes"][idx])
        world_mats[idx] = w
        for ch in out_doc["nodes"][idx].get("children", []):
            _walk(ch, w)

    for root in out_doc["scenes"][out_doc.get("scene", 0)].get("nodes", []):
        _walk(root, np.eye(4))
    shell_to_cap = inv_tf @ world_mats[shell_node.index]

    carved_total = 0
    for prim in out_doc["meshes"][shell_mesh_idx]["primitives"]:
        mode = prim.get("mode", 4)
        if mode != 4 or "POSITION" not in prim.get("attributes", {}):
            continue
        pos_local = _candidate_array(out_doc, out_binary, prim["attributes"]["POSITION"])
        pos_cap = pos_local @ shell_to_cap[:3, :3].T + shell_to_cap[:3, 3]
        if "indices" in prim:
            faces = _candidate_array(out_doc, out_binary, prim["indices"]).ravel().astype(np.int64).reshape(-1, 3)
        else:
            faces = np.arange(len(pos_cap), dtype=np.int64).reshape(-1, 3)
        if not len(faces):
            continue
        tris_cap = pos_cap[faces]
        cent_cap = tris_cap.mean(axis=1)
        cent_loc = _to_local(cent_cap, basis)
        fn_raw = np.cross(tris_cap[:, 1] - tris_cap[:, 0], tris_cap[:, 2] - tris_cap[:, 0])
        fn_norm = np.linalg.norm(fn_raw, axis=1, keepdims=True)
        areas = 0.5 * fn_norm[:, 0]
        fn_cap = fn_raw / np.maximum(fn_norm, 1e-20)
        fn_loc = _to_local(fn_cap, basis)
        fn_z = np.abs(fn_loc[:, 2])
        is_vert = fn_z <= 0.25
        n_xy = fn_loc[:, :2] / np.maximum(np.hypot(fn_loc[:, 0], fn_loc[:, 1])[:, None], 1e-20)
        # Canonicalize horizontal normal sign so opposite-facing wall triangles cluster together.
        flip_xy = (n_xy[:, 0] < -1e-6) | ((np.abs(n_xy[:, 0]) <= 1e-6) & (n_xy[:, 1] < 0))
        n_xy = np.where(flip_xy[:, None], -n_xy, n_xy)
        d_xy = np.sum(cent_loc[:, :2] * n_xy, axis=1)

        drop = np.zeros(len(faces), bool)
        for tree, z_bot, z_top, xy_lo, xy_hi, rad in carvers:
            cand_mask = (
                (cent_loc[:, 2] > z_bot + 0.035)
                & (cent_loc[:, 2] < z_top + min(0.08, rad))
                & (cent_loc[:, 0] >= xy_lo[0]) & (cent_loc[:, 0] <= xy_hi[0])
                & (cent_loc[:, 1] >= xy_lo[1]) & (cent_loc[:, 1] <= xy_hi[1])
                & ~((cent_loc[:, 2] <= z_bot + 0.10) & (fn_z >= 0.65))
            )
            ids = np.flatnonzero(cand_mask)
            if not len(ids):
                continue
            dists, _ = tree.query(cent_cap[ids])
            hit_ids = ids[dists <= rad]
            if not len(hit_ids):
                continue
            # Protect continuous architectural walls (>= 0.6 m^2 of coplanar vertical surface
            # extending outside this part's footprint or above its top) from being carved.
            vert_hits = hit_ids[is_vert[hit_ids]]
            if len(vert_hits):
                outside_vert = np.flatnonzero(
                    is_vert & (
                        (cent_loc[:, 0] < xy_lo[0]) | (cent_loc[:, 0] > xy_hi[0])
                        | (cent_loc[:, 1] < xy_lo[1]) | (cent_loc[:, 1] > xy_hi[1])
                        | (cent_loc[:, 2] > z_top + 0.15)
                    )
                )
                if len(outside_vert) and float(areas[outside_vert].sum()) >= 0.6:
                    ov_n = n_xy[outside_vert]
                    ov_xy = cent_loc[outside_vert, :2]
                    ov_a = areas[outside_vert]
                    wall_protected = set()
                    bins = {}
                    for hi in vert_hits:
                        ang = float(np.arctan2(n_xy[hi, 1], n_xy[hi, 0]))
                        key = (int(np.rint(ang / 0.15)), int(np.rint(d_xy[hi] / 0.10)))
                        bins.setdefault(key, []).append(hi)
                    for group in bins.values():
                        ref_n = n_xy[group[0]]
                        ref_d = float(np.median(d_xy[group]))
                        coplanar = (np.abs(ov_n @ ref_n) >= 0.92) & (np.abs(ov_xy @ ref_n - ref_d) <= 0.08)
                        if float(ov_a[coplanar].sum()) >= 0.6:
                            wall_protected.update(group)
                    if wall_protected:
                        hit_ids = np.array([hi for hi in hit_ids if hi not in wall_protected], dtype=np.intp)
            if len(hit_ids):
                drop[hit_ids] = True
        n_drop = int(drop.sum())
        if n_drop and n_drop < len(faces):
            kept = faces[~drop].ravel().astype("<u4")
            prim["indices"] = append_array(out_doc, out_binary, kept, "SCALAR", 5125, 34963)
            carved_total += n_drop
    return carved_total


def _heal_footprint_shadows(out_doc, out_binary, shell_node, floor_standing_tris, capture_to_gltf):
    """Lift baked dark contact shadows inside carved furniture footprints on RoomShell's UV atlas.

    Uses multiplicative low-frequency luminance normalization against the surrounding floor ring
    so real carpet/wood grain is preserved while dark ghost shadows disappear when parts move.
    """
    if not floor_standing_tris or shell_node is None:
        return 0
    shell_mesh_idx = out_doc["nodes"][shell_node.index]["mesh"]
    prim = out_doc["meshes"][shell_mesh_idx]["primitives"][0]
    mat_idx = prim.get("material")
    if mat_idx is None or "TEXCOORD_0" not in prim.get("attributes", {}):
        return 0
    pbr = out_doc.get("materials", [])[mat_idx].get("pbrMetallicRoughness", {})
    tex_info = pbr.get("baseColorTexture")
    if not tex_info:
        return 0
    img_idx = out_doc["textures"][tex_info["index"]]["source"]
    img_meta = out_doc["images"][img_idx]
    if "bufferView" not in img_meta:
        return 0
    bv = out_doc["bufferViews"][img_meta["bufferView"]]
    raw_img = bytes(out_binary[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
    from io import BytesIO
    atlas = np.asarray(Image.open(BytesIO(raw_img)).convert("RGB"))
    h, w = atlas.shape[:2]

    basis = _up_basis(capture_to_gltf)
    tf = np.asarray(capture_to_gltf, float)
    inv_tf = np.linalg.inv(tf)
    world_mats = {}

    def _walk(idx, parent):
        w_m = parent @ _transform(out_doc["nodes"][idx])
        world_mats[idx] = w_m
        for ch in out_doc["nodes"][idx].get("children", []):
            _walk(ch, w_m)

    for root in out_doc["scenes"][out_doc.get("scene", 0)].get("nodes", []):
        _walk(root, np.eye(4))
    shell_to_cap = inv_tf @ world_mats[shell_node.index]

    pos_local = _candidate_array(out_doc, out_binary, prim["attributes"]["POSITION"])
    uv_all = _candidate_array(out_doc, out_binary, prim["attributes"]["TEXCOORD_0"])
    pos_cap = pos_local @ shell_to_cap[:3, :3].T + shell_to_cap[:3, 3]
    if "indices" in prim:
        faces = _candidate_array(out_doc, out_binary, prim["indices"]).ravel().astype(np.int64).reshape(-1, 3)
    else:
        faces = np.arange(len(pos_cap), dtype=np.int64).reshape(-1, 3)
    if not len(faces):
        return 0

    tris_cap = pos_cap[faces]
    cent_loc = _to_local(tris_cap.mean(axis=1), basis)
    fn_cap = np.cross(tris_cap[:, 1] - tris_cap[:, 0], tris_cap[:, 2] - tris_cap[:, 0])
    fn_cap /= np.maximum(np.linalg.norm(fn_cap, axis=1, keepdims=True), 1e-20)
    is_horiz = np.abs(fn_cap @ basis[2]) >= 0.80
    uv_px = np.stack((
        np.clip(np.rint(uv_all[faces, 0] * (w - 1)), 0, w - 1),
        np.clip(np.rint(uv_all[faces, 1] * (h - 1)), 0, h - 1),
    ), axis=-1).astype(np.int32)

    lin = srgb_to_linear(atlas).astype(np.float32)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    healed_px = 0
    sigma_low = max(4.0, h / 160.0)
    sigma_edge = max(3.0, h / 256.0)

    for cand_tris in floor_standing_tris:
        c_loc = _to_local(cand_tris.reshape(-1, 3), basis)
        z_floor = float(c_loc[:, 2].min())
        obb_c, obb_w, obb_h, ax_x, ax_y = _fit_obb_2d(c_loc[:, :2])
        floor_mask = is_horiz & (np.abs(cent_loc[:, 2] - z_floor) <= 0.06)
        f_ids = np.flatnonzero(floor_mask)
        if len(f_ids) < 8:
            continue
        rel = cent_loc[f_ids, :2] - obb_c
        u = np.abs(rel @ ax_x)
        v = np.abs(rel @ ax_y)
        in_shadow = (u <= 0.5 * obb_w + 0.08) & (v <= 0.5 * obb_h + 0.08)
        in_ring = ((u <= 0.5 * obb_w + 0.45) & (v <= 0.5 * obb_h + 0.45)
                   & ~((u <= 0.5 * obb_w + 0.12) & (v <= 0.5 * obb_h + 0.12)))
        if not in_shadow.any() or not in_ring.any():
            continue
        sh_mask = np.zeros((h, w), np.uint8)
        rf_mask = np.zeros((h, w), np.uint8)
        for fi in f_ids[in_shadow]:
            cv2.fillPoly(sh_mask, [uv_px[fi]], 1)
        for fi in f_ids[in_ring]:
            cv2.fillPoly(rf_mask, [uv_px[fi]], 1)
        sh_bool = sh_mask > 0
        rf_bool = (rf_mask > 0) & ~sh_bool
        if int(sh_bool.sum()) < 20 or int(rf_bool.sum()) < 40:
            continue
        # Normalized convolution restricted to floor charts so dark adjacent charts/gutters
        # never bleed into y_low near UV seams.
        valid_floor = (sh_bool | rf_bool).astype(np.float32)
        num = cv2.GaussianBlur(lum * valid_floor, (0, 0), sigmaX=sigma_low)
        den = cv2.GaussianBlur(valid_floor, (0, 0), sigmaX=sigma_low)
        y_low = np.where(den > 1e-4, num / np.maximum(den, 1e-4), lum)

        # Match each shadow pixel only against surrounding ring pixels of the same floor
        # material (similar normalized RGB chromaticity), preventing false brightening on
        # multi-material floors (e.g. a light rug bordering dark charcoal carpet).
        chroma = lin / np.maximum(lin.sum(axis=-1, keepdims=True), 1e-4)
        rf_ys, rf_xs = np.nonzero(rf_bool)
        step_r = max(1, len(rf_ys) // 512)
        c_ring = chroma[rf_ys[::step_r], rf_xs[::step_r]]
        y_ring = lum[rf_ys[::step_r], rf_xs[::step_r]]
        sh_ys, sh_xs = np.nonzero(sh_bool)
        y_ref_map = np.zeros((h, w), np.float32)
        chunk = 4096
        for start in range(0, len(sh_ys), chunk):
            cy = sh_ys[start:start + chunk]
            cx = sh_xs[start:start + chunk]
            c_sh = chroma[cy, cx]
            dist = np.abs(c_sh[:, None, :] - c_ring[None, :, :]).sum(axis=-1)
            matched = dist <= 0.06
            counts = matched.sum(axis=1)
            good = counts >= 8
            if good.any():
                # Masked 40th percentile via sorted ring luminances (vectorized, conservative).
                order = np.argsort(y_ring)
                y_sorted = y_ring[order]
                m_sorted = matched[good][:, order]
                ranks = np.maximum(0, (counts[good] * 0.40).astype(int))
                csum = np.cumsum(m_sorted, axis=1)
                pick_col = np.argmax(csum > ranks[:, None], axis=1)
                y_ref_map[cy[good], cx[good]] = y_sorted[pick_col]

        darker = sh_bool & (y_ref_map > 0.03) & (y_low < 0.94 * y_ref_map)
        if not darker.any():
            continue
        raw_gain = np.where(darker, np.clip(y_ref_map / np.maximum(y_low, 0.04), 1.0, 2.5), 1.0).astype(np.float32)
        # Strictly zero-at-boundary feathering: blur(sh_mask) is ~0.5 on the outer edge, so
        # remapping [0.5, 1.0] -> [0.0, 1.0] guarantees C1-smooth zero step at triangle boundaries.
        blurred_m = cv2.GaussianBlur(sh_mask.astype(np.float32), (0, 0), sigmaX=sigma_edge)
        alpha = np.clip((blurred_m - 0.5) * 2.0, 0.0, 1.0) * sh_bool
        gain = 1.0 + alpha * (raw_gain - 1.0)
        lin = np.clip(lin * gain[..., None], 0.0, 1.0)
        lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
        healed_px += int((darker & (alpha > 0.05)).sum())

    if healed_px == 0:
        return 0
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.4) - 0.055)
    out_img = np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(out_img, mode="RGB").save(buf, format="PNG")
    new_bv = append_bytes(out_doc, out_binary, buf.getvalue())
    out_doc["images"][img_idx]["bufferView"] = new_bv
    out_doc["images"][img_idx]["mimeType"] = "image/png"
    return healed_px


def _heal_floor_under_part(shell_node, upgraded_tris_capture, capture_to_gltf):
    """Build a small flat floor patch directly beneath a floor-standing upgraded part."""
    basis = _up_basis(capture_to_gltf)
    up_local = _to_local(upgraded_tris_capture.reshape(-1, 3), basis)
    z_floor = float(up_local[:, 2].min())
    xy = up_local[:, :2]
    obb_center, obb_w, obb_h, ax_x, ax_y = _fit_obb_2d(xy)

    # Check whether RoomShell already has continuous floor geometry across the footprint
    # (e.g. from convex envelope sealing); if so, tuck the safety backstop 15 mm beneath it
    # so existing high-res textured carpet/floor shows cleanly without Z-fighting.
    top_offset = 0.002
    if shell_node is not None and len(shell_node.triangles):
        sh_cent = _to_local(shell_node.triangles.mean(axis=1), basis)
        near_fl = sh_cent[np.abs(sh_cent[:, 2] - z_floor) <= 0.05]
        if len(near_fl) >= 16:
            rel = near_fl[:, :2] - obb_center
            u = rel @ ax_x
            v = rel @ ax_y
            hw, hh = 0.5 * obb_w, 0.5 * obb_h
            in_fp = (np.abs(u) <= hw) & (np.abs(v) <= hh)
            if int(in_fp.sum()) >= 12:
                gu = np.clip(((u[in_fp] + hw) / max(obb_w, 1e-6) * 4).astype(int), 0, 3)
                gv = np.clip(((v[in_fp] + hh) / max(obb_h, 1e-6) * 4).astype(int), 0, 3)
                if len(set(zip(gu.tolist(), gv.tolist()))) >= 12:
                    top_offset = 0.015

    # Expand footprint slightly by 6 cm to seal scan seams around pedestal/legs.
    patch_local = _make_box_local(
        obb_center, obb_w + 0.12, obb_h + 0.12, ax_x, ax_y,
        z_floor - 0.025, z_floor - top_offset,
    )
    # Keep only the top two upward-facing triangles so it adds 2 clean walkable faces
    top_tris = patch_local[2:4]
    return _to_world(top_tris, basis)


def _seal_carved_shell_holes(out_doc, out_binary, shell_node, upgraded_part_infos, capture_to_gltf):
    """Seal open boundary-edge holes left in RoomShell behind upgraded full-3D parts.

    Welds UV-seam-split vertices on RoomShell primitive 0, traces open boundary loops inside
    each upgraded part's expanded bounding box, and seals each loop with a color-matched fan
    using colors sampled directly from RoomShell's own 4K baseColor atlas along the boundary
    vertices. Zero triangles can ever protrude outside the actual hole boundary.
    """
    if not upgraded_part_infos or shell_node is None:
        return 0
    tf = np.asarray(capture_to_gltf, float)
    inv_tf = np.linalg.inv(tf)
    shell_mesh_idx = out_doc["nodes"][shell_node.index]["mesh"]
    prims = out_doc["meshes"][shell_mesh_idx]["primitives"]
    if not prims or prims[0].get("mode", 4) != 4 or "POSITION" not in prims[0].get("attributes", {}):
        return 0
    prim0 = prims[0]

    # Compute RoomShell world transform.
    world_mats = {}

    def _walk(idx, parent):
        w = parent @ _transform(out_doc["nodes"][idx])
        world_mats[idx] = w
        for ch in out_doc["nodes"][idx].get("children", []):
            _walk(ch, w)

    for root in out_doc["scenes"][out_doc.get("scene", 0)].get("nodes", []):
        _walk(root, np.eye(4))
    shell_world = world_mats.get(shell_node.index, np.eye(4))
    shell_to_cap = inv_tf @ shell_world
    shell_tf = tf if np.allclose(shell_world, np.eye(4)) else np.linalg.inv(shell_world) @ tf

    pos_local = _candidate_array(out_doc, out_binary, prim0["attributes"]["POSITION"])
    pos_cap = pos_local @ shell_to_cap[:3, :3].T + shell_to_cap[:3, 3]
    if "indices" in prim0:
        faces = _candidate_array(out_doc, out_binary, prim0["indices"]).ravel().astype(np.int64).reshape(-1, 3)
    else:
        faces = np.arange(len(pos_cap), dtype=np.int64).reshape(-1, 3)
    if len(faces) < 16:
        return 0

    # Sample RoomShell baseColor atlas at each original vertex's UV (fallback: warm neutral).
    vert_rgb = np.full((len(pos_cap), 3), (170, 162, 146), dtype=np.uint8)
    mat_idx = prim0.get("material")
    if mat_idx is not None and "TEXCOORD_0" in prim0.get("attributes", {}):
        pbr = out_doc.get("materials", [])[mat_idx].get("pbrMetallicRoughness", {})
        tex_info = pbr.get("baseColorTexture")
        if tex_info is not None:
            img_idx = out_doc["textures"][tex_info["index"]]["source"]
            img_meta = out_doc["images"][img_idx]
            if "bufferView" in img_meta:
                from io import BytesIO
                bv = out_doc["bufferViews"][img_meta["bufferView"]]
                raw_img = bytes(out_binary[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
                atlas = np.asarray(Image.open(BytesIO(raw_img)).convert("RGB"))
                ah, aw = atlas.shape[:2]
                uvs = _candidate_array(out_doc, out_binary, prim0["attributes"]["TEXCOORD_0"])
                px = np.clip(np.rint(uvs[:, 0] * (aw - 1)).astype(int), 0, aw - 1)
                py = np.clip(np.rint(uvs[:, 1] * (ah - 1)).astype(int), 0, ah - 1)
                vert_rgb = atlas[py, px]

    # Weld vertices by 0.5 mm quantized 3D position so xatlas UV seam splits don't look like holes.
    q = np.rint(pos_cap * 2000.0).astype(np.int64)
    _, inv_idx = np.unique(q, axis=0, return_inverse=True)
    n_welded = int(inv_idx.max()) + 1
    wpos = np.zeros((n_welded, 3), float)
    wpos[inv_idx] = pos_cap
    wrgb = np.zeros((n_welded, 3), np.uint8)
    wrgb[inv_idx] = vert_rgb
    wf = inv_idx[faces]

    all_e = np.vstack([wf[:, [0, 1]], wf[:, [1, 2]], wf[:, [2, 0]]])
    u = np.minimum(all_e[:, 0], all_e[:, 1])
    v = np.maximum(all_e[:, 0], all_e[:, 1])
    keys = u * (n_welded + 1) + v
    _, idx_first, counts = np.unique(keys, return_index=True, return_counts=True)
    bnd_e = all_e[idx_first[counts == 1]]
    if not len(bnd_e):
        return 0
    mid = 0.5 * (wpos[bnd_e[:, 0]] + wpos[bnd_e[:, 1]])

    fan_tris = []
    fan_cols = []
    for cand_tris, eye_w in upgraded_part_infos:
        p_lo, p_hi = cand_tris.min(axis=(0, 1)), cand_tris.max(axis=(0, 1))
        near = ((mid >= p_lo - 0.35) & (mid <= p_hi + 0.35)).all(axis=1)
        near_e = bnd_e[near]
        if len(near_e) < 4:
            continue
        adj = {}
        for a, b in near_e:
            a, b = int(a), int(b)
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        visited = set()
        for start in list(adj):
            if start in visited:
                continue
            loop = [start]
            visited.add(start)
            cur = start
            while True:
                nxts = [x for x in adj.get(cur, []) if x not in visited]
                if not nxts:
                    break
                cur = nxts[0]
                visited.add(cur)
                loop.append(cur)
            if len(loop) < 4:
                continue
            # Only seal genuine closed (or nearly closed) loops — skip open outer room rims.
            if loop[0] not in adj.get(loop[-1], []) and float(np.linalg.norm(wpos[loop[0]] - wpos[loop[-1]])) > 0.35:
                continue
            pts = wpos[loop]
            cent = pts.mean(axis=0)
            if eye_w is not None:
                vdir = cent - eye_w
                vnorm = float(np.linalg.norm(vdir))
                if vnorm > 1e-6:
                    cent = cent + 0.06 * (vdir / vnorm)
            loop_rgb = wrgb[loop].astype(float)
            # Filter out dark black pixels (e.g. old piano edge) when computing the hole fill color.
            lum = loop_rgb.mean(axis=1)
            bright = loop_rgb[lum >= max(45.0, float(np.percentile(lum, 50)))]
            center_col = np.median(bright, axis=0) if len(bright) else np.median(loop_rgb, axis=0)
            for i in range(len(loop)):
                j = (i + 1) % len(loop)
                p0, p1 = pts[i], pts[j]
                tri = np.array([p0, p1, cent])
                if eye_w is not None:
                    n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
                    if float(np.dot(n, eye_w - cent)) < 0.0:
                        tri = tri[[0, 2, 1]]
                # Blend local boundary edge color with bright wall median so wall/rug zones match locally.
                edge_c = 0.5 * (loop_rgb[i] + loop_rgb[j])
                tri_c = 0.65 * edge_c + 0.35 * center_col if edge_c.mean() >= 65.0 else center_col
                fan_tris.append(tri)
                fan_cols.append(tuple(int(np.rint(np.clip(x, 0, 255))) for x in tri_c))

    if not fan_tris:
        return 0
    fan_arr = np.asarray(fan_tris, float)
    shell_mat = _vertex_color_material(out_doc, prim0.get("material"))
    pos_b, norm_b, col_b, idx_b, _ = _triangles_to_gltf_buffers(
        fan_arr, fan_cols, shell_tf, pivot_gltf=np.zeros(3)
    )
    prim = _append_primitive(out_doc, out_binary, pos_b, norm_b, col_b, idx_b, shell_mat)
    out_doc["meshes"][shell_mesh_idx]["primitives"].append(prim)
    return int(len(fan_arr))


def _sample_floor_color(patch_tris, shell_node, obs_views, fallback=(165, 148, 126)):
    """Project a five-centimetre band around the rectangular patch onto registered RGB-D."""
    corners = np.vstack((patch_tris[0], patch_tris[1, 2]))
    edges = np.roll(corners, -1, axis=0) - corners
    outward = _unit_vectors(np.cross(edges, np.cross(edges[0], edges[1])))
    outer = corners + .05 * (outward + np.roll(outward, 1, axis=0))
    following = np.roll(corners, -1, axis=0)
    outer_following = np.roll(outer, -1, axis=0)
    ring = np.concatenate((np.stack((corners, following, outer_following), axis=1),
                           np.stack((corners, outer_following, outer), axis=1)))
    ring_node = replace(shell_node, triangles=ring)
    samples = []
    for _, obs in obs_views:
        depth, face, _ = project_scene([ring_node], obs.k, obs.world_to_cam, obs.depth_m.shape)
        valid = (face >= 0) & (obs.depth_m > 0) & (np.abs(depth - obs.depth_m) <= .10)
        if valid.any():
            samples.append(obs.rgb[valid])
    if not samples:
        return fallback
    return tuple(int(round(c)) for c in np.median(np.concatenate(samples), axis=0))


def _vertex_color_material(doc, preferred_idx):
    """Return preferred_idx if untextured, else reuse/create a matte vertex-color material."""
    materials = doc.setdefault("materials", [])
    if preferred_idx is not None and 0 <= preferred_idx < len(materials):
        pbr = materials[preferred_idx].get("pbrMetallicRoughness", {})
        if "baseColorTexture" not in pbr:
            return preferred_idx
    for idx, mat in enumerate(materials):
        if mat.get("name") == "ScenonVertexColor":
            return idx
    materials.append(dict(
        name="ScenonVertexColor",
        pbrMetallicRoughness=dict(baseColorFactor=[1.0, 1.0, 1.0, 1.0], metallicFactor=0.0, roughnessFactor=0.82),
        doubleSided=True,
    ))
    return len(materials) - 1


def _append_primitive(doc, binary, pos, norm, col, idx, material_idx):
    p_acc = append_array(doc, binary, pos, "VEC3", 5126, 34962)
    doc["accessors"][p_acc]["min"] = pos.min(axis=0).tolist()
    doc["accessors"][p_acc]["max"] = pos.max(axis=0).tolist()
    n_acc = append_array(doc, binary, norm, "VEC3", 5126, 34962)
    c_acc = append_array(doc, binary, col, "VEC4", 5126, 34962)
    i_acc = append_array(doc, binary, idx, "SCALAR", 5125, 34963)
    prim = dict(attributes=dict(POSITION=p_acc, NORMAL=n_acc, COLOR_0=c_acc), indices=i_acc)
    if material_idx is not None:
        prim["material"] = material_idx
    return prim


def _base_color_image_indices(src):
    """Return source image indices referenced exclusively as baseColorTexture."""
    base_imgs, other_imgs = set(), set()
    textures = src.get("textures", [])

    def _tex_img(tex_idx):
        if tex_idx is None or not (0 <= tex_idx < len(textures)):
            return None
        tex = textures[tex_idx]
        if "source" in tex:
            return tex["source"]
        for ext in tex.get("extensions", {}).values():
            if isinstance(ext, dict) and "source" in ext:
                return ext["source"]
        return None

    for mat in src.get("materials", []):
        pbr = mat.get("pbrMetallicRoughness", {})
        bc = pbr.get("baseColorTexture")
        if isinstance(bc, dict) and "index" in bc:
            img = _tex_img(bc["index"])
            if img is not None:
                base_imgs.add(img)
        for tex_key in ("metallicRoughnessTexture",):
            ti = pbr.get(tex_key)
            if isinstance(ti, dict) and "index" in ti:
                img = _tex_img(ti["index"])
                if img is not None:
                    other_imgs.add(img)
        for tex_key in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            ti = mat.get(tex_key)
            if isinstance(ti, dict) and "index" in ti:
                img = _tex_img(ti["index"])
                if img is not None:
                    other_imgs.add(img)
    return base_imgs - other_imgs


def _compute_scene_lighting_gain(src, src_bin, candidate, v1_nodes, target_idx, obs_views):
    """Estimate a gentle linear-RGB ambient gain harmonizing an external PBR albedo to the real room."""
    bc_imgs = _base_color_image_indices(src)
    if not bc_imgs or not obs_views:
        return None
    from io import BytesIO

    src_samples = []
    for img_idx in sorted(bc_imgs):
        im_meta = src.get("images", [])[img_idx]
        if "bufferView" not in im_meta:
            continue
        bv = src["bufferViews"][im_meta["bufferView"]]
        start = bv.get("byteOffset", 0)
        raw = bytes(src_bin[start:start + bv["byteLength"]])
        rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
        step = max(1, min(rgb.shape[0], rgb.shape[1]) // 64)
        sub = rgb[::step, ::step].reshape(-1, 3)
        lin = srgb_to_linear(sub)
        lum = 0.2126 * lin[:, 0] + 0.7152 * lin[:, 1] + 0.0722 * lin[:, 2]
        valid = lum > 0.02
        if valid.any():
            src_samples.append(lin[valid])
    if not src_samples:
        return None
    src_lin = np.median(np.vstack(src_samples), axis=0)

    test_nodes = list(v1_nodes)
    orig = v1_nodes[target_idx]
    test_nodes[target_idx] = replace(orig, triangles=candidate.triangles)
    real_samples = []
    for _, obs in obs_views[:4]:
        depth, face, owners = project_scene(test_nodes, obs.k, obs.world_to_cam, obs.depth_m.shape)
        hit = face >= 0
        is_part = np.zeros(face.shape, bool)
        is_part[hit] = owners[face[hit]] == target_idx
        z = obs.depth_m
        agree = is_part & (z > 0) & (np.abs(z - depth) <= 0.10)
        if int(agree.sum()) >= 32:
            real_samples.append(srgb_to_linear(obs.rgb[agree]))
    if not real_samples:
        return None
    real_lin = np.median(np.vstack(real_samples), axis=0)
    raw_gain = np.clip(real_lin / np.maximum(src_lin, 0.03), 0.72, 1.38)
    return (1.0 + 0.65 * (raw_gain - 1.0)).astype(np.float32)


def _copy_candidate_materials(src, src_bin, dst, dst_bin, *, max_texture_size=None, base_color_gain=None):
    """Return a material importer with one resource map per source GLB."""
    bc_imgs = _base_color_image_indices(src) if base_color_gain is not None else set()

    def declare_extensions(obj):
        for name in obj.get("extensions", {}):
            for key in ("extensionsUsed", "extensionsRequired"):
                if name in src.get(key, []) and name not in dst.setdefault(key, []):
                    dst[key].append(name)

    @cache
    def resource(kind, index):
        obj = copy.deepcopy(src[kind][index])
        declare_extensions(obj)
        if kind == "images" and "bufferView" in obj:
            view = src["bufferViews"][obj["bufferView"]]
            start = view.get("byteOffset", 0)
            raw_bytes = bytes(src_bin[start:start + view["byteLength"]])
            need_tint = base_color_gain is not None and index in bc_imgs
            need_resize = max_texture_size is not None and max_texture_size > 0
            if need_tint or need_resize:
                from io import BytesIO
                pil = Image.open(BytesIO(raw_bytes))
                changed = False
                if need_resize and max(pil.size) > max_texture_size:
                    scale = max_texture_size / float(max(pil.size))
                    nw = max(1, int(round(pil.size[0] * scale)))
                    nh = max(1, int(round(pil.size[1] * scale)))
                    pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
                    changed = True
                if need_tint:
                    has_alpha = pil.mode in ("RGBA", "LA")
                    rgba = np.asarray(pil.convert("RGBA" if has_alpha else "RGB"))
                    lin = srgb_to_linear(rgba[..., :3]).astype(np.float32)
                    lin = np.clip(lin * base_color_gain[None, None, :], 0.0, 1.0)
                    srgb = np.where(lin <= 0.0031308, 12.92 * lin,
                                    1.055 * np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.4) - 0.055)
                    out_rgb = np.rint(np.clip(srgb, 0.0, 1.0) * 255.0).astype(np.uint8)
                    if has_alpha:
                        out_arr = np.dstack((out_rgb, rgba[..., 3]))
                        pil = Image.fromarray(out_arr, mode="RGBA")
                    else:
                        pil = Image.fromarray(out_rgb, mode="RGB")
                    changed = True
                if changed:
                    buf = BytesIO()
                    pil.save(buf, format="PNG")
                    raw_bytes = buf.getvalue()
                    obj["mimeType"] = "image/png"
            obj["bufferView"] = append_bytes(dst, dst_bin, raw_bytes)
        elif kind == "textures":
            for source in (obj, *obj.get("extensions", {}).values()):
                if "source" in source:
                    source["source"] = resource("images", source["source"])
            if "sampler" in obj:
                obj["sampler"] = resource("samplers", obj["sampler"])
        elif kind == "materials":
            remap_texture_info(obj)
        entries = dst.setdefault(kind, [])
        entries.append(obj)
        return len(entries) - 1

    def remap_texture_info(obj):
        declare_extensions(obj)
        for key, value in obj.items():
            if key == "extras" or not isinstance(value, dict):
                continue
            if key.endswith("Texture") and "index" in value:
                value["index"] = resource("textures", value["index"])
            remap_texture_info(value)

    return lambda index: resource("materials", index)


def _unit_vectors(values, fallback=(0., 1., 0.)):
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    unit = values / np.where(lengths > 0, lengths, 1.)
    unit[lengths[:, 0] == 0] = fallback
    return unit


def _merge_candidate(doc, binary, candidate, pivot, orig_mat, *, max_texture_size=None,
                     match_scene_lighting=False, v1_nodes=None, target_idx=None, obs_views=None):
    src, src_bin = load_glb(Path(candidate.metadata["source_glb"]))
    alignment = np.array(candidate.metadata["alignment"]["M_gltf"])
    alignment[:3, 3] -= pivot
    gain = None
    if match_scene_lighting and v1_nodes is not None and target_idx is not None and obs_views:
        gain = _compute_scene_lighting_gain(src, src_bin, candidate, v1_nodes, target_idx, obs_views)
    import_material = _copy_candidate_materials(
        src, src_bin, doc, binary, max_texture_size=max_texture_size, base_color_gain=gain
    )
    primitives = []
    for world, source, positions, faces in _candidate_primitives(src, src_bin):
        transform = alignment @ world
        linear = transform[:3, :3]
        determinant = np.linalg.det(linear)
        mirrored = determinant < 0
        if mirrored:
            faces = faces[:, [0, 2, 1]]
        attributes = {"POSITION": positions @ linear.T + transform[:3, 3]}
        for name, index in source["attributes"].items():
            if name == "NORMAL":
                normals = _candidate_array(src, src_bin, index)
                if determinant:
                    normals = normals @ np.linalg.inv(linear)
                else:
                    # For zero scale the cofactor matrix still maps oriented surface areas.
                    cofactors = np.cross(linear[[1, 2, 0]], linear[[2, 0, 1]])
                    normals = normals @ cofactors.T
                attributes[name] = _unit_vectors(normals)
            elif name == "TANGENT":
                tangent = _candidate_array(src, src_bin, index)
                xyz = _unit_vectors(tangent[:, :3] @ linear.T, fallback=(1., 0., 0.))
                attributes[name] = np.column_stack((xyz, -tangent[:, 3] if mirrored else tangent[:, 3]))
            elif name.startswith(("TEXCOORD_", "COLOR_")):
                attributes[name] = _candidate_array(src, src_bin, index)
        if "NORMAL" not in attributes:
            # Discontinuous face normals require a separate vertex at each corner.
            attributes = {k: v[faces.ravel()] for k, v in attributes.items()}
            a, b, c = attributes["POSITION"].reshape(-1, 3, 3).transpose(1, 0, 2)
            attributes["NORMAL"] = np.repeat(_unit_vectors(np.cross(b - a, c - a)), 3, axis=0)
            faces = np.arange(faces.size)
        prim = dict(attributes={}, mode=4)
        for name, values in attributes.items():
            values = values.astype("<f4", copy=False)
            index = append_array(doc, binary, values, f"VEC{values.shape[1]}", 5126, 34962)
            prim["attributes"][name] = index
            if name == "POSITION":
                doc["accessors"][index].update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
        prim["indices"] = append_array(doc, binary, faces.ravel().astype("<u4"), "SCALAR", 5125, 34963)
        if "material" in source:
            prim["material"] = import_material(source["material"])
        elif "COLOR_0" in attributes:
            prim["material"] = _vertex_color_material(doc, orig_mat)
        primitives.append(prim)
    return primitives
