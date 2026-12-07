"""Layer-1 deterministic room auditor: plane peeling, 3D object proposals, and defect scoring.

Scans a frozen Scenon mesh + calibrated CaptureSource in ~2-3s ($0, zero ML) to discover
movable interior object proposals, compute geometric completeness/roughness metrics, locate
interior seed click coordinates (fit_stamp, x, y) for 1-click SAM2 segmentation, and render
a numbered visual overview contact sheet ready for human review or Layer-2 VLM worth-triage.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from scenon.core.capture import CaptureSource
from scenon.core.reconstruct import depth_buffer


def _up_basis(capture_to_gltf: np.ndarray) -> np.ndarray:
    """Return 3x3 orthonormal rows (u, v, up) in capture-world coordinates."""
    tf = np.asarray(capture_to_gltf, float)
    up = np.linalg.inv(tf)[:3, 1]
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    ref = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, up)
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(up, u)
    return np.vstack((u, v, up))


def _fit_dominant_plane(centroids: np.ndarray, normals: np.ndarray, areas: np.ndarray,
                        mask: np.ndarray, *, dist_tol: float = 0.09, normal_cos: float = 0.90,
                        seed: int = 17) -> tuple[np.ndarray, float, np.ndarray, float] | None:
    """Find the largest-area plane among masked faces via deterministic RANSAC + weighted PCA."""
    ids = np.flatnonzero(mask)
    if len(ids) < 12:
        return None
    rng = np.random.default_rng(seed)
    c_m, n_m, a_m = centroids[ids], normals[ids], areas[ids]
    trials = min(140, len(ids))
    picks = rng.choice(len(ids), size=trials, replace=False)
    best_area = 0.0
    best_in = None
    best_n = None
    for p in picks:
        n0 = n_m[p]
        d0 = float(c_m[p] @ n0)
        inliers = (np.abs(c_m @ n0 - d0) <= dist_tol) & (np.abs(n_m @ n0) >= normal_cos)
        a_sum = float(a_m[inliers].sum())
        if a_sum > best_area:
            best_area = a_sum
            best_in = inliers
            best_n = n0
    if best_in is None or best_area <= 0.0:
        return None
    w = a_m[best_in]
    pts = c_m[best_in]
    mu = (pts * w[:, None]).sum(axis=0) / max(float(w.sum()), 1e-12)
    diff = pts - mu
    _, eigvecs = np.linalg.eigh((diff.T * w) @ diff)
    n_ref = eigvecs[:, 0]
    if float(n_ref @ best_n) < 0:
        n_ref = -n_ref
    d_ref = float(n_ref @ mu)
    full_in = (np.abs(centroids @ n_ref - d_ref) <= dist_tol) & (np.abs(normals @ n_ref) >= normal_cos)
    return n_ref, d_ref, full_in, float(areas[full_in & mask].sum())


def _strip_envelope_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    basis: np.ndarray,
    *,
    max_wall_planes: int = 6,
    visible_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float, dict]:
    """Identify architectural envelope faces (floor, ceiling, dominant vertical walls).

    Fits the true 3D floor/ceiling planes (handling up to ~25 deg camera/world tilt on
    monocular SfM captures) before peeling vertical room walls.
    """
    tris = vertices[faces]
    fn = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    areas = 0.5 * np.linalg.norm(fn, axis=1)
    unit_n = fn / np.maximum(2.0 * areas[:, None], 1e-12)
    cents = tris.mean(axis=1)
    cents_loc = cents @ basis.T
    nz = np.abs(unit_n @ basis[2])

    obs_sel = (np.ones(len(faces), dtype=bool)
               if visible_mask is None or not visible_mask.any()
               else np.asarray(visible_mask, dtype=bool))
    z_med = float(np.median(cents_loc[obs_sel, 2]))
    floor_cand = obs_sel & (nz >= 0.72) & (areas > 1e-6) & (cents_loc[:, 2] <= z_med + 0.15)
    floor_fit = _fit_dominant_plane(cents, unit_n, areas, floor_cand, dist_tol=0.10, normal_cos=0.92, seed=17)

    up_vec = basis[2].copy()
    envelope = np.zeros(len(faces), dtype=bool)
    if floor_fit is not None and floor_fit[3] >= 1.0:
        n_fl, d_fl, _, _ = floor_fit
        if float(n_fl @ basis[2]) < 0:
            n_fl, d_fl = -n_fl, -d_fl
        up_vec = n_fl
        ref_x = np.array([1.0, 0.0, 0.0]) if abs(up_vec[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(ref_x, up_vec)
        u_ax /= max(float(np.linalg.norm(u_ax)), 1e-12)
        v_ax = np.cross(up_vec, u_ax)
        local_basis = np.vstack((u_ax, v_ax, up_vec))
        cents_loc = cents @ local_basis.T
        nz = np.abs(unit_n @ up_vec)
        z_floor = float(d_fl)
        # Strip floor slab + tiny bevel lip (10cm) that connects watertight Poisson furniture bases.
        envelope |= (nz >= 0.75) & (np.abs(cents_loc[:, 2] - z_floor) <= 0.10)
        envelope |= cents_loc[:, 2] <= (z_floor + 0.045)
    else:
        local_basis = basis
        horiz = obs_sel & (nz >= 0.82) & (areas > 1e-6)
        z_floor = float(np.percentile(cents_loc[horiz, 2], 2)) if horiz.any() else float(np.percentile(cents_loc[obs_sel, 2], 2))
        envelope |= (nz >= 0.82) & (np.abs(cents_loc[:, 2] - z_floor) <= 0.08)
        envelope |= cents_loc[:, 2] <= (z_floor + 0.025)

    ceil_cand = obs_sel & (~envelope) & (nz >= 0.75) & (areas > 1e-6) & (cents_loc[:, 2] >= z_floor + 1.4)
    ceil_fit = _fit_dominant_plane(cents, unit_n, areas, ceil_cand, dist_tol=0.12, normal_cos=0.90, seed=29)
    if ceil_fit is not None and ceil_fit[3] >= 1.0:
        n_cl, d_cl, _, _ = ceil_fit
        if float(n_cl @ up_vec) < 0:
            n_cl, d_cl = -n_cl, -d_cl
        z_ceil = float(d_cl)
        envelope |= (np.abs(unit_n @ n_cl) >= 0.78) & (np.abs(cents @ n_cl - d_cl) <= 0.14)
        envelope |= (cents @ n_cl) >= (d_cl - 0.09)
    else:
        horiz = obs_sel & (nz >= 0.82) & (areas > 1e-6)
        z_ceil = float(np.percentile(cents_loc[horiz, 2], 98)) if horiz.any() else float(np.percentile(cents_loc[obs_sel, 2], 98))
        envelope |= (nz >= 0.82) & (np.abs(cents_loc[:, 2] - z_ceil) <= 0.12)
        envelope |= cents_loc[:, 2] >= (z_ceil - 0.08)

    # Peel up to max_wall_planes dominant vertical wall planes via deterministic RANSAC.
    vert_n_loc = unit_n @ local_basis.T
    vert_mask = obs_sel & (~envelope) & (np.abs(vert_n_loc[:, 2]) < 0.35) & (areas > 1e-5)
    wall_planes = 0
    rng = np.random.default_rng(17)
    room_xy_span = max(float(np.ptp(cents_loc[obs_sel, 0])), float(np.ptp(cents_loc[obs_sel, 1])), 1.0)
    min_wall_area = max(1.2, 0.10 * room_xy_span * max(z_ceil - z_floor, 1.5))

    for _ in range(max_wall_planes):
        cand_ids = np.flatnonzero(vert_mask)
        if len(cand_ids) < 25:
            break
        cand_xy = cents_loc[cand_ids, :2]
        cand_nxy = vert_n_loc[cand_ids, :2]
        cand_nxy_len = np.linalg.norm(cand_nxy, axis=1, keepdims=True)
        good_n = (cand_nxy_len[:, 0] > 0.5)
        if int(good_n.sum()) < 25:
            break
        cand_ids = cand_ids[good_n]
        cand_xy = cand_xy[good_n]
        cand_nxy = cand_nxy[good_n] / cand_nxy_len[good_n]
        cand_a = areas[cand_ids]

        trials = min(160, len(cand_ids))
        picks = rng.choice(len(cand_ids), size=trials, replace=False)
        best_area = 0.0
        best_inliers = None
        for p in picks:
            n2 = cand_nxy[p]
            d0 = float(cand_xy[p] @ n2)
            # Coplanar & parallel vertical triangles within 9cm of wall plane.
            inliers = (np.abs(cand_xy @ n2 - d0) <= 0.09) & (np.abs(cand_nxy @ n2) >= 0.85)
            a_sum = float(cand_a[inliers].sum())
            if a_sum > best_area:
                best_area = a_sum
                best_inliers = inliers
        if best_inliers is None or best_area < min_wall_area:
            break
        wall_ids = cand_ids[best_inliers]
        envelope[wall_ids] = True
        vert_mask[wall_ids] = False
        wall_planes += 1

    # Strip tiny baseboard/window-frame scraps tightly hugging stripped walls.
    stats = dict(
        z_floor=round(z_floor, 4),
        z_ceil=round(z_ceil, 4),
        room_height_m=round(max(0.0, z_ceil - z_floor), 4),
        envelope_faces=int(envelope.sum()),
        interior_faces=int((~envelope).sum()),
        wall_planes_peeled=wall_planes,
    )
    return envelope, z_floor, z_ceil, stats


def _cluster_interior_faces(vertices: np.ndarray, faces: np.ndarray, interior_ids: np.ndarray) -> list[np.ndarray]:
    """Group interior faces into 3D connected components via shared vertices."""
    if not len(interior_ids):
        return []
    sub_faces = faces[interior_ids]
    n_f = len(sub_faces)
    # Build face-to-vertex incidence sparse matrix -> face-to-face adjacency via M @ M.T.
    rows = np.repeat(np.arange(n_f, dtype=np.int32), 3)
    cols = sub_faces.ravel().astype(np.int32)
    n_v = int(vertices.shape[0])
    inc = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_f, n_v))
    adj = inc @ inc.T
    n_comp, labels = connected_components(adj, directed=False)
    groups: list[np.ndarray] = []
    for c in range(n_comp):
        members = interior_ids[labels == c]
        if len(members) >= 12:
            groups.append(members)
    return groups


def _interior_seed_pixel(mask: np.ndarray) -> tuple[int, int]:
    """Return the deepest interior pixel (maximum distance-transform) inside a binary 2D mask."""
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return int(x), int(y)


def _save_audit_overview(
    source: CaptureSource,
    proposals: list[dict],
    sampled_views: list[tuple[float, object]],
    proj_cache: dict[float, tuple[np.ndarray, np.ndarray]],
    face_to_prop: np.ndarray,
    out_png: Path,
):
    """Render a compact 2x2 numbered overview contact sheet + per-proposal crop strip."""
    if not sampled_views:
        return
    # Greedily select up to 4 views covering the maximum number of distinct top proposals.
    view_covers = []
    for stamp, obs in sampled_views:
        _, owner = proj_cache[stamp]
        hit = owner >= 0
        pids = set(np.unique(face_to_prop[owner[hit]]).tolist()) - {-1}
        view_covers.append((stamp, obs, pids))

    chosen = []
    covered: set[int] = set()
    remaining = list(view_covers)
    while len(chosen) < min(4, len(view_covers)) and remaining:
        best = max(remaining, key=lambda item: (len(item[2] - covered), len(item[2])))
        chosen.append(best)
        covered |= best[2]
        remaining.remove(best)

    palette = [
        (255, 195, 40), (65, 225, 140), (75, 185, 255), (255, 105, 145),
        (195, 130, 255), (255, 140, 55), (105, 240, 235), (235, 235, 90),
    ]
    tiles = []
    for stamp, obs, pids in chosen:
        im = Image.fromarray(obs.rgb.copy())
        draw = ImageDraw.Draw(im)
        _, owner = proj_cache[stamp]
        for prop in proposals:
            pid = prop["id"]
            if pid not in pids:
                continue
            mask = (owner >= 0) & (face_to_prop[np.maximum(owner, 0)] == pid)
            if int(mask.sum()) < 80:
                continue
            ys, xs = np.nonzero(mask)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            col = palette[(pid - 1) % len(palette)]
            draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
            label = f"#{pid}"
            draw.rectangle([x0, max(0, y0 - 16), x0 + 28, max(16, y0)], fill=col)
            draw.text((x0 + 3, max(1, y0 - 15)), label, fill=(15, 18, 24))
            if abs(prop["fit_stamp"] - stamp) < 1e-6:
                sx, sy = prop["seed_xy"]
                draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 45, 45), outline=(255, 255, 255))
        draw.rectangle([0, 0, 150, 20], fill=(18, 22, 30))
        draw.text((5, 3), f"fit t={stamp:.2f}s", fill=(235, 240, 250))
        tiles.append(im)

    tw, th = tiles[0].size
    cols = 2 if len(tiles) > 1 else 1
    rows = (len(tiles) + cols - 1) // cols
    grid_w, grid_h = tw * cols, th * rows

    # Append a crisp thumbnail strip of top proposals below the 2x2 overview.
    thumb_n = min(len(proposals), 8)
    thumb_h = 140 if thumb_n else 0
    canvas = Image.new("RGB", (grid_w, grid_h + thumb_h), (24, 28, 36))
    for i, tile in enumerate(tiles):
        canvas.paste(tile, ((i % cols) * tw, (i // cols) * th))

    if thumb_n:
        cell_w = grid_w // thumb_n
        draw_c = ImageDraw.Draw(canvas)
        for i, prop in enumerate(proposals[:thumb_n]):
            obs = source.observation(prop["fit_stamp"])
            x0, y0, x1, y1 = prop["screen_bbox"]
            pad = 12
            h_img, w_img = obs.rgb.shape[:2]
            cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
            cx1, cy1 = min(w_img, x1 + pad), min(h_img, y1 + pad)
            crop = Image.fromarray(obs.rgb[cy0:cy1, cx0:cx1])
            scale = min((cell_w - 8) / max(crop.width, 1), (thumb_h - 26) / max(crop.height, 1))
            nw, nh = max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale)))
            crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
            ox = i * cell_w + (cell_w - nw) // 2
            oy = grid_h + 22 + (thumb_h - 26 - nh) // 2
            canvas.paste(crop, (ox, oy))
            col = palette[(prop["id"] - 1) % len(palette)]
            draw_c.rectangle([i * cell_w + 2, grid_h + 2, (i + 1) * cell_w - 2, grid_h + 20], fill=col)
            sz = prop["size_m"]
            draw_c.text((i * cell_w + 5, grid_h + 4), f"#{prop['id']} {sz[0]:.1f}x{sz[1]:.1f}x{sz[2]:.1f}m", fill=(15, 18, 24))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


@dataclass
class RoomAuditResult:
    report: dict
    audit_json_path: Path | None
    overview_png_path: Path | None


def audit_room(
    frozen_dir: str | Path,
    source: CaptureSource,
    *,
    output_dir: str | Path | None = None,
    max_proposals: int = 12,
    sample_views: int = 16,
    capture_id: str | None = None,
) -> RoomAuditResult:
    """Discover interior 3D object proposals and geometric defect metrics without an LLM."""
    t0 = perf_counter()
    frozen = Path(frozen_dir)
    with np.load(frozen / "mesh.npz") as mesh_data:
        vertices = np.asarray(mesh_data["vertices"], dtype=float)
        faces = np.asarray(mesh_data["faces"], dtype=int)
    with np.load(frozen / "prediction.npz") as pred_data:
        fit_stamps = np.asarray(pred_data["fit_stamps"], dtype=float)

    basis = _up_basis(source.capture_to_gltf)

    # Sample evenly spaced fit_stamps and rasterize full frozen mesh once per sampled view.
    # Filtering to camera-observed faces prevents unseen watertight Poisson exterior shells
    # from skewing floor/ceiling bounds or crowding out interior furniture proposals.
    n_stamps = len(fit_stamps)
    pick_idx = np.unique(np.linspace(0, n_stamps - 1, min(sample_views, n_stamps), dtype=int))
    sampled_views = [(float(fit_stamps[int(i)]), source.observation(float(fit_stamps[int(i)]))) for i in pick_idx]
    proj_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    face_seen = np.zeros(len(faces), dtype=bool)
    for stamp, obs in sampled_views:
        rot = obs.world_to_cam[:3, :3]
        eye = -rot.T @ obs.world_to_cam[:3, 3]
        z_buf, owner = depth_buffer(vertices, faces, rot, eye, obs.k, obs.size, 0.05)
        proj_cache[stamp] = (z_buf, owner)
        hit = owner[owner >= 0]
        if len(hit):
            face_seen[hit] = True

    envelope, z_floor, z_ceil, env_stats = _strip_envelope_faces(
        vertices, faces, basis, visible_mask=face_seen,
    )
    interior_mask = (~envelope) & face_seen if face_seen.any() else ~envelope
    interior_ids = np.flatnonzero(interior_mask)
    raw_groups = _cluster_interior_faces(vertices, faces, interior_ids)

    # Filter out tiny noise and room-scale leftover shells; compute 3D geometric defect signals.
    verts_loc = vertices @ basis.T
    seen_verts = verts_loc[faces[face_seen].ravel()] if face_seen.any() else verts_loc
    room_area_xy = max(float(np.ptp(seen_verts[:, 0]) * np.ptp(seen_verts[:, 1])), 1.0)
    room_center_xy = 0.5 * (seen_verts[:, :2].min(axis=0) + seen_verts[:, :2].max(axis=0))

    tris_all = vertices[faces]
    fn_all = np.cross(tris_all[:, 1] - tris_all[:, 0], tris_all[:, 2] - tris_all[:, 0])
    areas_all = 0.5 * np.linalg.norm(fn_all, axis=1)
    unit_n_all = fn_all / np.maximum(2.0 * areas_all[:, None], 1e-12)
    unit_n_loc = unit_n_all @ basis.T

    filtered: list[dict] = []
    for f_ids in raw_groups:
        pts_l = verts_loc[faces[f_ids]].reshape(-1, 3)
        bmin, bmax = pts_l.min(axis=0), pts_l.max(axis=0)
        span = bmax - bmin
        max_dim = float(span.max())
        vol = float(span[0] * span[1] * span[2])
        fp_area = float(span[0] * span[1])
        room_h = max(float(z_ceil - z_floor), 1.5)
        is_wall_trim = min(float(span[0]), float(span[1])) < 0.18 and float(span[2]) > 1.4
        is_full_height_arch = float(bmax[2]) >= (z_ceil - 0.25) and float(span[2]) >= 0.72 * room_h
        is_flat_sheet = float(span[2]) < 0.08
        if max_dim < 0.22 or vol < 0.008 or fp_area > 0.35 * room_area_xy or is_wall_trim or is_full_height_arch or is_flat_sheet:
            continue
        floor_contact = bool(bmin[2] <= z_floor + 0.16)
        # Normal-roughness score: dispersion of non-flat normals around dominant axes.
        n_l = unit_n_loc[f_ids]
        a_l = areas_all[f_ids]
        tot_a = max(float(a_l.sum()), 1e-6)
        # Measure how strongly normals concentrate on 3 orthogonal axes (boxy = low roughness, organic = high).
        axis_align = np.max(np.abs(n_l), axis=1)
        roughness = float(1.0 - np.sum(axis_align * a_l) / tot_a)
        # One-sidedness: how many of 8 horizontal azimuth sectors have outward-facing side normals.
        side = np.abs(n_l[:, 2]) < 0.75
        if side.any():
            ang = np.arctan2(n_l[side, 1], n_l[side, 0])
            bins = np.floor(((ang + np.pi) / (2.0 * np.pi)) * 8.0).astype(int) % 8
            covered_bins = len(set(bins.tolist()))
            one_sided = float(1.0 - covered_bins / 8.0)
        else:
            one_sided = 1.0
        center_xy = 0.5 * (bmin[:2] + bmax[:2])
        dist_center = float(np.linalg.norm(center_xy - room_center_xy))
        filtered.append(dict(
            face_ids=f_ids,
            faces=int(len(f_ids)),
            size_m=[round(float(span[0]), 3), round(float(span[1]), 3), round(float(span[2]), 3)],
            volume_m3=round(vol, 4),
            bbox_local_min=[round(float(x), 3) for x in bmin],
            bbox_local_max=[round(float(x), 3) for x in bmax],
            floor_contact=floor_contact,
            roughness_score=round(roughness, 4),
            one_sided_ratio=round(one_sided, 4),
            dist_center_m=round(dist_center, 3),
            surface_area_m2=round(tot_a, 4),
        ))

    # Pre-rank by 3D size/prominence and cap before per-view scoring.
    filtered.sort(key=lambda d: (d["floor_contact"], d["surface_area_m2"]), reverse=True)
    filtered = filtered[: max(max_proposals * 2, 16)]

    # Map each face to its temporary filtered index.
    tmp_face_map = np.full(len(faces), -1, dtype=np.int32)
    for k, item in enumerate(filtered):
        tmp_face_map[item["face_ids"]] = k

    proposals: list[dict] = []
    for k, item in enumerate(filtered):
        best_px = 0
        best_view_score = -1.0
        best_stamp = None
        best_seed = None
        best_bbox = None
        obs_count = 0
        for stamp, obs in sampled_views:
            _, owner = proj_cache[stamp]
            mask = (owner >= 0) & (tmp_face_map[np.maximum(owner, 0)] == k)
            px = int(mask.sum())
            if px >= 120:
                obs_count += 1
            if px < 120:
                continue
            ys, xs = np.nonzero(mask)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            w_img, h_img = obs.size
            n_clipped = int(x0 <= 4) + int(x1 >= w_img - 5) + int(y0 <= 4) + int(y1 >= h_img - 5)
            view_score = float(px) * (0.35 ** n_clipped)
            if view_score > best_view_score:
                best_view_score = view_score
                best_px = px
                best_stamp = stamp
                best_seed = _interior_seed_pixel(mask)
                best_bbox = [x0, y0, x1, y1]
        if best_stamp is None or best_px < 200:
            continue
        # Deterministic worth score: screen visibility * floor standing * geometry defect need.
        prom = float(np.log1p(best_px) / np.log1p(25000.0))
        size_bonus = 1.15 if 0.35 <= max(item["size_m"]) <= 2.4 else 0.75
        floor_bonus = 1.25 if item["floor_contact"] else 0.70
        defect_need = 0.55 + 0.45 * item["one_sided_ratio"] + 0.50 * item["roughness_score"]
        worth = round(float(prom * size_bonus * floor_bonus * defect_need), 4)
        proposals.append(dict(
            face_ids=item["face_ids"],
            faces=item["faces"],
            size_m=item["size_m"],
            volume_m3=item["volume_m3"],
            floor_contact=item["floor_contact"],
            roughness_score=item["roughness_score"],
            one_sided_ratio=item["one_sided_ratio"],
            surface_area_m2=item["surface_area_m2"],
            observing_views=obs_count,
            fit_stamp=best_stamp,
            seed_xy=list(best_seed),
            screen_bbox=best_bbox,
            best_mask_px=best_px,
            heuristic_worth_score=worth,
        ))

    proposals.sort(key=lambda p: p["heuristic_worth_score"], reverse=True)
    proposals = proposals[:max_proposals]

    face_to_prop = np.full(len(faces), -1, dtype=np.int32)
    public_proposals = []
    for idx_p, prop in enumerate(proposals, start=1):
        face_to_prop[prop["face_ids"]] = idx_p
        clean = {k: v for k, v in prop.items() if k != "face_ids"}
        clean["id"] = idx_p
        public_proposals.append(clean)

    audit_json_path = overview_png_path = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        overview_png_path = out_root / "audit_overview.png"
        _save_audit_overview(source, public_proposals, sampled_views, proj_cache, face_to_prop, overview_png_path)
        audit_json_path = out_root / "room_audit.json"

    report = dict(
        schema_version=1,
        capture=capture_id or frozen.parent.name,
        frozen_dir=str(frozen),
        envelope=env_stats,
        proposals=public_proposals,
        overview_png=str(overview_png_path) if overview_png_path else None,
        elapsed_s=round(perf_counter() - t0, 3),
    )
    if audit_json_path is not None:
        audit_json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return RoomAuditResult(report=report, audit_json_path=audit_json_path, overview_png_path=overview_png_path)


def _select_wide_diverse_views(
    fit_stamps: np.ndarray,
    source: CaptureSource,
    *,
    count: int = 4,
    pool_size: int = 24,
) -> list[tuple[float, object]]:
    """Pick angularly diverse wide-shot room views (preferring larger median scene depth)."""
    cand_idx = np.unique(np.linspace(0, len(fit_stamps) - 1, min(pool_size, len(fit_stamps)), dtype=int))
    scored = []
    for ci in cand_idx:
        st = float(fit_stamps[int(ci)])
        obs = source.observation(st)
        d = obs.depth_m
        valid_d = d[d > 0.1]
        med_d = float(np.median(valid_d)) if len(valid_d) else 0.0
        fwd = obs.world_to_cam[:3, :3][2]
        scored.append((med_d, st, obs, fwd))
    scored.sort(key=lambda x: x[0], reverse=True)
    wide = scored[: max(count * 3, 12)]
    chosen = [wide[0]]
    rest = wide[1:]
    while len(chosen) < int(count) and rest:
        nxt = min(rest, key=lambda c: max(float(c[3] @ ch[3]) for ch in chosen))
        chosen.append(nxt)
        rest.remove(nxt)
    return [(st, obs) for _, st, obs, _ in sorted(chosen, key=lambda x: x[1])]


def audit_room_som(
    frozen_dir: str | Path,
    source: CaptureSource,
    *,
    output_dir: str | Path | None = None,
    max_proposals: int = 12,
    sample_views: int = 6,
    capture_id: str | None = None,
    model_id: str = "facebook/sam2.1-hiera-small",
) -> RoomAuditResult:
    """Set-of-Mark SAM2 furniture auditor for watertight Poisson rooms.

    Probes non-envelope interior pixels on wide calibrated views with SAM2 to produce
    pixel-accurate, 3D-deduplicated numbered object proposals (#1..#N) ready for VLM ID triage.
    """
    from scenon.frontends.segment import SAM2Backend

    t0 = perf_counter()
    frozen = Path(frozen_dir)
    with np.load(frozen / "mesh.npz") as mesh_data:
        vertices = np.asarray(mesh_data["vertices"], dtype=float)
        faces = np.asarray(mesh_data["faces"], dtype=int)
    with np.load(frozen / "prediction.npz") as pred_data:
        fit_stamps = np.asarray(pred_data["fit_stamps"], dtype=float)

    basis = _up_basis(source.capture_to_gltf)
    sampled_views = _select_wide_diverse_views(fit_stamps, source, count=sample_views)
    proj_cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    face_seen = np.zeros(len(faces), dtype=bool)
    for stamp, obs in sampled_views:
        rot = obs.world_to_cam[:3, :3]
        eye = -rot.T @ obs.world_to_cam[:3, 3]
        z_buf, owner = depth_buffer(vertices, faces, rot, eye, obs.k, obs.size, 0.05)
        proj_cache[stamp] = (z_buf, owner)
        hit = owner[owner >= 0]
        if len(hit):
            face_seen[hit] = True

    envelope, z_floor, z_ceil, env_stats = _strip_envelope_faces(
        vertices, faces, basis, visible_mask=face_seen,
    )

    sam = SAM2Backend(model_id=model_id)
    predictor = sam._load()
    raw_cands: list[dict] = []
    for stamp, obs in sampled_views:
        z_buf, owner = proj_cache[stamp]
        h, w = obs.rgb.shape[:2]
        img_area = float(h * w)
        interior_px = (owner >= 0) & (~envelope[np.maximum(owner, 0)])
        predictor.set_image(obs.rgb)
        view_masks: list[tuple[float, np.ndarray]] = []
        # 8x6 interior prompt grid skipping architectural floor/wall/ceiling pixels.
        xs_grid = np.linspace(int(w * 0.06), int(w * 0.94), 8, dtype=int)
        ys_grid = np.linspace(int(h * 0.16), int(h * 0.88), 6, dtype=int)
        for gy in ys_grid:
            for gx in xs_grid:
                if not interior_px[gy, gx]:
                    continue
                masks, scores, _ = predictor.predict(
                    point_coords=np.array([[float(gx), float(gy)]], dtype=np.float32),
                    point_labels=np.array([1], dtype=np.int32),
                    multimask_output=True,
                )
                # Prefer mid/whole-object masks (index 1 or 2) with high SAM2 score & reasonable area.
                best_m = None
                best_s = -1.0
                for mi in range(len(masks)):
                    m = masks[mi] > 0.5
                    area = int(m.sum())
                    frac = area / img_area
                    if not (0.015 <= frac <= 0.36):
                        continue
                    ys_m, xs_m = np.nonzero(m)
                    y0_m, y1_m = int(ys_m.min()), int(ys_m.max())
                    # Skip full-height wall/door/curtain strips and high ceiling/window regions.
                    if (y0_m <= 4 and y1_m >= h - 5) or y1_m < int(h * 0.42):
                        continue
                    fg_ratio = float(interior_px[m].mean())
                    if fg_ratio < 0.40:
                        continue
                    sc = float(scores[mi]) * (0.7 + 0.3 * fg_ratio)
                    if sc > best_s:
                        best_s = sc
                        best_m = m
                if best_m is not None and best_s >= 0.55:
                    view_masks.append((best_s, best_m))

        # Per-view NMS deduplication by mask IoU >= 0.50.
        view_masks.sort(key=lambda x: x[0], reverse=True)
        kept_view: list[tuple[float, np.ndarray]] = []
        for sc, m in view_masks:
            if any(
                float((m & km).sum()) / max(1, int((m | km).sum())) >= 0.50
                for _, km in kept_view
            ):
                continue
            kept_view.append((sc, m))

        rot = obs.world_to_cam[:3, :3]
        tvec = obs.world_to_cam[:3, 3]
        fx, fy, cx, cy = float(obs.k[0, 0]), float(obs.k[1, 1]), float(obs.k[0, 2]), float(obs.k[1, 2])
        for sc, m in kept_view:
            ys, xs = np.nonzero(m)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
            n_clipped = int(x0 <= 4) + int(x1 >= w - 5) + int(y0 <= 4) + int(y1 >= h - 5)
            d_m = z_buf[ys, xs]
            ok_d = np.isfinite(d_m) & (d_m > 0.2) & (d_m < 8.0)
            if int(ok_d.sum()) < 80:
                continue
            u_ok, v_ok, z_ok = xs[ok_d].astype(float), ys[ok_d].astype(float), d_m[ok_d].astype(float)
            pts_c = np.column_stack(((u_ok - cx) * z_ok / fx, (v_ok - cy) * z_ok / fy, z_ok))
            pts_w = (pts_c - tvec) @ rot
            pts_l = pts_w @ basis.T
            lo, hi = np.percentile(pts_l, [5, 95], axis=0)
            span = np.maximum(hi - lo, 0.05)
            if float(span.max()) < 0.28 or float(span.max()) > 3.2:
                continue
            center_3d = np.median(pts_w, axis=0)
            seed_xy = _interior_seed_pixel(m)
            mask_px = int(m.sum())
            view_score = float(mask_px) * (0.40 ** n_clipped) * sc
            raw_cands.append(dict(
                fit_stamp=stamp,
                mask=m,
                center_3d=center_3d,
                size_m=[round(float(span[0]), 3), round(float(span[1]), 3), round(float(span[2]), 3)],
                volume_m3=round(float(span[0] * span[1] * span[2]), 4),
                floor_contact=bool(lo[2] <= z_floor + 0.28),
                roughness_score=0.15,
                one_sided_ratio=0.5,
                surface_area_m2=round(float(span[0] * span[1] + 2 * (span[0] + span[1]) * span[2]), 3),
                observing_views=1,
                seed_xy=list(seed_xy),
                screen_bbox=[x0, y0, x1, y1],
                best_mask_px=mask_px,
                heuristic_worth_score=round(float(np.log1p(view_score) / np.log1p(40000.0)), 4),
                view_score=view_score,
            ))

    # Cross-view 3D deduplication: merge proposals whose 3D centroids are within 0.50 m.
    raw_cands.sort(key=lambda c: c["view_score"], reverse=True)
    deduped: list[dict] = []
    for c in raw_cands:
        dup = False
        for k in deduped:
            if float(np.linalg.norm(c["center_3d"] - k["center_3d"])) < 0.50:
                k["observing_views"] += 1
                dup = True
                break
        if not dup:
            deduped.append(c)
        if len(deduped) >= max_proposals:
            break

    public_proposals = []
    for idx_p, c in enumerate(deduped, start=1):
        clean = {k: v for k, v in c.items() if k not in ("mask", "center_3d", "view_score")}
        clean["id"] = idx_p
        public_proposals.append(clean)

    audit_json_path = overview_png_path = None
    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        palette = [
            (255, 195, 40), (65, 225, 140), (75, 185, 255), (255, 105, 145),
            (195, 130, 255), (255, 140, 55), (105, 240, 235), (235, 235, 90),
        ]
        tiles = []
        for stamp, obs in sampled_views:
            im_arr = obs.rgb.astype(np.float32).copy()
            for idx_p, c in enumerate(deduped, start=1):
                if abs(c["fit_stamp"] - stamp) > 1e-6:
                    continue
                col = np.array(palette[(idx_p - 1) % len(palette)], dtype=np.float32)
                m = c["mask"]
                im_arr[m] = 0.72 * im_arr[m] + 0.28 * col
            im = Image.fromarray(np.clip(im_arr, 0, 255).astype(np.uint8))
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, 150, 20], fill=(18, 22, 30))
            draw.text((5, 3), f"fit t={stamp:.2f}s", fill=(235, 240, 250))
            for idx_p, c in enumerate(deduped, start=1):
                if abs(c["fit_stamp"] - stamp) > 1e-6:
                    continue
                col = palette[(idx_p - 1) % len(palette)]
                x0, y0, x1, y1 = c["screen_bbox"]
                sx, sy = c["seed_xy"]
                draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
                tag_y = max(22, y0 - 16) if x0 < 155 else max(0, y0 - 16)
                draw.rectangle([x0, tag_y, x0 + 30, tag_y + 16], fill=col)
                draw.text((x0 + 3, tag_y + 1), f"#{idx_p}", fill=(15, 18, 24))
                draw.ellipse([sx - 4, sy - 4, sx + 4, sy + 4], fill=(255, 45, 45), outline=(255, 255, 255))
            tiles.append(im)
        tw, th = tiles[0].size
        cols = 3 if len(tiles) >= 5 else (2 if len(tiles) > 1 else 1)
        rows = (len(tiles) + cols - 1) // cols
        grid_w, grid_h = tw * cols, th * rows
        thumb_n = min(len(public_proposals), 8)
        thumb_h = 140 if thumb_n else 0
        canvas = Image.new("RGB", (grid_w, grid_h + thumb_h), (24, 28, 36))
        for i, tile in enumerate(tiles):
            canvas.paste(tile, ((i % cols) * tw, (i // cols) * th))
        if thumb_n:
            cell_w = grid_w // thumb_n
            draw_c = ImageDraw.Draw(canvas)
            for i, prop in enumerate(public_proposals[:thumb_n]):
                obs = source.observation(prop["fit_stamp"])
                x0, y0, x1, y1 = prop["screen_bbox"]
                h_img, w_img = obs.rgb.shape[:2]
                cx0, cy0 = max(0, x0 - 10), max(0, y0 - 10)
                cx1, cy1 = min(w_img, x1 + 10), min(h_img, y1 + 10)
                crop = Image.fromarray(obs.rgb[cy0:cy1, cx0:cx1])
                scale = min((cell_w - 8) / max(crop.width, 1), (thumb_h - 26) / max(crop.height, 1))
                nw, nh = max(1, int(round(crop.width * scale))), max(1, int(round(crop.height * scale)))
                crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
                canvas.paste(crop, (i * cell_w + (cell_w - nw) // 2, grid_h + 22 + (thumb_h - 26 - nh) // 2))
                col = palette[(prop["id"] - 1) % len(palette)]
                draw_c.rectangle([i * cell_w + 2, grid_h + 2, (i + 1) * cell_w - 2, grid_h + 20], fill=col)
                sz = prop["size_m"]
                draw_c.text((i * cell_w + 5, grid_h + 4), f"#{prop['id']} {sz[0]:.1f}x{sz[1]:.1f}x{sz[2]:.1f}m", fill=(15, 18, 24))
        overview_png_path = out_root / "audit_overview.png"
        canvas.save(overview_png_path)
        audit_json_path = out_root / "room_audit.json"

    report = dict(
        schema_version=1,
        capture=capture_id or frozen.parent.name,
        frozen_dir=str(frozen),
        proposer="sam2_som",
        envelope=env_stats,
        proposals=public_proposals,
        overview_png=str(overview_png_path) if overview_png_path else None,
        elapsed_s=round(perf_counter() - t0, 3),
    )
    if audit_json_path is not None:
        audit_json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return RoomAuditResult(report=report, audit_json_path=audit_json_path, overview_png_path=overview_png_path)


SceneAuditResult = RoomAuditResult
audit_scene = audit_room
