"""Training-free low-poly asset upgrader with calibrated multi-view scoring and floor healing.

Upgrades rough selected v1 scan parts into clean, watertight, base-pivoted low-poly v2
GLB assets while verifying every candidate against calibrated RGB-D observations and
Scenon's cross-topology scene_transfer gate. External/agentic or neural candidate
meshes can be supplied via extra_candidates and ranked with the exact same verifier.
"""
import copy
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .capture import CaptureSource, backproject
from .glb import append_array, digest, load_glb, save_glb
from .scene_transfer import (
    _reference,
    _sample_observing_views,
    _transform,
    _verify_completion_freespace,
    decide_part,
    mesh_nodes,
    project_scene,
)
from .upgrade_geometry import (
    UpgradeCandidate,
    _accessor_rows,
    _candidate_array,
    _candidate_primitives,
    _estimate_local_floor,
    _fit_circle_2d,
    _fit_obb_2d,
    _make_box_local,
    _make_frustum_local,
    _make_hollow_bin_local,
    _orient_outward,
    _primitive_colors,
    _refine_horizontal,
    _sample_part_color,
    _srgb_bytes,
    _to_local,
    _to_world,
    _up_basis,
    _yaw_matrix,
    align_external_candidate,
    generate_parametric_candidates,
    load_candidate_glb,
)
from .upgrade_heal import (
    _append_primitive,
    _base_color_image_indices,
    _bottom_center,
    _carve_shell_leftovers,
    _compute_scene_lighting_gain,
    _copy_candidate_materials,
    _heal_floor_under_part,
    _heal_footprint_shadows,
    _merge_candidate,
    _sample_floor_color,
    _seal_carved_shell_holes,
    _triangles_to_gltf_buffers,
    _unit_vectors,
    _vertex_color_material,
)


def _score_candidate(candidate: UpgradeCandidate, v1_nodes, target_idx, part, reference, obs_views,
                     capture_to_gltf=None, depth_margin=0.08):
    """Score one candidate against multi-view calibrated RGB-D observations and room_transfer."""
    test_nodes = list(v1_nodes)
    orig = v1_nodes[target_idx]
    test_nodes[target_idx] = type(orig)(orig.index, orig.name, orig.part_id, candidate.triangles,
                                        orig.path_indices, orig.local_bounds)

    view_projs = []
    for _, obs in obs_views:
        proj = project_scene(test_nodes, obs.k, obs.world_to_cam, obs.depth_m.shape)
        view_projs.append((obs.depth_m, proj))

    z0, proj0 = view_projs[0]
    decision = decide_part(test_nodes, part, z0, proj0, reference,
                           extra_views=view_projs if len(view_projs) >= 2 else None,
                           capture_to_gltf=capture_to_gltf)
    metric = decision["metrics"][target_idx]
    fs = _verify_completion_freespace(test_nodes, target_idx, reference, view_projs, depth_margin=depth_margin)

    # Multi-view overall depth agreement across all observing views
    tot_seen = tot_ok = 0
    for z, (depth, face, owners) in view_projs:
        hit = face >= 0
        is_target = np.zeros(face.shape, bool)
        is_target[hit] = owners[face[hit]] == target_idx
        valid = is_target & (z > 0)
        tot_seen += int(valid.sum())
        tot_ok += int((valid & (np.abs(depth - z) <= depth_margin)).sum())
    depth_agree = float(tot_ok / max(1, tot_seen))

    # Primary-view silhouette IoU against selection mask (recall & precision F1/IoU proxy)
    recall = float(metric["recall"])
    precision = float(metric["precision"])
    iou = float((recall * precision) / max(1e-9, recall + precision - recall * precision)) if (recall > 0 and precision > 0) else 0.0

    accepted = decision["status"] == "matched_unique" and not decision["blocked"]
    reason = decision["reason"]
    if accepted and decision["recipients"] != [orig.index]:
        accepted = False
        reason = "Transfer matched a different node than the proposed replacement."
    if accepted and (candidate.metadata or {}).get("source_glb") and not fs["verified"]:
        accepted = False
        reason = (f"External asset failed multi-view free-space verification across "
                  f"{fs['views_with_depth']} views with measured depth.")
    # Composite ranking score: prioritize accepted, high depth agreement & silhouette IoU,
    # low free-space violation, plus a modest bonus for verified full 3D completion over thin slabs.
    completion_bonus = 0.08 if (accepted and candidate.is_completed_3d and fs["tot_fs_violation_ratio"] <= 0.12) else 0.0
    score = (
        (1.0 if accepted else 0.0)
        + 0.45 * depth_agree
        + 0.45 * iou
        - 0.80 * fs["tot_fs_violation_ratio"]
        + completion_bonus
    )
    return dict(
        recipe=candidate.recipe,
        faces=int(len(candidate.triangles)),
        accepted=accepted,
        status=decision["status"],
        reason=reason,
        completion_verified=bool(metric.get("completion_verified", False)),
        recall=round(recall, 4),
        precision=round(precision, 4),
        silhouette_iou=round(iou, 4),
        depth_agree_ratio=round(depth_agree, 4),
        tot_fs_violation_ratio=round(fs["tot_fs_violation_ratio"], 4),
        ext_fs_violation_ratio=round(fs["ext_fs_violation_ratio"], 4),
        views_with_depth=int(fs["views_with_depth"]),
        score=round(float(score), 4),
        metadata=candidate.metadata or {},
    )


def _apply_local_delta(candidate: UpgradeCandidate, basis: np.ndarray, capture_to_gltf: np.ndarray,
                       *, d_xy=(0.0, 0.0), d_z=0.0, dyaw_rad=0.0, scale_xyz=(1.0, 1.0, 1.0)) -> UpgradeCandidate:
    """Apply a small bounded pose/scale perturbation around a candidate's base center."""
    pts_loc = _to_local(candidate.triangles.reshape(-1, 3), basis)
    anchor_loc = np.array([
        0.5 * (pts_loc[:, 0].min() + pts_loc[:, 0].max()),
        0.5 * (pts_loc[:, 1].min() + pts_loc[:, 1].max()),
        pts_loc[:, 2].min(),
    ])
    lin_loc = np.eye(3)
    lin_loc[:2, :2] = _yaw_matrix(dyaw_rad) @ np.diag([scale_xyz[0], scale_xyz[1]])
    lin_loc[2, 2] = scale_xyz[2]
    shift_loc = anchor_loc + np.array([d_xy[0], d_xy[1], d_z]) - anchor_loc @ lin_loc.T

    delta_cap = np.eye(4)
    delta_cap[:3, :3] = basis.T @ lin_loc @ basis
    delta_cap[:3, 3] = _to_world(shift_loc, basis)
    new_tris = candidate.triangles @ delta_cap[:3, :3].T + delta_cap[:3, 3]

    meta = copy.deepcopy(candidate.metadata or {})
    align = meta.get("alignment")
    if align and "M_gltf" in align:
        delta_gltf = capture_to_gltf @ delta_cap @ np.linalg.inv(capture_to_gltf)
        old_m = np.asarray(align["M_gltf"], float)
        align["M_gltf"] = (delta_gltf @ old_m).tolist()
        align["mode"] = "calibrated_multiview"
    return replace(candidate, triangles=new_tris, metadata=meta)


def _refine_external_multiview(candidate: UpgradeCandidate, entry: dict, v1_nodes, target_idx, part,
                               reference, obs_views, capture_to_gltf):
    """Coordinate-descent pose & bounded scale refinement directly minimizing multi-view depth + free-space error."""
    basis = _up_basis(capture_to_gltf)
    best_cand, best_entry = candidate, entry

    def _obj(e):
        # Hinge penalty on free-space above 6% so refinement never shrinks an already-safe
        # asset out of coverage just to squeeze 3% -> 0.1% free space.
        fs_tot = float(e["tot_fs_violation_ratio"])
        fs_ext = float(e["ext_fs_violation_ratio"])
        fs_pen = 0.30 * fs_tot + 2.80 * max(0.0, fs_tot - 0.06) + 0.90 * max(0.0, fs_ext - 0.15)
        rec_term = 0.70 * min(float(e["recall"]), 0.78)
        prec_term = 0.45 * min(float(e["precision"]), 0.92)
        return (
            (2.0 if e["accepted"] else 0.0)
            + 0.40 * float(e["depth_agree_ratio"])
            + 0.35 * float(e["silhouette_iou"])
            + rec_term
            + prec_term
            - fs_pen
        )

    best_val = _obj(best_entry)
    steps = [
        ("s_all", (0.82, 0.91, 1.12, 1.26, 1.40)),
        ("dx", (-0.28, -0.14, 0.14, 0.28)),
        ("dy", (-0.28, -0.14, 0.14, 0.28)),
        ("dz", (-0.16, -0.08, 0.08, 0.16)),
        ("yaw", (-np.deg2rad(24.0), -np.deg2rad(14.0), -np.deg2rad(7.0),
                 np.deg2rad(7.0), np.deg2rad(14.0), np.deg2rad(24.0))),
        ("sx", (0.84, 0.92, 1.10, 1.24, 1.38)),
        ("sy", (0.84, 0.92, 1.10, 1.24, 1.38)),
        ("sz", (0.84, 0.92, 1.10, 1.24)),
        ("dx", (-0.10, -0.05, 0.05, 0.10)),
        ("dy", (-0.10, -0.05, 0.05, 0.10)),
        ("dz", (-0.06, 0.06)),
        ("yaw", (-np.deg2rad(5.0), np.deg2rad(5.0))),
        ("sx", (0.92, 1.08, 1.16)),
        ("sy", (0.92, 1.08, 1.16)),
        ("sz", (0.92, 1.08, 1.16)),
        ("dx", (-0.05, 0.05)),
        ("dy", (-0.05, 0.05)),
    ]

    improved = False
    for kind, vals in steps:
        step_best = None
        for val in vals:
            kw = {}
            if kind == "s_all":
                kw["scale_xyz"] = (val, val, val)
            elif kind == "dx":
                kw["d_xy"] = (val, 0.0)
            elif kind == "dy":
                kw["d_xy"] = (0.0, val)
            elif kind == "dz":
                kw["d_z"] = val
            elif kind == "yaw":
                kw["dyaw_rad"] = val
            elif kind == "sx":
                kw["scale_xyz"] = (val, 1.0, 1.0)
            elif kind == "sy":
                kw["scale_xyz"] = (1.0, val, 1.0)
            elif kind == "sz":
                kw["scale_xyz"] = (1.0, 1.0, val)
            trial = _apply_local_delta(best_cand, basis, capture_to_gltf, **kw)
            t_entry = _score_candidate(trial, v1_nodes, target_idx, part, reference, obs_views,
                                       capture_to_gltf=capture_to_gltf)
            t_val = _obj(t_entry)
            if t_val > best_val + 1e-4 and (step_best is None or t_val > step_best[0]):
                step_best = (t_val, trial, t_entry)
        if step_best is not None:
            best_val, best_cand, best_entry = step_best
            improved = True
    if not improved:
        return None
    base_name = candidate.recipe.split("+mvref")[0]
    best_cand = replace(best_cand, recipe=f"{base_name}+mvref")
    best_entry = dict(best_entry, recipe=best_cand.recipe)
    return best_entry, best_cand


def _render_upgrade_overlay(v2_glb, selection, source: CaptureSource, upgraded_names, out_png, capture_to_gltf):
    """Render side-by-side source RGB vs upgraded low-poly depth/free-space verification overlay."""
    nodes = mesh_nodes(*load_glb(v2_glb), capture_to_gltf)
    rows = []
    for part in selection.get("parts", []):
        if part.get("visual_only") or part["name"] not in upgraded_names:
            continue
        idx = next((i for i, n in enumerate(nodes) if n.name == part["name"]), None)
        if idx is None:
            continue
        center = nodes[idx].triangles.mean(axis=(0, 1))
        obs_views = _sample_observing_views(source, part["fit_stamp"], center, max_views=3)
        tiles = []
        for t, obs in obs_views:
            depth, face, owners = project_scene(nodes, obs.k, obs.world_to_cam, obs.depth_m.shape)
            hit = face >= 0
            is_part = np.zeros(face.shape, bool)
            is_part[hit] = owners[face[hit]] == idx
            z = obs.depth_m
            agree = is_part & (z > 0) & (np.abs(z - depth) <= 0.08)
            fs = is_part & (z > 0) & (depth < z - 0.08)
            other = is_part & ~agree & ~fs
            vis = obs.rgb.astype(float).copy()
            vis[agree] = 0.5 * vis[agree] + 0.5 * np.array([40, 225, 95])
            vis[other] = 0.5 * vis[other] + 0.5 * np.array([70, 175, 255])
            vis[fs] = 0.4 * vis[fs] + 0.6 * np.array([255, 50, 50])
            im = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
            ImageDraw.Draw(im).text(
                (6, 6),
                f"{part['name']} t={t:.2f} ok={int(agree.sum())} fs={int(fs.sum())}",
                fill=(255, 255, 0),
            )
            tiles.append(im)
        if tiles:
            w, h = tiles[0].size
            row = Image.new("RGB", (w * len(tiles), h))
            for i, tile in enumerate(tiles):
                row.paste(tile, (i * w, 0))
            rows.append(row)
    if rows:
        width = max(r.width for r in rows)
        height = sum(r.height for r in rows)
        canvas = Image.new("RGB", (width, height), (35, 48, 57))
        y = 0
        for r in rows:
            canvas.paste(r, (0, y))
            y += r.height
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_png)


def _safe_slug(text):
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(text)).strip("_") or "candidate"


def _diagnose_candidate_views(candidate: UpgradeCandidate, v1_nodes, target_idx, part, obs_views,
                              capture_to_gltf, out_png=None, depth_margin=0.08):
    """Compute per-view free-space diagnostics, 3D violation centroid, and optional visual strip."""
    test_nodes = list(v1_nodes)
    orig = v1_nodes[target_idx]
    test_nodes[target_idx] = type(orig)(orig.index, orig.name, orig.part_id, candidate.triangles,
                                        orig.path_indices, orig.local_bounds)
    basis = _up_basis(capture_to_gltf)
    center_world = orig.triangles.reshape(-1, 3).mean(axis=0)
    center_local = _to_local(center_world[None, :], basis)[0]

    per_view = []
    fs_points_world = []
    tiles = []
    for view_i, (t, obs) in enumerate(obs_views):
        depth, face, owners = project_scene(test_nodes, obs.k, obs.world_to_cam, obs.depth_m.shape)
        hit = face >= 0
        is_part = np.zeros(face.shape, bool)
        is_part[hit] = owners[face[hit]] == target_idx
        z = obs.depth_m
        valid = is_part & (z > 0)
        agree = valid & (np.abs(z - depth) <= depth_margin)
        fs = valid & (depth < z - depth_margin)
        other = is_part & ~agree & ~fs
        seen = int(valid.sum())
        ok_n = int(agree.sum())
        fs_n = int(fs.sum())
        per_view.append(dict(
            stamp=round(float(t), 3),
            seen_px=seen,
            ok_px=ok_n,
            fs_violation_px=fs_n,
            fs_violation_ratio=round(float(fs_n / max(1, seen)), 4),
        ))
        if fs_n > 0:
            ys, xs = np.nonzero(fs)
            step = max(1, len(xs) // 400)
            pts_w = backproject(np.column_stack((xs[::step], ys[::step])), depth[ys[::step], xs[::step]],
                                obs.k, obs.world_to_cam)
            fs_points_world.append(pts_w)
        if out_png is not None and view_i < 4:
            vis = obs.rgb.astype(float).copy()
            vis[agree] = 0.5 * vis[agree] + 0.5 * np.array([40, 225, 95])
            vis[other] = 0.5 * vis[other] + 0.5 * np.array([70, 175, 255])
            vis[fs] = 0.4 * vis[fs] + 0.6 * np.array([255, 50, 50])
            im = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
            ImageDraw.Draw(im).text(
                (6, 6),
                f"{candidate.recipe} t={t:.2f} ok={ok_n} fs={fs_n}",
                fill=(255, 255, 0),
            )
            tiles.append(im)

    if out_png is not None and tiles:
        w, h = tiles[0].size
        strip = Image.new("RGB", (w * len(tiles), h))
        for i, tile in enumerate(tiles):
            strip.paste(tile, (i * w, 0))
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        strip.save(out_png)

    fs_centroid_local = None
    if fs_points_world:
        all_fs = np.vstack(fs_points_world)
        delta_local = _to_local(all_fs, basis) - center_local
        fs_centroid_local = [round(float(v), 4) for v in delta_local.mean(axis=0)]

    worst = max(per_view, key=lambda v: v["fs_violation_ratio"]) if per_view else None
    result = dict(
        worst_view_stamp=worst["stamp"] if worst else None,
        worst_view_fs_ratio=worst["fs_violation_ratio"] if worst else 0.0,
        fs_violation_centroid_local=fs_centroid_local,
        per_view=per_view,
    )
    if out_png is not None and tiles:
        result["overlay_path"] = str(out_png)
    return result


def build_part_brief(v1_glb, selection, source: CaptureSource, output_dir, *, part_names=None, capture_to_gltf=None):
    """Export structured 3D metric briefs and multi-view contact sheets for agentic/external modeling."""
    t0 = perf_counter()
    if isinstance(selection, (str, Path)):
        selection = json.loads(Path(selection).read_text())
    v1_glb, output_dir = Path(v1_glb), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transform = source.capture_to_gltf if capture_to_gltf is None else np.asarray(capture_to_gltf, float)
    basis = _up_basis(transform)

    doc, binary = load_glb(v1_glb)
    v1_nodes = mesh_nodes(doc, binary, transform)
    shell_node = next((n for n in v1_nodes if n.name in ("SceneShell", "RoomShell")), None)
    shell_local = _to_local(shell_node.triangles.reshape(-1, 3), basis) if shell_node is not None else np.empty((0, 3))

    selected_parts = [p for p in selection.get("parts", []) if not p.get("visual_only")]
    if part_names is not None:
        wanted = set(part_names)
        unknown = wanted - {p["name"] for p in selected_parts}
        if unknown:
            raise ValueError(f"Unknown brief parts: {sorted(unknown)}")
        selected_parts = [p for p in selected_parts if p["name"] in wanted]

    briefs = []
    for part in selected_parts:
        name = part["name"]
        target_idx = next((i for i, n in enumerate(v1_nodes) if n.name == name), None)
        if target_idx is None:
            raise ValueError(f"Selection part {name!r} not found in {v1_glb}")
        v1_node = v1_nodes[target_idx]
        reference = _reference(v1_node)
        pts_world = v1_node.triangles.reshape(-1, 3)
        pts_local = _to_local(pts_world, basis)
        xy = pts_local[:, :2]
        obb_center, obb_w, obb_h, ax_x, ax_y = _fit_obb_2d(xy)
        lateral_span = max(obb_w, obb_h)

        c0 = 0.5 * (xy.min(axis=0) + xy.max(axis=0))
        d0 = np.linalg.norm(xy - c0, axis=1)
        rim = xy[d0 >= np.percentile(d0, 65)]
        cx, cy, _ = _fit_circle_2d(rim if len(rim) >= 6 else xy)
        radius = float(np.percentile(np.linalg.norm(xy - np.array([cx, cy]), axis=1), 98))

        z_min_loc = float(pts_local[:, 2].min())
        z_max_loc = float(pts_local[:, 2].max())
        z_floor = _estimate_local_floor(shell_local, obb_center, lateral_span, z_min_loc)
        median_rgb = _sample_part_color(v1_node, part, source)

        # Surface-normal decomposition in gravity-aligned local (u, v, up) frame
        tri_loc = _to_local(v1_node.triangles.reshape(-1, 3), basis).reshape(-1, 3, 3)
        fn = np.cross(tri_loc[:, 1] - tri_loc[:, 0], tri_loc[:, 2] - tri_loc[:, 0])
        unit_n = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        centroids = tri_loc.mean(axis=1)
        horiz_mask = np.abs(unit_n[:, 2]) > 0.70
        vert_mask = np.abs(unit_n[:, 2]) < 0.55

        normal_decomp = dict(
            horizontal_faces=int(horiz_mask.sum()),
            vertical_faces=int(vert_mask.sum()),
        )
        if horiz_mask.any():
            h_pts = tri_loc[horiz_mask].reshape(-1, 3)
            z_horiz = float(np.median(h_pts[:, 2]))
            normal_decomp["horizontal_z_median"] = round(z_horiz, 4)
            upper_vert_mask = vert_mask & (centroids[:, 2] > z_horiz + 0.06)
            normal_decomp["upper_vertical_faces"] = int(upper_vert_mask.sum())
            if int(upper_vert_mask.sum()) >= 6:
                v_pts = tri_loc[upper_vert_mask].reshape(-1, 3)
                vxy = v_pts[:, :2]
                vmean = vxy.mean(axis=0)
                _, _, vt = np.linalg.svd(vxy - vmean, full_matrices=False)
                width_dir = vt[0]
                fwd_uv = np.array([-width_dir[1], width_dir[0]])
                if np.dot(fwd_uv, h_pts[:, :2].mean(axis=0) - vmean) < 0:
                    fwd_uv = -fwd_uv
                fwd_uv /= np.linalg.norm(fwd_uv)
                right_uv = np.array([fwd_uv[1], -fwd_uv[0]])
                origin_uv = h_pts[:, :2].mean(axis=0)

                def _proj_f(p3):
                    d = p3[:, :2] - origin_uv
                    return np.column_stack([d @ right_uv, d @ fwd_uv, p3[:, 2]])

                hl = _proj_f(h_pts)
                vl = _proj_f(v_pts)
                m_v, b_v = np.polyfit(vl[:, 2], vl[:, 1], 1) if np.ptp(vl[:, 2]) > 0.03 else (0.0, float(np.median(vl[:, 1])))
                v_top_z = float(np.percentile(vl[:, 2], 98))
                normal_decomp["facing_frame"] = dict(
                    origin_uv=[round(float(x), 4) for x in origin_uv],
                    origin_world=[round(float(x), 4) for x in _to_world(np.array([[origin_uv[0], origin_uv[1], z_horiz]]), basis)[0]],
                    fwd_uv=[round(float(x), 4) for x in fwd_uv],
                    right_uv=[round(float(x), 4) for x in right_uv],
                    fwd_world=[round(float(x), 4) for x in _to_world(np.array([[fwd_uv[0], fwd_uv[1], 0.0]]), basis)[0]],
                    right_world=[round(float(x), 4) for x in _to_world(np.array([[right_uv[0], right_uv[1], 0.0]]), basis)[0]],
                    horizontal_x_range=[round(float(x), 4) for x in np.percentile(hl[:, 0], [2, 98])],
                    horizontal_y_range=[round(float(x), 4) for x in np.percentile(hl[:, 1], [2, 98])],
                    vertical_x_range=[round(float(x), 4) for x in np.percentile(vl[:, 0], [2, 98])],
                    vertical_y_range=[round(float(x), 4) for x in np.percentile(vl[:, 1], [2, 98])],
                    vertical_z_range=[round(float(x), 4) for x in np.percentile(vl[:, 2], [2, 98])],
                    vertical_recline_deg=round(float(np.rad2deg(np.arctan(-m_v))), 2),
                    vertical_y_at_horizontal_z=round(float(m_v * z_horiz + b_v), 4),
                    vertical_y_at_top_z=round(float(m_v * v_top_z + b_v), 4),
                )

        # Observe multi-view calibrated frames and evaluate parametric baseline (pin primary fit_stamp at index 0)
        center_w = 0.5 * (np.array(reference["bbox_min"], float) + np.array(reference["bbox_max"], float))
        fit_st = float(part["fit_stamp"])
        obs_views = _sample_observing_views(source, fit_st, center_w, max_views=6)
        if not obs_views or abs(obs_views[0][0] - fit_st) > 1e-6:
            obs_views = [(fit_st, source.observation(fit_st))] + [
                (t, o) for t, o in obs_views if abs(t - fit_st) > 1e-6
            ][:5]

        param_cands = generate_parametric_candidates(v1_node, shell_node, part, source, transform)
        param_scores = sorted(
            (_score_candidate(c, v1_nodes, target_idx, part, reference, obs_views, capture_to_gltf=transform)
             for c in param_cands),
            key=lambda e: e["score"],
            reverse=True,
        )

        # Save multi-view RGB contact sheet with primary selection polygon drawn in gold
        tiles = []
        for idx_v, (t, obs) in enumerate(obs_views[:6]):
            vis = obs.rgb.copy()
            if idx_v == 0 and part.get("outline"):
                cv2.polylines(vis, [np.asarray(part["outline"], np.int32)], True, (255, 200, 40), 1)
                for hole in part.get("exclude", []):
                    cv2.polylines(vis, [np.asarray(hole, np.int32)], True, (255, 85, 165), 1)
            cam = obs.world_to_cam[:3, :3] @ center_w + obs.world_to_cam[:3, 3]
            im = Image.fromarray(vis)
            ImageDraw.Draw(im).text(
                (6, 6),
                f"{name} t={t:.2f} d={float(cam[2]):.2f}m",
                fill=(255, 255, 0),
            )
            tiles.append(im)
        views_path = output_dir / f"{_safe_slug(name)}_views.png"
        if tiles:
            cols = min(3, len(tiles))
            rows_n = (len(tiles) + cols - 1) // cols
            w, h = tiles[0].size
            grid = Image.new("RGB", (w * cols, h * rows_n), (35, 48, 57))
            for idx_t, tile in enumerate(tiles):
                grid.paste(tile, ((idx_t % cols) * w, (idx_t // cols) * h))
            grid.save(views_path)

        brief = dict(
            schema_version=1,
            capture=selection.get("capture"),
            part=name,
            fit_stamp=part["fit_stamp"],
            v1_faces=int(len(v1_node.triangles)),
            median_srgb=list(median_rgb),
            capture_to_gltf=np.asarray(transform, float).tolist(),
            up_basis=dict(u=basis[0].tolist(), v=basis[1].tolist(), up=basis[2].tolist()),
            bbox_world=dict(
                min=[round(float(x), 4) for x in reference["bbox_min"]],
                max=[round(float(x), 4) for x in reference["bbox_max"]],
                size=[round(float(b - a), 4) for a, b in zip(reference["bbox_min"], reference["bbox_max"])],
            ),
            local_z_range=[round(z_min_loc, 4), round(z_max_loc, 4)],
            z_floor=round(z_floor, 4) if z_floor is not None else None,
            height_above_floor_m=round(z_max_loc - z_floor, 4) if z_floor is not None else None,
            obb_2d=dict(
                center_uv=[round(float(x), 4) for x in obb_center],
                center_world=[round(float(x), 4) for x in _to_world(np.array([[obb_center[0], obb_center[1], 0.5 * (z_min_loc + z_max_loc)]]), basis)[0]],
                width_m=round(obb_w, 4),
                length_m=round(obb_h, 4),
                axis_x_uv=[round(float(x), 4) for x in ax_x],
                axis_y_uv=[round(float(x), 4) for x in ax_y],
                axis_x_world=[round(float(x), 4) for x in _to_world(np.array([[ax_x[0], ax_x[1], 0.0]]), basis)[0]],
                axis_y_world=[round(float(x), 4) for x in _to_world(np.array([[ax_y[0], ax_y[1], 0.0]]), basis)[0]],
            ),
            circle_2d=dict(center_uv=[round(cx, 4), round(cy, 4)], radius_m=round(radius, 4)),
            normal_decomposition=normal_decomp,
            observing_views=[round(float(t), 3) for t, _ in obs_views],
            views_image=str(views_path) if tiles else None,
            parametric_baseline=dict(
                any_accepted=any(e["accepted"] for e in param_scores),
                top_recipe=param_scores[0]["recipe"] if param_scores else None,
                top_score=param_scores[0]["score"] if param_scores else None,
                candidates=param_scores,
            ),
        )
        brief_path = output_dir / f"{_safe_slug(name)}_brief.json"
        brief_path.write_text(json.dumps(brief, indent=2, allow_nan=False) + "\n")
        brief["brief_path"] = str(brief_path)
        briefs.append(brief)

    summary = dict(
        schema_version=1,
        capture=selection.get("capture"),
        v1_glb=str(v1_glb),
        output_dir=str(output_dir),
        elapsed_s=round(perf_counter() - t0, 3),
        parts=[dict(name=b["part"], brief_path=b["brief_path"], views_image=b["views_image"],
                    parametric_accepted=b["parametric_baseline"]["any_accepted"],
                    top_parametric=b["parametric_baseline"]["top_recipe"]) for b in briefs],
    )
    (output_dir / "index.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def upgrade_room(
    v1_glb,
    selection,
    source: CaptureSource,
    output_glb,
    *,
    part_names=None,
    heal_floor=False,
    heal_shadows=False,
    max_part_texture=None,
    match_scene_lighting=False,
    extra_candidates=None,
    prefer_external_parts=None,
    capture_to_gltf=None,
    overlay=None,
    diagnose_dir=None,
):
    """Upgrade selected rough v1 scan parts into verified clean low-poly v2 meshes.

    Parameters
    ----------
    v1_glb : Path
        Source Scenon v1 room GLB.
    selection : dict | Path
        Declarative selection manifest matching v1_glb.
    source : CaptureSource
        Calibrated RGB-D capture source for multi-view scoring & free-space verification.
    output_glb : Path
        Destination path for the upgraded v2 GLB.
    part_names : Sequence[str] | None
        Optional subset of part names to upgrade (default: all physical parts).
    heal_floor : bool
        If True, add a flat walkable floor patch in RoomShell beneath floor-standing upgrades.
    extra_candidates : dict[str, Sequence[UpgradeCandidate | Path | str]] | None
        Optional externally generated candidates (e.g. from a VLM/Blender agent or neural model)
        keyed by part name, evaluated through the same calibrated multi-view verifier.
    """
    t0 = perf_counter()
    if isinstance(selection, (str, Path)):
        selection = json.loads(Path(selection).read_text())
    v1_glb, output_glb = Path(v1_glb), Path(output_glb)
    transform = source.capture_to_gltf if capture_to_gltf is None else np.asarray(capture_to_gltf, float)

    doc, binary = load_glb(v1_glb)
    v1_nodes = mesh_nodes(doc, binary, transform)
    shell_node = next((n for n in v1_nodes if n.name in ("SceneShell", "RoomShell")), None)

    out_doc = copy.deepcopy(doc)
    out_binary = bytearray(binary)

    world_mats = {}
    parent_mats = {}

    def _collect_mats(idx, parent):
        parent_mats[idx] = parent
        w = parent @ _transform(out_doc["nodes"][idx])
        world_mats[idx] = w
        for ch in out_doc["nodes"][idx].get("children", []):
            _collect_mats(ch, w)

    for root in out_doc["scenes"][out_doc.get("scene", 0)].get("nodes", []):
        _collect_mats(root, np.eye(4))

    selected_parts = [p for p in selection.get("parts", []) if not p.get("visual_only")]
    if part_names is not None:
        wanted = set(part_names)
        unknown = wanted - {p["name"] for p in selected_parts}
        if unknown:
            raise ValueError(f"Unknown upgrade parts: {sorted(unknown)}")
        selected_parts = [p for p in selected_parts if p["name"] in wanted]

    part_reports = []
    upgraded_names = set()
    upgraded_3d_tris = []
    floor_standing_tris = []
    floor_patches_tris = []
    floor_colors = []
    seal_part_infos = []

    for part in selected_parts:
        name = part["name"]
        target_idx = next((i for i, n in enumerate(v1_nodes) if n.name == name), None)
        if target_idx is None:
            raise ValueError(f"Selection part {name!r} not found in {v1_glb}")
        v1_node = v1_nodes[target_idx]
        reference = _reference(v1_node)
        center = 0.5 * (np.array(reference["bbox_min"], float) + np.array(reference["bbox_max"], float))
        fit_st = float(part["fit_stamp"])
        obs_views = _sample_observing_views(source, fit_st, center, max_views=6)
        if not obs_views or abs(obs_views[0][0] - fit_st) > 1e-6:
            obs_views = [(fit_st, source.observation(fit_st))] + [
                (t, o) for t, o in obs_views if abs(t - fit_st) > 1e-6
            ][:5]

        candidates = generate_parametric_candidates(v1_node, shell_node, part, source, transform)
        if extra_candidates and name in extra_candidates:
            for item in extra_candidates[name]:
                if isinstance(item, (str, Path)):
                    item = load_candidate_glb(item, transform)
                if (item.metadata or {}).get("source_glb"):
                    candidates.extend(align_external_candidate(item, v1_node, shell_node, part, transform))
                else:
                    candidates.append(item)

        scored = []
        for cand in candidates:
            entry = _score_candidate(cand, v1_nodes, target_idx, part, reference, obs_views, capture_to_gltf=transform)
            scored.append((entry, cand))
        scored.sort(key=lambda pair: pair[0]["score"], reverse=True)

        # Camera-calibrated multi-view refinement on the top external GLB candidates (by score
        # and by primary-view silhouette recall) so small pose or aspect-ratio mismatches align
        # tightly without missing the true yaw orientation or violating free space.
        ext_all = [
            pair for pair in scored
            if pair[0]["recipe"].startswith("external:") and (pair[1].metadata or {}).get("source_glb")
        ]
        ext_by_recall = sorted(
            (p for p in ext_all if p[0]["precision"] >= 0.55),
            key=lambda p: (p[0]["recall"], p[0]["silhouette_iou"]),
            reverse=True,
        )
        ext_top = []
        seen_recipes = set()
        for pair in ext_all[:2] + ext_by_recall[:2]:
            rec = pair[0]["recipe"]
            if rec not in seen_recipes:
                seen_recipes.add(rec)
                ext_top.append(pair)
        ext_top = ext_top[:4]
        for base_entry, base_cand in ext_top:
            refined = _refine_external_multiview(
                base_cand, base_entry, v1_nodes, target_idx, part, reference, obs_views, transform,
            )
            if refined is not None:
                scored.append(refined)
        scored.sort(key=lambda pair: pair[0]["score"], reverse=True)

        if diagnose_dir is not None and scored:
            diag_root = Path(diagnose_dir)
            to_diag = [scored[0]]
            best_ext = next((pair for pair in scored if pair[0]["recipe"].startswith("external:")), None)
            if best_ext is not None and best_ext is not scored[0]:
                to_diag.append(best_ext)
            for entry, cand in to_diag:
                png_path = diag_root / f"{_safe_slug(name)}__{_safe_slug(entry['recipe'])}.png"
                entry["diagnostics"] = _diagnose_candidate_views(
                    cand, v1_nodes, target_idx, part, obs_views, transform, out_png=png_path
                )

        if prefer_external_parts and name in prefer_external_parts:
            winner_entry, winner_cand = next(
                ((e, c) for e, c in scored if e["accepted"] and e["recipe"].startswith("external:")),
                (None, None),
            )
            if winner_cand is None:
                winner_entry, winner_cand = next(((e, c) for e, c in scored if e["accepted"]), (None, None))
        else:
            winner_entry, winner_cand = next(((e, c) for e, c in scored if e["accepted"]), (None, None))
        if winner_cand is not None:
            node_idx = v1_node.index
            orig_mesh_idx = out_doc["nodes"][node_idx]["mesh"]
            orig_mat = out_doc["meshes"][orig_mesh_idx]["primitives"][0].get("material")
            source_glb = (winner_cand.metadata or {}).get("source_glb")
            if source_glb and Path(source_glb).is_file():
                aligned = winner_cand.triangles @ transform[:3, :3].T + transform[:3, 3]
                pivot_gltf = _bottom_center(aligned)
                primitives = _merge_candidate(
                    out_doc, out_binary, winner_cand, pivot_gltf, orig_mat,
                    max_texture_size=max_part_texture,
                    match_scene_lighting=match_scene_lighting,
                    v1_nodes=v1_nodes, target_idx=target_idx, obs_views=obs_views,
                )
            else:
                mat_idx = _vertex_color_material(out_doc, orig_mat)
                pos, norm, col, idx, pivot_gltf = _triangles_to_gltf_buffers(
                    winner_cand.triangles, winner_cand.rgb, transform
                )
                primitives = [_append_primitive(out_doc, out_binary, pos, norm, col, idx, mat_idx)]
            new_mesh_idx = len(out_doc["meshes"])
            out_doc["meshes"].append(dict(name=f"{name}_{winner_cand.recipe}", primitives=primitives))
            out_doc["nodes"][node_idx]["mesh"] = new_mesh_idx
            # Place clean base-center local pivot (compensating for any non-identity ancestor transform)
            parent_tf = parent_mats.get(node_idx, np.eye(4))
            out_doc["nodes"][node_idx].pop("matrix", None)
            out_doc["nodes"][node_idx].pop("rotation", None)
            out_doc["nodes"][node_idx].pop("scale", None)
            if np.allclose(parent_tf, np.eye(4)):
                out_doc["nodes"][node_idx]["translation"] = pivot_gltf.tolist()
            else:
                local_tf = np.linalg.inv(parent_tf)
                world_goal = np.eye(4)
                world_goal[:3, 3] = pivot_gltf
                rel_tf = local_tf @ world_goal
                if np.allclose(rel_tf[:3, :3], np.eye(3), atol=1e-6):
                    out_doc["nodes"][node_idx]["translation"] = rel_tf[:3, 3].tolist()
                else:
                    out_doc["nodes"][node_idx].pop("translation", None)
                    out_doc["nodes"][node_idx]["matrix"] = rel_tf.T.ravel().tolist()
            upgraded_names.add(name)
            if winner_cand.is_completed_3d:
                # When v1_node already captured most of the part's full height (not a thin top slab),
                # use a tight 3 cm carve radius so we clean overlapping scan slivers without chewing
                # a halo into adjacent walls or rugs.
                basis_u = _up_basis(transform)
                v1_z = _to_local(v1_node.triangles.reshape(-1, 3), basis_u)[:, 2]
                c_z = _to_local(winner_cand.triangles.reshape(-1, 3), basis_u)[:, 2]
                v1_h = float(v1_z.max() - v1_z.min()) if len(v1_z) else 0.0
                c_h = float(c_z.max() - c_z.min()) if len(c_z) else 0.0
                rad = 0.03 if (c_h > 1e-3 and v1_h >= 0.55 * c_h) else 0.14
                upgraded_3d_tris.append((winner_cand.triangles, rad))
                eye0 = (-obs_views[0][1].world_to_cam[:3, :3].T @ obs_views[0][1].world_to_cam[:3, 3]) if obs_views else None
                seal_part_infos.append((winner_cand.triangles, eye0))
            if winner_cand.is_floor_standing:
                floor_standing_tris.append(winner_cand.triangles)
            if heal_floor and winner_cand.is_floor_standing and shell_node is not None:
                patch = _heal_floor_under_part(shell_node, winner_cand.triangles, transform)
                floor_patches_tris.append(patch)
                floor_colors.extend([_sample_floor_color(patch, shell_node, obs_views)] * len(patch))

        part_reports.append(dict(
            name=name,
            v1_faces=int(len(v1_node.triangles)),
            upgraded=winner_cand is not None,
            selected_recipe=winner_entry["recipe"] if winner_entry else None,
            v2_faces=winner_entry["faces"] if winner_entry else int(len(v1_node.triangles)),
            observing_views=[round(float(t), 3) for t, _ in obs_views],
            candidates=[e for e, _ in scored],
        ))

    carved_shell_faces = _carve_shell_leftovers(
        out_doc, out_binary, shell_node, upgraded_3d_tris, transform
    )
    sealed_hole_faces = (
        _seal_carved_shell_holes(out_doc, out_binary, shell_node, seal_part_infos, transform)
        if heal_floor and seal_part_infos and shell_node is not None
        else 0
    )
    healed_shadow_texels = (
        _heal_footprint_shadows(out_doc, out_binary, shell_node, floor_standing_tris, transform)
        if heal_shadows else 0
    )

    healed_floor_faces = 0
    if floor_patches_tris and shell_node is not None:
        shell_gltf_idx = shell_node.index
        shell_mesh_idx = out_doc["nodes"][shell_gltf_idx]["mesh"]
        shell_mat = _vertex_color_material(out_doc, out_doc["meshes"][shell_mesh_idx]["primitives"][0].get("material"))
        # Keep RoomShell's existing origin (compensating for any non-identity RoomShell world transform)
        shell_world = world_mats.get(shell_gltf_idx, np.eye(4))
        shell_tf = transform if np.allclose(shell_world, np.eye(4)) else np.linalg.inv(shell_world) @ transform
        patch_tris = np.concatenate(floor_patches_tris)
        pos, norm, col, idx, _ = _triangles_to_gltf_buffers(
            patch_tris, floor_colors, shell_tf, pivot_gltf=np.zeros(3)
        )
        prim = _append_primitive(out_doc, out_binary, pos, norm, col, idx, shell_mat)
        out_doc["meshes"][shell_mesh_idx]["primitives"].append(prim)
        healed_floor_faces = int(len(patch_tris))

    output_glb.parent.mkdir(parents=True, exist_ok=True)
    save_glb(output_glb, out_doc, out_binary)

    if overlay is not None:
        _render_upgrade_overlay(output_glb, selection, source, upgraded_names, overlay, transform)

    return dict(
        schema_version=1,
        capture=selection.get("capture"),
        v1_glb=str(v1_glb),
        v2_glb=str(output_glb),
        v2_sha256=digest(output_glb),
        upgraded_parts=sorted(upgraded_names),
        carved_shell_faces=carved_shell_faces,
        healed_shadow_texels=healed_shadow_texels,
        healed_floor_faces=healed_floor_faces,
        sealed_hole_faces=sealed_hole_faces,
        elapsed_s=round(perf_counter() - t0, 3),
        parts=part_reports,
    )


upgrade_scene = upgrade_room
