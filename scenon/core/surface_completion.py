"""Visibility-constrained distance extension, mesh smoothing and color completion."""
from numbers import Integral

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import cg, spsolve

from .visibility import depth_buffer


def _solve(matrix, rhs):
    """Solve an anchored positive definite system, sharing factors across channels."""
    matrix = matrix.tocsc()
    if matrix.shape[0] <= 8192:
        return spsolve(matrix, rhs)
    preconditioner = sparse.diags(1.0 / matrix.diagonal())
    columns = []
    for column in rhs.reshape(matrix.shape[0], -1).T:
        solution, status = cg(matrix, column, M=preconditioner, atol=1e-10)
        if status != 0:
            raise RuntimeError(f"Completion solve did not converge (status {status})")
        columns.append(solution)
    return np.column_stack(columns).reshape(rhs.shape)


def _bracketed(near_surface, radius):
    """Require opposing measured samples along at least one lattice axis."""
    supported = np.zeros_like(near_surface)
    for axis, length in enumerate(near_surface.shape):
        samples = np.moveaxis(near_surface, axis, 0)
        before, after = np.zeros_like(samples), np.zeros_like(samples)
        for offset in range(1, min(2 * radius + 1, length)):
            before[offset:] |= samples[:-offset]
            after[:-offset] |= samples[offset:]
        supported |= np.moveaxis(before & after, 0, axis)
    return supported


def complete_tsdf(field, known, free_space, *, band_voxels=3, data_weight=25.0,
                  biharmonic_weight=1.0, laplacian_weight=0.05):
    """Extend a normalized TSDF in bounded gaps. Measured values are clamped exactly.

    Exact elimination of the two observed rings makes the data penalty zero for
    every positive data_weight. Protected air is positive and never synthesized.
    """
    result = np.array(field, dtype=np.float32, copy=True)
    known, free_space = np.asarray(known, bool), np.asarray(free_space, bool)
    if result.ndim != 3 or known.shape != result.shape or free_space.shape != result.shape:
        raise ValueError("Expected a 3-D field and matching observation masks")
    weights = (data_weight, biharmonic_weight, laplacian_weight)
    if (not isinstance(band_voxels, Integral) or band_voxels < 0 or
            not np.all(np.isfinite(weights)) or data_weight <= 0 or min(weights) < 0 or
            max(weights[1:]) == 0):
        raise ValueError("Expected a nonnegative band and positive regularization")
    result[free_space & (result <= 0)] = 1
    near = known & ~free_space & (np.abs(result) < 0.85)
    filled = np.zeros_like(known)
    if band_voxels and near.any():
        filled = (~known & ~free_space & _bracketed(near, band_voxels)
                  & (ndimage.distance_transform_edt(~near) <= band_voxels))
        # Disallow extension onto the outer faces and unanchored islands behind air.
        for axis in range(3):
            np.moveaxis(filled, axis, 0)[[0, -1]] = False
        anchors = known & ~free_space
        filled = ndimage.binary_propagation(ndimage.binary_dilation(anchors) & filled, mask=filled)
    if not filled.any():
        return result, known.copy(), filled

    first = ndimage.binary_dilation(filled) & anchors
    second = ndimage.binary_dilation(first) & anchors & ~first
    # Ordering U, B1, B2 makes both the residual rows and variable columns slices.
    indices = np.concatenate([np.flatnonzero(mask) for mask in (filled, first, second)])
    n, nrows = filled.sum(), filled.sum() + first.sum()
    ids = np.full(result.shape, -1, dtype=np.int32)
    ids.flat[indices] = np.arange(len(indices))
    left, right = [], []
    for axis in range(3):
        grid = np.moveaxis(ids, axis, 0)
        a, b = grid[:-1], grid[1:]
        edge = (a >= 0) & (b >= 0)
        left.append(a[edge])
        right.append(b[edge])
    a, b = np.concatenate(left), np.concatenate(right)
    row, col = np.r_[a, b], np.r_[b, a]
    graph = sparse.csc_matrix((np.ones(len(row)), (row, col)), shape=(len(indices),) * 2)
    lap = csgraph.laplacian(graph).tocsc()
    observed = result.flat[indices[n:]].astype(float)
    residual = lap[:nrows, :n]
    system = biharmonic_weight * (residual.T @ residual) + laplacian_weight * lap[:n, :n]
    rhs = (-biharmonic_weight * (residual.T @ (lap[:nrows, n:] @ observed))
           - laplacian_weight * (lap[:n, n:] @ observed))
    result[filled] = np.clip(_solve(system, rhs), -1, 1)
    return result, known | filled, filled


def _extract_dominant_planes(field, surface_mask, *, max_planes=6, min_plane_voxels=120,
                             dist_tol=0.75, normal_cos=0.90):
    """Extract dominant planar surfaces directly from a TSDF volume via oriented RANSAC."""
    pts_ijk = np.argwhere(surface_mask)
    if len(pts_ijk) < min_plane_voxels:
        return []
    # Central finite-difference TSDF gradient at surface voxels (points toward positive/air side).
    g0, g1, g2 = np.gradient(field.astype(np.float32, copy=False))
    grads = np.column_stack((
        g0[pts_ijk[:, 0], pts_ijk[:, 1], pts_ijk[:, 2]],
        g1[pts_ijk[:, 0], pts_ijk[:, 1], pts_ijk[:, 2]],
        g2[pts_ijk[:, 0], pts_ijk[:, 1], pts_ijk[:, 2]],
    )).astype(np.float64)
    gnorm = np.linalg.norm(grads, axis=1)
    ok = gnorm >= 0.08
    if int(ok.sum()) < min_plane_voxels:
        return []
    pts_ijk = pts_ijk[ok]
    grads = grads[ok]
    gnorm = gnorm[ok]
    normals = grads / gnorm[:, None]
    vals = field[pts_ijk[:, 0], pts_ijk[:, 1], pts_ijk[:, 2]].astype(np.float64)
    # Sub-voxel zero-crossing position along the local TSDF gradient.
    zero_pts = pts_ijk.astype(np.float64) - (vals / gnorm)[:, None] * normals

    rng = np.random.default_rng(0)
    remaining = np.ones(len(pts_ijk), bool)
    planes = []
    for _ in range(max_planes):
        rem_idx = np.flatnonzero(remaining)
        if len(rem_idx) < min_plane_voxels:
            break
        sub_p = zero_pts[rem_idx]
        sub_n = normals[rem_idx]
        seed_count = min(200, len(rem_idx))
        seeds = rng.choice(len(rem_idx), size=seed_count, replace=False)
        best_count = 0
        best_inliers = None
        for s in seeds:
            n0 = sub_n[s]
            p0 = sub_p[s]
            inl = ((sub_n @ n0) >= normal_cos) & (np.abs((sub_p - p0) @ n0) <= dist_tol)
            cnt = int(inl.sum())
            if cnt > best_count:
                best_count = cnt
                best_inliers = inl
        if best_count < min_plane_voxels or best_inliers is None:
            break
        # SVD least-squares plane refinement on inlier zero-crossings.
        inlier_pts = sub_p[best_inliers]
        inlier_n = sub_n[best_inliers]
        mean_p = inlier_pts.mean(axis=0)
        _, _, vh = np.linalg.svd(inlier_pts - mean_p, full_matrices=False)
        n_plane = vh[-1]
        if float(np.mean(inlier_n @ n_plane)) < 0:
            n_plane = -n_plane
        d_plane = -float(n_plane @ mean_p)
        refined = ((sub_n @ n_plane) >= normal_cos) & (np.abs(sub_p @ n_plane + d_plane) <= dist_tol)
        if int(refined.sum()) < min_plane_voxels:
            break
        global_inliers = rem_idx[refined]
        inv_trunc = float(np.median(gnorm[global_inliers]))
        planes.append((n_plane, d_plane, inv_trunc, pts_ijk[global_inliers]))
        remaining[global_inliers] = False
    return planes


def propose_plane_shadow_voxels(field, known, free_space, *, max_planes=8, min_plane_voxels=120,
                                max_extend_voxels=22, slab_voxels=2.5, envelope_frac=0.96,
                                envelope_only=False):
    """Propose analytic TSDF values on dominant planes strictly inside unobserved shadow voxels.

    Envelope planes (planes where >= envelope_frac of all observed surface voxels lie on their
    interior side, such as floors, ceilings, outer walls, or plazas) extend cleanly across the
    convex half-space intersection of all envelope planes inside the observed scene bounds.
    When ``envelope_only=True``, interior planes (furniture) are untouched and envelope planes
    fill interior holes + bounded local reach rather than synthesizing distant exterior slabs.
    Callers with calibrated views should ray-test coords for free-space before committing.
    """
    field = np.asarray(field, dtype=np.float32)
    known, free_space = np.asarray(known, bool), np.asarray(free_space, bool)
    surface = known & ~free_space & (np.abs(field) < 0.55)
    all_surface_pts = np.argwhere(surface)
    planes = _extract_dominant_planes(field, surface, max_planes=max_planes,
                                      min_plane_voxels=min_plane_voxels)
    if not planes:
        return np.empty((0, 3), np.int32), np.empty((0,), np.float32)

    shape = np.asarray(field.shape, int)
    slab_half = max(2, int(np.ceil(slab_voxels)))
    scene_lo = np.maximum(1, all_surface_pts.min(axis=0) - slab_half)
    scene_hi = np.minimum(shape - 2, all_surface_pts.max(axis=0) + slab_half)

    # Classify purely geometric outer envelope planes vs interior planes.
    is_envelope = [
        float((all_surface_pts @ n_p + d_p >= -3.5).mean()) >= envelope_frac
        for n_p, d_p, _, _ in planes
    ]
    env_planes = [(idx, planes[idx][0], planes[idx][1]) for idx, flag in enumerate(is_envelope) if flag]

    # Track minimum (most interior/solid) CSG signed distance across intersecting planes
    # so concave corners (e.g. floor meeting wall or ceiling meeting wall) form crisp seams.
    best_val = np.full(field.shape, np.inf, np.float32)
    proposed = np.zeros(field.shape, bool)
    blocked = known | free_space

    for p_idx, (n_plane, d_plane, inv_trunc, inlier_ijk) in enumerate(planes):
        if envelope_only and not is_envelope[p_idx]:
            continue
        # Build orthonormal 2D tangent basis (u, v) on the plane.
        ref_axis = np.array([1.0, 0.0, 0.0]) if abs(n_plane[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        u_ax = np.cross(n_plane, ref_axis)
        u_ax /= np.linalg.norm(u_ax)
        v_ax = np.cross(n_plane, u_ax)

        dom = int(np.argmax(np.abs(n_plane)))
        ax0, ax1 = (a for a in (0, 1, 2) if a != dom)
        use_bounded_2d = (not is_envelope[p_idx]) or envelope_only
        if not use_bounded_2d:
            # Envelope plane spans the full observed scene footprint, bounded by all other
            # envelope half-spaces (e.g. ceiling meets all 4 walls; floor reaches behind sofas).
            aa, bb = np.meshgrid(np.arange(scene_lo[ax0], scene_hi[ax0] + 1, dtype=np.int32),
                                 np.arange(scene_lo[ax1], scene_hi[ax1] + 1, dtype=np.int32), indexing="ij")
            a_flat, b_flat = aa.ravel(), bb.ravel()
        else:
            proj_u = np.rint(inlier_ijk @ u_ax).astype(int)
            proj_v = np.rint(inlier_ijk @ v_ax).astype(int)
            u0, u1 = int(proj_u.min()), int(proj_u.max())
            v0, v1 = int(proj_v.min()), int(proj_v.max())
            pad = max(1, int(max_extend_voxels))
            w_u = (u1 - u0 + 1) + 2 * pad
            w_v = (v1 - v0 + 1) + 2 * pad
            occ = np.zeros((w_u, w_v), bool)
            occ[proj_u - u0 + pad, proj_v - v0 + pad] = True
            near_2d = ndimage.distance_transform_edt(~occ) <= max_extend_voxels
            dil_iters = 3 if envelope_only else 2
            closed_2d = ndimage.binary_fill_holes(ndimage.binary_dilation(occ, iterations=dil_iters))
            ext_2d = (near_2d | closed_2d) & ~occ
            if not envelope_only:
                margin = min(pad, max(2, int(max_extend_voxels // 2)))
                span_mask = np.zeros_like(occ)
                span_mask[pad - margin:w_u - pad + margin, pad - margin:w_v - pad + margin] = True
                ext_2d &= span_mask
            eu, ev = np.nonzero(ext_2d)
            if not len(eu):
                continue
            u_c = (eu + u0 - pad).astype(np.float64)
            v_c = (ev + v0 - pad).astype(np.float64)
            base_3d = u_c[:, None] * u_ax + v_c[:, None] * v_ax - d_plane * n_plane
            slab_reach = np.abs(n_plane) * (slab_half + 0.5) + 1.0
            lo3 = np.maximum(scene_lo, np.floor(base_3d.min(axis=0) - slab_reach).astype(np.int32))
            hi3 = np.minimum(scene_hi, np.ceil(base_3d.max(axis=0) + slab_reach).astype(np.int32))
            if (lo3 > hi3).any():
                continue
            aa, bb = np.meshgrid(np.arange(lo3[ax0], hi3[ax0] + 1, dtype=np.int32),
                                 np.arange(lo3[ax1], hi3[ax1] + 1, dtype=np.int32), indexing="ij")
            a_flat, b_flat = aa.ravel(), bb.ravel()

        # Enumerate every integer voxel in the slab along the plane's dominant normal axis
        # so oblique planes never suffer forward-splatting rounding pinholes.
        c_center = -(n_plane[ax0] * a_flat + n_plane[ax1] * b_flat + d_plane) / n_plane[dom]
        c_half = int(np.ceil((slab_half + 0.5) / abs(n_plane[dom]) + 0.5))
        c_offsets = np.arange(-c_half, c_half + 1, dtype=np.int32)
        c_grid = np.rint(c_center).astype(np.int32)[:, None] + c_offsets[None, :]
        k_count = len(c_offsets)
        pts = np.empty((len(a_flat) * k_count, 3), dtype=np.int32)
        pts[:, ax0] = np.repeat(a_flat, k_count)
        pts[:, ax1] = np.repeat(b_flat, k_count)
        pts[:, dom] = c_grid.ravel()
        in_bounds = (pts[:, dom] >= scene_lo[dom]) & (pts[:, dom] <= scene_hi[dom])
        pts = pts[in_bounds]
        if not len(pts):
            continue
        in_slab = np.abs(pts.astype(np.float64) @ n_plane + d_plane) <= (slab_half + 0.5)
        pts = pts[in_slab]
        if not len(pts):
            continue
        free_ok = ~blocked[pts[:, 0], pts[:, 1], pts[:, 2]]
        pts = pts[free_ok]
        if not len(pts):
            continue
        if use_bounded_2d:
            pu = np.rint(pts @ u_ax).astype(np.int32) - (u0 - pad)
            pv = np.rint(pts @ v_ax).astype(np.int32) - (v0 - pad)
            in_ext = (pu >= 0) & (pu < w_u) & (pv >= 0) & (pv < w_v)
            pts, pu, pv = pts[in_ext], pu[in_ext], pv[in_ext]
            if not len(pts):
                continue
            pts = pts[ext_2d[pu, pv]]
            if not len(pts):
                continue
        if is_envelope[p_idx] and len(env_planes) > 1:
            # Keep only voxels inside the convex intersection of all other envelope planes.
            inside = np.ones(len(pts), bool)
            pts_f = pts.astype(np.float64)
            for other_idx, n_other, d_other in env_planes:
                if other_idx == p_idx:
                    continue
                inside &= (pts_f @ n_other + d_other) >= -(slab_half + 1.0)
            pts = pts[inside]
            if not len(pts):
                continue
        sdf = np.clip((pts.astype(np.float64) @ n_plane + d_plane) * inv_trunc, -1.0, 1.0).astype(np.float32)
        idx = (pts[:, 0], pts[:, 1], pts[:, 2])
        best_val[idx] = np.minimum(best_val[idx], sdf)
        proposed[idx] = True

    if not proposed.any():
        return np.empty((0, 3), np.int32), np.empty((0,), np.float32)
    coords = np.argwhere(proposed).astype(np.int32)
    values = best_val[coords[:, 0], coords[:, 1], coords[:, 2]]
    return coords, values


def complete_dominant_planes(field, known, free_space, *, max_planes=8, min_plane_voxels=120,
                             max_extend_voxels=22, slab_voxels=2.5, envelope_only=False):
    """Extend dominant planar surfaces across unobserved shadow voids without entering free space."""
    result = np.array(field, dtype=np.float32, copy=True)
    known, free_space = np.asarray(known, bool), np.asarray(free_space, bool)
    result[free_space & (result <= 0)] = 1.0
    coords, values = propose_plane_shadow_voxels(
        result, known, free_space, max_planes=max_planes, min_plane_voxels=min_plane_voxels,
        max_extend_voxels=max_extend_voxels, slab_voxels=slab_voxels,
        envelope_only=envelope_only,
    )
    filled = np.zeros_like(known)
    if not len(coords):
        return result, known.copy(), filled
    cand = np.zeros_like(known)
    cand[coords[:, 0], coords[:, 1], coords[:, 2]] = True
    # Only keep shadow voxels connected to observed non-air anchors through non-air space.
    anchors = known & ~free_space
    connected = ndimage.binary_propagation(ndimage.binary_dilation(anchors) & cand, mask=cand)
    if not connected.any():
        return result, known.copy(), filled
    val_grid = np.zeros_like(result)
    val_grid[coords[:, 0], coords[:, 1], coords[:, 2]] = values
    result[connected] = val_grid[connected]
    filled = connected
    return result, known | filled, filled


def taubin_smooth(vertices, faces, *, iterations=6, lam=0.45, mu=-0.48, pinned=None):
    """Apply alternating uniform one-ring updates while holding pinned vertices fixed."""
    vertices = np.asarray(vertices)
    points = vertices.astype(np.result_type(vertices.dtype, np.float32), copy=True)
    if not isinstance(iterations, Integral) or iterations < 0 or not mu < -lam < 0:
        raise ValueError("Expected a nonnegative iteration count and mu < -lam < 0")
    if not iterations or not len(faces):
        return points
    faces = np.asarray(faces)
    a, b = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
    adjacency = sparse.csr_matrix((np.ones(len(a)), (a, b)), shape=(len(points),) * 2)
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    adjacency.data.fill(1)
    degree = adjacency.getnnz(axis=1)
    movable = degree > 0
    if pinned is not None:
        movable &= ~np.asarray(pinned, bool)
    inv_degree = movable / np.maximum(degree, 1)
    update = sparse.diags(inv_degree) @ adjacency - sparse.diags(movable.astype(float))
    for _ in range(iterations):
        points += lam * (update @ points)
        points += mu * (update @ points)
    return points


def _visible_colors(vertices, faces, views, missing):
    sums = np.zeros((len(faces), 3))
    counts = np.zeros(len(faces), dtype=int)
    centers = vertices[faces].mean(axis=1)
    for view in views:
        rotation = view.world_to_cam[:3, :3]
        eye = -rotation.T @ view.world_to_cam[:3, 3]
        depth, owner = depth_buffer(vertices, faces, rotation, eye, view.k, view.size, 1e-6)
        # A visible mesh fragment can still be behind a measured foreground
        # absent from the mesh. Missing sensor depth provides no such veto.
        y, x = np.nonzero((owner >= 0) & missing[owner] &
                          ((view.depth_m <= 0) | (depth <= view.depth_m + 0.01)))
        face = owner[y, x]
        if not len(face):
            continue
        cam = (centers - eye) @ rotation.T
        uv = cam[:, :2] / np.maximum(cam[:, 2:], 1e-10) * view.k.diagonal()[:2] + view.k[:2, 2]
        distance = (x - uv[face, 0]) ** 2 + (y - uv[face, 1]) ** 2
        order = np.lexsort((distance, face))
        chosen = order[np.r_[True, np.diff(face[order]) != 0]]
        sums[face[chosen]] += view.rgb[y[chosen], x[chosen]]
        counts[face[chosen]] += 1
    return sums, counts


def complete_face_colors(vertices, faces, views, *, base_colors=None, base_counts=None):
    """Color visible faces from RGB and harmonically extend anchored dual components.

    Positive base counts mark Dirichlet faces. With colors alone all are anchored.
    Statistics count only faces lacking a base observation.
    """
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    colors = np.full((len(faces), 3), 150, dtype=np.uint8)
    fixed = np.zeros(len(faces), bool)
    if base_colors is not None:
        fixed[:] = True if base_counts is None else np.asarray(base_counts) > 0
        colors[fixed] = np.asarray(base_colors)[fixed]
    elif base_counts is not None:
        raise ValueError("Base counts require base colors")
    stats = dict(reprojected_faces=0, diffused_faces=0, fallback_faces=0)
    if fixed.all():
        return colors, stats

    sums, counts = _visible_colors(vertices, faces, views, ~fixed)
    seen = counts > 0
    colors[seen] = np.rint(sums[seen] / counts[seen, None]).astype(np.uint8)
    fixed |= seen
    stats["reprojected_faces"] = int(seen.sum())
    if fixed.all() or not fixed.any():
        stats["fallback_faces"] = int((~fixed).sum())
        return colors, stats

    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=-1).reshape(-1, 2)
    _, edge_ids = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    incidence = sparse.csr_matrix((np.ones(len(edges)), (np.repeat(np.arange(len(faces)), 3),
                                                         edge_ids.ravel())))
    dual = incidence @ incidence.T
    _, labels = csgraph.connected_components(dual, directed=False)
    anchored = np.isin(labels, labels[fixed])
    unknown = anchored & ~fixed
    if unknown.any():
        lap = csgraph.laplacian(dual).tocsr()[unknown]
        solution = _solve(lap[:, unknown], -(lap[:, fixed] @ colors[fixed]))
        colors[unknown] = np.clip(np.rint(solution), 0, 255).astype(np.uint8)
    stats.update(diffused_faces=int(unknown.sum()), fallback_faces=int((~anchored).sum()))
    return colors, stats


def close_small_holes(vertices, faces, *, max_loop_edges=48, max_hole_radius_m=0.55):
    """Seal small open boundary loops in a surface mesh with outward-consistent centroid fans.

    Leaves large open boundaries (e.g. doorways or room exteriors exceeding ``max_hole_radius_m``)
    untouched while closing Swiss-cheese tears on walls, floors, ceilings, and furniture.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    if not len(tris):
        return verts, tris, 0
    # Count undirected edge multiplicities to identify open boundary half-edges.
    e0 = tris[:, [0, 1]]
    e1 = tris[:, [1, 2]]
    e2 = tris[:, [2, 0]]
    directed = np.vstack((e0, e1, e2))
    undir = np.sort(directed, axis=1)
    _, inv, counts = np.unique(undir, axis=0, return_inverse=True, return_counts=True)
    bnd_edges = directed[counts[inv] == 1]
    if not len(bnd_edges):
        return verts, tris, 0

    out_map: dict[int, list[int]] = {}
    for u, v in bnd_edges.tolist():
        out_map.setdefault(u, []).append(v)

    visited: set[tuple[int, int]] = set()
    new_verts = []
    new_tris = []
    holes_closed = 0
    v_next = len(verts)

    for u0, v0 in bnd_edges.tolist():
        if (u0, v0) in visited:
            continue
        loop = [u0]
        cur_u, cur_v = u0, v0
        ok = True
        while True:
            visited.add((cur_u, cur_v))
            if cur_v == u0:
                break
            if len(loop) > max_loop_edges:
                ok = False
                break
            nxt_list = out_map.get(cur_v)
            if not nxt_list or len(nxt_list) != 1:
                ok = False
                break
            loop.append(cur_v)
            cur_u, cur_v = cur_v, nxt_list[0]
            if (cur_u, cur_v) in visited:
                ok = False
                break
        if not ok or len(loop) < 3 or len(loop) > max_loop_edges:
            continue
        pts = verts[loop]
        center = pts.mean(axis=0)
        radius = float(np.linalg.norm(pts - center, axis=1).max())
        if radius > max_hole_radius_m:
            continue
        # Boundary half-edges run u -> v along the surrounding face; hole triangles wind v -> u.
        if len(loop) == 3:
            new_tris.append([loop[0], loop[2], loop[1]])
        else:
            c_idx = v_next
            v_next += 1
            new_verts.append(center)
            k = len(loop)
            for i in range(k):
                new_tris.append([c_idx, loop[(i + 1) % k], loop[i]])
        holes_closed += 1

    if not new_tris:
        return verts, tris, 0
    out_v = np.vstack((verts, np.asarray(new_verts, dtype=np.float64))) if new_verts else verts
    out_f = np.vstack((tris, np.asarray(new_tris, dtype=np.int32)))
    return out_v, out_f, holes_closed


def bilateral_normal_smooth(vertices, faces, *, normal_iters=5, vertex_iters=6,
                            sigma_angle_deg=22.0, max_disp_m=0.06):
    """Feature-preserving bilateral face-normal denoising and vertex update.

    Flattens marching-cubes/Poisson ripples across planar walls, floors, and tabletops
    while preserving sharp creases (>= sigma_angle_deg) at wall corners and furniture edges.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    if not len(tris) or normal_iters <= 0 or vertex_iters <= 0:
        return verts.copy()

    n_verts = len(verts)
    tri_pts = verts[tris]
    raw_n = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    twice_area = np.linalg.norm(raw_n, axis=1)
    area = np.maximum(0.5 * twice_area, 1e-12)
    normals = np.divide(raw_n, twice_area[:, None], out=np.zeros_like(raw_n), where=twice_area[:, None] > 1e-12)

    # Build symmetric interior face-to-face adjacency across shared undirected edges.
    e0 = tris[:, [0, 1]]
    e1 = tris[:, [1, 2]]
    e2 = tris[:, [2, 0]]
    edges = np.sort(np.vstack((e0, e1, e2)), axis=1)
    edge_faces = np.tile(np.arange(len(tris), dtype=np.int32), 3)
    keys = edges[:, 0].astype(np.int64) * n_verts + edges[:, 1].astype(np.int64)
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    faces_s = edge_faces[order]
    same = keys_s[:-1] == keys_s[1:]
    # Exclude non-manifold edges with 3+ incident faces.
    if len(same) > 1:
        not_prev = np.r_[True, ~same[:-1]]
        not_next = np.r_[~same[1:], True]
        manifold_pair = same & not_prev & not_next
    else:
        manifold_pair = same
    fa = faces_s[:-1][manifold_pair]
    fb = faces_s[1:][manifold_pair]
    if len(fa):
        src = np.concatenate((fa, fb))
        dst = np.concatenate((fb, fa))
        sigma_rad = np.deg2rad(max(float(sigma_angle_deg), 1.0))
        inv_2sig2 = 0.5 / (sigma_rad * sigma_rad)
        for _ in range(int(normal_iters)):
            cos_sim = np.clip(np.einsum("ij,ij->i", normals[src], normals[dst]), -1.0, 1.0)
            ang = np.arccos(cos_sim)
            w = area[dst] * np.exp(-inv_2sig2 * ang * ang)
            accum = normals * area[:, None]
            np.add.at(accum, src, w[:, None] * normals[dst])
            lens = np.linalg.norm(accum, axis=1, keepdims=True)
            normals = np.divide(accum, lens, out=normals, where=lens > 1e-12)

    # Iteratively update vertices toward incident filtered face planes with bounded drift.
    v_orig = verts.copy()
    v = verts.copy()
    f_idx = np.repeat(np.arange(len(tris), dtype=np.int32), 3)
    v_idx = tris.ravel()
    a_rep = np.repeat(area, 3)
    v_area = np.zeros(n_verts, dtype=np.float64)
    np.add.at(v_area, v_idx, a_rep)
    v_area = np.maximum(v_area, 1e-12)
    n_rep = normals[f_idx]
    for _ in range(int(vertex_iters)):
        cent = v[tris].mean(axis=1)
        proj = np.einsum("ij,ij->i", cent[f_idx] - v[v_idx], n_rep)
        dv = np.zeros_like(v)
        np.add.at(dv, v_idx, (a_rep * proj)[:, None] * n_rep)
        v = v + 0.5 * (dv / v_area[:, None])
        if max_disp_m is not None and max_disp_m > 0:
            delta = v - v_orig
            dlen = np.linalg.norm(delta, axis=1, keepdims=True)
            over = dlen > max_disp_m
            if over.any():
                v = np.where(over, v_orig + delta * (max_disp_m / np.maximum(dlen, 1e-12)), v)
    return v


def snap_architectural_planes(vertices, faces, *, max_planes=6, dist_tol_m=0.055,
                              normal_cos=0.92, min_plane_area_m2=1.2, max_rms_m=0.04,
                              blend=0.85):
    """Detect dominant room planes (floor, ceiling, walls) and project inliers flat.

    Solves exact 2-plane line and 3-plane corner intersections for shared boundary vertices
    so wall-floor and wall-wall corners become crisp, while leaving foreground furniture untouched.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    if not len(tris):
        return verts.copy(), dict(snapped_planes=0, snapped_vertices=0, snapped_vertex_fraction=0.0, plane_areas_m2=[])

    tri_pts = verts[tris]
    raw_n = np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0])
    twice_area = np.linalg.norm(raw_n, axis=1)
    area = 0.5 * twice_area
    normals = np.divide(raw_n, twice_area[:, None], out=np.zeros_like(raw_n), where=twice_area[:, None] > 1e-12)
    centroids = tri_pts.mean(axis=1)
    total_area = float(area.sum())
    if total_area <= 1e-6:
        return verts.copy(), dict(snapped_planes=0, snapped_vertices=0, snapped_vertex_fraction=0.0, plane_areas_m2=[])

    # Uniform Cartesian-quantized sphere bins (~9.5 deg) avoid polar singularities.
    q = np.rint(normals * 6.0).astype(np.int32)
    n_bins = (q[:, 0] + 6) * 169 + (q[:, 1] + 6) * 13 + (q[:, 2] + 6)
    search_rem = area > 1e-8
    min_area = max(float(min_plane_area_m2), 0.012 * total_area)

    planes = []
    face_plane = np.full(len(tris), -1, dtype=np.int32)
    bin_w = 0.03
    for _ in range(max_planes * 4):
        if len(planes) >= max_planes or not search_rem.any():
            break
        rem_idx = np.flatnonzero(search_rem)
        rem_bins = n_bins[rem_idx]
        uniq_b, inv_b = np.unique(rem_bins, return_inverse=True)
        bin_areas = np.bincount(inv_b, weights=area[rem_idx])
        best_b = uniq_b[int(np.argmax(bin_areas))]
        seed_mask = search_rem & (n_bins == best_b)
        n0 = (normals[seed_mask] * area[seed_mask, None]).sum(axis=0)
        n0_len = float(np.linalg.norm(n0))
        if n0_len < 1e-9:
            search_rem[seed_mask] = False
            continue
        n0 /= n0_len

        aligned = search_rem & ((normals @ n0) >= 0.88)
        if float(area[aligned].sum()) < min_area:
            search_rem[seed_mask] = False
            continue
        d_vals = centroids[aligned] @ n0
        d_min, d_max = float(d_vals.min()), float(d_vals.max())
        n_hist = max(1, int(np.ceil((d_max - d_min) / bin_w)) + 1)
        hist_idx = np.clip(np.floor((d_vals - d_min) / bin_w).astype(np.int32), 0, n_hist - 1)
        hist = np.bincount(hist_idx, weights=area[aligned], minlength=n_hist)
        if n_hist >= 3:
            hist = np.convolve(hist, np.array([0.25, 0.5, 0.25]), mode="same")
        d0 = d_min + (int(np.argmax(hist)) + 0.5) * bin_w

        cand = search_rem & ((normals @ n0) >= normal_cos) & (np.abs(centroids @ n0 - d0) <= dist_tol_m)
        cand_area = float(area[cand].sum())
        if cand_area < min_area:
            # Exclude this peak cluster from future search so other large planes can be found.
            search_rem[cand | seed_mask] = False
            continue

        # Refine plane via area-weighted PCA of inlier centroids.
        w_in = area[cand]
        pts_in = centroids[cand]
        mu = (pts_in * w_in[:, None]).sum(axis=0) / max(float(w_in.sum()), 1e-12)
        diff = pts_in - mu
        cov = (diff.T * w_in) @ diff
        eigvals, eigvecs = np.linalg.eigh(cov)
        n_ref = eigvecs[:, 0]
        if float(n_ref @ n0) < 0:
            n_ref = -n_ref
        d_ref = float(n_ref @ mu)

        inliers = search_rem & ((normals @ n_ref) >= normal_cos) & (np.abs(centroids @ n_ref - d_ref) <= dist_tol_m)
        in_area = float(area[inliers].sum())
        if in_area < min_area:
            search_rem[cand | seed_mask] = False
            continue
        resid = centroids[inliers] @ n_ref - d_ref
        rms = float(np.sqrt(np.sum(area[inliers] * resid * resid) / max(in_area, 1e-12)))
        dup = any(float(n_ref @ pn) > 0.96 and abs(d_ref - pd) < 0.12 for pn, pd, _ in planes)
        search_rem[inliers] = False
        if rms > max_rms_m or dup:
            continue
        p_id = len(planes)
        planes.append((n_ref, d_ref, in_area))
        face_plane[inliers] = p_id

    if not planes:
        return verts.copy(), dict(snapped_planes=0, snapped_vertices=0, snapped_vertex_fraction=0.0, plane_areas_m2=[])

    # Collect per-vertex plane memberships and incident plane-area fraction for smooth junction tapering.
    n_verts = len(verts)
    v_idx = tris.ravel()
    a_rep = np.repeat(area, 3)
    fp_rep = np.repeat(face_plane, 3)
    v_total_area = np.zeros(n_verts, dtype=np.float64)
    v_plane_area = np.zeros(n_verts, dtype=np.float64)
    np.add.at(v_total_area, v_idx, a_rep)
    on_plane_c = fp_rep >= 0
    np.add.at(v_plane_area, v_idx[on_plane_c], a_rep[on_plane_c])
    v_plane_frac = np.divide(v_plane_area, np.maximum(v_total_area, 1e-12))

    # Track per-vertex incident plane bitmask / area per plane (P <= max_planes).
    p_count = len(planes)
    v_p_area = np.zeros((n_verts, p_count), dtype=np.float64)
    for p_id, (pn, pd, _) in enumerate(planes):
        m = fp_rep == p_id
        if m.any():
            vs = v_idx[m]
            close = np.abs(verts[vs] @ pn - pd) <= dist_tol_m * 1.35
            np.add.at(v_p_area[:, p_id], vs[close], a_rep[m][close])

    v_out = verts.copy()
    max_step = dist_tol_m * 1.5
    plane_normals = np.array([p[0] for p in planes], dtype=np.float64)
    plane_offsets = np.array([p[1] for p in planes], dtype=np.float64)
    has_p = v_p_area > 0
    num_p = has_p.sum(axis=1)

    # Fast vectorized path for single-plane interior vertices (95%+ of snapped vertices).
    single = num_p == 1
    if single.any():
        s_ids = np.flatnonzero(single)
        p_ids = np.argmax(has_p[s_ids], axis=1)
        pn = plane_normals[p_ids]
        pd = plane_offsets[p_ids]
        dist = np.einsum("ij,ij->i", verts[s_ids], pn) - pd
        dv = -np.clip(dist, -max_step, max_step)[:, None] * pn
        alpha = (float(blend) * v_plane_frac[s_ids])[:, None]
        v_out[s_ids] = verts[s_ids] + alpha * dv

    # Exact 2-plane edge and 3-plane corner intersections for shared boundary vertices.
    multi_ids = np.flatnonzero(num_p >= 2)
    for vid in multi_ids.tolist():
        pids = np.flatnonzero(has_p[vid])
        # Sort incident planes by incident area descending so dominant walls win.
        pids = pids[np.argsort(v_p_area[vid, pids])[::-1]]
        chosen = [int(pids[0])]
        for cand_p in pids[1:]:
            if all(abs(float(plane_normals[cand_p] @ plane_normals[c])) < 0.85 for c in chosen):
                chosen.append(int(cand_p))
            if len(chosen) == 3:
                break
        if len(chosen) == 3:
            A = plane_normals[chosen]
            if abs(float(np.linalg.det(A))) < 0.25:
                chosen = chosen[:2]
        A = plane_normals[chosen]
        r = plane_offsets[chosen] - A @ verts[vid]
        if len(chosen) == 1:
            dv = r[0] * A[0]
        elif len(chosen) == 2:
            gram = A @ A.T
            dv = A.T @ np.linalg.solve(gram, r)
        else:
            dv = np.linalg.solve(A, r)
        dlen = float(np.linalg.norm(dv))
        if dlen > max_step:
            dv = dv * (max_step / dlen)
        v_out[vid] = verts[vid] + (float(blend) * float(v_plane_frac[vid])) * dv

    snapped_count = int((num_p >= 1).sum())
    stats = dict(
        snapped_planes=len(planes),
        snapped_vertices=snapped_count,
        snapped_vertex_fraction=round(snapped_count / max(n_verts, 1), 4),
        plane_areas_m2=[round(float(p[2]), 2) for p in planes],
    )
    return v_out, stats


def reconstruct_watertight_poisson(views, *, voxel=0.035, max_voxels=5_500_000, smooth_iters=2,
                                   refine_architecture=True):
    """Build a 100% watertight indoor room mesh via global 3D Screened-Poisson PDE.

    Solves (L + diag(w)) phi = -div(V) + w*t on a regular 3D voxel grid where:
      - Outer bounding box border is solid exterior (phi = -1)
      - Camera centers + conservative interior sightline rays (up to 0.55*depth) are air (phi = +1)
      - Observed depth surfaces anchor phi = 0 with camera-facing normal divergence div(V)
    Returns (vertices, faces, stats) with outward-into-room winding and zero wall/floor holes.
    """
    from skimage.measure import marching_cubes

    all_pts = []
    all_nrm = []
    cam_eyes = []
    ray_air_pts = []
    for vw in views:
        d = vw.depth_m
        k = vw.k
        pose = vw.world_to_cam
        rot = pose[:3, :3]
        eye = -rot.T @ pose[:3, 3]
        cam_eyes.append(eye)
        h, w = d.shape
        step = max(1, min(3, min(h, w) // 80))
        ds = d[::step, ::step]
        u, v = np.meshgrid(np.arange(0, w, step, dtype=np.float32), np.arange(0, h, step, dtype=np.float32))
        fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        if fx <= 0 or fy <= 0:
            continue
        pts_c = np.stack(((u - cx) * ds / fx, (v - cy) * ds / fy, ds), axis=-1)
        pts_w = pts_c @ rot + eye
        du = pts_w[:-1, 1:] - pts_w[:-1, :-1]
        dv = pts_w[1:, :-1] - pts_w[:-1, :-1]
        n = np.cross(dv, du)
        nl = np.linalg.norm(n, axis=-1)
        d00, d01, d10 = ds[:-1, :-1], ds[:-1, 1:], ds[1:, :-1]
        ok = (
            (d00 > 0.20) & (d00 < 9.5) & (d01 > 0.20) & (d10 > 0.20)
            & (np.abs(d01 - d00) < 0.14 * d00)
            & (np.abs(d10 - d00) < 0.14 * d00)
            & (nl > 1e-6)
        )
        if not ok.any():
            continue
        p_ok = pts_w[:-1, :-1][ok]
        n_ok = n[ok] / nl[ok, None]
        to_cam = eye[None, :] - p_ok
        flip = np.einsum("ij,ij->i", n_ok, to_cam) < 0
        n_ok[flip] *= -1.0
        all_pts.append(p_ok.astype(np.float32))
        all_nrm.append(n_ok.astype(np.float32))

        # Sample conservative interior air points along viewing rays so narrow doorways stay open.
        ry = np.linspace(int(h * 0.15), int(h * 0.85), 9, dtype=int)
        rx = np.linspace(int(w * 0.15), int(w * 0.85), 12, dtype=int)
        gy, gx = np.meshgrid(ry, rx, indexing="ij")
        rd = d[gy, gx].ravel()
        valid_r = (rd > 0.45) & (rd < 9.5)
        if valid_r.any():
            gu = gx.ravel()[valid_r].astype(np.float32)
            gv = gy.ravel()[valid_r].astype(np.float32)
            rz = rd[valid_r].astype(np.float32)
            rays_c = np.column_stack(((gu - cx) / fx, (gv - cy) / fy, np.ones_like(gu)))
            rays_w = rays_c @ rot
            for frac in (0.18, 0.36, 0.54):
                ray_air_pts.append((eye[None, :] + (rz * frac)[:, None] * rays_w).astype(np.float32))

    if not all_pts:
        raise ValueError("No valid depth samples for watertight Poisson reconstruction")
    pts = np.vstack(all_pts)
    nrms = np.vstack(all_nrm)
    eyes = np.asarray(cam_eyes, dtype=np.float32)

    lo = np.minimum(np.percentile(pts, 0.5, axis=0), eyes.min(axis=0) - 0.5)
    hi = np.maximum(np.percentile(pts, 99.5, axis=0), eyes.max(axis=0) + 0.5)
    vox = float(voxel)
    origin = np.floor((lo - 4 * vox) / vox) * vox
    shape = np.ceil((hi + 4 * vox - origin) / vox).astype(int) + 1
    if int(np.prod(shape)) > int(max_voxels):
        scale_up = (float(np.prod(shape)) / float(max_voxels)) ** (1.0 / 3.0)
        vox = float(vox * scale_up)
        origin = np.floor((lo - 4 * vox) / vox) * vox
        shape = np.ceil((hi + 4 * vox - origin) / vox).astype(int) + 1
    nx, ny, nz = [int(s) for s in shape]
    n_vox = nx * ny * nz

    ijk = np.rint((pts - origin) / vox).astype(np.int32)
    inb = ((ijk >= 1) & (ijk < shape - 1)).all(axis=1)
    ijk, nrms = ijk[inb], nrms[inb]
    flat = ijk[:, 0] * (ny * nz) + ijk[:, 1] * nz + ijk[:, 2]

    surf_count = np.bincount(flat, minlength=n_vox).astype(np.float32)
    vx = np.bincount(flat, weights=nrms[:, 0], minlength=n_vox).astype(np.float32)
    vy = np.bincount(flat, weights=nrms[:, 1], minlength=n_vox).astype(np.float32)
    vz = np.bincount(flat, weights=nrms[:, 2], minlength=n_vox).astype(np.float32)
    sc_safe = np.maximum(surf_count, 1.0)
    Vx = ndimage.gaussian_filter((vx / sc_safe).reshape(nx, ny, nz), sigma=0.6)
    Vy = ndimage.gaussian_filter((vy / sc_safe).reshape(nx, ny, nz), sigma=0.6)
    Vz = ndimage.gaussian_filter((vz / sc_safe).reshape(nx, ny, nz), sigma=0.6)

    div = np.zeros((nx, ny, nz), dtype=np.float32)
    div[1:-1, :, :] += 0.5 * (Vx[2:, :, :] - Vx[:-2, :, :])
    div[:, 1:-1, :] += 0.5 * (Vy[:, 2:, :] - Vy[:, :-2, :])
    div[:, :, 1:-1] += 0.5 * (Vz[:, :, 2:] - Vz[:, :, :-2])

    surf_occ = surf_count.reshape(nx, ny, nz) >= 2
    surf_near = ndimage.binary_dilation(surf_occ, iterations=1)

    air_mask = np.zeros((nx, ny, nz), dtype=bool)
    e_ijk = np.rint((eyes - origin) / vox).astype(np.int32)
    e_inb = ((e_ijk >= 1) & (e_ijk < shape - 1)).all(axis=1)
    air_mask[e_ijk[e_inb, 0], e_ijk[e_inb, 1], e_ijk[e_inb, 2]] = True
    air_mask = ndimage.binary_dilation(air_mask, iterations=2)
    if ray_air_pts:
        ap = np.vstack(ray_air_pts)
        a_ijk = np.rint((ap - origin) / vox).astype(np.int32)
        a_inb = ((a_ijk >= 1) & (a_ijk < shape - 1)).all(axis=1)
        air_mask[a_ijk[a_inb, 0], a_ijk[a_inb, 1], a_ijk[a_inb, 2]] = True
    air_mask &= ~surf_near

    w_grid = np.zeros((nx, ny, nz), dtype=np.float32)
    t_grid = np.zeros((nx, ny, nz), dtype=np.float32)

    border = np.zeros((nx, ny, nz), dtype=bool)
    border[0, :, :] = border[-1, :, :] = True
    border[:, 0, :] = border[:, -1, :] = True
    border[:, :, 0] = border[:, :, -1] = True
    w_grid[border] = 10.0
    t_grid[border] = -1.0

    w_grid[air_mask] = 1.5
    t_grid[air_mask] = 1.0

    w_surf = np.where(surf_occ, 1.5 * np.minimum(np.log1p(surf_count.reshape(nx, ny, nz)), 3.0), 0.0).astype(np.float32)
    w_grid += w_surf

    w_flat = w_grid.ravel().astype(np.float64)
    rhs = (-div.ravel() + (w_grid * t_grid).ravel()).astype(np.float64)

    idx_all = np.arange(n_vox, dtype=np.int32).reshape(nx, ny, nz)
    diag = w_flat.copy()
    rows, cols, vals = [], [], []
    for axis in (0, 1, 2):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[axis] = slice(0, -1)
        sl1[axis] = slice(1, None)
        a = idx_all[tuple(sl0)].ravel()
        b = idx_all[tuple(sl1)].ravel()
        np.add.at(diag, a, 1.0)
        np.add.at(diag, b, 1.0)
        rows.extend([a, b])
        cols.extend([b, a])
        vals.extend([np.full(len(a), -1.0), np.full(len(b), -1.0)])
    rows.append(np.arange(n_vox, dtype=np.int32))
    cols.append(np.arange(n_vox, dtype=np.int32))
    vals.append(diag)
    system = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_vox, n_vox),
    )
    precond = sparse.diags(1.0 / np.maximum(diag, 1e-6))
    phi_flat, cg_info = cg(system, rhs, M=precond, rtol=1e-4, maxiter=250)
    phi = phi_flat.reshape(nx, ny, nz).astype(np.float32)

    verts, faces, _, _ = marching_cubes(phi, level=0.0, allow_degenerate=False)
    tri = verts[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    cent = tri.mean(axis=1)
    fn_u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    probe = np.clip(np.rint(cent + 0.5 * fn_u).astype(int), 0, shape - 1)
    if float(np.median(phi[probe[:, 0], probe[:, 1], probe[:, 2]])) < 0:
        faces = faces[:, [0, 2, 1]]

    v_world = verts * vox + origin
    faces = faces.astype(np.int32)
    arch_stats = {}
    if refine_architecture:
        v_world = bilateral_normal_smooth(
            v_world, faces, normal_iters=5, vertex_iters=6, sigma_angle_deg=22.0, max_disp_m=max(0.05, 1.8 * vox),
        )
        v_world, arch_stats = snap_architectural_planes(
            v_world, faces, max_planes=6, dist_tol_m=max(0.065, 1.8 * vox), normal_cos=0.90,
            min_plane_area_m2=1.2, blend=0.85,
        )
    elif smooth_iters:
        v_world = taubin_smooth(v_world, faces, iterations=smooth_iters)
    stats = dict(
        method="poisson",
        voxel_m=round(vox, 4),
        grid_shape=[nx, ny, nz],
        cg_info=int(cg_info),
        surface_voxels=int(surf_occ.sum()),
        air_voxels=int(air_mask.sum()),
        refine_architecture=bool(refine_architecture),
        **arch_stats,
    )
    return v_world, faces, stats
