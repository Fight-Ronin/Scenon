"""Surface measurements and static layout checks on a shared editable Scene.

Clearance is an array of reserved world-space boxes (min, max), in metres.
The caller owns the route and any engine-specific body dimensions.
"""
import numpy as np
import trimesh
from scipy.spatial import ConvexHull, QhullError

from .collision import MIN_OVERLAP, collisions, components, intersects, overlap
from .tolerances import EPS
from .visibility import depth_buffer


def _clip_z_triangles(verts, faces, z_cut, keep_below: bool):
    """Keep whole faces by index and triangulate only polygons crossing the cut."""
    z = verts[faces, 2]
    lo, hi = z.min(axis=1), z.max(axis=1)
    whole = hi <= z_cut if keep_below else (lo >= z_cut) & (hi > z_cut)
    points, fragments = [], []
    for face in faces[(lo < z_cut) & (hi > z_cut)]:
        poly = []
        for i, j in zip(face, np.roll(face, -1)):
            a, b = verts[i], verts[j]
            if (a[2] <= z_cut if keep_below else a[2] >= z_cut):
                poly.append(i)
            if a[2] < z_cut < b[2] or b[2] < z_cut < a[2]:
                poly.append(len(verts) + len(points))
                points.append(a + (b - a) * ((z_cut - a[2]) / (b[2] - a[2])))
        fragments.extend((poly[0], poly[k], poly[k+1]) for k in range(1, len(poly)-1))
    if not fragments:
        return verts, faces[whole]
    return np.vstack((verts, points)), np.vstack((faces[whole], fragments))


def _enclosure_exits(crossings, inside):
    """Find the first return to open air along each enclosed ray."""
    pixels, heights, directions, labels = zip(*crossings)
    pixel, z, direction = map(np.concatenate, (pixels, heights, directions))
    if any(labels):
        component = np.repeat(labels, [len(p) for p in pixels])
        # Sweep from above to recover each open component's winding on
        # both sides of every hit. Only changes in its positive part count.
        ids = np.flatnonzero(component)
        ids = ids[np.lexsort((direction[ids], z[ids], pixel[ids], component[ids]))[::-1]]
        starts = np.r_[0, 1 + np.flatnonzero(
            (np.diff(pixel[ids]) != 0) | (np.diff(component[ids]) != 0))]
        cumulative = np.r_[0, np.cumsum(direction[ids])]
        below = cumulative[1:] - np.repeat(cumulative[starts], np.diff(np.r_[starts, len(ids)]))
        above = below - direction[ids]
        direction[ids] = np.maximum(0, below) - np.maximum(0, above)
    # Process entries before exits at coincident heights so touching solids
    # have no air gap. Each ray is clear when its net exits equal its total.
    order = np.lexsort((direction, z, pixel))
    pixel, z = pixel[order], z[order]
    balance = np.cumsum(direction[order])
    ends = np.flatnonzero(np.r_[pixel[1:] != pixel[:-1], True])
    clear = balance == np.repeat(balance[ends], np.diff(np.r_[-1, ends]))
    exits = np.full(inside.shape, np.inf)
    np.minimum.at(exits.ravel(), pixel[clear], z[clear])
    return exits


def _column_hits(triangles, lo, hi, mask):
    """Yield barycentric heights inside each triangle's clipped pixel bounds."""
    size = len(mask)
    xs, ys = lo[:, None] + (np.arange(size) + .5) * (hi - lo)[:, None] / size
    lower = triangles[:, :, :2].min(axis=1)
    upper = triangles[:, :, :2].max(axis=1)
    x0, x1 = xs.searchsorted(lower[:, 0]), xs.searchsorted(upper[:, 0], side="right")
    y0, y1 = ys.searchsorted(lower[:, 1]), ys.searchsorted(upper[:, 1], side="right")
    ab = triangles[:, 1] - triangles[:, 0]
    ac = triangles[:, 2] - triangles[:, 0]
    area = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    active = (x0 < x1) & (y0 < y1) & (abs(area) > 1e-12)

    for i in np.flatnonzero(active):
        region = np.s_[y0[i]:y1[i], x0[i]:x1[i]]
        px, py = xs[None, x0[i]:x1[i]], ys[y0[i]:y1[i], None]
        upward = area[i] > 0
        a, b, c = triangles[i] if upward else triangles[i, ::-1]
        hit = mask[region].copy()
        if not hit.any():
            continue
        # Orient coverage CCW. Evaluate shared edges from the same endpoint
        # in both triangles, including ties only on the top-left side.
        weights = []
        for p, q in ((b, c), (c, a), (a, b)):
            dx, dy = q[0] - p[0], q[1] - p[1]
            top_left = dy < 0 or (dy == 0 and dx > 0)
            origin = p if top_left else q
            edge = dx * (py - origin[1]) - dy * (px - origin[0])
            hit &= edge >= 0 if top_left else edge > 0
            weights.append(edge)
        if not hit.any():
            continue
        w, u, v = weights
        z = (w * a[2] + u * b[2] + v * c[2]) / abs(area[i])
        yield i, region, upward, hit, z


def _parent_crossings(triangles, lo, hi, z_cut, has_b, open_comp):
    """Accumulate winding and face heights at the selected column cuts."""
    winding = np.zeros(z_cut.shape, dtype=np.int32)
    enclosing_top = np.full_like(z_cut, -np.inf)
    up_below = np.full_like(z_cut, -np.inf)
    down_below = np.full_like(z_cut, -np.inf)
    any_up = np.zeros_like(has_b)
    multiple = False
    # Faces are contiguous by component. Reuse one scratch grid for all
    # open components, leaving closed shells in the shared signed winding.
    component = 0
    target = winding
    scratch = np.zeros_like(winding) if open_comp.any() else None
    for i, region, upward, hit, z in _column_hits(triangles, lo, hi, has_b):
        if scratch is not None and component != open_comp[i]:
            if component:
                winding += np.maximum(0, scratch)
                scratch.fill(0)
            component = open_comp[i]
            target = scratch if component else winding
        above = hit & (z > z_cut[region])
        below = hit & ~above
        # A closed overhang contributes one entry and one exit, even when
        # another solid crosses it. A net exit puts the cut inside solid.
        if upward:
            target[region] += above
            any_up[region] |= hit
            top = enclosing_top[region]
            multiple = multiple or (above & np.isfinite(top)).any()
            np.maximum(top, z, out=top, where=above)
            deck = up_below[region]
        else:
            target[region] -= above
            deck = down_below[region]
        np.maximum(deck, z, out=deck, where=below)
    if component:
        winding += np.maximum(0, scratch)
    return winding, enclosing_top, up_below, down_below, any_up, multiple


def _support_triangles(mesh, rotation):
    """Label open components by positive IDs and all closed faces by zero."""
    def closed(part):
        return (part.is_watertight and part.is_winding_consistent
                and np.all(part.edges[:, 0] != part.edges[:, 1]))

    # Weld chart seams for comparison only. Keep original indices for
    # components() to distinguish closed shells sharing a masonry cap.
    finite = np.isfinite(mesh.vertices).all()
    faces = np.asarray(mesh.faces)
    if finite:
        welded = trimesh.Trimesh(mesh.vertices, faces, process=False)
        welded.merge_vertices(merge_tex=True, merge_norm=True)
        faces = np.asarray(welded.faces)
    # Rotate without reversing so opposite sides of a shared cap survive.
    columns = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
    directed = np.take_along_axis(faces, columns, axis=1)
    keep, _ = trimesh.grouping.unique_rows(directed)
    if len(keep) != len(faces):
        mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[np.sort(keep)], process=False)

    watertight = closed(mesh)
    if watertight or not finite:
        return mesh.triangles @ rotation.T, np.full(len(mesh.faces), int(not watertight))
    shells = components(mesh)
    triangles = np.concatenate([part.triangles for part in shells])
    labels = [0 if closed(part) else i for i, part in enumerate(shells, 1)]
    return triangles @ rotation.T, np.repeat(labels, [len(part.faces) for part in shells])


def _parent_heights(mesh, rotation, lo, hi, z_cut, has_b, *, child_bounds=None):
    """Find the support or the top of the solid enclosing each local cut."""
    triangles, open_comp = _support_triangles(mesh, rotation)
    patches = open_comp != 0
    winding, enclosing_top, up_below, down_below, any_up, multiple = _parent_crossings(
        triangles, lo, hi, z_cut, has_b, open_comp)
    inside_solid = has_b & (winding > 0) & np.isfinite(enclosing_top)
    open_up = has_b & (winding <= 0) & np.isfinite(up_below)
    open_down = has_b & (winding == 0) & ~any_up & np.isfinite(down_below)
    # A disconnected closed solid (above or below) can hide a reversed open patch.
    # Only in columns where a downward face sits above every upward face below
    # z_cut, check the open components for upward faces.
    ambiguous = has_b & (winding == 0) & any_up & np.isfinite(down_below) & (down_below > up_below)
    if ambiguous.any() and patches.any() and not patches.all():
        for _, region, upward, hit, z in _column_hits(triangles[patches], lo, hi, ambiguous):
            if upward:
                ambiguous[region] &= ~hit
        open_down |= ambiguous
    # Only enclosed columns with multiple tops can need a sorted exit search.
    # Avoid storing crossings for the common open-air and single-block cases.
    if multiple and inside_solid.any():
        crossings = []
        for i, region, upward, hit, z in _column_hits(triangles, lo, hi, inside_solid):
            above = hit & (z > z_cut[region])
            if above.any():
                rows, cols = np.nonzero(above)
                pixel = (rows + region[0].start) * len(z_cut) + cols + region[1].start
                direction = np.full(len(pixel), 1 if upward else -1, dtype=np.int8)
                crossings.append((pixel, z[above], direction, open_comp[i]))
        enclosing_top = _enclosure_exits(crossings, inside_solid)
    # With only open sheets, a reversed deck below and a downward sheet
    # before the first upward hit leave no unambiguous support surface.
    if patches.all():
        reversed_deck = inside_solid & np.isfinite(down_below) & ~np.isfinite(up_below)
        if reversed_deck.any():
            for _, region, upward, hit, z in _column_hits(triangles, lo, hi, reversed_deck):
                if not upward:
                    inside_solid[region] &= ~(hit & (z > z_cut[region]) & (z < enclosing_top[region]))
    z_a = np.full_like(z_cut, np.nan)
    z_a[inside_solid] = enclosing_top[inside_solid]
    z_a[open_up] = up_below[open_up]
    z_a[open_down] = down_below[open_down]
    # A tall child can just graze the underside of an overhang. Only accept
    # a deck beneath it if the lower probe is in open air.
    if child_bounds is not None and inside_solid.any():
        b_lo, b_hi = child_bounds
        probe = inside_solid & (b_hi - b_lo > .02)
        if probe.any():
            z_alt = z_cut.copy()
            z_alt[probe] = np.maximum(b_lo[probe] + EPS, b_hi[probe] - .008 - EPS)
            alt_winding, _, alt_up, alt_down, *_ = _parent_crossings(triangles, lo, hi, z_alt, probe, open_comp)
            # The highest faces at or below z_cut must show an entry and
            # no exit in (z_alt, z_cut]. Also exclude obstructions below it.
            grazing = probe & (alt_winding == 0) & np.isfinite(alt_up)
            grazing &= (down_below > z_alt) & (up_below <= z_alt)
            grazing &= ~(np.isfinite(alt_down) & (alt_down > alt_up + EPS))
            # Require a closed underside for the grazing exception.
            if grazing.any() and patches.any():
                for _, region, _, hit, z in _column_hits(triangles[patches], lo, hi, grazing):
                    grazing[region] &= ~(hit & (z > z_alt[region]))
            z_a[grazing] = alt_up[grazing]
    return z_a


def _fix_winding(mesh):
    """Align face winding across shared edges on a watertight component without networkx."""
    faces = np.asarray(mesh.faces, int).copy()
    if len(faces) < 2:
        return
    edge_faces = {}
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_faces.setdefault(key, []).append((fi, u < v))
    adj = [[] for _ in range(len(faces))]
    for inc in edge_faces.values():
        if len(inc) == 2:
            (f0, d0), (f1, d1) = inc
            same_dir = d0 == d1
            adj[f0].append((f1, same_dir))
            adj[f1].append((f0, same_dir))
    visited = np.zeros(len(faces), dtype=bool)
    flip = np.zeros(len(faces), dtype=bool)
    for start in range(len(faces)):
        if visited[start]:
            continue
        visited[start] = True
        stack = [start]
        while stack:
            cur = stack.pop()
            for nb, same_dir in adj[cur]:
                if not visited[nb]:
                    visited[nb] = True
                    flip[nb] = flip[cur] ^ same_dir
                    stack.append(nb)
    if flip.any():
        faces[flip] = faces[flip, ::-1]
        mesh.faces = faces


def center_of_mass_3d(mesh):
    """Compute the 3D uniform-density center of mass (volume-weighted if closed, else area-weighted)."""
    if not len(mesh.vertices) or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        return None

    # Weld GLB chart seams without changing the original mesh.
    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    all_closed = True
    total_vol = 0.0
    v_num = np.zeros(3)
    for part in components(welded):
        # Integrate near the origin so world offsets don't swamp small volumes.
        origin = part.vertices.mean(axis=0)
        local = trimesh.Trimesh(part.vertices - origin, part.faces, process=False)
        if local.is_watertight and not local.is_winding_consistent:
            _fix_winding(local)
        if not (local.is_watertight and local.is_winding_consistent):
            all_closed = False
            break
        scale = float(local.extents.max())
        if not (scale > 0.0 and np.isfinite(scale)):
            all_closed = False
            break
        # Trimesh divides by volume to compute the centroid even for flat shells.
        with np.errstate(divide="ignore", invalid="ignore"):
            vol = abs(float(local.volume))  # Reversed shells still have positive mass.
            center = local.center_mass + origin
        if not np.isfinite(vol) or vol <= 1e-9 * scale ** 3 or not np.isfinite(center).all():
            all_closed = False
            break
        total_vol += vol
        v_num += vol * center

    if all_closed and total_vol > 0.0:
        return v_num / total_vol
    # If any shell is open, use the same surface density for all faces.
    areas = np.asarray(mesh.area_faces, float)
    total = float(areas.sum())
    if total > 1e-12:
        return (mesh.triangles_center.T @ areas) / total
    return (mesh.vertices.max(0) + mesh.vertices.min(0)) / 2


def _center_of_mass(mesh, rotation):
    """Project the uniform-density center of mass onto the contact plane."""
    com = center_of_mass_3d(mesh)
    return None if com is None else com @ rotation[:2].T


def _surface(a, b, axis, *, patch_out=None, support_out=None):
    """Measure directional gaps on a shared grid normal to the supplied axis.

    A distant telephoto camera estimates the child's local depth range.
    Parent triangles are sampled directly at the parallel grid centers.
    """
    if not len(a.vertices) or not len(b.vertices) or not len(a.faces) or not len(b.faces):
        return None, None, False, 0
    n = np.asarray(axis, float)
    if n.shape != (3,) or not np.isfinite(n).all():
        raise ValueError("invalid contact normal")
    scale = float(np.max(np.abs(n)))
    if scale <= 0.0:
        raise ValueError("invalid contact normal")
    n_scaled = n / scale
    scaled_norm = float(np.linalg.norm(n_scaled))
    if scale < 1e-8 and scaled_norm * scale < 1e-8:
        raise ValueError("invalid contact normal")
    n = n_scaled / scaled_norm
    x=np.cross(n,np.eye(3)[np.argmin(abs(n))])
    x/=np.linalg.norm(x)
    r=np.stack([x,np.cross(n,x),n])
    aa,bb=[np.asarray(m.vertices)@r.T for m in (a,b)]
    lo=np.maximum(aa.min(0),bb.min(0))[:2]
    hi=np.minimum(aa.max(0),bb.max(0))[:2]
    if np.any(hi-lo<=1e-6):
        return None,None,False,0
    size = 128

    def _sample_grid(lo_w, hi_w):
        k = np.eye(3)
        k[[0, 1], [0, 1]] = 1e5 * size / (hi_w - lo_w)
        k[:2, 2] = (size - 1) / 2
        eye = np.r_[(lo_w + hi_w) / 2, -1e5]

        def facing(sign):
            pt = bb.copy()
            pt[:, 2] *= sign
            return depth_buffer(pt, b.faces, np.eye(3), eye, k, (size, size), .01)[0] - 1e5

        b_lo, b_hi = facing(1), -facing(-1)
        has_b = np.isfinite(b_lo) & np.isfinite(b_hi)
        if not has_b.any():
            return None, None, None, None
        # Keep a flush deck even where the child is thinner than the tolerance.
        z_cut = np.maximum(b_hi - EPS, b_lo + EPS)
        z_a = _parent_heights(a, r, lo_w, hi_w, z_cut, has_b, child_bounds=(b_lo, b_hi))
        gap = b_lo - z_a
        valid = has_b & np.isfinite(gap)
        return gap, valid, (float(gap[valid].min()) if valid.any() else None), z_a

    def _support_samples(lo_w, hi_w, gap, valid, minimum):
        sy, sx = np.nonzero(valid & (gap <= minimum + .002))
        return lo_w + (np.c_[sx, sy] + .5) * (hi_w - lo_w) / size

    def _zoom_window(points, lo_w, hi_w):
        span = hi_w - lo_w
        pad = 2.0 * span / size
        lower = np.maximum(lo_w, points.min(0) - pad)
        upper = np.minimum(hi_w, points.max(0) + pad)
        if np.all(upper - lower > 1e-6) and (upper - lower).max() < .9 * span.max():
            return lower, upper

    gap, valid, value, z_a = _sample_grid(lo, hi)
    if value is None:
        return None, None, False, 0
    # Penetration is an area statistic over the full overlap, even after zooming.
    p01 = float(np.quantile(gap[valid], .01))

    # A grounded foot can fall between grid centers while a higher foot is visible.
    # Probe compact candidate regions: lowest child vertices, flush stepped child
    # vertices (<= 2 mm from any parent deck below child top), and narrow raised
    # parent steps so arbitrarily tall steps never dilute the zoom window.
    low_support = []
    in_xy = ((bb[:, :2] >= lo - 1e-6) & (bb[:, :2] <= hi + 1e-6)).all(axis=1)
    if in_xy.any():
        low_bb = bb[in_xy]
        z_min = float(low_bb[:, 2].min())
        candidates = [low_bb[low_bb[:, 2] <= z_min + .002, :2]]
        in_xy_a = ((aa[:, :2] >= lo - 1e-6) & (aa[:, :2] <= hi + 1e-6)).all(axis=1)
        if in_xy_a.any():
            below_top = in_xy_a & (aa[:, 2] < float(low_bb[:, 2].max()) - .008)
            deck_z = np.sort(np.unique(aa[below_top, 2]))
            if len(deck_z):
                idx = np.searchsorted(deck_z, low_bb[:, 2], side="right") - 1
                flush = (idx >= 0) & (low_bb[:, 2] - deck_z[np.maximum(idx, 0)] <= .002)
                nxt = np.minimum(idx + 1, len(deck_z) - 1)
                flush |= (idx + 1 < len(deck_z)) & (deck_z[nxt] - low_bb[:, 2] <= .002)
                candidates.append(low_bb[flush, :2])
            raised = aa[below_top & (aa[:, 2] > float(z_a[valid].min()) + .002), :2]
            if len(raised):
                candidates.append(raised)
        base_lo, base_hi = lo, hi
        for pts in candidates:
            if len(pts) and (window := _zoom_window(pts, base_lo, base_hi)):
                l_gap, l_valid, l_val, _ = _sample_grid(*window)
                if l_val is None:
                    continue
                if l_val < value - 1e-4:
                    lo, hi = window
                    gap, valid, value = l_gap, l_valid, l_val
                    low_support.clear()
                elif l_val <= value + .002:
                    s_pts = _support_samples(*window, l_gap, l_valid, min(value, l_val))
                    if len(s_pts):
                        low_support.append(s_pts)

    # Keep the wider proximity patch separate from the load-bearing samples.
    y, x = np.nonzero(valid & (gap <= value + .008))
    patch = lo + (np.c_[x, y] + .5) * (hi - lo) / size

    # A wide canopy can leave only a few grid centers on a load-bearing foot.
    support_patch = _support_samples(lo, hi, gap, valid, value)
    if low_support:
        extra = np.vstack(low_support)
        support_patch = np.vstack([support_patch, extra]) if len(support_patch) else extra
    span = hi - lo
    if len(support_patch) and (len(support_patch) < 64 or
                               np.ptp(support_patch, axis=0).max() < .25 * span.max()):
        if window := _zoom_window(support_patch, lo, hi):
            z_gap, z_valid, z_val, _ = _sample_grid(*window)
            if z_val is not None:
                support_patch = _support_samples(*window, z_gap, z_valid, min(value, z_val))

    # When coarse sampling under-resolves a real foot (<3 pixels), promote refined support samples.
    if len(patch) < 3 <= len(support_patch):
        patch = support_patch
    if patch_out is not None and len(patch):
        # Project the actual contact samples back to the world plane.
        patch_out.extend(patch @ r[:2])
    if support_out is not None and len(support_patch):
        support_out.extend(support_patch @ r[:2])

    center = _center_of_mass(b, r)
    stable = False
    if len(support_patch) >= 3 and center is not None:
        try:
            eq = ConvexHull(support_patch).equations
            stable = bool(np.all(eq[:, :2] @ center + eq[:, 2] <= .001))
        except QhullError:
            stable = False
    return value, p01, stable, len(patch)


def _links(scene, edges):
    seen=set()
    for e in edges:
        key=e["kind"],e["parent"],e["child"]
        if key[0] not in {"support","contact","attach"} or key[1]==key[2] or key in seen:
            raise ValueError(key)
        seen.add(key)
        if not set(key[1:])<=scene.instances.keys():
            raise ValueError("unknown endpoint")
        yield key


def check(scene,edges,reference=None):
    """Check relationships against an immutable reference when available."""
    edges=list(edges)
    meshes={}
    def mesh(uid):
        if uid not in meshes:
            meshes[uid]=scene.instances[uid].world_mesh()
        return meshes[uid]
    rows=[]
    for e,(kind,a,b) in zip(edges,_links(scene,edges),strict=True):
        row=dict(kind=kind,parent=a,child=b)
        if kind=="attach":
            if reference is None:
                raise ValueError("attachments need the original scene")
            def relative(s):
                t=lambda uid:s.instances[uid].mesh_transform
                return np.linalg.solve(t(a),t(b))
            error=float(np.max(abs(relative(scene)-relative(reference))))
            row.update(relative_error=error,passed=error<=1e-5)
        else:
            axis=[0,1,0] if kind=="support" else e["normal"]
            gap,penetration,stable,count=_surface(mesh(a),mesh(b),axis)
            limit=.008
            if reference is not None:
                # A soft asset can already be compressed in the reference.
                _,old,_,_=_surface(reference.instances[a].world_mesh(),
                                    reference.instances[b].world_mesh(),axis)
                if old is not None:limit=max(limit,-old+.004)
            passed=(gap is not None and gap<=.009 and penetration>=-limit and count>=3
                    and (kind!="support" or stable))
            row.update(gap_m=gap,p01_m=penetration,stable=stable,patch=count,passed=bool(passed))
        rows.append(row)
    return dict(passed=all(r["passed"] for r in rows),rows=rows)


def groups(scene, edges, shifts):
    """Rigid closure, then connected components of the *moving* endpoints.

    Two objects on the same stationary support need not be edited together.
    Disjoint groups may still interact visually, so evaluate on the current scene.
    """
    links = list(_links(scene, edges))
    moving = set(shifts)
    if not moving <= scene.instances.keys():
        raise ValueError("unknown target")
    neighbours = {k: set() for k in scene.instances}
    for kind, a, b in links:
        if kind == "attach":
            neighbours[a].add(b)
            neighbours[b].add(a)
    pending = list(moving)
    while pending:
        new = neighbours[pending.pop()] - moving
        pending.extend(new)
        moving.update(new)
    for _, a, b in links:
        if a in moving and b in moving:
            neighbours[a].add(b)
            neighbours[b].add(a)
    result = []
    while moving:
        pending = [min(moving)]
        component = set()
        while pending:
            key = pending.pop()
            if key in moving:
                moving.remove(key)
                component.add(key)
                pending.extend(neighbours[key])
        result.append(sorted(component))
    return result


def _obstacles(scene):
    return {k: (o.original_collision.copy().apply_transform(o.mesh_transform)
                if o.original_collision is not None else o.world_mesh())
            for k, o in scene.instances.items() if o.collision}


def _boxes(clearance):
    a = np.asarray(clearance, float)
    if not a.size:
        return np.empty((0, 2, 3))
    if (a.ndim != 3 or a.shape[1:] != (2, 3) or not np.isfinite(a).all()
            or (a[:, 0] >= a[:, 1]).any()):
        raise ValueError("expected finite clearance boxes with positive extents")
    return a


def _blocked(mesh, boxes):
    # A doorway or arch can surround a reserved volume without blocking it.
    for i in np.flatnonzero((overlap(mesh.bounds, boxes) > MIN_OVERLAP).all(1)):
        if intersects(mesh, trimesh.creation.box(bounds=boxes[i])):
            yield int(i)


def inspect(scene, movable, edges=(), clearance=(), *, reference=None):
    """Check solid pairs touching a target, declared relations and reserved space."""
    movable = set(movable)
    if not movable <= scene.instances.keys():
        raise ValueError("unknown movable object")
    boxes = _boxes(clearance)
    meshes = _obstacles(scene)
    hits = collisions(meshes, movable)
    blocked = {k: ids for k, mesh in meshes.items() if (ids := list(_blocked(mesh, boxes)))}
    edges = list(edges)
    # Support tolerances are absolute. Only attachment offsets use the draft.
    rows = check(scene, [e for e in edges if e["kind"] != "attach"])["rows"]
    rows += check(scene, [e for e in edges if e["kind"] == "attach"],
                  reference if reference is not None else scene)["rows"]
    return dict(collisions=hits, blocked=blocked, relations=rows,
                passed=not hits and not blocked and all(r["passed"] for r in rows))
