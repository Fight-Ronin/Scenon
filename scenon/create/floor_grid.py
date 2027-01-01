"""Floor support, collision shells and projected occupancy."""
import math

import numpy as np

from ..core.collision import components
from ..core.scene import merge_geometry
from .canopy import _projected_areas, _union_measure
from .clearance import PLAYER_HEIGHT, PLAYER_RADIUS, _floor_geometry, _height_field, _walk_floor_faces
from .elevation import RIM_HEIGHT_TOLERANCE, _is_walkable_surface_uid
from .sweep import _clip_height, _point_to_segment_dist2
from .local_clearance import LocalObstacles, _is_closed_cycle


def _rasterize_obstacle_triangles(xs: np.ndarray, zs: np.ndarray, tris_xz: np.ndarray,
                                  clearance: float) -> np.ndarray:
    """Mark grid cells within `clearance` horizontally of any 2D obstacle triangle."""
    nx, nz = len(xs), len(zs)
    blocked = np.zeros((nx, nz), dtype=bool)
    if not len(tris_xz):
        return blocked
    c2 = clearance * clearance
    tris_xz = np.asarray(tris_xz, dtype=float)
    x0, z0 = (tris_xz.min(axis=1) - clearance).T
    x1, z1 = (tris_xz.max(axis=1) + clearance).T
    rows = xs.searchsorted(x0), xs.searchsorted(x1, side="right")
    cols = zs.searchsorted(z0), zs.searchsorted(z1, side="right")
    for tri, i0, i1, j0, j1 in zip(tris_xz, *rows, *cols):
        # Dense meshes often project thousands of faces onto already occupied cells.
        if i0 >= i1 or j0 >= j1 or blocked[i0:i1, j0:j1].all():
            continue
        sub_x, sub_z = xs[i0:i1, None], zs[None, j0:j1]
        ax, az = float(tri[0, 0]), float(tri[0, 1])
        bx, bz = float(tri[1, 0]), float(tri[1, 1])
        cx, cz = float(tri[2, 0]), float(tri[2, 1])
        # Inside 2D triangle test (handles both CW and CCW winding) plus edge clearance.
        s1 = (bx - ax) * (sub_z - az) - (bz - az) * (sub_x - ax)
        s2 = (cx - bx) * (sub_z - bz) - (cz - bz) * (sub_x - bx)
        s3 = (ax - cx) * (sub_z - cz) - (az - cz) * (sub_x - cx)
        inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        inside &= (bx - ax) * (cz - az) != (bz - az) * (cx - ax)
        near = (
            inside
            | (_point_to_segment_dist2(sub_x, sub_z, ax, az, bx, bz) <= c2)
            | (_point_to_segment_dist2(sub_x, sub_z, bx, bz, cx, cz) <= c2)
            | (_point_to_segment_dist2(sub_x, sub_z, cx, cz, ax, az) <= c2)
        )
        blocked[i0:i1, j0:j1] |= near
    return blocked


def _shells(obj):
    """Weld each material's indexed surface before joining any open seams."""
    fragments = []
    for part in obj.parts.values():
        if not len(part.mesh.faces):
            continue
        # components welds duplicate GLB positions before splitting, preserving
        # indexed neighbours even when independent solids share a cap.
        for body in components(part.mesh):
            if body.is_watertight:
                yield body
            else:
                fragments.append(body)
    if len(fragments) > 1 and len(obj.parts) > 1:
        yield from components(merge_geometry(fragments))
    else:
        yield from fragments


def _placement_triangles(obj, world_mesh, floor_y, *, height=2.2):
    """Recover independent closed shells, welding open fragments across material seams."""
    low, high = floor_y + .04, floor_y + height
    mesh = world_mesh
    if len(mesh.faces) != sum(len(p.mesh.faces) for p in obj.parts.values()):
        mesh = obj.world_mesh()  # Restore caps removed by floor extraction.
    # GLB stores positions as float32. A face exactly at player height
    # can come back a fraction of a micron below the authored plane.
    tolerance = 1e-6
    if mesh.bounds[1, 1] <= low + tolerance or mesh.bounds[0, 1] >= high - tolerance:
        return
    # Only volumes spanning the entire band can hide an interior from projected
    # faces. All other occupied columns have at least one surface in the band.
    if mesh.bounds[0, 1] > low + tolerance or mesh.bounds[1, 1] < high - tolerance:
        bodies = [(mesh, False)]
    else:
        bodies = ((body.apply_transform(obj.mesh_transform), _is_closed_cycle(body)) for body in _shells(obj))
    for body, closed in bodies:
        tris = body.triangles
        ys = tris[:, :, 1]
        band = (ys.max(1) > low + tolerance) & (ys.min(1) < high - tolerance)
        if band.any():
            clipped = _clip_height(_clip_height(tris[band], low, 1), high, -1)
            yield clipped, closed and ys.min() <= low + tolerance and ys.max() >= high - tolerance


def _portal_samples(axis, bounds, margin):
    """Add centers of narrow openings and samples just outside padded faces."""
    if not bounds:
        return axis
    lo, hi = np.asarray(bounds).T
    cuts = np.unique(np.r_[lo - margin, hi + margin])
    cuts = cuts[(cuts > axis[0]) & (cuts < axis[-1])]
    gaps = np.diff(cuts)
    mids = cuts[:-1] + gaps / 2
    # Bound the Cartesian product even for highly fragmented scenes.
    narrow = mids[np.argsort(gaps)[:96]]
    if len(cuts) > 96:
        cuts = cuts[np.linspace(0, len(cuts) - 1, 96, dtype=int)]
    return np.unique(np.r_[axis, narrow, cuts])


def _block_slice_interiors(blocked, xs, zs, tris, floor_y):
    """Fill horizontal sections by counting +X ray crossings, independently per part."""
    y = floor_y + .06
    above = tris[:, :, 1] > y
    face, edge = np.nonzero(above != np.roll(above, 1, axis=1))
    if not len(face):
        return
    # Each straddling face has two crossing edges. Interpolate low to high
    # so adjacent faces produce identical endpoints on their shared edge.
    low = np.where(above[face, edge], edge - 1, edge)
    high = np.where(above[face, edge], edge, edge - 1)
    a, b = tris[face, low], tris[face, high]
    t = (y - a[:, 1]) / (b[:, 1] - a[:, 1])
    segments = (a[:, ::2] + t[:, None] * (b[:, ::2] - a[:, ::2])).reshape(-1, 2, 2)
    (x0, z0), (x1, z1) = segments.transpose(1, 2, 0)
    # Half-open Z spans count a shared vertex once. Bin each crossing
    # at the first X it no longer affects, then sum from right to left.
    k, j = np.nonzero((z0[:, None] > zs) != (z1[:, None] > zs))
    cross = x0[k] + (zs[j] - z0[k]) * (x1[k] - x0[k]) / (z1[k] - z0[k])
    hits = np.zeros((len(xs) + 1, len(zs)), dtype=np.int32)
    np.add.at(hits, (xs.searchsorted(cross), j), 1)
    parity = hits[::-1].cumsum(axis=0)[::-1] % 2
    # An unpaired crossing of an open panel cannot enclose a solid.
    blocked |= (parity[1:] != 0) & (parity[0] == 0)


class _Obstacles(dict):
    """Projected triangles by UID, with separate masks for solid interiors."""

    def __init__(self):
        super().__init__()
        self.interiors = {}

    def blocked(self, xs, zs, margin, uids=None):
        owners = self.keys() if uids is None else uids
        faces = [self[uid] for uid in owners]
        mask = _rasterize_obstacle_triangles(xs, zs, np.vstack(faces) if faces else [], margin)
        for uid in self.interiors.keys() & owners:
            mask |= self.interiors[uid]
        return mask


def _rim_distances(X, Z, heights, rim):
    """Measure each layer against rims in its own elevation band."""
    distances = np.full_like(heights, np.inf)
    for a, b in rim:
        dx, dy, dz = b-a
        x, z = X-a[0], Z-a[2]
        t = np.clip((x*dx + z*dz)/(dx*dx + dz*dz), 0., 1.)
        d2 = (x-t*dx)**2 + (z-t*dz)**2
        y = a[1] + t*dy
        if heights.ndim == 3:
            d2, y = d2[..., None], y[..., None]
        np.minimum(distances, d2, out=distances, where=abs(heights-y) <= RIM_HEIGHT_TOLERANCE)
    return distances


def _floor_grid(scene, observation, boundary, strict, *, placement=False, adaptive_margin=None, anchors=()):
    """Rasterize the union of walkable faces and collect obstacles in the requested height band."""
    named, floor_y, non_floor_meshes = _floor_geometry(scene, include_visuals=placement, named=True)
    floors = [mesh for _, mesh in named]
    field = _height_field(floors, floor_y, placement_uids=[uid for uid, _ in named] if placement else ())
    floor_boxes = [mesh.bounds for mesh in floors]
    if not floor_boxes:
        if placement:
            return None  # Never suggest a placement on inferred observation bounds.
        # A completely steep named surface must never acquire a synthetic floor.
        floor_boxes = [mesh.bounds for uid, mesh in non_floor_meshes if _is_walkable_surface_uid(uid)]
        if floor_boxes:
            strict = True
        else:
            x_lo, x_hi, z_lo, z_hi = observation["floor_bounds"]
            floor_boxes.append((np.array([x_lo, -0.2, z_lo]), np.array([x_hi, 0.0, z_hi])))
    gx_lo, _, gz_lo = np.min([b[0] for b in floor_boxes], axis=0)
    gx_hi, _, gz_hi = np.max([b[1] for b in floor_boxes], axis=0)

    step, limit = (.04, 360) if placement else (.08, 180)
    nx = max(4, min(limit, math.ceil((gx_hi - gx_lo) / step) + 1))
    nz = max(4, min(limit, math.ceil((gz_hi - gz_lo) / step) + 1))
    xs = np.linspace(gx_lo, gx_hi, nx)
    zs = np.linspace(gz_lo, gz_hi, nz)
    obs_by_uid, shells = _Obstacles(), []
    bounds = ([], [])
    if field:
        obs_by_uid = LocalObstacles(field, 2.2 if placement else PLAYER_HEIGHT, placement=placement)
        field.reference = observation.get("start_y")
        for (uid, mesh), mask in zip(named, field.floor_masks):
            obj = scene.instances[uid]
            bodies = (body.apply_transform(obj.mesh_transform) for body in _shells(obj))
            obs_by_uid.add_floor(uid, mesh, mask, bodies=bodies)
        for uid, mesh in non_floor_meshes:
            obj = scene.instances[uid]
            for body in _shells(obj):
                body.apply_transform(obj.mesh_transform)
                obs_by_uid.add(uid, body.triangles, closed=_is_closed_cycle(body))
            if adaptive_margin is not None:
                for k, spans in enumerate(bounds):
                    spans.append(mesh.bounds[:, 2*k])
    for uid, mesh in (() if field else non_floor_meshes):
        faces = []
        for tris, closed in _placement_triangles(scene.instances[uid], mesh, floor_y,
                                                  height=2.2 if placement else PLAYER_HEIGHT):
            if closed:
                shells.append((uid, tris))
            faces.append(tris[:, :, ::2])
            if adaptive_margin is not None:
                for k, spans in enumerate(bounds):
                    coords = faces[-1][:, :, k]
                    spans.append((coords.min(), coords.max()))
                    # Interior jambs can belong to a single wall mesh. Keep
                    # the axis-aligned edges even when its AABB spans the gap.
                    flat = np.ptp(coords, axis=1) < 1e-7
                    spans.extend((v, v) for v in np.unique(coords[flat, 0]))
        if faces:
            obs_by_uid[uid] = np.vstack(faces)

    grid_diag = .5 * math.hypot(xs[1] - xs[0], zs[1] - zs[0])
    if adaptive_margin is not None:
        xs = _portal_samples(xs, bounds[0], adaptive_margin)
        zs = _portal_samples(zs, bounds[1], adaptive_margin)
        if len(anchors):
            ax, az = np.asarray(anchors).T
            xs = np.union1d(xs, ax[(gx_lo <= ax) & (ax <= gx_hi)])
            zs = np.union1d(zs, az[(gz_lo <= az) & (az <= gz_hi)])
        grid_diag = 0.  # Adaptive routes certify the rounded segments directly.
    X, Z = np.meshgrid(xs, zs, indexing="ij")

    edges = [] if boundary is None else boundary
    if field:
        floor_y = obs_by_uid.surface_y = field.raster(xs, zs, layered=not placement)
        supported = np.isfinite(floor_y)
        triangles = field.xz
    else:
        tops = [mesh.triangles[_walk_floor_faces(mesh, floor_y), :, ::2] for mesh in floors]
        if not floors and not strict:
            corners = np.array([[gx_lo, gz_lo], [gx_lo, gz_hi], [gx_hi, gz_hi], [gx_hi, gz_lo]])
            tops.append(corners[[[0, 1, 2], [0, 2, 3]]])
        triangles = np.vstack(tops) if tops else np.empty((0, 3, 2))
        triangles = triangles[_projected_areas(triangles) > 0]
        # Roundoff on a shared triangle edge must not punch holes in a flat slab.
        supported = _rasterize_obstacle_triangles(xs, zs, triangles, 1e-9 if placement else 0.)

    # The half-cell diagonal protects diagonal A* steps and rounded waypoints.
    inset = (.15 if placement else PLAYER_RADIUS) + grid_diag + .001
    if field is not None and field.needs_local_rim and not placement:
        edges.extend(field.support_rim[:, :, ::2])
        edge_dist2 = _rim_distances(X, Z, floor_y, field.support_rim)
    else:
        if field is None or not field.can_stack:
            _union_measure(triangles, boundary=edges)
        if placement:
            X, Z = X.round(2), Z.round(2)  # Measure at the reported center.
            if field:
                edges.extend(field.selection_edges())
        edge_dist2 = np.full_like(X, np.inf)
        for (ax, az), (bx, bz) in edges:
            np.minimum(edge_dist2, _point_to_segment_dist2(X, Z, ax, az, bx, bz), out=edge_dist2)
    supported &= edge_dist2 >= inset**2

    for uid, tris in shells:
        if uid not in obs_by_uid.interiors:
            obs_by_uid.interiors[uid] = np.zeros_like(supported)
        _block_slice_interiors(obs_by_uid.interiors[uid], xs, zs, tris, floor_y)
    return xs, zs, floor_y, supported, obs_by_uid, grid_diag, edge_dist2
