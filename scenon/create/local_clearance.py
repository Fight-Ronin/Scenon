"""Clip collision shells against cylinders rooted at individual walk heights."""
import numpy as np
from scipy import ndimage

from ..core.collision import components
from .elevation import MAX_GRADIENT, MAX_STEP_HEIGHT, RIM_HEIGHT_TOLERANCE, WalkPoint
from .sweep import _clip_halfspace, _clip_height, _swept_hit
from .walk_search import layer_components
from .walk_snap import PLAYER_RADIUS


def _is_closed_cycle(mesh):
    """True for watertight shells and mod-2 closed multi-solid unions with shared rims."""
    if mesh.is_watertight:
        return True
    if not len(mesh.faces):
        return False
    welded = type(mesh)(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True)
    edges = welded.edges_sorted
    edges = edges[edges[:, 0] != edges[:, 1]]
    if not len(edges):
        return False
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts % 2 == 0).all())


def _near_edge(points, a, b, radius):
    delta = b-a
    offset = points-a
    t = (offset*delta).sum(1) / np.maximum((delta*delta).sum(1), 1e-24)
    return ((offset-t.clip(0, 1)[:, None]*delta)**2).sum(1) <= radius**2


def _face_hits(tri, points, low, high, radius):
    """Test the interior and all edges of a triangle clipped to each local band."""
    a, b, c = tri
    u, v = b-a, c-a
    det = u[0]*v[2]-u[2]*v[0]
    hits = np.zeros(len(points), bool)
    if abs(det) > 1e-14:
        x, z = (points-a[::2]).T
        s, t = (x*v[2]-z*v[0])/det, (z*u[0]-x*u[2])/det
        y = a[1]+s*u[1]+t*v[1]
        hits |= (s >= 0) & (t >= 0) & (s+t <= 1) & (y >= low) & (y <= high)
    # The other edges lie on the two clipping planes. Connect the clipped
    # endpoints of original edges which cross the same plane.
    cuts = ([], [])
    for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
        if a[1] > b[1]:
            a, b = b, a
        valid = (b[1] >= low) & (a[1] <= high)
        if not valid.any():
            continue
        if a[1] == b[1]:
            hits |= valid & _near_edge(points, a[None, ::2], b[None, ::2], radius)
            continue
        slope = (b-a)[::2]/(b[1]-a[1])
        p = a[::2]+np.maximum(0., low-a[1])[:, None]*slope
        q = b[::2]+np.minimum(0., high-b[1])[:, None]*slope
        hits |= valid & _near_edge(points, p, q, radius)
        for row, end, cross in zip(cuts, (p, q), (valid & (low >= a[1]), valid & (high <= b[1]))):
            for other, mask in row:
                hits |= cross & mask & _near_edge(points, end, other, radius)
            row.append((end, cross))
    return hits


def _inside(tris, points, levels):
    """Parity along +Y, with a half-open edge rule for coincident ray hits."""
    parity = np.zeros(len(points), bool)
    x, z = points.T
    for tri in tris:
        a, b, c = tri
        normal = np.cross(b-a, c-a)
        if abs(normal[1]) < 1e-14:
            continue
        inside = np.zeros_like(parity)
        for p, q in ((a, b), (b, c), (c, a)):
            if p[2] != q[2]:
                inside ^= ((p[2] > z) != (q[2] > z)) & (x < p[0]+(z-p[2])*(q[0]-p[0])/(q[2]-p[2]))
        y = a[1] - ((x-a[0])*normal[0]+(z-a[2])*normal[2])/normal[1]
        parity ^= inside & (y > levels)
    return parity


def _clip_base(points, levels, riser):
    """Only a certified riser gets a step allowance at its boundary."""
    if riser is None:
        return levels + .04 + 1e-6
    lip, grade = riser
    return levels + np.maximum(0., (points-lip) @ grade) + MAX_STEP_HEIGHT + 1e-6


def _crosses_rim(points, heights, rim):
    """Sweep each continuous portion against rims at the feet's elevation."""
    low, high = rim.min(1), rim.max(1)
    for (a, b), (y0, y1) in zip(points.reshape(-1, 2, 2), heights.reshape(-1, 2)):
        bottom, top = min(y0, y1)-RIM_HEIGHT_TOLERANCE, max(y0, y1)+RIM_HEIGHT_TOLERANCE
        near = ((low[:, 1] <= top) & (high[:, 1] >= bottom)
                & (low[:, ::2] <= np.maximum(a, b)+PLAYER_RADIUS).all(1)
                & (high[:, ::2] >= np.minimum(a, b)-PLAYER_RADIUS).all(1))
        if not near.any():
            continue
        # Clip long sloping edges to this band before projecting into XZ.
        edges = rim[near]
        p, q = edges.transpose(1, 0, 2)
        dy = q[:, 1]-p[:, 1]
        shift = np.clip(edges[:, :, 1], bottom, top)-edges[:, :, 1]
        t = np.divide(shift, dy[:, None], out=np.zeros_like(shift), where=dy[:, None] != 0)
        clipped = edges[:, :, ::2] + t[:, :, None]*(q-p)[:, None, ::2]
        if _swept_hit(a, b, clipped, PLAYER_RADIUS):
            return True
    return False


class LocalObstacles(dict):
    """Keep projected UID diagnostics alongside the original 3D shells."""

    def __init__(self, field, height, *, placement=False):
        super().__init__()
        self.field, self.height = field, height
        self.placement = placement
        self.shells = {}
        self.solids = {}
        self.ground = set()
        self.interiors = {}

    def add_solid(self, uid, tris):
        self.solids.setdefault(uid, []).append((tris, tris.min((0, 1)), tris.max((0, 1))))

    def add(self, uid, tris, *, closed=False, ground=False, riser=None):
        if not len(tris):
            return
        if ground:
            self.ground.add(uid)
        if closed:
            self.add_solid(uid, tris)
        self.shells.setdefault(uid, []).append((tris, riser))
        self[uid] = np.vstack([t[:, :, ::2] for t, _ in self.shells[uid]])

    def add_floor(self, uid, mesh, mask, *, bodies=None):
        """Keep closed volumes intact even when the filtered shell loses its caps."""
        for body in components(mesh) if bodies is None else bodies:
            if _is_closed_cycle(body):
                self.add_solid(uid, body.triangles)
        tris = mesh.triangles
        other = ~mask
        risers = []
        exposed = []
        for k in np.flatnonzero(other & (abs(mesh.face_normals[:, 1]) < 1e-7)):
            points = tris[k, :, ::2]
            normal = mesh.face_normals[k, ::2]
            tangent = normal[::-1] * [1, -1]
            along = points @ tangent
            a, b = points[along.argmin()], points[along.argmax()]
            top = tris[k, :, 1]
            cuts, inside, outside, grade = self.field.edge_profiles(
                a, b, normal, approach=True, reference=top.max())
            rise = inside-outside
            # A skirt ending below both treads is internal, including the
            # back of a shallow tread tucked against the next legal riser.
            joined = ((rise >= -MAX_STEP_HEIGHT-1e-6) & (rise <= 2e-5)).all(0)
            # A tapered lip may meet the ramp flush at one end. Splitting
            # that interval at a triangle diagonal must not change its status.
            step = ((rise >= -1e-6) & (rise <= MAX_STEP_HEIGHT+1e-6)
                    & (top.min() <= outside+1e-5) & (abs(top.max()-inside) < 1e-5)).all(0)
            step &= (rise > 1e-6).any(0)
            t = (along-along.min()) / np.ptp(along)
            if joined.any():
                if np.all((t < 1e-7) | (t > 1-1e-7)):
                    rim = np.interp(cuts, [0., 1.], [top[t < .5].max(), top[t >= .5].max()])
                    upper = np.stack((rim[:-1], rim[1:]))
                else:
                    upper = top.max()
                joined &= (upper <= np.minimum(inside, outside)+2e-5).all(0)
            if not (joined | step).any():
                continue
            other[k] = False
            if step.all():
                risers.append((tris[k:k+1], (a, normal * max(0., grade.min()))))
                continue
            # A ramp can meet just part of a wider deck. Only the shared
            # interval gets a step allowance. Retain the exposed cliff.
            for i in np.flatnonzero(~joined):
                piece = _clip_halfspace(tris[k:k+1], t[None]-cuts[i])
                along_piece = (piece[:, :, ::2]-a) @ tangent / np.ptp(along)
                piece = _clip_halfspace(piece, cuts[i+1]-along_piece)
                if step[i]:
                    risers.append((piece, (a, normal * max(0., grade[i]))))
                else:
                    exposed.append(piece)
        self.add(uid, np.vstack([tris[other], *exposed]), ground=True)
        for faces, profile in risers:
            self.add(uid, faces, ground=True, riser=profile)

    def occupancy(self, points, levels, margin, uids=None):
        blocked = np.zeros(len(points), bool)
        for uid in self if uids is None else uids:
            stepping = uid in self.ground and not self.placement
            for tris, lo, hi in self.solids.get(uid, ()):
                # The cap of a floor solid may have been removed from the
                # collision shell even when it ends inside the placement band.
                # At a legal step the lower one-sided limit can lie exactly
                # on the next tread's wall. Its riser uses the same allowance.
                probe = levels + (MAX_STEP_HEIGHT if stepping else .04) + 1e-6
                inside = np.flatnonzero(~blocked & (points >= lo[::2]).all(1) & (points <= hi[::2]).all(1)
                                        & (probe >= lo[1]) & (probe < hi[1]))
                if len(inside):
                    blocked[inside] |= _inside(tris, points[inside], probe[inside])
            for tris, riser in self.shells[uid]:
                # The extra furniture margin must not reach over the current
                # tread and mistake the *next* riser for a single double step.
                radius = min(PLAYER_RADIUS, margin) if stepping else margin
                low = _clip_base(points, levels, riser if stepping else None)
                high = levels + self.height - 1e-6
                lo, hi = tris.min(1), tris.max(1)
                left, right = lo[:, ::2]-radius, hi[:, ::2]+radius
                where = np.flatnonzero(~blocked & (points >= left.min(0)).all(1)
                                       & (points <= right.max(0)).all(1)
                                       & (high > lo[:, 1].min()) & (low < hi[:, 1].max()))
                if not len(where):
                    continue
                x, z = points[where].T
                nearby = ((left <= points[where].max(0)) & (right >= points[where].min(0))).all(1)
                for k in np.flatnonzero(nearby):
                    i = where[(x >= left[k, 0]) & (x <= right[k, 0]) & (z >= left[k, 1]) & (z <= right[k, 1])
                              & ~blocked[where] & (low[where] < hi[k, 1]) & (high[where] > lo[k, 1])]
                    if len(i):
                        blocked[i] |= _face_hits(tris[k], points[i], low[i], high[i], radius)
        return blocked

    def blocked(self, xs, zs, margin, uids=None):
        points = np.stack(np.meshgrid(xs, zs, indexing="ij"), axis=-1).reshape(-1, 2)
        if self.surface_y.ndim == 3:
            blocked = np.zeros_like(self.surface_y, dtype=bool)
            i, j, layer = np.nonzero(np.isfinite(self.surface_y))
            blocked[i, j, layer] = self.occupancy(
                points[i*len(zs)+j], self.surface_y[i, j, layer], margin, uids)
            return blocked
        return self.occupancy(points, self.surface_y.ravel(), margin, uids).reshape(self.surface_y.shape)

    def components(self, free, xs=None, zs=None):
        """Label four-neighbour free regions without linking different storeys."""
        if free.ndim == 3:
            return layer_components(free, self.surface_y, xs, zs)
        nx, nz = free.shape
        nodes = np.zeros((2*nx-1, 2*nz-1), bool)
        nodes[::2, ::2] = free
        nodes[1::2, ::2] = abs(np.diff(self.surface_y, axis=0)) <= MAX_STEP_HEIGHT+1e-6
        nodes[::2, 1::2] = abs(np.diff(self.surface_y, axis=1)) <= MAX_STEP_HEIGHT+1e-6
        return ndimage.label(nodes)[0][::2, ::2]

    def clear_run(self, a, b, radius, *, start_y=None, end_y=None):
        """Certify continuous slopes, instantaneous steps and the swept volume."""
        if start_y is None:
            start_y = self.field.at(a)
        if end_y is None and isinstance(b, WalkPoint):
            end_y = b.y
        points, y = self.field.run_from(a, b, start_y)
        if not np.isfinite(y).all():
            return False
        changes = np.abs(np.diff(y))
        lengths = np.linalg.norm(points[1::2]-points[::2], axis=1)
        if (np.any(changes[::2] > lengths*MAX_GRADIENT + 1e-9)
                or np.any(changes[1::2] > MAX_STEP_HEIGHT+1e-6)):
            return False
        # A run starting or ending exactly on an edge must agree with the
        # chosen grid layer too, including when smoothing splits at a cliff.
        for i, level in ((0, start_y), (-1, end_y)):
            if level is None:
                level = self.field.at(b, reference=y[-1])
            actual = self.field.at(points[i], reference=level)
            if (not np.isfinite(actual) or abs(actual-level) > 1e-6
                    or abs(level-y[i]) > MAX_STEP_HEIGHT+1e-6):
                return False
        # Limit overestimation of the vertical collision band on long grades.
        # Every piece is swept in full, including both ends of each step.
        if np.any(changes[::2] > .04):
            runs = np.column_stack((points, y)).reshape(-1, 2, 3)
            pairs = []
            for (p, q), rise in zip(runs, changes[::2]):
                cuts = np.linspace(p, q, int(np.ceil(rise/.04))+2)
                pairs.append(np.stack((cuts[:-1], cuts[1:]), axis=1))
            xyz = np.vstack(pairs).reshape(-1, 3)
            points, y = xyz[:, :2], xyz[:, 2]
        if self.field.needs_local_rim and _crosses_rim(points, y, self.field.support_rim):
            return False
        if self.occupancy(points, y, radius).any():
            return False
        for uid in self:
            r = min(radius, PLAYER_RADIUS) if uid in self.ground else radius
            for tris, riser in self.shells[uid]:
                lo, hi = tris.min(1), tris.max(1)
                lows = _clip_base(points, y, riser).reshape(-1, 2).min(1)
                highs = y.reshape(-1, 2).max(1) + self.height - 1e-6
                for (start, end), low, high in zip(points.reshape(-1, 2, 2), lows, highs):
                    near = ((lo[:, ::2] <= np.maximum(start, end)+r)
                            & (hi[:, ::2] >= np.minimum(start, end)-r)).all(1)
                    candidates = tris[near & (lo[:, 1] < high) & (hi[:, 1] > low)]
                    if not len(candidates):
                        continue
                    clipped = _clip_height(_clip_height(candidates, low, 1), high, -1)
                    edges = clipped[:, [[0, 1], [1, 2], [2, 0]], ::2].reshape(-1, 2, 2)
                    if _swept_hit(start, end, edges, r):
                        return False
        return True
