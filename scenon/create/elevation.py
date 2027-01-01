"""Walkable triangles, their elevation layers and exact local ground support."""
from functools import cached_property
import math

import numpy as np

from ..core.collision import components
from ..core.walk_surfaces import excluded_surface, walkable_uid as _is_walkable_surface_uid
from .binding_rules import _is_floor_uid
from .canopy import _union_measure
from .surface_links import face_components, face_links, surface_layers
from .sweep import _clip_halfspace, _clip_height, _clip_triangle_polygon, _point_to_segment_dist2
from .tread import opened_faces, strip_faces
from .walk_snap import PLAYER_HEIGHT

MAX_STEP_HEIGHT = .24
MIN_TREAD_DEPTH = .25
_SEAM = 1e-6
# Rim membership is local to a step-height band, independent of capsule radius.
RIM_HEIGHT_TOLERANCE = MAX_STEP_HEIGHT + _SEAM
_TREAD_RADIUS = MIN_TREAD_DEPTH/2
MAX_WALK_SLOPE_DEG = 38.0
# Float32 GLB positions perturb an authored 38 degree normal by a few ulps.
MIN_NORMAL_Y = math.cos(math.radians(MAX_WALK_SLOPE_DEG)) - 1e-5
MAX_GRADIENT = math.tan(math.acos(MIN_NORMAL_Y))


def _stair_section(field, center, edge, bottom, top):
    """A shallow stair must have a lower approach and a higher landing opposite it."""
    direction = edge[1]-edge[0]
    axis = direction[::-1] * [1, -1] / np.linalg.norm(direction)
    offset = MIN_TREAD_DEPTH*axis
    points, heights = field.run(center-offset, center+offset)
    distances = ((points-center) @ axis).reshape(-1, 2)
    levels = heights.reshape(-1, 2)
    other = ~np.all((levels >= bottom-_SEAM) & (levels <= top+_SEAM), axis=1)
    before = np.flatnonzero(other & (distances[:, 0] < 0))
    after = np.flatnonzero(other & (distances[:, 1] > 0))
    if not len(before) or not len(after):
        return False
    low, high = sorted((levels[before[-1], 1], levels[after[0], 0]))
    return (low < bottom-_SEAM and high > top+_SEAM
            and max(top-low, high-bottom) <= MAX_STEP_HEIGHT+_SEAM)


def _rim(xz, *, boundary_limit=None):
    """Oriented boundary segments of the actual union, including partial seams."""
    boundary = []
    _union_measure(xz, boundary=boundary, boundary_limit=boundary_limit)
    edges = np.asarray(boundary).reshape(-1, 2, 2)
    return edges[np.linalg.norm(edges[:, 1]-edges[:, 0], axis=1) > _SEAM]


def _wide_landing(edges):
    """Certify a convex landing as a whole, even if its rim has tiny triangles."""
    if not len(edges):
        return False
    a, b = edges.transpose(1, 0, 2)
    lengths = np.linalg.norm(b-a, axis=1)
    center = np.average((a+b)/2, weights=lengths, axis=0)
    # The union is convex only if every rim segment supports the whole
    # polygon. A reentrant corner must go through the local test instead.
    normals = (b-a)[:, ::-1] * [-1, 1] / lengths[:, None]
    if np.any(((center-a)*normals).sum(1) < _TREAD_RADIUS - _SEAM/2):
        return False
    return all(((a-p) @ n).min() >= -_SEAM for p, n in zip(a, normals))


def _check_caps(tri, keep, cap):
    """Test local inscribed disks against the open rim of the assembled level."""
    xz = tri[cap, :, ::2]
    # Flush neighbours and step-height landings cover only the portions
    # of the cap rim they actually meet. Keep disk centres on the cap.
    heights = tri[cap, :, 1]
    bottom, top = heights.min(), heights.max()
    low, high = top-.04-_SEAM, bottom+MAX_STEP_HEIGHT+_SEAM
    nearby = keep & (tri[:, :, 1].max(1) >= low) & (tri[:, :, 1].min(1) <= high)
    nearby[cap] = False
    band = _clip_height(_clip_height(tri[nearby], low, 1), high, -1)

    def boundaries(faces):
        rim = _rim(faces)
        if not len(band):
            return rim, rim
        return rim, _rim(np.vstack((faces, band[:, :, ::2])), boundary_limit=len(faces))

    rim, edges = boundaries(xz)
    if not len(edges):
        return
    strip = strip_faces(xz, edges, MIN_TREAD_DEPTH)
    accepted = ~strip
    if accepted.any():
        outline, exposed = boundaries(xz[accepted]) if strip.any() else (rim, edges)
        if len(exposed):
            accepted[~strip] = opened_faces(xz[~strip], outline, exposed, _TREAD_RADIUS, _SEAM)
    if not accepted.all() and len(band) and band[:, :, 1].max() > top+_SEAM:
        field = HeightField(tri[keep], reference=top)
        (ax, az), (bx, bz) = edges.transpose(1, 2, 0)
        for k in np.flatnonzero(~accepted):
            center = xz[k].mean(0)
            d2 = _point_to_segment_dist2(*center, ax, az, bx, bz)
            accepted[k] = _stair_section(field, center, edges[d2.argmin()], bottom, top)
    keep[cap] = accepted


def upward_mask(mesh):
    """A small upward face can support a furniture foot even on a narrow slab."""
    return mesh.face_normals[:, 1] >= MIN_NORMAL_Y


def walk_masks(meshes):
    """Check the projected width of continuous patches, including graded caps."""
    masks = [upward_mask(mesh) for mesh in meshes]
    tri = np.vstack([mesh.triangles[mask] for mesh, mask in zip(meshes, masks)])
    if not len(tri):
        return masks
    keep = np.ones(len(tri), bool)
    # Follow shared 3D seams across a grade, but keep risers between
    # successive stair treads as boundaries even when the step is legal.
    links = ((i, j) for i, j, _ in face_links(tri, _SEAM))
    labels = face_components(len(tri), links)
    patches = np.split(np.argsort(labels, kind="stable"), np.cumsum(np.bincount(labels))[:-1])
    # Settle higher treads first so rejected trim cannot serve as a landing.
    for patch in sorted(patches, key=lambda ids: tri[ids, :, 1].max(), reverse=True):
        if not _wide_landing(_rim(tri[patch, :, ::2])):
            _check_caps(tri, keep, patch)
    boundaries = np.cumsum([mask.sum() for mask in masks])[:-1]
    for mask, accepted in zip(masks, np.split(keep, boundaries)):
        mask[mask] = accepted
    return masks


def walk_faces(mesh):
    return walk_masks([mesh])[0]


def upward(mesh):
    """Return walkable triangles after applying tread-width checks."""
    return mesh.triangles[walk_faces(mesh)]


def _height(triangle, x, z, *, plane=False):
    """Evaluate a triangle (or broadcast batch) at XZ coordinates."""
    a, b, c = np.moveaxis(triangle, -2, 0)
    dx, dz = x-a[..., 0], z-a[..., 2]
    u, v = b-a, c-a
    det = u[..., 0]*v[..., 2] - u[..., 2]*v[..., 0]
    s = (dx*v[..., 2] - dz*v[..., 0])/det
    t = (dz*u[..., 0] - dx*u[..., 2])/det
    if plane:
        return a[..., 1]+s*u[..., 1]+t*v[..., 1]
    # Express barycentric tolerances in metres. Independently exported
    # rotated split edges can differ even after shared vertices are welded.
    tol = _SEAM / abs(det)
    inside = ((s >= -tol*np.hypot(v[..., 0], v[..., 2]))
              & (t >= -tol*np.hypot(u[..., 0], u[..., 2]))
              & (s+t <= 1 + tol*np.hypot(u[..., 0]-v[..., 0], u[..., 2]-v[..., 2])))
    return np.where(inside, a[..., 1]+s*u[..., 1]+t*v[..., 1], np.nan)


class WalkPoint(list):
    """An XZ waypoint with its selected support elevation, even on a return visit."""

    def __init__(self, xz, y):
        super().__init__(xz)
        self.y = float(y)


class HeightField:
    """Walkable planes with independent local height and segment queries."""

    @classmethod
    def from_floors(cls, floors, masks):
        """Associate upright solids with their bases so buried layers cannot be selected."""
        tops = [mesh.triangles[mask] for mesh, mask in zip(floors, masks)]
        if not any(map(len, tops)):
            return None
        levels = []
        for mesh, triangles in zip(floors, tops):
            bases = np.full(len(triangles), np.inf)
            if np.ptp(mesh.bounds[:, 1]) >= PLAYER_HEIGHT:
                by_face = {}
                for body in components(mesh):
                    if not body.is_watertight:
                        continue
                    down = body.triangles[body.face_normals[:, 1] < -1e-7]
                    if not len(down) or np.ptp(down[:, :, 1]) > 1e-6:
                        continue
                    if len(body.faces) == len(mesh.faces):
                        bases[:] = down[0, 0, 1]
                        break
                    by_face.update(dict.fromkeys((t.tobytes() for t in body.triangles), down[0, 0, 1]))
                if by_face:
                    bases = [by_face.get(t.tobytes(), np.inf) for t in triangles]
            levels.append(bases)
        field = cls(np.vstack(tops), bases=np.concatenate(levels))
        field.floor_masks = masks
        return field

    def __init__(self, triangles, reference=None, *, bases=None):
        self.bases = np.full(len(triangles), np.inf) if bases is None else bases
        self.reference = reference
        self.triangles = np.array(triangles, dtype=float, order="C")
        span = np.ptp(self.triangles[:, :, 1])
        # A drop can expose a rim even without headroom for a second storey.
        self.needs_local_rim = span > RIM_HEIGHT_TOLERANCE
        self.can_stack = span >= PLAYER_HEIGHT-_SEAM
        a, b, c = self.triangles.transpose(1, 0, 2)
        normals = np.cross(b-a, c-a)
        self.walkable = normals[:, 1] >= MIN_NORMAL_Y * np.linalg.norm(normals, axis=1)
        # Join independent float32 GLB seams without rounding every slope.
        for axis in (0, 2):
            coords = self.triangles[:, :, axis]
            values, ids = np.unique(coords.ravel(), return_inverse=True)
            first = np.r_[True, np.diff(values) > _SEAM]
            coords[:] = values[first][first.cumsum()[ids]-1].reshape(coords.shape)
        self.xz = self.triangles[:, :, ::2]
        self.sheets, self.snaps = surface_layers(self.triangles, MAX_STEP_HEIGHT)
        if self.snaps:
            for p in self.xz.reshape(-1, 2):
                p[:] = self.snaps.get(tuple(p), p)
        self.lo = self.xz.min(1)
        self.hi = self.xz.max(1)

        self.origin = None

    def _overlaps(self):
        """Exact overlap polygons and the two affine heights at each vertex."""
        active = []
        for i in np.argsort(self.lo[:, 0]):
            x, z = self.lo[i]
            active = [j for j in active if self.hi[j, 0] > x]
            for j in active:
                if self.hi[j, 1] <= z or self.lo[j, 1] >= self.hi[i, 1]:
                    continue
                poly = _clip_triangle_polygon(self.xz[i], self.xz[j])
                if poly:
                    points = np.asarray(poly)
                    a, b = _height(self.triangles[[i, j], None], *points.T, plane=True)
                    yield i, j, points, a, b
            active.append(i)

    def follow(self, point):
        """For standalone point queries, follow flush support from this origin."""
        self.origin = (point, self.at(point))

    def _exposed(self, values, ids, *, clearance=0.):
        """Remove duplicates, treads without headroom and floors inside taller solids."""
        # Work down from the highest surface. Even a blocked surface can
        # obstruct the level below it. Only closed bodies have finite bases.
        order = np.argsort(-values, axis=0)
        levels = np.take_along_axis(values, order, axis=0)
        bases = self.bases[np.take_along_axis(ids, order, axis=0)]
        ceiling = np.minimum.accumulate(np.where(np.isfinite(levels), bases, np.inf), axis=0)
        keep = ((levels[:-1] - levels[1:] >= PLAYER_HEIGHT-_SEAM)
                & (levels[1:] + clearance + _SEAM < ceiling[:-1]))
        levels[1:] = np.where(keep, levels[1:], np.nan)
        return levels

    def _select(self, values, faces, reference=None):
        """Project to one layer only for point, placement and profile queries."""
        if len(values) == 1:
            return values[0]
        if not self.can_stack:
            return np.fmax.reduce(values, axis=0)
        levels = self._exposed(np.asarray(values), faces)
        if reference is None:
            return np.fmin.reduce(levels, axis=0)
        distance = np.where(np.isfinite(levels), abs(levels-reference), np.inf)
        return np.fmin.reduce(np.where(distance == distance.min(0), levels, np.nan), axis=0)

    def raster(self, xs, zs, *, layered=False):
        shape = (len(xs), len(zs))
        layers = [np.full(shape, np.nan)]
        faces = [np.zeros(shape, dtype=int)]
        i0, j0 = xs.searchsorted(self.lo[:, 0]-_SEAM), zs.searchsorted(self.lo[:, 1]-_SEAM)
        i1, j1 = xs.searchsorted(self.hi[:, 0]+_SEAM), zs.searchsorted(self.hi[:, 1]+_SEAM)
        for k, (tri, a, b, c, d) in enumerate(zip(self.triangles, i0, i1, j0, j1)):
            if a < b and c < d:
                heights = _height(tri, xs[a:b, None], zs[None, c:d])
                for layer, ids in zip(layers, faces):
                    region = layer[a:b, c:d]
                    empty = np.isnan(region)
                    region[empty] = heights[empty]
                    ids[a:b, c:d][empty] = k
                    heights[empty] = np.nan
                    if not np.isfinite(heights).any():
                        break
                else:
                    layers.append(np.full(shape, np.nan))
                    layers[-1][a:b, c:d] = heights
                    faces.append(np.full(shape, k, dtype=int))
        values, ids = np.asarray(layers), np.asarray(faces)
        surface = None
        if layered and len(values) > 1 and self.can_stack:
            levels = self._exposed(values, ids, clearance=.04)
            count = np.isfinite(levels).sum(0).max()
            if count > 1:
                # Layer numbers are local to a column. NaN pads shorter columns.
                surface = np.moveaxis(np.sort(levels, axis=0)[:count], 0, -1)
        if surface is None:
            surface = self._select(values, ids, self.reference)
        self.minimum = float(np.nanmin(surface)) if np.isfinite(surface).any() else math.nan
        return surface

    def near(self, a, b):
        return ((self.hi >= np.minimum(a, b)-_SEAM) & (self.lo <= np.maximum(a, b)+_SEAM)).all(1)

    def at(self, point, default=math.nan, *, reference=None):
        if reference is None:
            if isinstance(point, WalkPoint):
                return point.y
            reference = self.reference
            if self.origin is not None:
                start, y = self.origin
                _, profile = self.run_from(start, point, y)
                if np.isfinite(profile).all() and np.all(abs(np.diff(profile)[1::2]) <= .04+_SEAM):
                    reference = profile[-1]
        near = self.near(point, point)
        values = _height(self.triangles[near], *point)
        return float(self._select(values, np.flatnonzero(near), reference)) if np.isfinite(values).any() else default

    def placement_limits(self, xs, zs, clearance):
        """Bound each disk by 4 cm of rise from its centre on either side.

        A disk intersecting a triangle of grade g must either end before that
        triangle or have radius <= .04/g. First apply the local bound, then
        examine neighbouring faces only for contenders in the placement loop.
        """
        a, b, c = self.triangles.transpose(1, 0, 2)
        normals = np.cross(b-a, c-a)
        grade = np.linalg.norm(normals[:, ::2], axis=1) / abs(normals[:, 1])
        limits = np.divide(.04, grade, out=np.full_like(grade, np.inf), where=grade > 0)
        for k in np.flatnonzero(limits < clearance.max()):
            x0, z0 = self.lo[k]
            x1, z1 = self.hi[k]
            i = slice(xs.searchsorted(x0), xs.searchsorted(x1, side="right"))
            j = slice(zs.searchsorted(z0), zs.searchsorted(z1, side="right"))
            inside = np.isfinite(_height(self.triangles[k], xs[i, None], zs[None, j]))
            np.minimum(clearance[i, j], limits[k], where=inside, out=clearance[i, j])
        return limits

    def placement_radius(self, point, radius, limits):
        center = np.asarray(point)
        near = (limits < radius) & self.near(center-radius, center+radius)
        if not near.any():
            return radius
        edges = self.xz[near]
        d2 = _point_to_segment_dist2(*point, *edges.transpose(2, 0, 1),
                                    *np.roll(edges, 1, axis=1).transpose(2, 0, 1))
        distance = np.sqrt(d2.min(1))
        distance[np.isfinite(_height(self.triangles[near], *point))] = 0.
        return min(radius, np.maximum(distance, limits[near]).min())

    def selection_edges(self):
        """Cut placement disks at discontinuities of the selected storey.

        Within a fixed set of faces, exchanging two equal heights is continuous.
        Headroom and solid-base comparisons can instead jump between storeys.
        Their zero sets are line segments in the convex overlap polygon.
        """
        for a, b in self.open_edges()[:, :, ::2]:
            normal = (b-a)[::-1] * [1, -1]
            cuts, left, right = self.edge_profiles(a, b, normal / np.linalg.norm(normal), reference=self.reference)
            exposed = (abs(left-right) > 2e-5) | (np.isfinite(left) != np.isfinite(right))
            for k in np.flatnonzero(exposed.any(0)):
                yield a + cuts[k]*(b-a), a + cuts[k+1]*(b-a)

        for i, j, points, a, b in self._overlaps():
            for values in (a-b-PLAYER_HEIGHT, b-a-PLAYER_HEIGHT,
                           a + 1e-6 - self.bases[j], b + 1e-6 - self.bases[i]):
                if values.min() > 0 or values.max() < 0 or np.ptp(values) == 0:
                    continue
                nxt = np.roll(values, -1)
                k = np.flatnonzero((values > 0) != (nxt > 0))
                if not len(k):
                    k = np.flatnonzero((values < 0) != (nxt < 0))
                frac = values[k] / (values[k] - nxt[k])
                cuts = points[k] + frac[:, None]*(points[(k+1) % len(points)] - points[k])
                yield cuts[0], cuts[-1]

    def open_edges(self):
        """Edges without a matching 3D neighbour, including internal cliffs."""
        edges = self.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2, 3)
        keys = edges.round(6)
        # Coincident faces with the same winding still have an outer rim.
        _, unique = np.unique(keys.reshape(-1, 6), axis=0, return_index=True)
        edges, keys = edges[unique], keys[unique]
        flip = (keys[:, 0, 0] > keys[:, 1, 0]) | ((keys[:, 0, 0] == keys[:, 1, 0])
                                                & (keys[:, 0, 2] > keys[:, 1, 2]))
        keys[flip] = keys[flip, ::-1]
        _, idx, count = np.unique(keys.reshape(-1, 6), axis=0, return_index=True, return_counts=True)
        return edges[idx[count == 1]]

    @cached_property
    def support_rim(self):
        """Exposed 3D edges, including rims above or below another walkable face.

        A ramp can connect two storeys of the same sheet. Test each interval
        locally for a legal continuation across it or burial from above.
        """
        rim = []
        for a, b in self.open_edges():
            delta = b-a
            length = np.linalg.norm(delta[::2])
            if length <= _SEAM:
                continue
            # Upward triangles wind clockwise in XZ. A face on the left
            # continues support across the edge within one legal step.
            faces = self.triangles[self.near(a[::2], b[::2])]
            outward = np.array([-delta[2], delta[0]]) / length
            side = (faces[:, :, ::2]-a[::2]) @ outward
            across = side.max(1) > _SEAM
            # On the source side a higher surface without headroom below
            # buries the rim, even if the grade exceeds a step at the lip.
            # A full storey above must leave the lower rim intact.
            covers = side.min(1) < -_SEAM
            min_gap = np.where(across, -RIM_HEIGHT_TOLERANCE, _SEAM)
            max_gap = np.where(covers, PLAYER_HEIGHT-_SEAM, RIM_HEIGHT_TOLERANCE)
            sides = np.roll(faces, -1, axis=1)-faces
            inward = sides[:, :, [2, 0]] * [1, -1]
            inward /= np.linalg.norm(inward, axis=2, keepdims=True)

            def margins(p):
                inside = ((p[::2]-faces[:, :, ::2])*inward).sum(2) + _SEAM
                gap = _height(faces, *p[::2], plane=True)-p[1]
                return np.column_stack((inside, max_gap-gap, gap-min_gap))

            # Each of the three side tests and two height tests is affine
            # along the rim. Intersect their intervals, then emit the gaps.
            first, last = margins(a), margins(b)
            valid = (np.maximum(first, last) >= 0).all(1)
            cut = np.divide(first, first-last, out=np.zeros_like(first), where=first != last)
            lo = np.where(first < 0, cut, 0.).max(1)
            hi = np.where(last < 0, cut, 1.).min(1)
            cursor = 0.
            for left, right in sorted(zip(lo[valid], hi[valid])):
                if right <= left:
                    continue
                if (left-cursor)*length > _SEAM:
                    rim.append((a+cursor*delta, a+left*delta))
                cursor = max(cursor, right)
            if (1-cursor)*length > _SEAM:
                rim.append((a+cursor*delta, b))
        return np.asarray(rim).reshape(-1, 2, 3)

    def edge_profiles(self, a, b, normal, *, approach=False, reference=None):
        """Align one-sided height profiles along both sides of a projected edge."""
        a, b = self.snaps.get(tuple(a), a), self.snaps.get(tuple(b), b)
        # Avoid adjacent side walls at the two end vertices.
        a, b = a + (b-a)*1e-6, b + (a-b)*1e-6
        axis = np.argmax(abs(b-a))
        profiles = []
        for offset in (-1e-5*normal, 1e-5*normal):
            points, heights, faces = self._profile(a+offset, b+offset, reference=reference, with_faces=True)
            # Select the planes on opposite sides but measure both right at
            # the lip. The normal grade also locates the source under a toe.
            triangles = self.triangles[faces]
            u, v = (triangles[:, 1:] - triangles[:, :1]).transpose(1, 0, 2)
            n = np.cross(u, v)
            grade = (n[:, ::2] @ normal) / n[:, 1]
            heights = heights.reshape(-1, 2) + grade[:, None]*(offset @ normal)
            times = (points[:, axis]-a[axis]-offset[axis])/(b-a)[axis]
            profiles.append((times.reshape(-1, 2), heights, grade))
        cuts = np.unique(np.vstack([times for times, _, _ in profiles]).round(10))
        mids = (cuts[1:]+cuts[:-1])/2
        aligned = []
        grades = []
        for times, heights, grade in profiles:
            k = times[:, 1].searchsorted(mids).clip(max=len(times)-1)
            grades.append(grade[k])
            start, end = times[k].T
            low, high = heights[k].T
            slope = (high-low)/(end-start)
            aligned.append(np.stack([low + slope*(cut-start) for cut in (cuts[:-1], cuts[1:])]))
        # Undo the tiny endpoint inset when clipping skirt triangles.
        cuts = 1e-6 + cuts*(1-2e-6)
        cuts[0], cuts[-1] = 0., 1.
        if approach:
            return cuts, *aligned, grades[1]
        return cuts, *aligned

    def run(self, a, b, *, with_faces=False):
        if isinstance(a, WalkPoint):
            return self.run_from(a, b, a.y, with_faces=with_faces)
        return self._profile(a, b, reference=self.reference, with_faces=with_faces)

    def run_from(self, a, b, start_y, *, with_faces=False):
        """Propagate the incoming height across successive one-sided plane limits."""
        return self._profile(a, b, reference=start_y, propagate=True, with_faces=with_faces)

    def _profile(self, a, b, *, reference, propagate=False, with_faces=False):
        """Return paired one-sided limits on every open interval of support."""
        delta = np.subtract(b, a)
        near = self.near(a, b)
        edges = self.xz[near]
        u, v = (edges-a).reshape(-1, 2).T
        dx, dz = (np.roll(edges, -1, axis=1)-edges).reshape(-1, 2).T
        det = delta[0]*dz - delta[1]*dx
        good = np.abs(det) > 1e-12
        t = (u*dz-v*dx)[good]/det[good]
        s = (u*delta[1]-v*delta[0])[good]/det[good]
        cuts = t[(t > 0) & (t < 1) & (s >= -1e-9) & (s <= 1+1e-9)]
        ts = np.unique(np.r_[0., cuts, 1.].round(12))
        triangles, faces = self.triangles[near], np.flatnonzero(near)
        # Determine membership strictly inside each interval, then extrapolate
        # those planes to both ends. A vertex shared with a cliff has two Ys.
        mids = a + ((ts[:-1]+ts[1:])/2)[:, None]*delta
        active = np.isfinite(_height(triangles[:, None], *mids.T))
        left = _height(triangles, *a, plane=True)
        slope = _height(triangles, *b, plane=True) - left
        intervals = []
        for i, (lo, hi) in enumerate(zip(ts, ts[1:])):
            mask = active[:, i]
            planes, rates = left[mask], slope[mask]
            ids = faces[mask]
            # Split at every predicate change in _select, including headroom
            # and a sloping plane crossing the base of a closed solid.
            splits = [lo, hi]
            for j in range(len(planes)):
                if abs(rates[j]) > 1e-12:
                    cross = (self.bases[ids] - 1e-6 - planes[j])/rates[j]
                    splits.extend(cross[(cross > lo) & (cross < hi)])
                diff = rates[:j] - rates[j]
                valid = abs(diff) > 1e-12
                if valid.any():
                    for offset in (0., PLAYER_HEIGHT, -PLAYER_HEIGHT):
                        cross = (planes[j] + offset - planes[:j][valid]) / diff[valid]
                        splits.extend(cross[(cross > lo) & (cross < hi)])
            times = np.unique(splits)
            for l, r in zip(times, times[1:]):
                if not len(planes):
                    intervals.append((l, r, math.nan, math.nan, -1))
                    continue
                values = planes + rates * ((l+r)/2)
                if propagate:
                    # Exposure is constant on the open interval. At its left
                    # limit choose the exposed plane nearest the incoming feet.
                    exposed = self._exposed(values, ids) if len(ids) > 1 else values
                    eligible = np.isin(values, exposed) if len(ids) > 1 else True
                    gap = np.where(eligible, abs(planes + l*rates - reference), np.inf)
                    k = gap.argmin()
                    if not gap[k] <= MAX_STEP_HEIGHT + _SEAM:
                        intervals.append((l, r, math.nan, math.nan, -1))
                        continue
                    reference = planes[k] + r*rates[k]
                else:
                    k = np.argmax(values == self._select(values, ids, reference))
                # A transverse run can be level even on a nearly vertical face.
                if not self.walkable[ids[k]]:
                    intervals.append((l, r, math.nan, math.nan, -1))
                else:
                    intervals.append((l, r, planes[k]+l*rates[k], planes[k]+r*rates[k], ids[k]))
        rows = np.asarray(intervals)
        points = a + rows[:, :2].reshape(-1, 1)*delta
        heights = rows[:, 2:4].ravel()
        if with_faces:
            return points, heights, rows[:, 4].astype(int)
        return points, heights


def ground_triangles(meshes, tolerance, *, compiled=False):
    """Collect physical support faces, retaining the datum of legacy indoor floors."""
    surfaces = []
    legacy = not compiled
    for uid, mesh in meshes.items():
        if _is_walkable_surface_uid(uid):
            legacy &= _is_floor_uid(uid) and abs(mesh.bounds[1, 1]) <= .16 + tolerance
        elif excluded_surface(uid) or abs(mesh.bounds[1, 1]) > .04 + tolerance:
            continue
        elif compiled and np.ptp(mesh.bounds[:, ::2], axis=0).min() < 1.:
            continue  # A small mounted prop cannot serve as its own anonymous floor.
        surfaces.append(mesh.triangles[upward_mask(mesh)])
    triangles = np.vstack(surfaces) if surfaces else np.empty((0, 3, 3))
    if legacy and len(triangles) and np.ptp(triangles[:, :, 1]) <= .04 + tolerance:
        triangles = triangles[np.abs(triangles[:, :, 1]).max(1) <= .04 + tolerance]
    # None preserves the legacy datum. An empty compiled surface set means
    # geometry was present but supplied no valid supporting faces.
    return triangles if len(triangles) or (compiled and surfaces) else None


def footprint_height(tris, mesh, tolerance):
    """Return the seated bottom Y obtained by lowering the object to first contact."""
    if tris is None:
        return 0.
    bottom = mesh.bounds[0, 1]
    contact = _clip_height(mesh.triangles, bottom+.08, -1)
    lo, hi = contact[:, :, ::2].min(1), contact[:, :, ::2].max(1)
    clearance = math.inf
    nearby = ((tris[:, :, ::2].max(1) >= lo.min(0)-tolerance)
              & (tris[:, :, ::2].min(1) <= hi.max(0)+tolerance)).all(1)
    for tri in tris[nearby & (tris[:, :, 1].min(1) <= bottom+.08+tolerance)]:
        edge = tri[:, ::2]
        overlap = ((hi >= edge.min(0)-tolerance) & (lo <= edge.max(0)+tolerance)).all(1)
        patches = contact[overlap]
        for a, b in zip(edge, np.roll(edge, -1, axis=0)):
            if not len(patches):
                break
            dx, dz = b-a
            dist = (patches[:, :, ::2]-a) @ [dz, -dx]
            patches = _clip_halfspace(patches, dist + tolerance*math.hypot(dx, dz))
        if len(patches):
            # The gap is affine on each clipped triangle. Its minimum occurs
            # at a vertex or at zero where the two planes intersect.
            gap = patches[:, :, 1] - _height(tri, patches[:, :, 0], patches[:, :, 2], plane=True)
            below = gap.max(1) >= -tolerance
            if below.any():
                clearance = min(clearance, max(0., gap[below].min()))
    return bottom - clearance if np.isfinite(clearance) else None
