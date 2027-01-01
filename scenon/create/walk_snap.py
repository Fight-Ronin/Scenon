"""Exact Stage 2 walk anchors on padded obstacle rectangles."""
import math

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist

from .binding_rules import _is_finite_num, _is_finite_vec3, _is_floor_uid


PLAYER_RADIUS, PLAYER_HEIGHT = .18, 1.65
_MIN_WALK = .70 - 1e-6


def _walk_obstacle_bounds(objects):
    pad = PLAYER_RADIUS + .14
    for obj in objects:
        if _is_floor_uid(obj.get("uid")):
            continue
        if not all(_is_finite_vec3(obj.get(k)) for k in ("anchor_xyz", "span_xyz")):
            continue
        ax, _, az = obj["anchor_xyz"]
        sx, sy, sz = obj["span_xyz"]
        base_y = float(obj.get("base_y", 0.0))
        if base_y >= PLAYER_HEIGHT or base_y + sy <= .04:
            continue
        yield ax - sx/2 - pad, ax + sx/2 + pad, az - sz/2 - pad, az + sz/2 + pad


def _walk_bounds(bounds, wall_planes=None, has_ceiling=None, *, inset=None):
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 4 or not all(_is_finite_num(v) for v in bounds):
        return None
    x0, x1, z0, z1 = (float(v) for v in bounds)
    if has_ceiling is True and isinstance(wall_planes, dict):
        for key, side in (("west_x", 0), ("east_x", 1), ("north_z", 2), ("south_z", 3)):
            plane = wall_planes.get(key)
            if isinstance(plane, dict) and _is_finite_num(plane.get("coord")):
                v = float(plane["coord"])
                if side == 0 and x0 < v < x1: x0 = v
                elif side == 1 and x0 < v < x1: x1 = v
                elif side == 2 and z0 < v < z1: z0 = v
                elif side == 3 and z0 < v < z1: z1 = v
    pad = PLAYER_RADIUS + (.12 if inset is None else inset)
    return x0 + pad, x1 - pad, z0 + pad, z1 - pad


def _walk_cells(objects, bounds, wall_planes=None, has_ceiling=None, *, inset=None):
    """Split at every padded side so a midpoint classifies the entire open cell."""
    rect = _walk_bounds(bounds, wall_planes, has_ceiling, inset=inset)
    if rect is None:
        return np.empty(0), np.empty(0), np.empty(0), np.empty(0), np.zeros((0, 0), dtype=bool)
    obstacles = list(_walk_obstacle_bounds(objects))
    bx0, bx1, bz0, bz1 = rect

    def axis(lo, hi, offset):
        cuts = [v for rect in obstacles for v in rect[offset:offset+2] if lo < v < hi]
        edges = np.unique([lo, *cuts, max(lo, hi)])
        keep = np.diff(edges) > 1e-9
        return edges[:-1][keep], edges[1:][keep]

    x0, x1 = axis(bx0, bx1, 0)
    z0, z1 = axis(bz0, bz1, 2)
    x, z = (x0 + x1) / 2, (z0 + z1) / 2
    free = np.ones((len(x), len(z)), dtype=bool)
    for left, right, front, back in obstacles:
        free[np.ix_((left < x) & (x < right), (front < z) & (z < back))] = False
    return x0, x1, z0, z1, free


def _corners(lo, hi):
    return [lo, hi, np.column_stack((lo[:, 0], hi[:, 1])), np.column_stack((hi[:, 0], lo[:, 1]))]


def _diameter_pair(lo, hi):
    """Only the lowest and highest corner at each X can realize the diameter."""
    points = np.vstack(_corners(lo, hi))
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    cuts = np.flatnonzero(np.diff(points[:, 0])) + 1
    edges = points[np.r_[0, cuts, cuts - 1, -1]]
    distances = cdist(edges, edges)
    i, j = np.unravel_index(distances.argmax(), distances.shape)
    return edges[i].tolist(), edges[j].tolist()


def _snap_boxes(lo, hi, free, i, j):
    """Leave rounding room at blocked sides, without shrinking internal seams."""
    blocked = np.pad(~free, 1)
    margin = np.minimum(.005, .25 * (hi - lo))
    lower = lo + margin * np.column_stack((blocked[i, j+1], blocked[i+1, j]))
    upper = hi - margin * np.column_stack((blocked[i+2, j+1], blocked[i+1, j+2]))
    # Prefer millimetre coordinates. Very narrow cells may require full precision.
    first = np.ceil((lo - 1e-9) * 1000) / 1000
    last = np.floor((hi + 1e-9) * 1000) / 1000
    return tuple(np.where(first <= last, np.clip(p.round(3), first, last), p) for p in (lower, upper))


def _nearest_walk_point(lo, hi, target, fixed=None, *, rounded=True):
    """Project onto the boxes, optionally excluding the disk around a fixed anchor."""
    nearest = np.clip(target, lo, hi)
    if fixed is None:
        points = np.clip(nearest.round(3), lo, hi) if rounded else nearest
    else:
        # A constrained minimum is a box projection, a radial projection, a
        # corner, or an intersection of the separation circle with a box edge.
        delta = np.subtract(target, fixed)
        radial = fixed + delta * (_MIN_WALK / max(math.dist(target, fixed), 1e-12))
        candidates = [nearest, np.clip(radial, lo, hi), *_corners(lo, hi)]
        for edge in (lo, hi):
            for axis in (0, 1):
                other = 1 - axis
                offset = np.sqrt(np.maximum(0, _MIN_WALK**2 - (edge[:, axis] - fixed[axis])**2))
                for sign in (-1, 1):
                    point = edge.copy()
                    point[:, other] = fixed[other] + sign * offset
                    candidates.append(np.clip(point, lo, hi))
        points = np.stack(candidates)
        if rounded:
            # Compare both millimetre neighbors on each axis at circle crossings.
            steps = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
            points = np.clip((np.floor(points[:, None] * 1000) + steps[:, None]) / 1000, lo, hi)
        points = points.reshape(-1, 2)
        points = points[np.hypot(*(points - fixed).T) >= _MIN_WALK]
        if not len(points):
            return None
    return points[np.linalg.norm(points - target, axis=1).argmin()].tolist()


def snap_walk_task_to_free(start_xz: list[float], end_xz: list[float], objects: list[dict],
                           floor_bounds: list[float], *, camera_floor_path: list | None = None,
                           wall_planes: dict | None = None, has_ceiling: bool | None = None
                           ) -> tuple[list[float], list[float], bool, bool]:
    """Keep valid lifted anchors, otherwise find a separated pair on one free floor component."""
    unchanged = start_xz, end_xz, False, False
    insets = (.30, .12) if has_ceiling is True else (.12,)
    for inset in insets:
        x0, x1, z0, z1, free = _walk_cells(objects, floor_bounds, wall_planes, has_ceiling, inset=inset)
        if not free.any():
            continue
        labels, count = ndimage.label(free)

        def labels_at(point):
            x, z = point
            rows = (x0 - 1e-9 <= x) & (x <= x1 + 1e-9)
            cols = (z0 - 1e-9 <= z) & (z <= z1 + 1e-9)
            return set(labels[np.ix_(rows, cols)].ravel()) - {0}

        a, b = labels_at(start_xz), labels_at(end_xz)
        if a & b and math.dist(start_xz, end_xz) >= _MIN_WALK:
            return unchanged

        preferred = (a or b) if bool(a) != bool(b) else set()
        observed = {label for p in camera_floor_path or [] for label in labels_at(p)}
        areas = np.bincount(labels.ravel(), weights=np.outer(x1 - x0, z1 - z0).ravel())
        order = sorted(range(1, count + 1), key=lambda k: (k in preferred, k in observed, areas[k]), reverse=True)
        for label in order:
            i, j = np.nonzero(labels == label)
            lo, hi = np.column_stack((x0[i], z0[j])), np.column_stack((x1[i], z1[j]))
            p, q = _diameter_pair(lo, hi)
            if math.dist(p, q) < _MIN_WALK:
                continue
            lower, upper = _snap_boxes(lo, hi, free, i, j)
            if (label in a) != (label in b):
                fixed, target = (start_xz, end_xz) if label in a else (end_xz, start_xz)
                moved = _nearest_walk_point(lower, upper, target, fixed)
                if moved is None:
                    moved = _nearest_walk_point(lo, hi, target, fixed, rounded=False)
                if moved is not None:
                    return (fixed, moved, False, True) if label in a else (moved, fixed, True, False)

            start = _nearest_walk_point(lower, upper, start_xz)
            end = _nearest_walk_point(lower, upper, end_xz)
            if math.dist(start, end) < _MIN_WALK:
                start, end = _diameter_pair(lower, upper)
                if math.dist(start, end) < _MIN_WALK:
                    start, end = p, q  # Only the unrounded extent admits a walk.
                if math.dist(start, start_xz) + math.dist(end, end_xz) > math.dist(end, start_xz) + math.dist(start, end_xz):
                    start, end = end, start
            return start, end, start != start_xz, end != end_xz
    return unchanged
