"""Public layout operations and compatibility exports for geometry helpers."""
from .placement import (
    _blocked, _boxes, _center_of_mass, _clip_z_triangles, _column_hits, _enclosure_exits,
    _links, _obstacles, _parent_crossings, _parent_heights, _support_triangles, _surface,
    check, groups, inspect,
)
from .settle import _failures, _plan_lifts, _seat, _separate, settle
from .sweep import (
    _clip_xz, _lift_intersects, _resting_lifts, _resting_loads, _snap_lift,
    _sweep_intervals, _top_gap, _triangle_interval, _vertical_interval,
)
from .tolerances import EPS, LIFT_TOL, MAX_SEAT, SEAT_CLEARANCE, SWEEP_TOL

__all__ = ["check", "groups", "inspect", "settle", "EPS", "LIFT_TOL", "MAX_SEAT", "SEAT_CLEARANCE", "SWEEP_TOL"]
