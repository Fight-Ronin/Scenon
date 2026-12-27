"""World-space tolerances shared by layout checks and placement repairs."""
EPS = 1e-4  # Ignore GLB round-off when ordering nearly flush surfaces.
MAX_SEAT = .15
SEAT_CLEARANCE = .002
LIFT_TOL = 1e-12
SWEEP_TOL = 1e-9
