"""Geometric regressions for Stage 2 walk anchors and live edit placement."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh as tm

from scenon.core.scene import Part, Scene
from scenon.create import bind, corridor, edit
from scenon.create.corridor import PLAYER_HEIGHT, PLAYER_RADIUS, open_floor_spots, snap_walk_task_to_free


BOUNDS = [-2.3, 2.3, -2.3, 2.3]
WALK = dict(start_xz=[0, -1.5], end_xz=[0, 1.5])


def _box(scene, uid, center, size, collision=True):
    mesh = tm.creation.box(size).apply_translation(center)
    scene.add_world(uid, None, np.eye(4), mesh, dict(collision=collision))


def _floor():
    scene = Scene()
    _box(scene, "Floor", [0, -.1, 0], [6, .2, 4])
    return scene


def _object(uid, x, z, size, base=0., **kw):
    return dict(uid=uid, anchor_xyz=[x, base, z], span_xyz=size, base_y=base, **kw)


def test_open_floor_radii_follow_support_obstacles_and_walk():
    scene = _floor()
    _box(scene, "Sofa", [1.5, .5, 0], [1, 1, 1])
    spots = open_floor_spots(scene, {}, WALK)
    assert len(spots) == 6
    assert spots == open_floor_spots(scene, {}, WALK, max_spots=10)[:6]
    assert spots == sorted(spots, key=lambda row: -row["clear_radius_m"])
    waypoints, _ = corridor._walk_waypoints(scene, WALK["start_xz"], WALK["end_xz"], {}, strict=True)
    path = [WALK["start_xz"], *waypoints, WALK["end_xz"]]
    for i, spot in enumerate(spots):
        x, z = spot["at_xz"]
        radius = spot["clear_radius_m"]
        edge = min(3 - abs(x), 2 - abs(z)) - .15
        obstacle = math.hypot(max(abs(x - 1.5) - .5, 0), max(abs(z) - .5, 0))
        route = min(math.sqrt(corridor._point_to_segment_dist2(x, z, *a, *b))
                    for a, b in zip(path, path[1:])) - PLAYER_RADIUS - .20
        assert radius <= min(edge, obstacle, route) + 1e-9
        # Only the final rounding down to whole centimeters loses clearance.
        assert radius == pytest.approx(min(edge, obstacle, route), abs=.01)
        assert radius >= .35
        for later in spots[i + 1:]:
            assert math.dist([x, z], later["at_xz"]) >= max(.85, .90 * radius) - .01
    assert open_floor_spots(scene, {}, WALK, min_clearance=2) == []
    assert open_floor_spots(scene, {}, max_spots=0) == []


def test_floor_union_excludes_gaps_but_has_no_internal_seams():
    scene = Scene()
    for x in (-1, 1):
        _box(scene, str(x), [x, -.1, 0], [2, .2, 4])
    spot, = open_floor_spots(scene, {}, max_spots=1)
    assert spot["at_xz"] == [0, 0]
    assert spot["clear_radius_m"] == pytest.approx(1.85, abs=.04)
    scene.instances["1"].transform[0, 3] += 2
    spots = open_floor_spots(scene, {"floor_bounds": [-10, 10, -10, 10]})
    assert len(spots) >= 2
    assert all(-1.85 <= s["at_xz"][0] <= -.15 or 2.15 <= s["at_xz"][0] <= 3.85 for s in spots)


def test_clear_disk_fits_inset_square_at_reported_center():
    scene = Scene()
    _box(scene, "Floor", [0, -.1, 0], [1, .2, 1])
    spots = open_floor_spots(scene, {}, min_clearance=.25)
    assert spots
    for spot in spots:
        x, z = spot["at_xz"]
        assert .25 <= spot["clear_radius_m"] <= .35 - max(abs(x), abs(z)) + 1e-9


def test_clear_disks_do_not_bridge_subgrid_floor_gap():
    scene = Scene()
    for side in (-1, 1):
        _box(scene, str(side), [side * 30.0025, -.1, 0], [59.995, .2, 120])
    spots = open_floor_spots(scene, {})
    assert spots
    for spot in spots:
        x, z = spot["at_xz"]
        assert spot["clear_radius_m"] + .15 <= min(abs(x) - .005, 60 - abs(x), 60 - abs(z)) + 1e-9


@pytest.mark.parametrize("base, top", [(0, 2.5), (-.1, 3), (.02, 2.21)])
def test_solid_cabinet_spanning_placement_band_has_no_interior_spots(base, top):
    scene = _floor()
    _box(scene, "Cabinet", [0, (base + top) / 2, 0], [2, top - base, 2])
    spots = open_floor_spots(scene, {})
    assert spots
    for spot in spots:
        x, z = spot["at_xz"]
        assert max(abs(x), abs(z)) > 1
        assert spot["clear_radius_m"] <= math.hypot(max(0, abs(x) - 1), max(0, abs(z) - 1)) + 1e-9


def test_doorway_with_high_lintel_and_low_mat_in_one_mesh_stays_open():
    scene = _floor()
    pieces = [tm.creation.box([1, 2.5, 4]).apply_translation([x, 1.25, 0]) for x in (-2, 2)]
    pieces.append(tm.creation.box([5, .25, 4]).apply_translation([0, 2.375, 0]))
    pieces.append(tm.creation.box([2, .02, 2]).apply_translation([0, .01, 0]))
    scene.add_world("Doorway", None, np.eye(4), tm.util.concatenate(pieces), {})
    spot, = open_floor_spots(scene, {}, max_spots=1)
    assert spot["at_xz"][0] == 0 and spot["clear_radius_m"] > 1.4


def test_watertight_doorway_with_connected_sill_only_blocks_the_piers():
    scene = Scene()
    _box(scene, "Floor", [0, -.1, 0], [8, .2, 4])
    # Extrude a single rectangular frame. Each end has an outer and an inner loop.
    frame = [(-4, 0), (4, 0), (4, 2.6), (-4, 2.6),
             (-1.5, .02), (1.5, .02), (1.5, 2.25), (-1.5, 2.25)]
    vertices = [(x, y, z) for z in (-2, 2) for x, y in frame]
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        for a, b, c, d in [(j, i, i+4, j+4), (i+8, j+8, j+12, i+12),
                           (i, j, j+8, i+8), (j+4, i+4, i+12, j+12)]:
            faces.extend([(a, b, c), (a, c, d)])
    doorway = tm.Trimesh(vertices, faces)
    assert doorway.is_volume and doorway.body_count == 1
    scene.add_world("Doorway", None, np.eye(4), doorway, {})
    spots = open_floor_spots(scene, {}, max_spots=30)
    assert spots and spots[0]["clear_radius_m"] == 1.5
    assert all(abs(s["at_xz"][0]) + s["clear_radius_m"] <= 1.5 + 1e-9 for s in spots)


def test_cabinet_bottom_survives_floor_extraction_from_same_group():
    scene = _floor()
    _box(scene, "Group", [0, 1.25, 0], [2, 2.5, 2])
    mat = tm.creation.box([2.5, .02, 2.5]).apply_translation([0, .01, 0])
    scene.instances["Group"].parts["Mat"] = Part(mat, {})
    spots = open_floor_spots(scene, {})
    assert spots and all(max(map(abs, spot["at_xz"])) > 1 for spot in spots)


@pytest.mark.parametrize("base, height, blocked", [
    (0, .03, False), (.04, .1, True), (1.95, .2, True), (2.21, .2, False),
])
def test_obstacle_height_band_includes_visual_meshes(base, height, blocked):
    scene = _floor()
    _box(scene, "Cover", [0, base + height / 2, 0], [6, height, 4], collision=False)
    assert (open_floor_spots(scene, {}) == []) is blocked


def test_no_inferred_floor_or_placement_on_blocked_scene():
    assert open_floor_spots(Scene(), {}) == []
    scene = Scene()
    scene.add_world("Empty", None, np.eye(4), tm.Trimesh(), {})
    assert open_floor_spots(scene, {}) == []
    _box(scene, "Cabinet", [0, .6, 0], [.5, 1.2, .5])
    assert open_floor_spots(scene, {"floor_bounds": BOUNDS}) == []
    scene = _floor()
    _box(scene, "Blocker", [0, .6, 0], [6, 1.2, 4])
    assert open_floor_spots(scene, {}, WALK, min_clearance=0) == []


def test_invalid_route_and_failed_route_planning(monkeypatch):
    scene = _floor()
    plain = open_floor_spots(scene, {})
    for bad in (None, [], [1], [float("nan"), 0], [True, 0]):
        assert open_floor_spots(scene, {}, dict(WALK, end_xz=bad)) == plain

    def unreachable(*args, **kwargs):
        raise ValueError("Unreachable walk task")

    monkeypatch.setattr(corridor, "_walk_waypoints", unreachable)
    spots = open_floor_spots(scene, {}, WALK)
    assert spots and all(abs(s["at_xz"][0]) > PLAYER_RADIUS + .20 for s in spots)


def test_detour_is_reserved_around_obstruction():
    scene = _floor()
    _box(scene, "Island", [0, .5, 0], [1, 1, 1])
    route, _ = corridor._walk_waypoints(scene, WALK["start_xz"], WALK["end_xz"], {}, strict=True)
    assert len(route) > 2
    spots = open_floor_spots(scene, {}, WALK)
    assert spots
    for spot in spots:
        for a, b in zip(route, route[1:]):
            distance = math.sqrt(corridor._point_to_segment_dist2(*spot["at_xz"], *a, *b))
            assert distance + 1e-9 >= spot["clear_radius_m"] + PLAYER_RADIUS + .20


def test_stage2_capsule_matches_compiled_planner():
    assert (bind.PLAYER_RADIUS, bind.PLAYER_HEIGHT) == (PLAYER_RADIUS, PLAYER_HEIGHT)


def test_valid_endpoints_are_exact_and_rug_passable():
    start, end = [-1.12345, .56789], [1.23456, -.12345]
    objects = [_object("FloorSlab", 0, 0, [5, .2, 5]), _object("Ceiling", 0, 0, [5, .2, 5], 2.6),
               _object("Rug", 0, 0, [5, .04, 5]), _object("High", 0, 0, [5, 1, 5], PLAYER_HEIGHT),
               _object("Lamp", 0, 0, [5, .8, 5], PLAYER_HEIGHT, mount="ceiling"),
               _object("Bad", math.nan, 0, [5, 1, 5]), {"uid": "Unknown"}]
    assert snap_walk_task_to_free(start, end, objects, BOUNDS) == (start, end, False, False)


@pytest.mark.parametrize("mount,base,height,blocked", [
    ("floor", 0, .048, True), ("ceiling", 1.4, 1.2, True),
    ("floor", 0, .04, False), ("ceiling", PLAYER_HEIGHT, 1, False),
])
def test_stage2_snap_respects_vertical_clearance(mount, base, height, blocked):
    obj = _object("Fixture", 0, 0, [.6, height, .6], base, mount=mount)
    start, end, moved, other = snap_walk_task_to_free([0, 0], [1.8, 0], [obj], BOUNDS)
    assert moved is blocked and not other and end == [1.8, 0]
    if blocked:
        assert max(map(abs, start)) >= .3 + PLAYER_RADIUS + .14
    else:
        assert start == [0, 0]


@pytest.mark.parametrize("end", [[1.8, 0], [-1.8, 0]])
def test_clear_endpoint_next_to_blocked_grid_center_survives_direct_and_detour_paths(end):
    cube = _object("Cube", 0, 0, [1, 1, 1])
    start = [.83, 0]
    assert snap_walk_task_to_free(start, end, [cube], BOUNDS) == (start, end, False, False)


def test_clear_segment_through_subgrid_opening_preserves_both_anchors():
    # The padded walls leave only .03 < z < .05 between the 0 and .08 grid rows.
    walls = [_object("Wall", 0, z, [.2, 2, 2]) for z in (-1.29, 1.37)]
    start, end = [-1, .04], [1, .04]
    assert snap_walk_task_to_free(start, end, walls, BOUNDS) == (start, end, False, False)


@pytest.mark.parametrize("gap", [.02, .001])
def test_detour_through_narrow_opening_preserves_both_anchors(gap):
    # The straight segment hits the lower wall. The only detour crosses at z = .04.
    walls = [_object("Wall", 0, .04 + sign * (1.32 + gap / 2), [.2, 2, 2]) for sign in (-1, 1)]
    start, end = [-1, 0], [1, 0]
    assert snap_walk_task_to_free(start, end, walls, BOUNDS) == (start, end, False, False)


@pytest.mark.parametrize("thickness", [.08, .001])
def test_spanning_wall_on_large_floor_separates_anchors(thickness):
    bounds = [-60, 60, -60, 60]
    walls = [_object("Wall", 0, 0, [thickness, 2, 120])]
    start, end, a, b = snap_walk_task_to_free([-1, 0], [1, 0], walls, bounds, camera_floor_path=[[2, 0]])
    assert a and not b and end == [1, 0]
    assert start[0] >= .32 + thickness / 2 and math.dist(start, end) >= .70 - 1e-6
    assert snap_walk_task_to_free(start, end, walls, bounds) == (start, end, False, False)


def test_corner_anchor_belongs_to_both_incident_free_components():
    walls = [_object("Wall", x, x, [1.36, 2, 1.36]) for x in (-1, 1)]
    for end in ([-1, 1], [1, -1]):
        assert snap_walk_task_to_free([0, 0], end, walls, BOUNDS) == ([0, 0], end, False, False)
    # Two cells meeting only at that corner do not share a walkable edge.
    _, _, a, b = snap_walk_task_to_free([-1, 1], [1, -1], walls, BOUNDS)
    assert a != b


def test_exact_seventy_centimeters_survives_binary_roundoff():
    start, end = [.68, 0], [1.38, 0]
    assert snap_walk_task_to_free(start, end, [], BOUNDS) == (start, end, False, False)


def test_lift_binding_keeps_observed_seventy_centimeter_walk():
    capture = SimpleNamespace(frames=[{}], sizes=np.array([[16, 16]]), K=[np.eye(3)], poses=[np.eye(4)],
                              depth=lambda i: np.ones((16, 16)), image=lambda i: np.zeros((16, 16, 3)),
                              unproject=lambda i, uv, depth: np.array([.68 + .1 * uv[0], 0, 0]))
    obs = dict(t_canon=np.eye(4), floor_bounds=BOUNDS, key_views=[], partition={},
               camera_floor_path=[[-1, -1], [1, 1]])
    plan = dict(objects=[dict(uid="Floor", approx_size=[4, .1, 4])],
                walk_task=dict(start=dict(frame=0, u=0, v=0), end=dict(frame=0, u=7, v=0)))
    walk = bind.lift_binding(capture, obs, plan)["walk_task"]
    assert walk["start_xz"] == [.68, 0] and walk["end_xz"] == [1.38, 0]
    assert walk["start_source"] == walk["end_source"] == "observed"


@pytest.mark.parametrize("other", [[0, 0], [-1.501, .345]])
def test_keep_off_grid_anchor_when_repairing_blocked_or_disconnected_partner(other):
    wall = _object("Wall", 0, 0, [1, 2, 6])
    fixed = [.83, .12345]
    start, end, a, b = snap_walk_task_to_free(fixed, other, [wall], BOUNDS, camera_floor_path=[[1.5, 0]])
    assert start == fixed and not a and b
    assert end[0] > .82 and math.dist(start, end) >= .70 - 1e-6


@pytest.mark.parametrize("reverse", [True, False])
def test_single_snap_nearest_with_fixed_endpoint(reverse):
    sofa = _object("FloorLamp", 0, 0, [1, 1, .6])
    fixed, inside = [1.45678, -.12345], [0, .15]
    # The nearest padded side is z = .30 + .32, plus 5 mm of rounding margin.
    if reverse:
        assert snap_walk_task_to_free(fixed, inside, [sofa], BOUNDS) == (fixed, [0, .625], False, True)
    else:
        assert snap_walk_task_to_free(inside, fixed, [sofa], BOUNDS) == ([0, .625], fixed, True, False)


def test_fixed_endpoint_constrains_nearest_and_component():
    wall = _object("WallDivider", 0, 0, [.2, 2, 6])
    fixed = [-.55, 0]
    start, end, a, b = snap_walk_task_to_free(fixed, [.3, 0], [wall], BOUNDS)
    assert start == fixed and not a and b
    assert end[0] < -.42 and math.dist(start, end) >= .70
    # The nearest feasible point lies at the wall / separation circle intersection.
    assert end[0] == -.425
    assert abs(end[1]) == pytest.approx(math.sqrt(.70**2 - (.55 - .425)**2), abs=.001)
    assert snap_walk_task_to_free(start, end, [wall], BOUNDS) == (start, end, False, False)


def test_disconnected_components_prefer_camera_then_size():
    wall = _object("Wall", -.5, 0, [.2, 2, 6])
    # The smaller left region has more cells because the stool splits it.
    stool = _object("Stool", -1.5, 0, [.1, .5, .1])
    args = ([-1.5, -1], [1.5, 1], [wall, stool], BOUNDS)
    start, end, *_ = snap_walk_task_to_free(*args)
    assert min(start[0], end[0]) > -.08
    start, end, *_ = snap_walk_task_to_free(*args, camera_floor_path=[[-1.3, .7]])
    assert max(start[0], end[0]) < -.92
    assert math.dist(start, end) >= .70


def test_camera_component_must_admit_a_full_walk():
    # The left room is only .42 by .40 after padding. Both targets are in the wall.
    wall = _object("Wall", 1.08, .5, [.08, 2, 2])
    bounds = [0, 2.8, 0, 1]
    start, end, a, b = snap_walk_task_to_free([1, .4], [1, .6], [wall], bounds, camera_floor_path=[[.5, .5]])
    assert a and b and min(start[0], end[0]) >= 1.44
    assert math.dist(start, end) >= .70 - 1e-6
    assert snap_walk_task_to_free(start, end, [wall], bounds) == (start, end, False, False)


def test_only_diagonal_corners_fit_seventy_centimeters():
    # The .42 by .56 free cell has an exact .70 m diagonal.
    bounds = [0, 1.02, 0, 1.16]
    start, end, a, b = snap_walk_task_to_free([0, 0], [0, 0], [], bounds)
    assert a and b and math.dist(start, end) == pytest.approx(.70)
    assert snap_walk_task_to_free(start, end, [], bounds) == (start, end, False, False)


def test_close_pair_and_unusable_grids():
    start, end, a, b = snap_walk_task_to_free([0, 0], [.1, 0], [], BOUNDS)
    assert a and b and math.dist(start, end) == pytest.approx(math.hypot(4, 4))
    original = ([0, 0], [.1, 0], False, False)
    for bounds in ([0, .5, 0, 6], [0, 1, 0, 1]):
        assert snap_walk_task_to_free(*original[:2], [], bounds) == original
    assert snap_walk_task_to_free(*original[:2], [_object("Box", 0, 0, [5, 1, 5])], BOUNDS) == original


def test_hearth_medieval_tavern_binding():
    # Recorded coordinates from the original failed hearth walk.
    start, end = [-1.809, 1.917], [-.519, .206]
    bounds = [-2.057, 1.874, -.543, 7.162]
    objects = [
        _object("StoneHearth", -.543, .018, [.89, 1.313, .38]),
        _object("WoodStove", -.56, -.049, [.385, .681, .245], .19),
        _object("Sofa", -1.964, 1.275, [.47, .559, 2.323]),
        _object("PatternedRug", -.5, .801, [1.765, .3, .958]),
        _object("FrenchDoors", -1.607, 3.805, [2.628, 1.519, .52]),
        _object("ForegroundLoveseat", -.313, 2.584, [1.996, .435, .47]),
        _object("Television", .93, .139, [.51, .651, .178], .479),
        _object("MediaCabinet", .994, .282, [.652, .267, .225]),
        _object("Sideboard", 1.453, 1.554, [.23, .715, .71]),
        _object("RightWindow", 1.774, .123, [.115, .66, .825], .975),
        _object("WindowCurtains", 1.524, .01, [.248, .945, .99], 1.224),
        _object("SideTable", -2.065, .098, [.345, .68, .23]),
        _object("TableLamp", -2.473, .052, [.28, .282, .28], .77),
        _object("HearthWreath", -.573, .031, [.195, .223, .09], 1.604),
    ]
    path = [[-.41, 6.562], [.542, 3.462], [.234, 1.895]]
    s, e, a, b = snap_walk_task_to_free(start, end, objects, bounds, camera_floor_path=path)
    assert a and b and math.dist(s, e) >= .70
    # The 13 mm gap between the loveseat and sideboard connects the sofa's
    # right side to the cameras, so no detour past the sofa's far end is needed.
    assert s[0] == pytest.approx(-1.964 + .47 / 2 + .32 + .005)
    assert s[1] == start[1]
    assert e[1] > .018 + .38 / 2 + .32
    for x, z in (s, e):
        assert all(not (l < x < r and f < z < b) for l, r, f, b in bind._walk_obstacle_bounds(objects))
    assert snap_walk_task_to_free(s, e, objects, bounds) == (s, e, False, False)


def test_lift_sources_and_fingerprint_use_corrected_anchor():
    capture = SimpleNamespace(frames=[], sizes=np.array([[16, 16]]))
    obs = dict(t_canon=np.eye(4).tolist(), floor_bounds=BOUNDS, key_views=[], partition={},
               camera_floor_path=[[0, .15], [1.5, 0]])
    plan = dict(objects=[dict(uid="Sofa", approx_size=[1, 1, .6])])
    binding = bind.lift_binding(capture, obs, plan)
    walk = binding["walk_task"]
    assert walk["start_source"] == "snapped_clear" and walk["start_xz"] == [0, .625]
    assert walk["end_source"] == "camera_fallback" and walk["end_xz"] == [1.5, 0]
    original = dict(binding, walk_task=dict(walk, start_xz=[0, .15]))
    assert bind.binding_fingerprint(binding, obs) != bind.binding_fingerprint(original, obs)


def test_edit_and_repair_use_current_open_floor():
    scene, obs = _floor(), {"floor_bounds": [-3, 3, -2, 2]}
    binding = dict(style="toon", objects=[], walk_task=WALK)
    prompt = edit._edit_prompt("Add a tree", obs, binding, {}, scene, set(), None, None, None, True)
    context = json.loads(prompt.split("Live scene (takes precedence over reference photos): ")[1].splitlines()[0])
    assert "sun X negative (-65..-12)" in prompt
    assert context["open_floor_spots"] == open_floor_spots(scene, obs, WALK)
    x, z = context["open_floor_spots"][0]["at_xz"]
    _box(scene, "Added", [x, .5, z], [1, 1, 1])
    messages = []

    def runner(message, *_):
        messages.append(message)
        return '{"edits":[]}'

    failures = {0: (dict(op="upsert", uid="Tree"), {}, ["Added"])}
    assert edit._repair_edits(failures, scene, binding, dict(runner=runner), obs) == []
    row, = json.loads(messages[0].splitlines()[-1])
    assert row["open_floor_spots"] == open_floor_spots(scene, obs, WALK)
    assert row["open_floor_spots"] != context["open_floor_spots"]


def test_concatenated_solids_and_panels_keep_independent_occupancy():
    def panel(x):
        return tm.Trimesh(vertices=[[x, 0, -2], [x, 2.5, -2], [x, 2.5, 2], [x, 0, 2]], faces=[[0, 1, 2], [0, 2, 3]])

    def box(x):
        return tm.creation.box([2, 2.5, 2]).apply_translation([x, 1.25, 0])

    # 1) Cabinet + separate vertical panel in one mesh part must still block cabinet interior.
    s1 = Scene()
    _box(s1, "Floor", [0, -.1, 0], [4, .2, 4])
    s1.add_world("Fixture", None, np.eye(4), tm.util.concatenate([box(0), panel(1.5)]), {})
    spots1 = open_floor_spots(s1, {})
    assert spots1 and all(max(abs(s["at_xz"][0]), abs(s["at_xz"][1])) >= 1.0 for s in spots1)

    # 2) Two overlapping tall cabinets in one mesh part must union (not cancel) their interiors.
    s2 = Scene()
    _box(s2, "Floor", [0, -.1, 0], [4, .2, 4])
    s2.add_world("Fixture", None, np.eye(4), tm.util.concatenate([box(-.25), box(.25)]), {})
    spots2 = open_floor_spots(s2, {})
    assert spots2 and all(not (-1.25 < s["at_xz"][0] < 1.25 and -1.0 < s["at_xz"][1] < 1.0) for s in spots2)

    # 3) Two separate open vertical panels in one mesh part must leave the corridor between them open.
    s3 = Scene()
    _box(s3, "Floor", [0, -.1, 0], [4, .2, 4])
    s3.add_world("Fixture", None, np.eye(4), tm.util.concatenate([panel(-1.5), panel(1.5)]), {})
    spots3 = open_floor_spots(s3, {}, max_spots=1)
    assert spots3 and abs(spots3[0]["at_xz"][0]) < .2 and spots3[0]["clear_radius_m"] >= 1.3

    # 4) Unwelded flat-shaded closed box (per-face duplicate vertices) must still block its interior.
    s4 = Scene()
    _box(s4, "Floor", [0, -.1, 0], [4, .2, 4])
    raw = box(0)
    unwelded = tm.Trimesh(vertices=raw.triangles.reshape(-1, 3),
                          faces=np.arange(len(raw.faces) * 3).reshape(-1, 3), process=False)
    s4.add_world("Cabinet", None, np.eye(4), unwelded, {})
    spots4 = open_floor_spots(s4, {})
    assert spots4 and all(max(abs(s["at_xz"][0]), abs(s["at_xz"][1])) >= 1.0 for s in spots4)

    # 5) Two coincident watertight boxes in one mesh part must keep their interior blocked.
    s5 = Scene()
    _box(s5, "Floor", [0, -.1, 0], [4, .2, 4])
    s5.add_world("Fixture", None, np.eye(4), tm.util.concatenate([box(0), box(0)]), {})
    spots5 = open_floor_spots(s5, {})
    assert spots5 and all(max(abs(s["at_xz"][0]), abs(s["at_xz"][1])) >= 1.0 for s in spots5)

    # 6) Flat-shaded textured cabinet with UV seams + 2 cm floor mat in one mesh part must block interior.
    s6 = Scene()
    _box(s6, "Floor", [0, -.1, 0], [4, .2, 4])
    tex_box = tm.Trimesh(vertices=raw.triangles.reshape(-1, 3),
                         faces=np.arange(len(raw.faces) * 3).reshape(-1, 3), process=False)
    tex_box.vertex_normals = np.repeat(raw.face_normals, 3, axis=0)
    tex_box.visual = tm.visual.texture.TextureVisuals(
        uv=np.tile([[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]], (6, 1)))
    mat = tm.creation.box([3.2, .02, 3.2]).apply_translation([0, .01, 0])
    s6.add_world("Fixture", None, np.eye(4), tm.util.concatenate([tex_box, mat]), {})
    spots6 = open_floor_spots(s6, {})
    assert spots6 and all(max(abs(s["at_xz"][0]), abs(s["at_xz"][1])) >= 1.0 for s in spots6)



@pytest.mark.parametrize("strict", [True, False])
@pytest.mark.parametrize("width", [.66, .641])
def test_compiled_walk_finds_subgrid_doorway(tmp_path, width, strict):
    from scenon.create.author import compile_anime_spec

    start, end = [-1, 0], [1, 0]
    walls = [_object(uid, 0, .04 + sign * (1 + width / 2), [.2, 2, 2])
             for uid, sign in (("Left", -1), ("Right", 1))]
    assert snap_walk_task_to_free(start, end, walls, BOUNDS) == (start, end, False, False)
    groups = [dict(uid="Floor", parts=[dict(op="box", at=[0, -.1, 0], size=[24, .2, 4])])]
    groups.append(dict(uid="Lintel", parts=[dict(op="box", at=[0, PLAYER_HEIGHT + .1, 0], size=[.2, .2, 4])]))
    for wall in walls:
        groups.append(dict(uid=wall["uid"], parts=[dict(op="box", at=[0, 1, wall["anchor_xyz"][2]],
                                                        size=wall["span_xyz"])]))
    compile_anime_spec(dict(groups=groups), tmp_path, dict(objects=[]), "toon")
    scene = Scene.load(tmp_path)
    boundary = []
    obstacles = corridor._build_walk_grid(scene, {}, strict=True, boundary=boundary)[5]
    assert "Lintel" not in obstacles
    player, routes = corridor._plan_walk_route(scene, start, end, {}, strict=strict)
    points = [player["feet"][::2], player["at"][::2], *(r["to"] for r in routes)]
    assert math.dist(points[0], start) <= corridor.MAX_SNAP
    assert math.dist(points[-1], end) <= corridor.MAX_SNAP
    for a, b in zip(points, points[1:]):
        assert corridor._supported_run(a, b, boundary, obstacles.values(), radius=PLAYER_RADIUS + .119)
    assert corridor.check_walk_corridor(scene, start, end, {}, strict=strict)["reachable"]


@pytest.mark.parametrize("strict", [True, False])
def test_adaptive_walk_keeps_central_anchor_on_large_empty_floor(strict):
    scene = Scene()
    _box(scene, "Floor", [0, -.1, 0], [120, .2, 120])
    start, end = [0, 0], [17.25, -8.75]
    points, _ = corridor._walk_waypoints(scene, start, end, {}, strict=strict)
    assert points == [start, end]
    assert corridor.check_walk_corridor(scene, start, end, {}, strict=strict)["reachable"]


def test_compiled_walk_clips_slopes_and_excludes_overhead_faces():
    scene = _floor()
    _box(scene, "Lintel", [0, PLAYER_HEIGHT + .05, 0], [6, .1, 4])
    slope = tm.Trimesh([[0, 1, -1], [0, 1, 1], [2, 3, 0]], [[0, 1, 2]])
    scene.add_world("Slope", None, np.eye(4), slope, {})
    xs, zs, _, _, free, obstacles, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert "Lintel" not in obstacles
    assert obstacles["Slope"][:, :, 0].max() == pytest.approx(PLAYER_HEIGHT - 1)
    assert free[abs(xs - 1.3).argmin(), abs(zs).argmin()]


def test_flat_shaded_adjacent_material_shells_keep_both_interiors(tmp_path, monkeypatch):
    from scenon.creation.construct import World

    world = World("toon")
    with world.group("Floor"):
        world.box([0, -.1, 0], [6, .2, 4], "aaaaaa")
    with world.group("Cabinet"):
        for x, family in [(-1, "wood"), (1, "matte")]:
            world.box([x, 1.5, 0], [2, 3, 2], "888888", family)
    world.save(tmp_path)
    scene = Scene.load(tmp_path)
    parts = scene.instances["Cabinet"].parts
    assert len(parts) == 2 and all(len(p.mesh.vertices) == 3 * len(p.mesh.faces) for p in parts.values())
    split = tm.Trimesh.split

    def split_indexed(mesh, *args, **kwargs):
        # Splitting the raw export would allocate one mesh per triangle.
        assert len(mesh.vertices) < 3 * len(mesh.faces)
        return split(mesh, *args, **kwargs)

    monkeypatch.setattr(tm.Trimesh, "split", split_indexed)
    xs, zs, _, supported, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    inside = np.ix_(abs(xs) < 2, abs(zs) < 1)
    assert supported[inside].all() and not free[inside].any()
    spots = open_floor_spots(scene, {}, max_spots=20)
    assert spots and all(abs(x) >= 2 or abs(z) >= 1 for x, z in (s["at_xz"] for s in spots))


def test_tall_material_split_collider_blocks_walk_and_placement():
    scene = _floor()
    box = tm.creation.box([2, 3, 2]).apply_translation([0, 1.5, 0])
    sides, caps = box.submesh([abs(box.face_normals[:, 1]) < .5, abs(box.face_normals[:, 1]) > .5],
                              repair=False)
    scene.add_world("Cabinet", None, np.eye(4), sides, {})
    scene.instances["Cabinet"].parts["Caps"] = Part(caps, {})
    xs, zs, _, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert not free[np.ix_(abs(xs) < 1, abs(zs) < 1)].any()
    assert all(max(map(abs, s["at_xz"])) > 1 for s in open_floor_spots(scene, {}))
    del scene.instances["Cabinet"].parts["Caps"]
    xs, zs, _, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert free[abs(xs).argmin(), abs(zs).argmin()]


def test_continuous_sweep_catches_between_sample_graze():
    edges = [((-2, -2), (2, -2))]
    point = np.array([[[.01, PLAYER_RADIUS - .00001]] * 3])
    assert not corridor._supported_run([0, 0], [1, 0], edges, [point])


def test_shared_face_multi_material_tall_boxes_block_both_interiors():
    scene = Scene()
    _box(scene, "Floor", [0, -.1, 0], [12, .2, 12])
    left = tm.creation.box([2, 3, 2]).apply_translation([-1, 1.5, 0])
    right = tm.creation.box([2, 3, 2]).apply_translation([1, 1.5, 0])
    sides_l, caps_l = left.submesh([abs(left.face_normals[:, 1]) < .5, abs(left.face_normals[:, 1]) > .5],
                                   repair=False)
    sides_r, caps_r = right.submesh([abs(right.face_normals[:, 1]) < .5, abs(right.face_normals[:, 1]) > .5],
                                    repair=False)
    shared_caps = tm.util.concatenate([caps_l, caps_r])
    scene.add_world("TwinCabinet", None, np.eye(4), sides_l, {})
    scene.instances["TwinCabinet"].parts["RightSides"] = Part(sides_r, {})
    scene.instances["TwinCabinet"].parts["SharedCaps"] = Part(shared_caps, {})
    xs, zs, _, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert not free[np.ix_(abs(xs) < 2, abs(zs) < 1)].any()
    spots = open_floor_spots(scene, {}, max_spots=30)
    assert spots and all(abs(x) >= 2 or abs(z) >= 1 for x, z in (s["at_xz"] for s in spots))


def test_indoor_walk_snap_respects_wall_planes_and_wall_thickness():
    bounds = [-2.057, 1.874, -.543, 7.162]
    walls = {"west_x": {"coord": -1.95}, "east_x": {"coord": 1.80}}
    # Outdoor keeps standard inset (0.30 m); indoor adds wall thickness (0.48 m) + measured wall_planes.
    s_out, e_out, a_out, b_out = snap_walk_task_to_free([-1.60, 1.8], [0.5, 1.8], [], bounds, has_ceiling=False)
    assert (s_out, e_out, a_out, b_out) == ([-1.60, 1.8], [0.5, 1.8], False, False)
    s_in, e_in, a_in, b_in = snap_walk_task_to_free([-1.60, 1.8], [0.5, 1.8], [], bounds,
                                                    wall_planes=walls, has_ceiling=True)
    assert a_in and not b_in and s_in[0] >= -1.95 + PLAYER_RADIUS + .30 - 1e-3
    assert snap_walk_task_to_free(s_in, e_in, [], bounds, wall_planes=walls, has_ceiling=True) == (s_in, e_in, False, False)

    # Narrow 1.4x1.4 m indoor room: 0.48 m inset has diagonal 0.62 m < 0.70 m, so must retry 0.30 m inset.
    s_n, e_n, a_n, b_n = snap_walk_task_to_free([0, 0], [0, 0], [], [0, 1.4, 0, 1.4], has_ceiling=True)
    assert a_n and b_n and math.dist(s_n, e_n) >= .70 - 1e-6
    assert snap_walk_task_to_free(s_n, e_n, [], [0, 1.4, 0, 1.4], has_ceiling=True) == (s_n, e_n, False, False)

    # Non-finite floor_bounds returns unchanged safely.
    assert snap_walk_task_to_free([0, 0], [1, 0], [], [-math.inf, 2, -2, 2], has_ceiling=True) == ([0, 0], [1, 0], False, False)
