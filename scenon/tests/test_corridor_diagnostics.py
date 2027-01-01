"""Walk-grid floor tolerance and failed route diagnostics."""
import re

import numpy as np
import pytest
import trimesh as tm

from scenon.core.scene import Scene
from scenon.create.compile import check_walk_corridor


def _box(scene, uid, size, center):
    mesh = tm.creation.box(size).apply_translation(center)
    scene.add_world(uid, None, np.eye(4), mesh, {"collision": True})


def _room(width=1.8):
    scene = Scene()
    _box(scene, "Floor", [width, .2, 5], [0, -.1, 0])
    return scene


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("height", [.035, .048, .05])
def test_flat_rug_and_low_step(strict, height):
    scene = _room()
    _box(scene, "Trim", [1.7, height, .85], [0, height / 2, 0])
    result = check_walk_corridor(scene, [0, -2], [0, 2], {}, strict=strict)
    if height == .035:
        assert result["reachable"] and result["route_issue"] is None
        assert not result["blocking_uids"]
    else:
        assert not result["reachable"] and result["route_issue"]
        assert result["blocking_uids"] == ["Trim"]


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("wall_depth,bench_depth,chair", [(.8, .2, False), (.1, .8, False), (.8, .2, True)])
def test_pinched_detour_reports_furniture(strict, wall_depth, bench_depth, chair):
    scene = _room(5)
    _box(scene, "Wall", [3.5, 2, wall_depth], [-.75, 1, 0])
    start, end = [-1, -2], [-1, 2]
    if chair:
        _box(scene, "Chair", [.3, 1, .3], [-1, .5, -1])
    assert check_walk_corridor(scene, start, end, {}, strict=strict)["reachable"]
    # The only detour is to the right of x=1, well away from the direct ray.
    _box(scene, "Bench", [1, 1, bench_depth], [2, .5, 0])
    result = check_walk_corridor(scene, start, end, {}, strict=strict)
    assert not result["reachable"]
    assert result["blocking_uids"] == (["Bench", "Chair"] if chair else ["Bench"])
    assert "disconnected" in result["route_issue"]


@pytest.mark.parametrize("strict", [False, True])
def test_pinch_lands_on_one_of_two_separated_barriers(strict):
    scene = _room(5)
    _box(scene, "Bench", [5, 1, .2], [0, .5, -1])
    _box(scene, "Desk", [5, 1, .2], [0, .5, 1])
    result = check_walk_corridor(scene, [0, -2], [0, 2], {}, strict=strict)
    assert not result["reachable"]
    assert result["blocking_uids"] == ["Bench", "Desk"]
    pinch = re.search(r"pinch near \(([^,]+), ([^)]+)\)", result["route_issue"])
    assert pinch and abs(float(pinch[2])) >= .6, result["route_issue"]


def test_wall_only_is_explained_but_never_movable():
    scene = _room()
    _box(scene, "Wall", [1.8, 2, .15], [0, 1, 0])
    result = check_walk_corridor(scene, [0, -2], [0, 2], {})
    assert not result["reachable"] and not result["blocking_uids"]
    assert "Wall" in result["route_issue"] and "disconnected" in result["route_issue"]


def test_unsupported_endpoint_reports_snap_limit():
    result = check_walk_corridor(_room(), [0, -2], [0, 3.5], {})
    assert not result["reachable"] and not result["blocking_uids"]
    assert "end snap" in result["route_issue"] and "0.45" in result["route_issue"]


@pytest.mark.parametrize("strict", [False, True])
def test_no_free_floor_excludes_architecture_and_outside_furniture(strict):
    scene = _room()
    _box(scene, "Walls", [1.8, 2, 5], [0, 1.1, 0])
    _box(scene, "Bench", [1, 1, .2], [10, .5, 10])
    result = check_walk_corridor(scene, [0, -2], [0, 2], {}, strict=strict)
    assert not result["reachable"] and not result["blocking_uids"]
    assert result["route_issue"] == "no_free_walkable_floor"

    _box(scene, "Desk", [1, 1, .5], [0, .5, 0])
    assert check_walk_corridor(scene, [0, -2], [0, 2], {}, strict=strict)["blocking_uids"] == ["Desk"]


@pytest.mark.parametrize("strict", [False, True])
def test_closed_cabinet_interior_reports_owner_even_with_faces_off_floor(strict):
    scene = _room()
    _box(scene, "Cabinet", [5, 3, 8], [0, 1.5, 0])
    result = check_walk_corridor(scene, [0, -2], [0, 2], {}, strict=strict)
    assert not result["reachable"] and result["route_issue"] == "no_free_walkable_floor"
    assert result["blocking_uids"] == ["Cabinet"]


def test_snap_reports_furniture_just_outside_direct_clearance():
    scene = _room()
    for side, uid in [(-1, "Desk"), (1, "Seat")]:
        _box(scene, uid, [.62, 1, 1.5], [side * .59, .5, -1.5])
    result = check_walk_corridor(scene, [0, -1.5], [0, 2], {})
    assert not result["reachable"] and "start snap" in result["route_issue"]
    assert result["blocking_uids"] == ["Desk", "Seat"]
