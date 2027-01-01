"""Heightfield solids, walking clearance, local seating and real engine proofs."""
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest
import trimesh as tm

from scenon.core.executables import godot_executable
from scenon.core.glb import array, load_glb
from scenon.core.json_io import write
from scenon.core.scene import Scene
from scenon.create import clearance, corridor
from scenon.create.author import compile_anime_spec, validate_ground_mounts
from scenon.creation.construct import _terrain
from scenon.delivery import build


@pytest.fixture
def engine(tmp_path, monkeypatch):
    try:
        binary = godot_executable(None)
    except ValueError:
        pytest.skip("Godot is unavailable")
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        # As in test_organic_geometry, avoid Keychain access in sandboxed runs.
        templates = shutil.copytree(build.TEMPLATES, tmp_path / "templates")
        with (templates / "project.godot").open("a") as project:
            project.write('\n[network]\ntls/certificate_bundle_override="/etc/ssl/cert.pem"\n')
        monkeypatch.setattr(build, "TEMPLATES", templates)
    return binary


def slab(uid, left, right, y):
    return dict(uid=uid, parts=[dict(op="box", size=[right-left, y+.2, 4], at=[(left+right)/2, (y-.2)/2, 0])])


def courtyard():
    return [slab("LowerTerrace", -3, -.4, 0), slab("Step1", -.4, 0, .18),
            slab("Step2", 0, .4, .36), slab("UpperTerrace", .4, 3, .54)]


def hill():
    heights = [[0, 0, .30, .55, .85, .85], [0, 0, .25, .60, .85, .85], [0, 0, .30, .55, .85, .85]]
    return [dict(uid="Terrain", parts=[dict(op="terrain", size=[6, 4], heights=heights)])]


def compile_groups(folder, groups, style="toon"):
    compile_anime_spec(dict(groups=groups), folder, dict(objects=[], relations=[]), style)
    return Scene.load(folder)


@pytest.mark.parametrize("groups, rise", [(courtyard, .54), (hill, .85)])
def test_godot_walk_up_and_back(tmp_path, engine, groups, rise):
    source = tmp_path / "scene"
    probe = dict(uid="Stool", parts=[dict(op="box", at=[-2.4, .2, 1.4], size=[.4]*3)])
    scene = compile_groups(source, [*groups(), probe])
    player, routes = corridor._plan_walk_route(scene, [-2.2, 0], [2.2, 0], {}, strict=True)
    assert not routes and player["spawn_end_y"] == rise
    options = tmp_path / "options.json"
    write(options, dict(player=player, routes=routes, views=[dict(eye=[-2, 1.6, 0], at=[2, 1, 0])],
                        locked=[g["uid"] for g in groups()], editable=["Stool"],
                        probe=dict(uid="Stool", shift=[.1, 0, 0])))
    report = build.deliver(source, tmp_path / "delivery", "toon", engine, settings=options)
    up, down = report["save"]["routes"]
    assert [r["id"] for r in (up, down)] == ["spawn", "return"]
    assert all(r["passed"] and not r["blockers"] for r in (up, down))
    assert max(r["max_advance_m"] for r in (up, down)) <= 1.55 / 60 + .01
    assert [up["end_y"], down["end_y"]] == pytest.approx([rise, 0.], abs=.01)


@pytest.mark.parametrize("heights", [
    [[0, 0], [0, 0]], [[0, .4, .8], [0, .4, .8]],
    [[-1, .2, .5], [.3, .6, 0], [.5, -.3, .2]], [[.5]*65]*65,
])
def test_closed_heightfield(heights):
    mesh = _terrain([1, 2, 3], [6, .3, 4], heights)
    assert mesh.is_watertight and mesh.is_volume and mesh.is_winding_consistent
    rows, cols = np.shape(heights)
    top = mesh.vertices[:rows*cols].reshape(rows, cols, 3)
    np.testing.assert_allclose(top[:, :, 1], np.array(heights)+2)
    np.testing.assert_allclose(top[0, :, 0], np.linspace(-2, 4, cols))
    np.testing.assert_allclose(top[:, 0, 2], np.linspace(1, 5, rows))
    assert mesh.bounds[0, 1] == pytest.approx(2 + np.min(heights) - .3)
    normals = mesh.face_normals[:, 1]
    n = 2*(rows-1)*(cols-1)
    assert (normals[:n] > 0).all() and (normals[n:] <= 0).all()
    np.testing.assert_allclose(mesh.visual.uv, mesh.vertices[:, ::2])


@pytest.mark.parametrize("change", [
    dict(heights=h) for h in (None, [], [[0, 1]], [[0], [1]], [[1, 0], [0]], [[0, 1]]*66, [[0]*66]*2,
                               [[0, np.nan], [0, 0]], [[0, np.inf], [0, 0]], [[0, -50.01], [0, 0]],
                               [[0, 51], [0, 0]], [[False, 0], [1, 1]], [["1", 0], [1, 1]])
] + [dict(size=s) for s in ([], [1], [-1, 2], [1, .19], [1, 201], [1, .04, 1], [1, 21, 1], [np.inf, 1])]
  + [dict(at=[np.nan, 0, 0]), dict(rot=[0, np.inf, 0]), dict(rot=[0])])
def test_malformed_terrain(tmp_path, change):
    part = dict(op="terrain", heights=[[0, 0], [0, 0]], size=[2, 2])
    with pytest.raises(ValueError):
        compile_groups(tmp_path, [dict(uid="Terrain", parts=[part | change])])


@pytest.mark.parametrize("style", ["toon", "ink", "genshin", "endfield", "ghibli_meadow", "lowpoly", "voxel"])
def test_world_space_uvs(tmp_path, style):
    from scenon.core.style_spec import load_style_spec
    from scenon.create.author import compile_world_spec
    from scenon.style.packs import active_style_spec

    part = dict(op="terrain", size=[4, 2], heights=[[0, 1], [0, 1]], at=[1, 2, -1],
                rot=[0, 90, 0], color="#aaccee")
    tile = [1, 1]
    if style in ("lowpoly", "voxel"):
        room = dict(assets=dict(Hill=dict(parts=[part], pitch=.1)), instances=[dict(id="Terrain", asset="Hill")])
        folder = compile_world_spec(dict(room=room, items=["Terrain"], rig=dict(lights=[]), guide=[]),
                                    tmp_path, dict(objects=[dict(uid="Terrain", role="editable")]), style)
        doc, binary = load_glb(folder / "Room.glb")
    else:
        theme = load_style_spec(style) if style == "ghibli_meadow" else None
        with active_style_spec(theme):
            scene = compile_groups(tmp_path, [dict(uid="Terrain", parts=[part])], theme.base_style if theme else style)
        surface, = scene.instances["Terrain"].parts.values()
        tile = surface.material.get("tile_m", tile)
        doc, binary = load_glb(tmp_path / "world.glb")
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]
    uv = array(doc, binary, attrs["TEXCOORD_0"])
    assert np.isfinite(uv).all()
    assert np.ptp(uv, axis=0).min() > 0
    positions = array(doc, binary, attrs["POSITION"]).astype(float)
    for node in doc["nodes"]:
        positions += node.get("translation", [0, 0, 0])
    # Vertex-painted Creation writes its group pivot as a matrix.
    for node in doc["nodes"]:
        if "matrix" in node:
            positions += node["matrix"][12:15]
    top = array(doc, binary, attrs["NORMAL"])[:, 1] > .75
    assert top.any()
    np.testing.assert_allclose(uv[top]*tile, positions[top, ::2], atol=1e-5)


def box(scene, uid, at, size, solid=True):
    mesh = tm.creation.box(size).apply_translation(at)
    scene.add_world(uid, None, np.eye(4), mesh, dict(collision=solid))


def slope():
    scene = Scene()
    mesh = _terrain([0, 0, 0], [2.8, 4], [[0, .8], [0, .8]])
    scene.add_world("Meadow", None, np.eye(4), mesh, {})
    return scene


def nearest(xs, zs, x, z=0):
    return np.argmin(abs(xs-x)), np.argmin(abs(zs-z))


def test_steps_route_and_local_clearance(tmp_path):
    scene = compile_groups(tmp_path, courtyard())
    start, end = [-2.2, 0], [2.2, 0]
    xs, zs, y, supported, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert y.dtype == np.float64 and y.shape == supported.shape
    path = corridor._astar_grid(free, nearest(xs, zs, *start), nearest(xs, zs, *end), y, xs, zs)
    assert np.unique([y[cell] for cell in path]) == pytest.approx([0, .18, .36, .54], abs=1e-5)
    result = corridor.check_walk_corridor(scene, start, end, {}, strict=True)
    assert result["reachable"]
    assert np.array(result["clearance_boxes"])[[0, -1], 0, 1] == pytest.approx([.05, .59], abs=1e-5)
    player, _ = corridor._plan_walk_route(scene, start, end, {})
    assert player["feet"][1] == .035 and player["at"][1] == 2.04
    assert player["min_walk_y"] == -2
    box(scene, "Pillar", [1.6, 1, 0], [.4, .92, .4])
    box(scene, "Arch", [0, 2.4, 0], [5, .2, .6])
    box(scene, "Beam", [0, 1.9, 1.2], [5, .2, .2])
    xs, zs, _, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert free[nearest(xs, zs, -1.6)] and not free[nearest(xs, zs, 1.6)]
    assert free[nearest(xs, zs, -1.6, 1.2)] and not free[nearest(xs, zs, 1.6, 1.2)]
    player, routes = corridor._plan_walk_route(scene, start, [2.5, 0], {}, strict=True)
    assert routes and player["spawn_end_y"] == routes[0]["from_y"]
    assert routes[-1]["to_y"] == .54


def test_cliff_and_diagonal_rejected(tmp_path):
    scene = compile_groups(tmp_path, [slab("Terrace1", -3, 0, 0), slab("Terrace2", 0, 3, .6)])
    xs, zs, y, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert corridor._astar_grid(free, nearest(xs, zs, -2), nearest(xs, zs, 2), y, xs, zs) is None
    for strict in (True, False):
        assert not corridor.check_walk_corridor(scene, [-2, 0], [2, 0], {}, strict=strict)["reachable"]
        with pytest.raises(ValueError):
            corridor._plan_walk_route(scene, [-2, 0], [2, 0], {}, strict=strict)
    y = np.array([[0., .6], [.6, 0.]])
    assert corridor._astar_grid(np.ones_like(y, bool), (0, 0), (1, 1), y) is None


def test_slope_barycentrics_and_obstacles():
    scene = slope()
    xs, zs, y, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    np.testing.assert_allclose(y, np.broadcast_to(.4+xs[:, None]/3.5, y.shape), atol=1e-10)
    assert free[nearest(xs, zs, 0)]
    player, _ = corridor._plan_walk_route(scene, [-1, 0], [1, 0], {}, strict=True)
    assert player["feet"][1] == round(.435 + player["feet"][0]/3.5, 3)
    assert player["at"][1] == round(1.9 + player["at"][0]/3.5, 3)
    assert player["min_walk_y"] == -2.
    box(scene, "Boulder", [.8, .85, 0], [.4, .35, .4])
    box(scene, "Buried", [-.8, -.2, 0], [.3, .4, .3])
    xs, zs, _, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert not free[nearest(xs, zs, .8)] and free[nearest(xs, zs, -.8)]


def test_flat_contract_and_furniture():
    scene = Scene()
    box(scene, "Unnamed", [0, -.1, 0], [4, .2, 4])
    player, routes = corridor._plan_walk_route(scene, [-1.2, 0], [1.2, 0], {}, strict=True)
    assert player == dict(feet=[-1.2, .035, 0], at=[1.2, 1.5, 0], height=1.65, radius=.18, walk_m=2.4)
    assert routes == []
    for uid in ("TerraceChair", "Stool", "Terrain_Table", "Desk", "RampRail", "StepLamp", "Cabinet",
                "Shelf", "PathwayTree", "CourtyardWall", "Stairs_Bench", "Bed", "FloorLamp"):
        assert not clearance._is_walkable_surface_uid(uid)
        box(scene, uid, [0, 0, 0], [1, .1, 1])
    box(scene, "Landing", [0, 1, 0], [2, .2, 2], False)
    floors, _, _ = clearance._floor_geometry(scene, named=True)
    assert [u for u, _ in floors] == ["Unnamed"]


@pytest.mark.parametrize("x, y, target", [(-1.5, 0, "0"), (1.5, .54, "0.54"), (0, .4, "0.42")])
def test_local_floor_mounts(tmp_path, x, y, target):
    scene = slope() if x == 0 else compile_groups(tmp_path, courtyard())
    box(scene, "Chair", [x, y+.2, 0], [.14, .4, .2])
    binding = dict(objects=[dict(uid=u, mount="floor") for u in scene.instances])
    validate_ground_mounts(scene, binding, compiled=True)
    scene.instances["Chair"].transform[1, 3] += .25
    with pytest.raises(ValueError) as error:
        validate_ground_mounts(scene, binding, compiled=True)
    assert str(error.value).endswith(f"Seat its base flush on y={target}.")


def test_swept_route_cannot_skip_a_subgrid_drop(tmp_path):
    # A continuous lower layer keeps the footprint union intact. Both X samples
    # bordering the 4 mm slot still sit on top of the upper terrace.
    scene = compile_groups(tmp_path, [slab("Ground", -3, 3, 0), slab("Terrace1", -3, .011, .6),
                                      slab("Terrace2", .015, 3, .6)])
    boundary = []
    xs, zs, y, _, _, obstacles, _ = corridor._build_walk_grid(scene, {}, strict=True, boundary=boundary)
    assert np.nanmin(y) == pytest.approx(.6)
    assert not corridor._supported_run([-2, 0], [2, 0], boundary, obstacles)
    assert not corridor.check_walk_corridor(scene, [-2, 0], [2, 0], {}, strict=True)["reachable"]


def test_steep_faces_and_unsupported_gaps():
    scene = Scene()
    terrain = _terrain([0, 0, 0], [6, 4], [[0, 0, 3, 3]]*2)
    scene.add_world("Terrain", None, np.eye(4), terrain, {})
    xs, zs, y, supported, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    middle = nearest(xs, zs, 0)
    assert np.isnan(y[middle]) and not supported[middle] and not free[middle]
    assert not corridor.check_walk_corridor(scene, [-2, 0], [2, 0], {}, strict=True)["reachable"]


def test_raised_solid_interior_and_overlapping_tops(tmp_path):
    scene = compile_groups(tmp_path, [slab("Ground", -3, 3, 0), slab("Terrace", 0, 3, .54)])
    box(scene, "Cabinet", [1.5, 1.3, 0], [2, 3, 2])
    xs, zs, y, supported, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    middle = nearest(xs, zs, 1.5)
    assert y[middle] == pytest.approx(.54)
    assert supported[middle] and not free[middle]
    assert free[nearest(xs, zs, -1.5)]


def test_free_orbit_tracks_local_terrace_elevation():
    scene = Scene()
    box(scene, "LowerTerrace", [-2, -.1, 0], [4, .2, 5])
    box(scene, "UpperTerrace", [2, 3.9, 0], [4, .2, 5])
    views, opposing = clearance._select_free_orbit_views(scene, {})
    assert opposing and len(views) == 2
    for view in views:
        x, y, _ = view["eye"]
        assert 1.1 <= y - (4 if x >= 0 else 0) <= 2.2
        assert view["at"][1] > 4


def test_godot_explicit_elevations_and_long_descent(tmp_path, engine):
    terrain = dict(op="terrain", size=[12, 4], heights=[[0, 0, 1.25, 2.5, 2.5]]*2)
    probe = dict(uid="Chair", parts=[dict(op="box", size=[.3]*3, at=[-5, .15, -1.5])])
    source = tmp_path / "source"
    scene = compile_groups(source, [dict(uid="Terrain", parts=[terrain]), probe])
    player, _ = corridor._plan_walk_route(scene, [4, 0], [-4, 0], {}, strict=True)
    assert player["min_walk_y"] == -2. and player["feet"][1] == 2.535
    options = tmp_path / "options.json"
    routes = [{"id": "ascend", "from": [-4, 0], "to": [4, 0], "from_y": 0, "to_y": 2.5},
              {"id": "descend", "from": [4, 0], "to": [-4, 0], "from_y": 2.5, "to_y": 0}]
    write(options, dict(player=player, routes=routes, views=[dict(eye=[-4, 1.6, 0], at=[4, 3, 0])],
                        locked=["Terrain"], editable=["Chair"], probe=dict(uid="Chair", shift=[.1, 0, 0])))
    report = build.deliver(source, tmp_path / "delivery", "toon", engine, settings=options)
    assert [r["end_y"] for r in report["save"]["routes"]] == pytest.approx([0, 2.5, 0], abs=.01)


def test_trim_over_terrace_is_obstacle_not_support():
    scene = Scene()
    box(scene, "LowerTerrace", [-2, -.1, 0], [4, .2, 4])
    slab_mesh = tm.creation.box([4, .2, 4]).apply_translation([2, .44, 0])
    trim = tm.creation.box([.15, .6, 4]).apply_translation([2, .84, 0])
    scene.add_world("UpperTerrace", None, np.eye(4), tm.util.concatenate([slab_mesh, trim]), {})
    xs, zs, y, _, free, _, _ = corridor._build_walk_grid(scene, {}, strict=True)
    center = nearest(xs, zs, 2.)
    assert y[center] == pytest.approx(.54) and not free[center]
    assert free[nearest(xs, zs, 1)]


def test_steep_only_terrain_never_infers_flat_support():
    scene = Scene()
    mesh = _terrain([0, 0, 0], [3, 4], [[0, 5], [0, 5]])
    scene.add_world("Terrain", None, np.eye(4), mesh, {})
    for strict in (True, False):
        _, _, _, supported, free, _, _ = corridor._build_walk_grid(scene, {}, strict=strict)
        assert not supported.any() and not free.any()


def test_narrow_terrain_without_accepted_treads():
    from scenon.create.elevation import HeightField, walk_masks

    scene = Scene()
    mesh = _terrain([0]*3, [.20, .18, 4], [[.18, .18], [.28, .28]])
    scene.add_world("Terrain", None, np.eye(4), mesh, {})
    masks = walk_masks([mesh])
    assert not masks[0].any()
    assert HeightField.from_floors([mesh], masks) is None
    assert clearance._height_field([mesh], .18) is None
    assert corridor.open_floor_spots(scene, {}) == []
    for strict in (False, True):
        result = corridor.check_walk_corridor(scene, [0, -1], [0, 1], {}, strict=strict)
        assert not result["reachable"] and result["route_issue"] == "no_free_walkable_floor"
        with pytest.raises(ValueError, match="No supported walkable floor"):
            corridor._plan_walk_route(scene, [0, -1], [0, 1], {}, strict=strict)


def test_slope_contract_at_planning_and_certification():
    from scenon.create.elevation import HeightField, MIN_NORMAL_Y
    from scenon.create.local_clearance import LocalObstacles

    assert MIN_NORMAL_Y == pytest.approx(np.cos(np.radians(38)) - 1e-5)
    for degrees in (37.9, 38., 38.02, 38.5, 40):
        scene = Scene()
        rise = 6*np.tan(np.radians(degrees))
        mesh = _terrain([0]*3, [6, 4], [[0, rise]]*2)
        scene.add_world("Ramp", None, np.eye(4), mesh, {})
        xs = np.linspace(-3, 3, 76)
        raw = np.broadcast_to((xs[:, None]+3)*rise/6, (76, 5))
        path = corridor._astar_grid(np.ones_like(raw, bool), (1, 2), (74, 2), raw, xs)
        assert bool(path) == (degrees <= 38)
        # Exercise the interval check independently of walk_faces().
        obstacles = LocalObstacles(HeightField(mesh.triangles[:2]), 1.65)
        assert obstacles.clear_run([-2, 0], [2, 0], .18) == (degrees <= 38)
        assert corridor.check_walk_corridor(scene, [-2, 0], [2, 0], {}, strict=True)["reachable"] == (degrees <= 38)


@pytest.mark.parametrize("drop", [.24, .243])
def test_one_sided_cliff_into_ramp(drop):
    from scenon.create.elevation import HeightField, upward
    from scenon.create.local_clearance import LocalObstacles

    scene = Scene()
    box(scene, "UpperTerrace", [-1.5, .2, 0], [3, .8, 4])
    ramp = _terrain([1.5, .6-drop, 0], [3, 4], [[0, 1.95]]*2)
    scene.add_world("Ramp", None, np.eye(4), ramp, {})
    field = HeightField(np.vstack([upward(o.world_mesh()) for o in scene.instances.values()]))
    for a, b in (([-2, 0], [2, 0]), ([2, 0], [-2, 0])):
        points, heights = field.run(a, b)
        assert sorted(heights[abs(points[:, 0]) < 1e-8]) == pytest.approx([.6-drop, .6])
        assert LocalObstacles(field, 1.65).clear_run(a, b, .18) == (drop <= .24)
    if drop > .24:
        with pytest.raises(ValueError):
            corridor._plan_walk_route(scene, [-2, 0], [2, 0], {}, strict=True)


def test_overlap_selects_reference_floor_and_checks_underside():
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [8, .2, 4])
    box(scene, "UpperTerrace", [0, 2.9, 0], [4, .2, 4])
    for a, b, ref in [(-3, 3, 0), (-1, 1, 0), (-1, 1, 3)]:
        player, routes = corridor._plan_walk_route(scene, [a, 0], [b, 0], dict(start_y=ref), strict=True)
        assert not routes
        assert player["feet"][1] == ref+.035 and player["spawn_end_y"] == ref
    scene.instances["UpperTerrace"].transform[1, 3] -= 1.25
    assert not corridor.check_walk_corridor(scene, [-3, 0], [3, 0], {}, strict=True)["reachable"]


def test_unspecified_destination_snaps_on_reachable_storey():
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [6, .2, 4])
    box(scene, "UpperDeck", [0, 2.9, 0], [6, .2, 4])
    box(scene, "Pillar", [1.35, 1, 0], [.2, 2, .2])
    points, _ = corridor._walk_waypoints(scene, [-1, 0], [1, 0], dict(start_y=0), strict=True)
    assert points[-1] == [.84, 0] and points[-1].y == 0
    with pytest.raises(ValueError):
        corridor._walk_waypoints(scene, [-1, 0], [1, 0], dict(start_y=0, end_y=3), strict=True)


@pytest.mark.parametrize("level,other", [(0, 3), (3, 0)])
@pytest.mark.parametrize("width", [.200, .249, .30])
@pytest.mark.parametrize("start,end", [([-2, 0], [2, 0]), ([2, 0], [-2, 0])])
def test_explicit_start_cannot_leave_rejected_bridge(level, other, width, start, end):
    scene = Scene()
    box(scene, "Bridge", [0, level-.1, 0], [6, .2, width])
    box(scene, "Floor", [0, other-.1, 0], [6, .2, 4])
    with pytest.raises(ValueError, match="Unreachable"):
        corridor._plan_walk_route(scene, start, end, dict(start_y=level), strict=True)
    player, _ = corridor._plan_walk_route(scene, start, end, dict(start_y=other), strict=True)
    assert player["feet"][1] == other+.035


@pytest.mark.parametrize("start,end", [([-2, 0], [2, 0]), ([2, 0], [-2, 0])])
def test_buried_floor_edge_does_not_split_continuous_terrace(start, end):
    scene = Scene()
    box(scene, "Floor", [-1.5, -.1, 0], [3, .2, 4])
    box(scene, "Terrace", [0, .2, 0], [6, .2, 4])
    box(scene, "UpperDeck", [0, 2.9, 0], [6, .2, 4])
    player, routes = corridor._plan_walk_route(scene, start, end, dict(start_y=.30), strict=True)
    assert not routes
    assert player["feet"][1] == .335 and player["spawn_end_y"] == .30


@pytest.mark.parametrize("start,end", [([-2, 0], [2, 0]), ([2, 0], [-2, 0])])
def test_buried_floor_edge_under_graded_terrace(start, end):
    scene = Scene()
    box(scene, "Floor", [-1.5, -.1, 0], [3, .2, 4])
    terrace = _terrain([0, 0, 0], [6, .05, 4], [[.095, .395]]*2)
    scene.add_world("Terrace", None, np.eye(4), terrace, {})
    box(scene, "UpperDeck", [0, 2.9, 0], [6, .2, 4])
    # The grade crosses the step-height threshold within a radius of the buried edge.
    xs, zs, levels, supported, *_ = corridor._build_walk_grid(scene, {}, strict=True)
    cell = nearest(xs, zs, -.12) + (0,)
    assert levels[cell] == pytest.approx(.239)
    assert supported[cell]
    y = .245 + .05*start[0]
    player, routes = corridor._plan_walk_route(scene, start, end, dict(start_y=y), strict=True)
    assert not routes
    # Strict planning snaps endpoints to the 8 cm grid.
    x, feet_y, _ = player["feet"]
    assert feet_y == pytest.approx(.245 + .05*x + .035)
    assert player["spawn_end_y"] == pytest.approx(.245 + .05*player["at"][0])


@pytest.mark.parametrize("level,other", [(0, None), (0, 3), (3, 0)])
@pytest.mark.parametrize("width", [.30, .50])
def test_bridge_inset_is_local_to_each_storey(level, other, width):
    scene = Scene()
    box(scene, "Bridge", [0, level-.1, 0], [6, .2, width])
    if other is not None:
        box(scene, "Floor", [0, other-.1, 0], [6, .2, 4])
    start, end = [-2, 0], [2, 0]
    observation = dict(start_y=level)
    boundary = []
    xs, zs, _, supported, _, obstacles, _ = corridor._build_walk_grid(
        scene, observation, strict=True, boundary=boundary, adaptive=True, anchors=(start, end))
    cell = nearest(xs, zs, 0)
    if other is not None:
        assert supported.ndim == 3
        assert supported[cell][int(other > level)]
        cell += (int(level > other),)
    assert supported[cell] == (width >= .50)
    assert corridor._supported_run(start, end, boundary, obstacles) == (width >= .50)
    if width < .50:
        with pytest.raises(ValueError):
            corridor._walk_waypoints(scene, start, end, observation, strict=True)
    else:
        points, _ = corridor._walk_waypoints(scene, start, end, observation, strict=True)
        if other is not None:
            assert all(p.y == level for p in points)


@pytest.mark.parametrize("level", [.30, .60, 1., 3.])
@pytest.mark.parametrize("width", [.30, .50])
@pytest.mark.parametrize("landings", [False, True], ids=["standalone", "landings"])
def test_bridge_cannot_borrow_clearance_from_lower_floor(level, width, landings):
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [6, .2, 4])
    box(scene, "Bridge", [0, level-.1, 0], [6, .2, width])
    if landings:
        box(scene, "WestLanding", [-4, level-.1, 0], [2, .2, 4])
        box(scene, "EastLanding", [4, level-.1, 0], [2, .2, 4])
    x = 4 if landings else 2
    observation = dict(start_y=level, end_y=level)
    for start, end in (([-x, 0], [x, 0]), ([x, 0], [-x, 0])):
        if width == .30:
            with pytest.raises(ValueError, match="Unreachable"):
                corridor._plan_walk_route(scene, start, end, observation, strict=True)
        else:
            player, routes = corridor._plan_walk_route(scene, start, end, observation, strict=True)
            assert not routes
            assert player["feet"][1] == pytest.approx(level+.035)
            assert player["spawn_end_y"] == level


@pytest.mark.parametrize("level,other", [(0, 3), (3, 0)])
def test_stacked_bridge_checks_placement_and_swept_interior(level, other):
    scene = Scene()
    box(scene, "Bridge", [0, level-.1, 0], [2, .2, .30])
    box(scene, "WestLanding", [-2, level-.1, 0], [2, .2, 4])
    box(scene, "EastLanding", [2, level-.1, 0], [2, .2, 4])
    box(scene, "Floor", [0, other-.1, 0], [6, .2, 4])
    boundary = []
    obstacles = corridor._build_walk_grid(scene, {}, strict=True, boundary=boundary)[5]
    for y, distance in [(level, .15), (other, 2.)]:
        xs, zs, heights, supported, _, _, dist2 = corridor._floor_grid(
            scene, dict(start_y=y), None, True, placement=True)
        cell = nearest(xs, zs, 0)
        assert heights[cell] == y and supported[cell] == (y == other)
        assert np.sqrt(dist2[cell]) == pytest.approx(distance)
        a, b = [-2, 0], [2, 0]
        for p in (a, b):
            assert corridor._supported_run(p, p, boundary, obstacles, start_y=y)
        assert corridor._supported_run(a, b, boundary, obstacles, start_y=y) == (y == other)


def test_floor_barrier_remains_solid_on_elevated_grid():
    scene = Scene()
    floor = tm.creation.box([6, .2, 4]).apply_translation([0, -.1, 0])
    barrier = tm.creation.box([.15, .18, 4]).apply_translation([0, .09, 0])
    scene.add_world("Floor", None, np.eye(4), tm.util.concatenate([floor, barrier]), {})
    for elevated in (False, True):
        if elevated:
            box(scene, "Step", [2.5, .09, 1.5], [.6, .18, .6])
        assert not corridor.check_walk_corridor(scene, [-2, 0], [2, 0], {}, strict=True)["reachable"]


def test_floor_uid_tokens_and_legacy_slab():
    for uid in ("OutdoorGround", "UpperFloor", "MainDeck", "Staircase", "Terraces", "Bridge", "GardenPath",
                "RockFloor", "Walkway", "Pathway", "Courtyard", "Plaza", "Landing", "Stairs", "Steps", "Hill"):
        assert clearance._is_walkable_surface_uid(uid)
    for uid in ("StepStool", "DeckChair", "TerraceTable", "StairLamp", "WallPanel", "FloorLamp",
                "TerracePlanter", "StepLadder", "StepOttoman", "LandingLight", "BridgeRailing"):
        assert not clearance._is_walkable_surface_uid(uid)
    scene = Scene()
    box(scene, "RockFloor", [0, -.1, 0], [4, .2, 4])
    assert len(clearance._floor_geometry(scene)[0]) == 1
    assert corridor._plan_walk_route(scene, [-1, 0], [1, 0], {}, strict=True)[0]["feet"][1] == .035
    box(scene, "TerracePlanter", [0, .095, 0], [.4, .19, 4])
    assert not corridor.check_walk_corridor(scene, [-1, 0], [1, 0], {}, strict=True)["reachable"]


def test_continuous_sweep_catches_tangent_needle():
    scene = slope()
    box(scene, "Needle", [.007143, 1, .18045], [.001, 1, .001])
    obstacles = corridor._build_walk_grid(scene, {}, strict=True)[5]
    assert not obstacles.clear_run([0, 0], [1, 0], .18)
    assert obstacles.clear_run([0, 0], [1, 0], .179)


def test_retry_subgrid_slot_via_bridge(tmp_path):
    groups = [slab("Ground", -3, 3, 0), slab("Terrace1", -3, .011, .6), slab("Terrace2", .015, 3, .6)]
    groups.append(dict(uid="Bridge", parts=[dict(op="box", at=[.013, .3, 1.4], size=[.004, .6, .8])]))
    scene = compile_groups(tmp_path, groups)
    points, _ = corridor._walk_waypoints(scene, [-2, 0], [2, 0], {}, strict=True)
    assert max(p[1] for p in points) >= 1
    boundary = []
    obstacles = corridor._build_walk_grid(scene, {}, strict=True, boundary=boundary)[5]
    for a, b in zip(points, points[1:]):
        assert corridor._supported_run(a, b, boundary, obstacles)


def test_narrow_slab_supports_furniture_feet():
    from scenon.create.elevation import walk_faces

    scene = Scene()
    box(scene, "FloorSlab", [0, -.03, 0], [.20, .14, .4])
    box(scene, "Lamp", [0, .17, 0], [.1, .2, .1])
    binding = dict(objects=[dict(uid="Lamp", mount="floor")])
    assert not walk_faces(scene.instances["FloorSlab"].world_mesh()).any()
    validate_ground_mounts(scene, binding, compiled=True)
    scene.instances["Lamp"].transform[1, 3] += .03
    with pytest.raises(ValueError, match=r"flush on y=0\.04"):
        validate_ground_mounts(scene, binding, compiled=True)


def test_ground_contact_excludes_overhang_overhead_and_gap():
    binding = dict(objects=[dict(uid="Chair", mount="floor")])
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [4, .2, 4])
    box(scene, "UpperTerrace", [0, 2.9, 0], [4, .2, 4])
    box(scene, "Chair", [0, .7, 0], [.4]*3)
    with pytest.raises(ValueError, match="Chair"):
        validate_ground_mounts(scene, binding, compiled=True)
    scene.instances["Chair"].transform[:3, 3] += [3, -.5, 0]
    with pytest.raises(ValueError, match="no support"):
        validate_ground_mounts(scene, binding, compiled=True)
    box(scene, "OutdoorGround", [3, .7, 0], [1, .2, 1])
    scene.instances["Chair"].transform[1, 3] += .8
    validate_ground_mounts(scene, binding, compiled=True)
    scene = slope()
    leg = tm.creation.box([.1, .5, .1]).apply_translation([-.7, .79, 0])
    seat = tm.creation.box([2, .1, .5]).apply_translation([.15, 1.09, 0])
    scene.add_world("Chair", None, np.eye(4), tm.util.concatenate([leg, seat]), {})
    with pytest.raises(ValueError, match="Chair"):
        validate_ground_mounts(scene, binding, compiled=True)


def test_placement_disks_end_at_stair_edges(tmp_path):
    scene = compile_groups(tmp_path, courtyard())
    spots = corridor.open_floor_spots(scene, {})
    assert spots and {s["y"] for s in spots} == {0, .54}
    for spot in spots:
        assert abs(spot["at_xz"][0]) - spot["clear_radius_m"] >= .4
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [6, .2, 4])
    assert "y" not in corridor.open_floor_spots(scene, {})[0]
    box(scene, "UpperTerrace", [1.5, 1.1, 0], [3, 2.2, 4])
    for spot in corridor.open_floor_spots(scene, {}):
        assert abs(spot["at_xz"][0]) >= spot["clear_radius_m"]
        assert spot["y"] == (2.2 if spot["at_xz"][0] > 0 else 0)


def test_camera_box_and_sightline_clear_terrace():
    from scenon.core.collision import intersects

    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [6, .2, 4])
    box(scene, "UpperTerrace", [-2.5, 1.1, 0], [1, 2.2, 4])
    terrace = scene.instances["UpperTerrace"].world_mesh()
    views, opposing = clearance._select_free_orbit_views(scene, {})
    assert opposing
    for v in views:
        assert not intersects(tm.creation.box([.36]*3).apply_translation(v["eye"]), terrace)
        assert clearance._sightline_clear(v["eye"], v["at"], terrace.triangles, t_min=.001)


def test_elevated_detour_names_pinch():
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [5, .2, 5])
    box(scene, "Wall", [-.75, 1, 0], [3.5, 2, .8])
    box(scene, "Bench", [2, .5, 0], [1, 1, .2])
    box(scene, "Step", [2, .09, 2], [.5, .18, .5])
    result = corridor.check_walk_corridor(scene, [-1, -2], [-1, 2], {}, strict=True)
    assert not result["reachable"] and result["blocking_uids"] == ["Bench"]


@pytest.mark.parametrize("value", [2., -1e200, -2200.1, True, np.nan, np.inf, -.4, -.95, -1.49])
def test_min_walk_y_checks_all_elevations(value):
    from scenon.delivery.config import validate

    config = dict(player=dict(feet=[0, .035, 0], at=[1, 1.5, 0], walk_m=1, height=1.65, radius=.18,
                              min_walk_y=value, spawn_end_y=-.5),
                  routes=[{"id": "task", "from": [1, 0], "to": [2, 0], "from_y": -.5, "to_y": -1}],
                  views=[dict(eye=[0, 1, 0], at=[1, 1, 0])], editable=["Chair"], locked=[], relations=[],
                  probe=dict(uid="Chair", shift=[.1, 0, 0]))
    with pytest.raises(ValueError):
        validate(config, {"Chair"})
    config["player"]["min_walk_y"] = -1.5
    validate(config, {"Chair"})


@pytest.mark.parametrize("change", [dict(thickness=-100), dict(size=None), dict(heights=None),
                                    dict(heights=[[0, 0], [1]]), dict(heights=[[0, False]]*2),
                                    dict(heights=[[0, np.nan]]*2), dict(size=[np.inf, 2]),
                                    dict(at=[False, 0, 0]), dict(at=[1e20, 0, 0]), dict(at=[0, -1001, 0]),
                                    dict(size=[.2, .2], heights=[[0]*65]*65, at=[90000, 0, 0])])
def test_terrain_contract_in_both_compilers(tmp_path, change):
    from scenon.world.validation import validate_asset

    part = dict(op="terrain", size=[4, 4], heights=[[0, 0]]*2) | change
    part = {k: v for k, v in part.items() if v is not None}
    with pytest.raises(ValueError):
        validate_asset("Hill", dict(parts=[part]))
    with pytest.raises(ValueError):
        compile_groups(tmp_path, [dict(uid="Hill", parts=[part])])


def test_float32_collapse_and_voxel_cut_rejected():
    from scenon.core.terrain import check_precision
    from scenon.world.ops import expand
    from scenon.world.world import parts

    hill = _terrain([0, 0, 0], [.2, .2], [[0]*65]*65)
    with pytest.raises(ValueError, match="float32"):
        check_precision(hill.triangles + [90000, 0, 0])
    part = dict(op="terrain", size=[4, 4], heights=[[0, .7]]*2, cut=[dict(op="box", size=[1, 1, 1])])
    with pytest.raises(ValueError, match="cuts on terrain"):
        expand([part])
    with pytest.raises(ValueError, match="cuts on terrain"):
        parts(dict(parts=[part], pitch=.04), {}, True)


def test_uv_skirts_share_chart_at_diagonal_yaw(tmp_path):
    from scenon.core.terrain import terrain_uv

    mesh = _terrain([0, 0, 0], [4, 2], [[0, .3, .6]]*2)
    mesh.apply_transform(tm.transformations.euler_matrix(1e-8, np.pi/4, 0))
    uv = terrain_uv(mesh.triangles).reshape(-1, 3, 2)
    for i in range(6):
        np.testing.assert_allclose(uv[4+i, [0, 2]], uv[10+i, [0, 1]], atol=1e-7)
    part = dict(op="terrain", size=[4, 2], heights=[[0, .3, .6]]*2, rot=[1e-7, 45, 0])
    compile_groups(tmp_path, [dict(uid="Terrain", parts=[part])], "genshin")


def physics_routes(tmp_path, engine, groups, script):
    """Run the shipping segment verifier directly so rejected routes remain inspectable."""
    source = tmp_path / "source"
    probe = dict(uid="Probe", parts=[dict(op="box", at=[-1.6, .1, 1.5], size=[.2]*3)])
    compile_groups(source, [*groups, probe])
    settings = tmp_path / "options.json"
    write(settings, dict(player=dict(feet=[-1, .035, 0], at=[1, 1.5, 0], height=1.65, radius=.18,
                                     walk_m=2., min_walk_y=-2.), views=[dict(eye=[-1, 1.6, 0], at=[1, 1, 0])],
                         locked=[g["uid"] for g in groups], editable=["Probe"],
                         probe=dict(uid="Probe", shift=[.1, 0, 0])))
    _, config, models = build.prepare(source, tmp_path / "model", "toon", settings)
    build.bake(config, models, engine, tmp_path, tmp_path / "physics.zip")
    game = tmp_path / "Game"
    (game / "physics.gd").write_text('''extends "res://verify.gd"

func verify():
    player = load("res://Walk.tscn").instantiate()
    root.add_child(player)
    player.set_physics_process(false)
    await physics_frame
    await physics_frame
    var rows = []
''' + script + '''
    print("PHYSICS ",JSON.stringify(rows))
    quit(int(failed))
''')
    return build.launch(engine, game, "physics", [], "PHYSICS ")


@pytest.mark.parametrize("uid,rise,obstacle", [
    ("Step", .26, None), ("Step", .241, None), ("Stool", .18, None), ("Cabinet", .18, None),
    ("Step", .18, "Ceiling"), ("Step", .18, "Wall"),
])
def test_godot_rejects_unsafe_steps(tmp_path, engine, uid, rise, obstacle):
    groups = [slab("Floor", -2, 0, 0), slab(uid, 0, 2, rise)]
    if obstacle:
        part = (dict(op="box", size=[1, .12, 4], at=[0, 1.79, 0]) if obstacle == "Ceiling" else
                dict(op="box", size=[.1, 2, 4], at=[-.1, 1, 0], rot=[0, 30, 0]))
        groups.append(dict(uid=obstacle, parts=[part]))
    row, = physics_routes(tmp_path, engine, groups, f'''
    rows.append(await segment("unsafe",Vector3(-1,.035,0),Vector3(1,{rise},0)))
''')
    assert not row["passed"] and row["assists"] == 0 and row["end_y"] < .02, row
    assert ("Wall" if obstacle == "Wall" else uid) in row["blockers"]


def test_godot_nominally_level_route_checks_end_y(tmp_path, engine):
    groups = [slab("Floor", -2, 0, 0), slab("Step", 0, 2, .18)]
    row, limit, overshoot = physics_routes(tmp_path, engine, groups, '''
    rows.append(await segment("level",Vector3(-1,.035,0),Vector3(1,0,0)))
    rows.append(terminal_status(2.08, 2., .12, 0., []))
    rows.append(terminal_status(2.081, 2., 0., 0., []))
''')
    assert (limit, overshoot) == ("reached", "overshoot")
    assert not row["passed"] and row["status"] == "wrong_elevation", row
    assert row["assists"] == 1 and row["end_y"] == pytest.approx(.18, abs=.01)


def test_godot_reports_wall_on_assisted_tick(tmp_path, engine):
    groups = [slab("Floor", -2, 0, 0), slab("Step", 0, 2, .18),
              dict(uid="Wall", parts=[dict(op="box", size=[.05, .17, 1], at=[-.045, .085, .5])])]
    row, = physics_routes(tmp_path, engine, groups, '''
    rows.append(await segment("wall",Vector3(-1,.035,-.14),Vector3(1,.18,-.14)))
''')
    assert row["assists"] == 1 and not row["passed"], row
    assert row["step_blockers"] == row["blockers"] == ["Wall"]


def test_terrain_guidance_passes_strict_geometry(tmp_path):
    import json
    import re

    from scenon.create.geometry import validate_strict_geometry
    from scenon.create.looks import TERRAIN_GUIDANCE, _world_author_prompt

    binding = dict(objects=[], intent="Hillside", style="lowpoly", walk_task=dict(start_xz=[-1, 0], end_xz=[1, 0]))
    obs = dict(floor_bounds=[-3, 3, -2, 2], has_ceiling=False, ceiling_y=3)
    prompt = _world_author_prompt(obs, binding)
    assert "|terrain|" in prompt and "replace the flat Floor slab" in prompt
    example = json.loads(re.search(r'\{"op":"terrain".*?\}', TERRAIN_GUIDANCE).group())
    scene = compile_groups(tmp_path, [dict(uid="Terrain", parts=[example])], "genshin")
    validate_strict_geometry(scene, binding)


def test_godot_accepts_limit_step_and_rejects_steep_ramp(tmp_path, engine):
    terrain = dict(op="terrain", size=[3, 4], heights=[[0, 3*np.tan(np.radians(40))]]*2, at=[1.5, .24, 0])
    groups = [slab("Floor", -3, -1, 0), slab("Step", -1, 0, .24), dict(uid="Ramp", parts=[terrain])]
    step, ramp = physics_routes(tmp_path, engine, groups, '''
    rows.append(await segment("step",Vector3(-2,.035,0),Vector3(-.5,.24,0)))
    rows.append(await segment("ramp",Vector3(-.5,.275,0),Vector3(1,1.0791,0)))
''')
    assert step["passed"] and step["assists"] == 1, step
    assert not ramp["passed"], ramp


@pytest.mark.parametrize("lip", [.241, .245])
def test_godot_descending_tread_measures_actual_lip(tmp_path, engine, lip):
    ramp = dict(op="terrain", size=[2, 4], heights=[[lip, lip-1.3]]*2, at=[1, 0, 0])
    groups = [slab("Floor", -2, 0, 0), dict(uid="Ramp", parts=[ramp])]
    row, = physics_routes(tmp_path, engine, groups, f'''
    rows.append(await segment("lip", Vector3(-1,.035,0), Vector3(1,{lip-.65},0)))
''')
    assert not row["passed"] and row["assists"] == 0 and "Ramp" in row["blockers"], row


@pytest.mark.parametrize("degrees", [38.02, 38.5])
def test_godot_rejects_steep_tread_and_contact(tmp_path, engine, degrees):
    grade = np.tan(np.radians(degrees))
    ramp = dict(op="terrain", size=[2, 4], heights=[[0, 2*grade]]*2, at=[1, 0, 0])
    groups = [slab("Floor", -2, 0, 0), dict(uid="Ramp", parts=[ramp])]
    floor_y, tread, row = physics_routes(tmp_path, engine, groups, f'''
    rows.append(player.FLOOR_Y)
    player.walk_start()
    await physics_frame
    rows.append(player.tread_at(Vector3(.25,{grade*.25},0)).is_empty())
    player.walk_stop()
    rows.append(await segment("slope", Vector3(-1,.035,0), Vector3(1,{grade},0)))
''')
    from scenon.create.elevation import MIN_NORMAL_Y
    assert floor_y == pytest.approx(MIN_NORMAL_Y, abs=1e-7)
    assert tread and not row["passed"] and "Ramp" in row["blockers"], row


@pytest.mark.parametrize("base", [.01, .02])
@pytest.mark.parametrize("compiled", [False, True])
def test_walk_surface_closed_solid_blocks_buried_floor(tmp_path, base, compiled):
    at, size = [0, (3+base)/2, 0], [4, 3-base, 4]
    if compiled:
        terrace = dict(uid="UpperTerrace", parts=[dict(op="box", size=size, at=at)])
        scene = compile_groups(tmp_path, [slab("Floor", -4, 4, 0), terrace])
    else:
        scene = Scene()
        box(scene, "Floor", [0, -.1, 0], [8, .2, 4])
        box(scene, "UpperTerrace", at, size)
    xs, zs, y, _, free, obs, _ = corridor._build_walk_grid(scene, {}, strict=True)
    cell = nearest(xs, zs, 0)
    assert y[cell] == pytest.approx(0, abs=1e-6) and not free[cell]
    assert not obs.clear_run([-1, 0], [1, 0], .18)
    with pytest.raises(ValueError):
        corridor._plan_walk_route(scene, [-1, 0], [1, 0], {}, strict=True)
    player, _ = corridor._plan_walk_route(scene, [-1, 0], [1, 0], dict(start_y=3), strict=True)
    assert player["spawn_end_y"] == 3


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("floor_start", [0, -10])
def test_ramp_follows_connected_deck_above_lower_floor(tmp_path, reverse, floor_start):
    ramp = dict(op="terrain", size=[10, 4], heights=[[0, 0, 1, 2, 3, 3]]*2, at=[-5, 0, 0])
    deck = dict(op="box", size=[4, .2, 6], at=[2, 2.9, 0])
    scene = compile_groups(tmp_path, [slab("Floor", floor_start, 4, 0), dict(uid="Ramp", parts=[ramp]),
                                      dict(uid="Deck", parts=[deck])])
    a, b = ([-9, 0], [3, 0]) if not reverse else ([3, 0], [-9, 0])
    start_y, end_y = (0, 3) if not reverse else (3, 0)
    player, routes = corridor._plan_walk_route(scene, a, b, dict(start_y=start_y), strict=True)
    assert not routes and player["feet"][1] == start_y+.035 and player["spawn_end_y"] == end_y
    lower, _ = corridor._plan_walk_route(scene, [1, 0], [3, 0], {}, strict=True)
    assert lower["feet"][1] == .035 and lower["spawn_end_y"] == 0


def test_overlapping_profile_run_raster_and_point_agree():
    from scenon.create.elevation import HeightField, upward

    lower = _terrain([0, -1.5, 0], [8, 4], [[0, 0]]*2)
    upper = _terrain([0, 0, 0], [8, 4], [[2.6, 1.4, 2.6]]*2)
    for faces in ([upward(lower), upward(upper)], [upward(upper), upward(lower)]):
        field = HeightField(np.vstack(faces))
        points, heights = field.run([-3, 0], [3, 0])
        np.testing.assert_allclose(heights, -1.5)
        np.testing.assert_allclose([field.at(p) for p in points], heights)
        np.testing.assert_allclose(field.raster(points[:, 0], np.array([0]))[:, 0], heights)
        assert field.at([0, 0]) == pytest.approx(-1.5)


def test_disconnected_cap_cannot_authorize_barrier(tmp_path):
    floor = slab("Floor", -3, 3, 0)
    floor["parts"].extend([dict(op="box", size=[.15, .18, 4], at=[0, .09, 0]),
                           dict(op="box", size=[.6, .18, .6], at=[2.5, .09, 1.5])])
    scene = compile_groups(tmp_path, [floor])
    assert not corridor.check_walk_corridor(scene, [-2, 0], [2, 0], {}, strict=True)["reachable"]


@pytest.mark.parametrize("rise", [.96, 2., 2.4])
def test_flush_ramp_to_separate_landing(tmp_path, rise):
    ramp = dict(op="terrain", size=[4, 4], at=[-2, 0, 0], heights=[[0, rise]]*2)
    scene = compile_groups(tmp_path, [dict(uid="Ramp", parts=[ramp]), slab("Landing", 0, 3, rise)])
    for a, b in (([-3, 0], [2, 0]), ([2, 0], [-3, 0])):
        player, routes = corridor._plan_walk_route(scene, a, b, {}, strict=True)
        assert not routes and player["spawn_end_y"] == pytest.approx(rise if b[0] > 0 else rise/4, abs=.03)
    scene.instances["Landing"].transform[1, 3] += .25
    assert not corridor.check_walk_corridor(scene, [-3, 0], [2, 0], {}, strict=True)["reachable"]


def test_soft_goods_never_grant_walk_permissions():
    from scenon.core.walk_surfaces import excluded_surface, walkable_uid

    for word in """cushion pillow lounger pouf ottoman stool chair table bench sofa couch bed desk cabinet shelf
                   planter ladder light lamp rug carpet mat pad beanbag futon hammock counter rail railing
                   balustrade fence wall pillar column post tree bush boulder""".split():
        for uid in ("Floor"+word.title(), "Step"+word.title()+"Floor", "Terrace_"+word, "Deck"+word.title()):
            assert excluded_surface(uid) and not walkable_uid(uid), uid
    for uid in ("RockFloor", "StoneFloor", "RockGround", "StoneTerrace", "RockStair", "StonePath",
                "OutdoorGround", "UpperFloor", "MainDeck", "Staircase", "Terraces", "Bridge"):
        assert walkable_uid(uid), uid
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [6, .2, 4])
    box(scene, "FloorCushion", [0, .09, 0], [1.2, .18, 1.2])
    points, _ = corridor._walk_waypoints(scene, [-2, 0], [2, 0], {}, strict=True)
    assert max(abs(p[1]) for p in points) > .6


def test_lower_brace_measured_at_its_own_height():
    scene = slope()
    # Rightmost X of leg and brace are -.65 and .05. Actual gaps above
    # y=.4+x/3.5 are .185714 and .060714, respectively.
    leg = tm.creation.box([.1, .5, .1]).apply_translation([-.7, .65, 0])
    brace = tm.creation.box([.75, .02, .1]).apply_translation([-.325, .485, 0])
    scene.add_world("Chair", None, np.eye(4), tm.util.concatenate([leg, brace]), {})
    binding = dict(objects=[dict(uid="Chair", mount="floor")])
    with pytest.raises(ValueError, match="Chair"):
        validate_ground_mounts(scene, binding, compiled=True)
    validate_ground_mounts(scene, binding, compiled=True, max_float_m=.061)
    # Seat the leg without sinking the brace into the incline.
    del scene.instances["Chair"]
    leg.apply_translation([0, -.185714, 0])
    scene.add_world("Chair", None, np.eye(4), tm.util.concatenate([leg, brace]), {})
    validate_ground_mounts(scene, binding, compiled=True)


def test_compiled_steep_only_support_is_not_legacy_datum(tmp_path):
    chair = dict(uid="Chair", parts=[dict(op="box", size=[.4]*3, at=[3, .2, 0])])
    binding = dict(objects=[dict(uid="Chair", mount="floor")])
    validate_ground_mounts(compile_groups(tmp_path / "empty", [chair]), binding, compiled=True)
    steep = dict(uid="Terrain", parts=[dict(op="terrain", size=[3, 4], heights=[[0, 5]]*2)])
    scene = compile_groups(tmp_path / "steep", [chair, steep])
    with pytest.raises(ValueError, match="Chair has no support"):
        validate_ground_mounts(scene, binding, compiled=True)


def test_elevated_and_sloping_placement_disks():
    scene = Scene()
    box(scene, "UpperFloor", [0, 2.9, 0], [6, .2, 4])
    assert {s["y"] for s in corridor.open_floor_spots(scene, {})} == {3.}
    shallow = Scene()
    shallow.add_world("Terrain", None, np.eye(4), _terrain([0]*3, [4, 4], [[0, .03]]*2), {})
    center, = corridor.open_floor_spots(shallow, {}, max_spots=1)
    assert center["y"] == .015
    assert corridor.open_floor_spots(slope(), {}) == []
    spots = corridor.open_floor_spots(slope(), {}, min_clearance=.1)
    assert spots
    for spot in spots:
        assert spot["y"] == round(.4+spot["at_xz"][0]/3.5, 3)
        assert 2*spot["clear_radius_m"]/3.5 <= .08+1e-9
    scene = Scene()
    scene.add_world("Terrain", None, np.eye(4), _terrain([0]*3, [6, 4], [[0, 0, 1.5]]*2), {})
    spots = corridor.open_floor_spots(scene, {})
    assert spots
    for spot in spots:
        assert max(0., spot["at_xz"][0]+spot["clear_radius_m"])*.5 <= .08


@pytest.mark.parametrize("at,yaw,rot", [
    ([1001, 0, 0], 0, 0), ([0, -1000.01, 0], 0, 0), ([0, 0, 90000], 0, 0),
    ([0]*3, 3600.01, 0), ([0]*3, -100001, 0), ([0]*3, 0, 100001), ([0]*3, 0, -3600.01),
    ([1000, -1000, 0], -3600, 3600),
])
def test_terrain_transform_bounds_shared_by_builders(tmp_path, at, yaw, rot):
    from scenon.world.ops import expand
    from scenon.world.validation import validate
    from scenon.world.world import assemble, solid

    part = dict(op="terrain", size=[4, 4], heights=[[0, 0]]*2, rot=[0, rot, 0])
    group = dict(uid="Hill", parts=[part], at=at, yaw=yaw)
    asset = dict(parts=[part], pitch=.1)
    room = dict(assets=dict(Hill=asset), instances=[dict(id="Hill", asset="Hill", at=at, yaw=yaw)])
    doc = dict(room=room, items=["Hill"], rig=dict(lights=[]), guide=[])

    def world():
        assemble(tmp_path / "world", room["assets"], room["instances"], dict(Hill=solid(asset, {}, False)))

    if max(map(abs, at)) <= 1000 and max(abs(yaw), abs(rot)) <= 3600:
        validate(doc)
        expand([part])
        compile_groups(tmp_path / "creation", [group])
        world()
    else:
        with pytest.raises(ValueError, match="terrain"):
            validate(doc)
        with pytest.raises(ValueError, match="terrain"):
            compile_groups(tmp_path / "creation", [group])
        with pytest.raises(ValueError, match="terrain"):
            world()
        if abs(rot) > 3600:
            with pytest.raises(ValueError, match="terrain"):
                expand([part])


@pytest.mark.parametrize("base,part_y", [(0, 0), (-49, 0), (-50, 0), (-50, -49), (-50, -1000)])
def test_recovery_threshold_at_coordinate_boundary(tmp_path, base, part_y):
    from scenon.delivery.config import validate

    part = dict(op="terrain", at=[0, part_y, 0], size=[6, 4], heights=[[base, base+.6]]*2)
    group = dict(uid="Terrain", at=[0, -1000, 0], parts=[part])
    scene = compile_groups(tmp_path, [group])
    player, routes = corridor._plan_walk_route(scene, [-2, 0], [2, 0], {}, strict=True)
    assert player["min_walk_y"] == -1002. + base + part_y
    config = dict(player=player, routes=routes, views=[dict(eye=[0, 1, 0], at=[1, 1, 0])],
                  editable=["Chair"], locked=[], relations=[], probe=dict(uid="Chair", shift=[.1, 0, 0]))
    validate(config, {"Chair"})
    player["min_walk_y"] = -2200.
    validate(config, {"Chair"})
    player["min_walk_y"] = player["feet"][1]-.49
    with pytest.raises(ValueError, match="min_walk_y"):
        validate(config, {"Chair"})


def test_partial_landing_only_opens_joined_skirt():
    scene = Scene()
    scene.add_world("Ramp", None, np.eye(4), _terrain([-2, 0, 0], [4, 6], [[0, 2]]*2), {})
    box(scene, "Landing", [1, 1, 0], [2, 2, 2])
    box(scene, "Floor", [1, -.1, 0], [2, .2, 6])
    obs = corridor._build_walk_grid(scene, {}, strict=True)[5]
    assert obs.clear_run([-2, 0], [1, 0], .18)
    assert not obs.clear_run([-2, 2], [1, 2], .18)
    assert obs.occupancy(np.array([[.1, 2]]), np.array([0.]), .18).all()


APPROACHES = [(-.1, .24), (-.1, .241), (.1, .23), (.1, .24), (.1, .241)]


def ramp_to_step(grade, rise):
    approach = dict(op="terrain", size=[2, 4], heights=[[-2*grade, 0]]*2, at=[-1, 0, 0])
    return [dict(uid="Ramp", parts=[approach]), slab("Step", 0, 2, rise)]


@pytest.mark.parametrize("grade,rise", APPROACHES)
def test_approach_measures_source_at_lip(tmp_path, grade, rise):
    scene = compile_groups(tmp_path, ramp_to_step(grade, rise))
    if rise <= .24:
        player, routes = corridor._plan_walk_route(scene, [-1, 0], [1, 0], {}, strict=True)
        assert not routes and player["spawn_end_y"] == rise
    else:
        with pytest.raises(ValueError):
            corridor._plan_walk_route(scene, [-1, 0], [1, 0], {}, strict=True)


@pytest.mark.parametrize("grade", [.10, .20])
@pytest.mark.parametrize("rise", [.230, .240, .241])
def test_stacked_approach_measures_source_at_lip(tmp_path, grade, rise):
    scene = compile_groups(tmp_path, ramp_to_step(grade, rise))
    box(scene, "UpperDeck", [0, 2.9, 0], [4, .2, 4])
    for a, b, start_y in [(-1, 1, -grade), (1, -1, rise)]:
        if rise > .24:
            with pytest.raises(ValueError):
                corridor._plan_walk_route(scene, [a, 0], [b, 0], dict(start_y=start_y), strict=True)
        else:
            player, routes = corridor._plan_walk_route(scene, [a, 0], [b, 0], dict(start_y=start_y), strict=True)
            expected = rise if b > 0 else grade*player["at"][0]
            assert not routes and player["spawn_end_y"] == pytest.approx(expected, abs=.0005)


@pytest.mark.parametrize("uid,at,size", [
    ("Ceiling", [0, 1.8, 0], [1, .1, 4]), ("Wall", [-.1, 1, 0], [.05, 2, 4]),
])
def test_uphill_lip_still_requires_capsule_clearance(tmp_path, uid, at, size):
    scene = compile_groups(tmp_path, ramp_to_step(.1, .24))
    box(scene, uid, at, size)
    assert not corridor.check_walk_corridor(scene, [-1, 0], [1, 0], {}, strict=True)["reachable"]


@pytest.mark.parametrize("grade,rise", APPROACHES)
def test_godot_approach_measures_source_at_lip(tmp_path, engine, grade, rise):
    row, = physics_routes(tmp_path, engine, ramp_to_step(grade, rise), f'''
    rows.append(await segment("approach", Vector3(-1,{.035-grade},0), Vector3(1,{rise},0)))
''')
    if rise <= .24:
        assert row["passed"] and row["assists"] == 1, row
    else:
        assert not row["passed"] and row["assists"] == 0 and "Step" in row["blockers"], row


@pytest.mark.parametrize("level", [-3, 3])
@pytest.mark.parametrize("height", [.18, .6, 3., None])
def test_single_level_floor_preserves_wall_and_ridge(tmp_path, level, height):
    floor = slab("UpperFloor", -3, 3, 0)
    floor["at"] = [0, level, 0]
    if height is None:
        wall = dict(op="terrain", size=[2, 4], heights=[[0, 5, 0]]*2)
        half_width = 1.
    else:
        wall = dict(op="box", size=[.15, height, 4], at=[0, height/2, 0])
        half_width = .075
    floor["parts"].append(wall)
    scene = compile_groups(tmp_path, [floor])
    with pytest.raises(ValueError):
        corridor._plan_walk_route(scene, [-2, 0], [2, 0], {}, strict=True)
    xs, zs, _, _, free, obstacles, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert not free[nearest(xs, zs, 0)]
    assert not obstacles.clear_run([-.01, 0], [.01, 0], .18)
    spots = corridor.open_floor_spots(scene, {})
    assert spots
    for spot in spots:
        assert spot["y"] == level
        assert abs(spot["at_xz"][0]) - spot["clear_radius_m"] >= half_width - .02


@pytest.mark.parametrize("width", [3, 4, 6, 8, 10])
@pytest.mark.parametrize("degrees", [38., 38.02])
def test_compiled_slope_face_limit(tmp_path, width, degrees):
    from scenon.create.elevation import upward

    rise = width*np.tan(np.radians(degrees))
    ramp = dict(op="terrain", size=[width, 4], heights=[[0, rise]]*2)
    scene = compile_groups(tmp_path, [dict(uid="Ramp", parts=[ramp])])
    assert len(upward(scene.instances["Ramp"].world_mesh())) == (2 if degrees == 38 else 0)
    assert corridor.check_walk_corridor(scene, [-1, 0], [1, 0], {}, strict=True)["reachable"] == (degrees == 38)


@pytest.mark.parametrize("degrees", [38., 38.02, 38.5, 45.])
def test_raw_cross_slope_and_diagonal_check_plane(degrees):
    from scenon.create.elevation import HeightField
    from scenon.create.local_clearance import LocalObstacles

    mesh = _terrain([0]*3, [6, 4], [[0, 6*np.tan(np.radians(degrees))]]*2)
    field = HeightField(mesh.triangles[:2])
    obstacles = LocalObstacles(field, 1.65)
    for x in (0, 1):
        a, b = [-x, -1], [x, 1]
        assert np.isfinite(field.run(a, b)[1]).all() == (degrees == 38)
        assert obstacles.clear_run(a, b, .18) == (degrees == 38)


def rotated_x(x, yaw):
    return [x*np.cos(np.radians(yaw)), -x*np.sin(np.radians(yaw))]


def overpass(profile=None):
    ramp = dict(op="terrain", size=[10, 4], heights=[profile or [0, 0, 1, 2, 3, 3]]*2, at=[-5, 0, 0])
    deck = dict(op="box", size=[4, .2, 6], at=[2, 2.9, 0])
    return [dict(uid="Ramp", parts=[ramp]), dict(uid="UpperDeck", parts=[deck])]


def underpass_groups(lower, *, profile=None, extra=()):
    approach = dict(op="box", size=[10, .2, 4], at=[-5, -.1, -4])
    return [dict(uid="LowerFloor", parts=[lower]), dict(uid="LowerApproachFloor", parts=[approach]),
            *overpass(profile), *extra]


def underpass_scene(tmp_path, lower, *, profile=None, extra=()):
    return compile_groups(tmp_path, underpass_groups(lower, profile=profile, extra=extra))


@pytest.fixture
def connected_underpass(tmp_path):
    return underpass_scene(tmp_path, dict(op="box", size=[4, .2, 12], at=[2, -.1, 0]))


@pytest.mark.parametrize("level,other", [(0, 3), (3, 0)])
def test_bridge_inset_still_applies_when_storeys_join_at_a_ramp(connected_underpass, level, other):
    scene = connected_underpass
    box(scene, "Bridge", [6, level-.1, 0], [4, .2, .30])
    box(scene, "EastFloor", [6, other-.1, 0], [4, .2, 4])
    xs, zs, _, supported, _, obstacles, _ = corridor._build_walk_grid(scene, {}, strict=True)
    assert len(np.unique(obstacles.field.sheets)) == 1
    np.testing.assert_array_equal(supported[nearest(xs, zs, 6)], [level != 0, level != 3])


def graded_floor():
    heights = [[h, h] for h in [0, 0, 0, .1, 0, 0, 0]]
    return dict(op="terrain", size=[4, 12], at=[2, 0, 0], heights=heights)


@pytest.fixture
def graded_underpass(tmp_path):
    return underpass_scene(tmp_path, graded_floor())


@pytest.mark.parametrize("start,end", [([-1, -4], [2, 5]), ([2, 5], [-1, -4])])
def test_connected_underpass_across_grades(graded_underpass, start, end):
    points, field = corridor._walk_waypoints(graded_underpass, start, end, dict(start_y=0), strict=True)
    assert field.at([2, 0]) == pytest.approx(.1)
    for a, b in zip(points, points[1:]):
        xz, heights = field.run(a, b)
        np.testing.assert_allclose(heights, np.maximum(0, .1 - .05*abs(xz[:, 1])), atol=1e-6)


@pytest.mark.parametrize("level", [.1, 3])
def test_start_on_stacked_grade(graded_underpass, level):
    _, field = corridor._walk_waypoints(graded_underpass, [2, 0], [3, 0], dict(start_y=level), strict=True)
    assert field.at([2, 0]) == pytest.approx(level)
    np.testing.assert_allclose(field.raster(np.array([2., 3.]), np.array([0.])), level, atol=1e-6)


def test_connected_underpass_keeps_local_storey(connected_underpass):
    scene = connected_underpass
    for a, b, y in [([2, 0], [3, 0], 0), ([2, 0], [3, 0], 3), ([2, -5], [2, 5], 0)]:
        player, routes = corridor._plan_walk_route(scene, a, b, dict(start_y=y), strict=True)
        assert not routes and player["feet"][1] == y+.035 and player["spawn_end_y"] == y
        points, field = corridor._walk_waypoints(scene, a, b, dict(start_y=y), strict=True)
        assert len(np.unique(field.sheets)) == 1
        np.testing.assert_allclose(field.run(*points)[1], y, atol=1e-6)


@pytest.mark.parametrize("start,end", [([-1, -4], [2, 5]), ([2, 5], [-1, -4]), ([-1, -4], [2, 0])])
def test_connected_underpass_across_flush_panels(connected_underpass, start, end):
    points, field = corridor._walk_waypoints(connected_underpass, start, end, dict(start_y=0), strict=True)
    assert field.at([2, 0]) == pytest.approx(0, abs=1e-6)
    for a, b in zip(points, points[1:]):
        np.testing.assert_allclose(field.run(a, b)[1], 0, atol=1e-6)


def check_ramp_ascent(scene, start, end):
    points, field = corridor._walk_waypoints(scene, start, end, dict(start_y=0), strict=True)
    profile = np.concatenate([field.run(a, b)[1] for a, b in zip(points, points[1:])])
    assert profile[[0, -1]] == pytest.approx([0, 3], abs=1e-6)
    assert np.all(np.diff(profile) >= -1e-6) and np.any((profile > .5) & (profile < 2.5))


@pytest.mark.parametrize("start,end", [([-9, -4], [3, 0]), ([-9, -3], [2, 0])])
def test_connected_underpass_ramp_to_deck(connected_underpass, start, end):
    _, field = corridor._walk_waypoints(connected_underpass, start, end, dict(start_y=0), strict=True)
    assert field.at(end) == pytest.approx(0, abs=1e-6)
    box(connected_underpass, "Wall", [-4, 1, -4], [.2, 2, 4])
    check_ramp_ascent(connected_underpass, start, end)


def test_graded_underpass_ramp_to_deck(graded_underpass):
    _, field = corridor._walk_waypoints(graded_underpass, [-9, -3], [2, 0], dict(start_y=0), strict=True)
    assert field.at([2, 0]) == pytest.approx(.1)
    box(graded_underpass, "Wall", [-4, 1, -4], [.2, 2, 4])
    check_ramp_ascent(graded_underpass, [-9, -3], [2, 0])


def isolated_ramp(lip):
    wall = dict(uid="Wall", parts=[dict(op="box", size=[.2, 2, 4], at=[-4, 1, -4])])
    return underpass_groups(graded_floor(), profile=[0, 0, 1, 2, 2.9-lip, 3-lip], extra=[wall])


@pytest.mark.parametrize("start,end,y", [
    ([2, -5], [2, 0], .1), ([2, -5], [2, 5], 0),
    ([-9, 0], [2, 0], 3), ([-9, 0], [2, 2.7], 3),
])
def test_isolated_ramp_prefers_reachable_lower_floor(tmp_path, start, end, y):
    scene = compile_groups(tmp_path, isolated_ramp(0))
    player, routes = corridor._plan_walk_route(scene, start, end, dict(start_y=0), strict=True)
    assert (routes[-1]["to_y"] if routes else player["spawn_end_y"]) == y
    if start == [2, -5]:
        assert not routes


def cantilevered_deck(tmp_path, west_deck, split, north_z=None, *, flip=False, grouping=None):
    groups = isolated_ramp(0)
    if grouping == "merged":
        parts = [part for group in groups[:3] for part in group["parts"]]
        groups[:3] = [dict(uid="LowerFloor", parts=parts)]
    elif grouping == "split":
        ramp = groups[2]["parts"][0]
        ramp.update(at=[-4, 0, 0], size=[8, 4], heights=[row[1:] for row in ramp["heights"]])
        groups.extend([slab("EntryFloor", -10, -8.5, 0), slab("RampFloor", -8.5, -8, 0)])
    deck = next(g for g in groups if g["uid"] == "UpperDeck")
    width = split or 6
    deck["parts"][0].update(size=[width, .2, 6], at=[width/2, 2.9, 0])
    if split:
        panel = dict(op="box", size=[6-split, .2, 6], at=[(split+6)/2, 2.9, 0])
        groups.append(dict(uid="EastDeck", parts=[panel]))
    if west_deck:
        groups.append(dict(uid="WestDeck", parts=[dict(op="box", size=[2, .2, 4], at=[-9, 2.9, 0])]))
    if north_z is not None:
        north = dict(op="box", size=[10, .2, 1], at=[-5, 2.9, north_z])
        if flip:  # Swap the top diagonal without changing the footprint.
            north.update(size=[1, .2, 10], rot=[0, 90, 0])
        groups.append(dict(uid="NorthDeck", parts=[north]))
    return compile_groups(tmp_path, groups)


@pytest.mark.parametrize("split", [None, 3, 4])
@pytest.mark.parametrize("north_z", [None, 2.5, -2.5])
def test_cantilevered_deck_preserves_start_storey(tmp_path, split, north_z):
    scene = cantilevered_deck(tmp_path, west_deck=True, split=split, north_z=north_z)
    start, end = [2, 0], [5, 0]
    with pytest.raises(ValueError, match="Unreachable"):
        corridor._plan_walk_route(scene, start, end, dict(start_y=.1), strict=True)
    player, routes = corridor._plan_walk_route(scene, start, end, dict(start_y=3.), strict=True)
    assert not routes and player["feet"][1] == 3.035 and player["spawn_end_y"] == 3
    check_ramp_ascent(scene, [-9, 0], end)


@pytest.mark.parametrize("split", [None, 3, 4])
@pytest.mark.parametrize("flip", [False, True], ids=["default", "flipped"])
@pytest.mark.parametrize("north_z", [2.5, -2.5])
def test_north_deck_detour_when_descent_blocked(tmp_path, split, flip, north_z):
    scene = cantilevered_deck(tmp_path, west_deck=True, split=split, north_z=north_z, flip=flip)
    box(scene, "RampWall", [-5, 2.5, 0], [.2, 4, 4])
    points, field = corridor._walk_waypoints(scene, [5, 0], [-9, 0], dict(start_y=3), strict=True)
    assert max(np.sign(north_z)*z for x, z in points) > 2
    assert field.at(points[-1]) == pytest.approx(3)
    for a, b in zip(points, points[1:]):
        np.testing.assert_allclose(field.run(a, b)[1], 3, atol=1e-6)


@pytest.mark.parametrize("split", [None, 3, 4])
@pytest.mark.parametrize("grouping,north_z", [("merged", -2.5), ("split", 2.5)])
def test_ramp_grouping_invariance(tmp_path, split, grouping, north_z):
    scene = cantilevered_deck(tmp_path, True, split, north_z, grouping=grouping)
    east = [5, 0]

    def check(start, end, y, finish):
        player, routes = corridor._plan_walk_route(scene, start, end, dict(start_y=y), strict=True)
        assert player["feet"][1] == pytest.approx(y+.035, abs=.003)
        assert (routes[-1]["to_y"] if routes else player["spawn_end_y"]) == finish

    for west in ([-9, 0], [-9, .1], [-9.1, 0], [-8.6, 1.2]):
        check(west, east, 0, 3)
    for west in ([-9, 0], [-9, .1]):
        check(east, west, 3, 0)
    with pytest.raises(ValueError, match="Unreachable"):
        corridor._plan_walk_route(scene, [2, 0], east, dict(start_y=.1), strict=True)
    check([2, 0], east, 3, 3)
    check([2, -5], [2, 0], 0, .1)


@pytest.mark.parametrize("north_z", [-2.5, 2.5])
def test_deck_diagonal_preserves_layer_occupancy(tmp_path, north_z):
    grids = []
    for flip, grouping in ((False, "merged"), (True, "split")):
        scene = cantilevered_deck(tmp_path / grouping, True, 4, north_z, flip=flip, grouping=grouping)
        grids.append(corridor._build_walk_grid(scene, {}, strict=True))
    for a, b in zip(grids[0][:3], grids[1][:3]):
        np.testing.assert_allclose(a, b, atol=1e-6)
    for a, b in zip(grids[0][3:5], grids[1][3:5]):
        np.testing.assert_array_equal(a, b)


def test_explicit_destination_can_revisit_the_same_column(connected_underpass):
    # Reach the deck by leaving the underpass, returning above the same XZ.
    point = [2, 0]
    points, field = corridor._walk_waypoints(
        connected_underpass, point, point, dict(start_y=0, end_y=3), strict=True)
    assert points[0] == points[-1]
    assert (field.at(points[0]), field.at(points[-1])) == pytest.approx((0, 3), abs=1e-6)
    assert min(x for x, z in points) <= -8
    for a, b in zip(points, points[1:]):
        _, y = field.run_from(a, b, field.at(a))
        assert np.isfinite(y).all() and abs(y[-1]-field.at(b)) <= .240001


def test_stacked_obstacles_and_disconnected_goals():
    scene = Scene()
    for i, y in enumerate((0, 3, 6)):
        box(scene, f"Floor{i}", [0, y-.1, 0], [8, .2, 4])
    box(scene, "Wall", [-1, 1, 0], [.2, 2, 4])
    box(scene, "Pillar", [1, 4, 0], [.2, 2, .2])
    xs, zs, y, _, free, obs, _ = corridor._build_walk_grid(scene, {}, strict=True)
    low, high = nearest(xs, zs, -1), nearest(xs, zs, 1)
    np.testing.assert_allclose(y[low], [0, 3, 6], atol=1e-6)
    np.testing.assert_array_equal(free[low], [False, True, True])
    np.testing.assert_array_equal(free[high], [True, False, True])
    assert not obs.clear_run([-2, 0], [0, 0], .18, start_y=3, end_y=6)
    assert obs.clear_run([-2, 0], [0, 0], .18, start_y=3, end_y=3)
    with pytest.raises(ValueError, match="Unreachable"):
        corridor._plan_walk_route(scene, [-2, 0], [2, 0], dict(start_y=3, end_y=6), strict=True)
    with pytest.raises(ValueError, match="Unreachable"):
        corridor._plan_walk_route(scene, [-2, 0], [2, 0], dict(start_y=6, end_y=9), strict=True)


def test_saved_route_keeps_deck_height_after_ascent(tmp_path):
    from scenon.create.compare85 import _route

    scene = cantilevered_deck(tmp_path, True, None, -2.5, grouping="merged")
    box(scene, "Block", [1.3, 1, 1.4], [.2, 1, .2])
    start, end = [-9, 0], [2, 2.7]
    player, routes = corridor._plan_walk_route(scene, start, end, dict(start_y=0), strict=True)
    assert routes and player["spawn_end_y"] == routes[0]["from_y"] == 3.
    task = dict(start_xz=start, end_xz=end)
    config = dict(player=player, routes=routes)
    assert not _route(scene, dict(start_y=0), task, config)["failures"]
    routes[0]["from_y"] = 0.
    assert _route(scene, dict(start_y=0), task, config)["failures"]


def test_layered_diagonal_requires_both_orthogonal_connections():
    heights = np.array([[[0., 3.], [0., 3.]], [[3., np.nan], [0., 3.]]])
    free = np.isfinite(heights)
    lower = corridor._astar_grid(free, (0, 0, 0), (1, 1), heights)
    upper = corridor._astar_grid(free, (0, 0, 1), (1, 1), heights)
    assert lower == [(0, 0, 0), (0, 1, 0), (1, 1, 0)]
    assert upper == [(0, 0, 1), (1, 1, 1)]


@pytest.mark.parametrize("west_deck,split,north_z", [(False, None, None)] + [
    (True, split, north_z) for north_z in (None, 2.5, -2.5) for split in (None, 3, 4)
])
@pytest.mark.parametrize("start,end,start_y,end_y", [
    ([-9, 0], [5, 0], 0, 3), ([5, 0], [-9, 0], 3, 0),
    ([-9, .1], [5, 0], 0, 3), ([-9.1, 0], [5, 0], 0, 3),
    ([-8.6, 1.2], [5, 0], 0, 3), ([5, 0], [-9, .1], 3, 0),
    ([-9, -3], [5, 0], 0, 3),  # Enter the covered approach from outside the deck.
    ([2, -5], [2, 0], 0, .1), ([2, -5], [2, 5], 0, 0),
    ([-9, 0], [2, 0], 0, 3), ([-9, 0], [2, 2.7], 0, 3),
])
def test_cantilevered_deck(tmp_path, start, end, start_y, end_y, west_deck, split, north_z):
    scene = cantilevered_deck(tmp_path, west_deck, split, north_z)
    points, field = corridor._walk_waypoints(scene, start, end, dict(start_y=start_y), strict=True)
    assert field.at(start) == pytest.approx(start_y, abs=1e-6)
    assert field.at(points[-1]) == pytest.approx(end_y, abs=1e-6)
    for a, b in zip(points, points[1:]):
        xz, heights = field.run(a, b)
        if 3 in (start_y, end_y):
            expected = np.interp(xz[:, 0], [-8, -6, -4, -2, 0], [0, 1, 2, 2.9, 3])
        else:
            expected = np.maximum(0, .1 - .05*abs(xz[:, 1]))
        np.testing.assert_allclose(heights, expected, atol=1e-6)


@pytest.mark.parametrize("deck_z,lip", [(0, 0), (2.7, 0), (2.7, .18)])
@pytest.mark.parametrize("y", [0, 3])
def test_continuous_ramp_to_deck(tmp_path, deck_z, lip, y):
    start, end = [-9, 0], [2, deck_z]
    if y == 3:
        start, end = end, start
    scene = compile_groups(tmp_path, isolated_ramp(lip))
    points, field = corridor._walk_waypoints(scene, start, end, dict(start_y=y), strict=True)
    profile = np.concatenate([field.run(a, b)[1] for a, b in zip(points, points[1:])])
    assert profile[[0, -1]] == pytest.approx([y, 3-y], abs=1e-6)
    assert np.all(np.diff(profile if y == 0 else profile[::-1]) >= -1e-6)
    if lip:
        # The deck extends a metre beyond the ramp on both sides.
        obs = corridor._build_walk_grid(scene, dict(start_y=y), strict=True, anchors=(start, end))[5]
        assert obs.occupancy(np.array([[-.1, 2.5]]), np.array([3-lip]), .18).all()


@pytest.mark.parametrize("lip", [0, .18])
def test_godot_off_axis_ramp_to_deck(tmp_path, engine, lip):
    groups = isolated_ramp(lip)
    scene = compile_groups(tmp_path / "plan", groups)
    script = []
    for start, end, y in [([-9, 0], [2, 2.7], 0), ([2, 2.7], [-9, 0], 3)]:
        points, field = corridor._walk_waypoints(scene, start, end, dict(start_y=y), strict=True)
        for k, (p, q) in enumerate(zip(points, points[1:])):
            height = field.at(p) + (.035 if k == 0 else 0)
            script.append(f'    rows.append(await segment("from-{y}-{k}", Vector3({p[0]}, {height}, {p[1]}), '
                          f'Vector3({q[0]}, {field.at(q)}, {q[1]})))')
    rows = physics_routes(tmp_path, engine, groups, "\n".join(script))
    assert len(rows) == len(script) and all(row["passed"] for row in rows), rows


@pytest.mark.parametrize("distant_samples", [0, 5])
def test_translated_world_split_deck(tmp_path, distant_samples):
    from scenon.world.world import assemble, solid

    components = []
    for offset in (0., 900.05):
        assets, instances = {}, []
        for group in [slab("LowerFloor", 0, 4, 0), *overpass()]:
            uid = group["uid"]
            part, = group["parts"]
            x, y, _ = part["at"]
            dx, dz = rotated_x(x, 37)
            part.update(at=[float(offset+dx), y, float(offset+dz)], rot=[0, 37, 0], color="#aabbcc")
            assets[uid] = dict(parts=[part])
            instances.append(dict(id=uid, asset=uid))
        if distant_samples:
            terrain = dict(op="terrain", size=[4, 4], at=[900.05, 0, .05], color="#aabbcc",
                           heights=[[0]*distant_samples]*distant_samples)
            assets["DistantTerrain"] = dict(parts=[terrain])
            instances.append(dict(id="DistantTerrain", asset="DistantTerrain"))
        folder = tmp_path / str(offset)
        assemble(folder, assets, instances, {uid: solid(asset, {}, False) for uid, asset in assets.items()})
        scene = Scene.load(folder)
        field = corridor._build_walk_grid(scene, {}, strict=True)[5].field
        components.append(field.sheets)
        assert len(np.unique(field.sheets)) == (3 if distant_samples else 2)
        for start, end, y in [(-9, 3, 0), (3, -9, 3)]:
            a, b = [(np.array(rotated_x(x, 37)) + offset).tolist() for x in (start, end)]
            player, routes = corridor._plan_walk_route(scene, a, b, dict(start_y=y), strict=True)
            assert not routes and player["feet"][1] == y+.035 and player["spawn_end_y"] == 3-y
    np.testing.assert_array_equal(*components)


@pytest.mark.parametrize("yaw", [0, 5, 30, 37, 45])
def test_flush_approach_and_rotated_split_deck(tmp_path, yaw):
    groups = [slab("LowerFloor", -12, 4, 0), *overpass()]
    scene = compile_groups(tmp_path, [dict(group, yaw=yaw) for group in groups])
    for start, end, y in [(-11, 3, 0), (3, -11, 3), (1, 3, 0)]:
        player, routes = corridor._plan_walk_route(scene, rotated_x(start, yaw), rotated_x(end, yaw),
                                                  dict(start_y=y), strict=True)
        assert not routes and player["feet"][1] == y+.035
        assert player["spawn_end_y"] == (3 if start == -11 else 0)


@pytest.mark.parametrize("yaw", [0, 5, 15, 30, 45])
@pytest.mark.parametrize("variant", ["original", "separate", "touching"])
def test_rotating_trim_does_not_widen_tread(tmp_path, yaw, variant):
    from scenon.create.elevation import walk_faces

    group = slab("UpperFloor", -3, 3, 0)
    groups = [group]
    if variant == "separate":
        groups.append(dict(uid="Step", parts=[]))
    groups[-1]["parts"].append(dict(op="box", size=[.15, .18, 4], at=[0, .09, 0]))
    if variant == "touching":
        group["parts"].append(dict(op="box", size=[.6, .09, .6], at=[.375, .045, 1.6]))
    scene = compile_groups(tmp_path, [dict(g, yaw=yaw, at=[0, 3, 0]) for g in groups])
    mesh = scene.instances[groups[-1]["uid"]].world_mesh()
    cap = mesh.triangles[mesh.triangles[:, :, 1].min(1) > 3.1]
    assert np.ptp(cap[:, :, ::2] @ rotated_x(1, yaw)) == pytest.approx(.15, abs=1e-6)
    if variant == "original":
        assert walk_faces(mesh).sum() == 2
    boundary = []
    obs = corridor._build_walk_grid(scene, {}, strict=True, boundary=boundary)[5]
    assert not corridor._supported_run(rotated_x(-1, yaw), rotated_x(1, yaw), boundary, obs)
    with pytest.raises(ValueError):
        corridor._plan_walk_route(scene, rotated_x(-2, yaw), rotated_x(2, yaw), {}, strict=True)


@pytest.mark.parametrize("yaw", range(46))
@pytest.mark.parametrize("gap", [.15, .05])
@pytest.mark.parametrize("tiled,offset", [(False, 0), (True, 0), (True, 50)], ids=["box", "terrain", "translated"])
def test_l_shaped_split_barrier(tmp_path, yaw, gap, tiled, offset):
    floor = slab("Floor", -3, -gap/2, 0)
    floor["parts"].extend(slab("Floor", gap/2, 3, 0)["parts"])
    base = -.2 if gap == .15 else 0.
    for depth, z in [(3, -.5), (1, 1.5)]:
        floor["parts"].append(dict(op="box", size=[.15, .18-base, depth], at=[0, (.18+base)/2, z]))
    cap = dict(op="box", size=[.6, .18, 1], at=[.375, .09, 1.5])
    if tiled:
        cap.update(op="terrain", heights=[[.09]*7]*11)
    floor["parts"].append(cap)
    if offset:
        from scenon.world.world import assemble, solid

        # Bake the translation into the World GLB's float32 positions.
        for part in floor["parts"]:
            x, y, z = part["at"]
            dx, dz = np.add(rotated_x(x, yaw), rotated_x(z, yaw-90))
            part.update(at=[float(offset+dx), y, float(offset+dz)], rot=[0, yaw, 0], color="#aabbcc")
        asset = dict(parts=floor["parts"])
        assemble(tmp_path, {"Floor": asset}, [dict(id="Floor", asset="Floor")],
                 {"Floor": solid(asset, {}, False)})
        scene = Scene.load(tmp_path)
    else:
        scene = compile_groups(tmp_path, [dict(floor, yaw=yaw)])
    boundary = []
    a, b = [(np.array(rotated_x(x, yaw)) + offset).tolist() for x in (-2, 2)]
    obs = corridor._build_walk_grid(scene, {}, strict=True, boundary=boundary, anchors=(a, b))[5]
    assert obs.field.at([offset, offset], 0.) == pytest.approx(0, abs=1e-6)
    assert not corridor._supported_run(a, b, boundary, obs)
    # The landing itself must still be walkable.
    landing = np.add(rotated_x(.375, yaw), rotated_x(1.5, yaw-90)) + offset
    assert obs.field.at(landing) == pytest.approx(.18)
    tops = obs.field.triangles.mean(1)
    raised = tops[np.isclose(tops[:, 1], .18)]
    assert len(raised) == (120 if tiled else 2)
    assert np.all((raised[:, ::2] - offset) @ rotated_x(1, yaw) > .075)
    if tiled and yaw == 0:
        for start, end, y in [([2, 1.5], [.375, 1.5], 0), ([.375, 1.5], [2, 1.5], .18)]:
            a0, b0 = [(np.array(p) + offset).tolist() for p in (start, end)]
            player, routes = corridor._plan_walk_route(scene, a0, b0, dict(start_y=y), strict=True)
            assert not routes and player["spawn_end_y"] == pytest.approx(.18-y)
    with pytest.raises(ValueError, match="Unreachable walk task"):
        corridor._plan_walk_route(scene, a, b, {}, strict=True)


@pytest.mark.parametrize("yaw", range(46))
@pytest.mark.parametrize("gap", [.15, .05])
@pytest.mark.parametrize("graded", [False, True], ids=["flat", "graded"])
def test_narrow_barrier_across_split_floor(tmp_path, yaw, gap, graded):
    from scenon.create.elevation import upward

    floor = slab("Floor", -3, -gap/2, 0)
    floor["parts"].extend(slab("Floor", gap/2, 3, 0)["parts"])
    if graded:
        floor["parts"].append(dict(op="terrain", size=[.20, .18, 4], heights=[[.18, .181]]*2))
    elif gap == .15:
        floor["parts"].extend(slab("Floor", -.075, .075, .18)["parts"])
    else:
        floor["parts"].append(dict(op="box", size=[.15, .18, 4], at=[0, .09, 0]))
    scene = compile_groups(tmp_path, [dict(floor, yaw=yaw)])
    np.testing.assert_allclose(upward(scene.instances["Floor"].world_mesh())[:, :, 1], 0, atol=1e-6)
    with pytest.raises(ValueError):
        corridor._plan_walk_route(scene, rotated_x(-2, yaw), rotated_x(2, yaw), {}, strict=True)


def test_tiled_landing_keeps_its_rim():
    from scenon.create.elevation import upward

    landing = _terrain([0, .18, 0], [.6, 1], [[0]*7]*11)
    assert len(upward(landing)) == 2*6*10


@pytest.mark.parametrize("width,expected", [(.249, 0), (.25, 120), (.6, 120)])
def test_tiled_cap_disk_opening(width, expected):
    from scenon.create.elevation import _rim
    from scenon.create.tread import opened_faces

    # Exercise erosion directly, before the convex landing and strip shortcuts.
    # At exactly one diameter the core is a line, not an empty polygon.
    mesh = _terrain([0]*3, [width, 1], [[0]*7]*11)
    faces = mesh.triangles[mesh.face_normals[:, 1] > .99][:, :, ::2]
    rim = _rim(faces)
    assert opened_faces(faces, rim, rim, .125, 1e-6).sum() == expected


@pytest.mark.parametrize("landing,allowed", [(None, False), (.15, False), (1., True)])
def test_narrow_tread_needs_walkable_opposite_landing(landing, allowed):
    from scenon.create.elevation import upward

    parts = [slab("Floor", -3, 0, 0), slab("Step", 0, .15, .18)]
    if landing:
        parts.append(slab("Landing", .15, .15+landing, .36))
    mesh = tm.util.concatenate([tm.creation.box(p["size"]).apply_translation(p["at"])
                                for group in parts for p in group["parts"]])
    assert bool(np.isclose(upward(mesh)[:, 0, 1], .18).any()) == allowed


@pytest.mark.parametrize("depth,landing,allowed", [(.15, .18, True), (.249, 0, False), (.25, 0, True)])
def test_local_tread_depth_or_opposing_landings(depth, landing, allowed):
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [6, .2, 4])
    box(scene, "Step", [0, .045, 0], [depth, .09, 4])
    if landing:
        box(scene, "Landing", [(3+depth/2)/2, landing/2, 0], [3-depth/2, landing, 4])
    result = corridor.check_walk_corridor(scene, [-1, 0], [1, 0], {}, strict=True)
    assert result["reachable"] == allowed


def test_only_surface_head_nouns_grant_walk_permissions():
    from scenon.core.walk_surfaces import walkable_uid

    for uid in """FloorMattress FloorBeanBag DeckRecliner FloorFan FloorSpeaker FloorMirror FloorBasket
                  FloorCushion FloorPillow DeckLounger TerracePouf StepStoolFloor TerracePlanter StepLadder
                  StepOttoman LandingLight StepStool DeckChair TerraceTable StairLamp WallPanel FloorLamp
                  FloorDecoration FloorUnknownNorth TableFloor FloorMatSide""".split():
        assert not walkable_uid(uid), uid
    for uid in """RockFloor OutdoorGround UpperFloor MainDeck Staircase Terraces Bridge Floor_1 TerraceNorth
                  CourtyardWest Terrain Ramp_Upper FloorSlab_2 PlazaMainInner Patio Pavement Sidewalk
                  Platform Floors Ramps""".split():
        assert walkable_uid(uid), uid


@pytest.mark.parametrize("heights,depth", [([1.61, 1.67], 1.60), ([2., 2.], 1.99)])
def test_placement_certifies_layer_selection_and_solid_interior(tmp_path, heights, depth):
    terrace = dict(op="terrain", size=[4, depth, 4], heights=[heights]*2)
    scene = compile_groups(tmp_path, [slab("Floor", -2, 2, 0), dict(uid="UpperTerrace", parts=[terrace])])
    spots = corridor.open_floor_spots(scene, {})
    if heights[0] == 2:
        assert not spots
    else:
        assert spots
        for spot in spots:
            x, _ = spot["at_xz"]
            r = spot["clear_radius_m"]
            assert spot["y"] == pytest.approx(1.64+.015*x, abs=.001)
            assert 1.64+.015*(x+r) < 1.65
            assert .03*r <= .08


@pytest.mark.parametrize("width", [.200, .249])
def test_refinement_accepts_lamp_on_narrow_floor_strip(tmp_path, width):
    from scenon.create import refine_gates

    floor = slab("Floor", -3, 0, 0)
    floor["parts"].append(dict(op="box", size=[width, .2, 4], at=[1, -.1, 0]))
    lamp = dict(uid="Lamp", parts=[dict(op="box", size=[.12, .6, .12], at=[1, .3, 0])])
    scene = compile_groups(tmp_path, [floor, lamp])
    binding = dict(objects=[dict(uid="Lamp", role="editable", mount="floor")], relations=[],
                   walk_task=dict(start_xz=[-2, 0], end_xz=[-1, 0]))
    validate_ground_mounts(scene, binding, compiled=True)
    result = refine_gates.diagnose(tmp_path, {}, binding, "toon", strict_route=True, required_mounts={"Lamp"})
    assert result["passed_hard"], result
    # Inferred contact must also survive so a subsequent lift is detected.
    row, = refine_gates._floor_supports(scene, scene, {"Lamp"}, [])
    assert row["passed"] and row["stable"]


@pytest.mark.parametrize("y", [.54, 1.])
def test_refinement_preserves_local_floor_support(tmp_path, y):
    from scenon.create.refine_gates import _floor_supports

    terrain = dict(op="terrain", size=[6, 4], heights=[[0, 1, 1]]*2)
    groups = courtyard() if y == .54 else [dict(uid="Terrain", parts=[terrain])]
    chair = dict(uid="Chair", parts=[dict(op="box", size=[.4]*3, at=[1.5, y+.2, 0])])
    scene = compile_groups(tmp_path, [*groups, chair])
    ref = Scene.load(tmp_path)
    for required in (set(), {"Chair"}):
        row, = _floor_supports(scene, ref, {"Chair"}, [], required)
        assert row["passed"] and row["stable"] and row["gap_m"] == pytest.approx(0., abs=1e-5)
    scene.instances["Chair"].transform[1, 3] += .08
    row, = _floor_supports(scene, ref, {"Chair"}, [])
    assert not row["passed"]


@pytest.mark.parametrize("at,step,turn", [
    ([900, 0, -900], [100, 0, 0], 3600), ([0, -900, 0], [0, -100, 0], 0),
    ([900, 0, 0], [100, 0, 0], 3600), ([0, 0, 900], [0, 0, 100], 0), ([800, 0, 800], [0, 0, 0], 45),
])
def test_world_repeat_checks_each_terrain_origin(at, step, turn):
    from scenon.world.ops import expand
    from scenon.world.validation import validate

    repeat = dict(count=3, step=step, turn=turn)
    part = dict(op="terrain", at=at, size=[4, 4], heights=[[0, 0]]*2, repeat=repeat)
    room = dict(assets=dict(Hill=dict(parts=[part], pitch=.1)), instances=[dict(id="Hill", asset="Hill")])
    doc = dict(room=room, items=["Hill"], rig=dict(lights=[]), guide=[])
    with pytest.raises(ValueError, match="terrain"):
        validate(doc)
    with pytest.raises(ValueError, match="terrain"):
        expand([part])
    repeat["count"] = 1 if turn == 45 else 2
    validate(doc)
    assert len(expand([part])) == repeat["count"]


def test_placement_detects_internal_flip_without_collision_shell():
    # Isolate support selection from the containment and underside filters.
    scene = Scene()
    box(scene, "Floor", [0, -.1, 0], [4, .2, 4])
    mesh = _terrain([0]*3, [4, 4], [[1.61, 1.67]]*2)
    mesh.update_faces(mesh.face_normals[:, 1] > 0)
    scene.add_world("UpperTerrace", None, np.eye(4), mesh, {})
    spots = corridor.open_floor_spots(scene, {})
    assert {spot["y"] == 0 for spot in spots} == {True, False}
    for spot in spots:
        x, _ = spot["at_xz"]
        r = spot["clear_radius_m"]
        # The active plane changes inside the triangles at x = 2/3.
        assert abs(x - 2/3) > r


def test_split_edge_candidates_require_geometric_agreement():
    from scenon.create.surface_links import face_links

    # Both expanded bounding boxes overlap. Only the first pair
    # satisfies the millimetre endpoint-to-line tolerance.
    for gap in (.0009, .0011):
        triangles = np.array([[[0, 0, -1], [0, 0, 1], [1, 0, 0]],
                              [[-gap, 0, 2], [-gap, 0, -2], [-1, 0, 0]]])
        assert bool(list(face_links(triangles, .24))) == (gap < .001)


@pytest.mark.parametrize("shift", [0., -1e6, 1e6])
def test_split_edge_rise_only_over_shared_interval(shift):
    from scenon.create.surface_links import face_links

    # The long rim rises from 0 to 1. Only its middle half abuts the landing.
    triangles = np.array([[[0, 0, -2], [0, 1, 2], [1, .5, 0]],
                          [[0, .5, 1], [0, .5, -1], [-1, .5, 0]]])
    triangles[:, :, ::2] += [shift, -shift]
    assert not list(face_links(triangles, .24))
    (_, _, rise), = face_links(triangles, .25)
    assert rise == pytest.approx(.25)
    triangles[1, :, 2] += 3  # A corner alone cannot support a crossing.
    assert not list(face_links(triangles, 1.))


@pytest.mark.parametrize("gap", [.04, .041])
def test_overlapping_sheet_join_uses_flush_tolerance(gap):
    from scenon.create.elevation import HeightField, upward

    lower = _terrain([0]*3, [14, 4], [[0, 0]]*2)
    ramp = _terrain([0]*3, [10, 4], [[gap, gap, 1, 2, 3, 3]]*2)
    field = HeightField(np.vstack([upward(lower), upward(ramp)]))
    field.follow([-6, 0])
    assert field.at([4, 0]) == (3 if gap <= .04 else 0)


def test_nested_terrain_repeat_validation_matches_expansion():
    from scenon.world.ops import expand
    from scenon.world.validation import validate_asset

    cutter = dict(op="terrain", at=[900, 0, 0], size=[4, 4], heights=[[0, 0]]*2,
                  repeat=dict(count=3, step=[100, 0, 0]))
    parts = [dict(op="box", size=[1]*3, color="#123456", cut=[cutter])]
    with pytest.raises(ValueError, match="terrain at"):
        validate_asset("Room", dict(parts=parts))
    with pytest.raises(ValueError, match="terrain at"):
        expand(parts)
