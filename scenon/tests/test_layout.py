"""Shared constraints on native World and Creation poses, without a camera feed."""
from copy import deepcopy

import numpy as np
import pytest
import trimesh

from scenon.core.layout import _clip_z_triangles, _lift_intersects, _seat, _support_triangles, _surface, check, inspect, settle
from scenon.core.scene import Scene
from scenon.creation.construct import World
from scenon.world.validation import walk_clearance


def room(*boxes):
    scene = Scene()
    for uid, position, size in boxes:
        pose = np.eye(4)
        pose[:3, 3] = position
        scene.add_world(uid, uid, pose, trimesh.creation.box(size), {})
    return scene


def assert_support_below_overhang(scene, parent, child, height, *, height_tol=1e-9):
    edges = [dict(kind="support", parent=parent, child=child)]
    row = check(scene, edges)["rows"][0]
    assert row["passed"] and row["stable"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)

    scene.instances[child].transform[1, 3] += .04
    fixed, log = settle(scene, [child], edges)
    before = log["before"]["relations"][0]
    assert not before["passed"] and before["stable"]
    assert before["gap_m"] == pytest.approx(.04)
    assert log["shifts"] == {child: pytest.approx([0, -.04, 0])}
    assert log["after"]["passed"]
    assert fixed.instances[child].world_mesh().bounds[0, 1] == pytest.approx(height, abs=height_tol)
    return fixed


def test_book_on_middle_shelf_below_upper_shelf_and_roof():
    scene = room(("book", [0, .925, 0], [.06, .25, .2]))
    shelves = [trimesh.creation.box([1, .02, .4]).apply_translation([0, y, 0])
               for y in (.39, .79, 1.19, 1.99)]
    scene.add_world("case", "case", np.eye(4), trimesh.util.concatenate(shelves), {})
    assert_support_below_overhang(scene, "case", "book", .80)


@pytest.mark.parametrize("below,count,area", [(True, 1, .5), (False, 2, 1.5)])
def test_cut_splits_triangle_at_edge_midpoints(below, count, area):
    verts = np.array([[0., 0., 0.], [2., 0., 2.], [0., 2., 2.]])
    points, faces = _clip_z_triangles(verts, np.array([[0, 1, 2]]), 1., below)
    assert len(faces) == count
    triangles = points[faces]
    z = triangles[:, :, 2]
    assert (z <= 1).all() if below else (z >= 1).all()
    a, b, c = triangles.transpose(1, 0, 2)
    assert np.cross(b - a, c - a)[:, 2].sum() / 2 == pytest.approx(area)


def test_cut_keeps_touching_triangle_above_and_coplanar_triangle_below():
    verts = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [0., 1., 2.]])
    faces = np.array([[0, 1, 2], [0, 1, 3]])
    for below, expected in ((True, faces[:1]), (False, faces[1:])):
        _, kept = _clip_z_triangles(verts, faces, 1., below)
        np.testing.assert_array_equal(kept, expected)


def test_tilted_shelf_crosses_cut_only_outside_child_footprint():
    scene = room(("box", [0, .9, 0], [.2, .2, .2]))
    deck = trimesh.creation.box([1.6, .1, 1]).apply_translation([0, .75, 0])
    shelf = trimesh.creation.box([1.6, .04, 1]).apply_translation([0, 1.2, 0])
    # The low end tops out at .90 m, but the underside over the box is >= 1.14 m.
    shelf.vertices[:, 1] += .4 * shelf.vertices[:, 0]
    scene.add_world("case", "case", np.eye(4), trimesh.util.concatenate([deck, shelf]), {})
    reference = assert_support_below_overhang(scene, "case", "box", .8)
    scene.instances["box"].transform[1, 3] = .85
    edge = dict(kind="support", parent="case", child="box")
    row, = check(scene, [edge], reference=reference)["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.05)


@pytest.mark.parametrize("baked", [False, True])
def test_wedge_below_parallel_tilted_shelf(baked):
    scene = Scene()
    deck = trimesh.creation.box([1, .1, 1]).apply_translation([0, .75, 0])
    wedge = trimesh.creation.box([.8, .3, .6])
    shelf = trimesh.creation.box([1, .04, 1]).apply_translation([0, 1.20, 0])
    # The shelf underside follows the wedge top with 8 cm of clearance.
    top = wedge.vertices[:, 1] > 0
    wedge.vertices[top, 1] += .5 * wedge.vertices[top, 0]
    shelf.vertices[:, 1] += .5 * shelf.vertices[:, 0]
    scene.add_world("case", "case", np.eye(4), trimesh.util.concatenate([deck, shelf]), {})
    pose = trimesh.transformations.translation_matrix([0, .95, 0])
    if baked:
        wedge.apply_transform(pose)
        pose = np.eye(4)
    scene.add_world("wedge", "wedge", pose, wedge, {})
    assert_support_below_overhang(scene, "case", "wedge", .8, height_tol=3e-8 if baked else 1e-9)


@pytest.mark.parametrize("height", [0., .00005])
def test_flush_and_floating_thin_child(height):
    scene = room(("deck", [0, .75, 0], [1, .1, 1]),
                 ("sheet", [0, .8 + height / 2, 0], [.2, height, .2]))
    assert_support_below_overhang(scene, "deck", "sheet", .8)


def test_empty_mesh_has_no_surface_measurement():
    box = trimesh.creation.box()
    for empty in (trimesh.Trimesh(), trimesh.Trimesh(vertices=box.vertices, faces=[], process=False)):
        for a, b in ((empty, box), (box, empty)):
            assert _surface(a, b, [0, 1, 0]) == (None, None, False, 0)


def test_cushion_on_armchair_below_overhanging_headrest():
    scene = room(("cushion", [0, .785, 0], [.6, .33, .6]))
    chair = trimesh.util.concatenate([
        trimesh.creation.box([.9, .12, .8]).apply_translation([0, .56, 0]),
        trimesh.creation.box([.9, .48, .08]).apply_translation([0, .86, -.36]),
        trimesh.creation.box([.9, .25, .4]).apply_translation([0, 1.225, -.2]),
        *[trimesh.creation.box([.1, .3, .72]).apply_translation([x, .77, .04])
          for x in (-.4, .4)],
    ])
    scene.add_world("chair", "chair", np.eye(4), chair, {})
    assert_support_below_overhang(scene, "chair", "cushion", .62)


@pytest.mark.parametrize("graze,hearth,passes,defect", [
    (0, True, True, None), (.003, True, True, None), (.008, True, True, None),
    (0, True, True, "duplicate-underside"), (0, True, True, "flipped-side"),
    (.003, True, True, "split-cyclic-duplicate"),
    (.020, True, False, None), (.003, False, False, None),
])
def test_alcove_support_at_lintel(graze, hearth, passes, defect):
    bottom, underside, top = .153, 1.039, 2.468
    height = underside + graze - bottom
    scene = room(("stove", [0, bottom + height / 2, 0], [.4, height, .4]))
    lintel = trimesh.creation.box([1, top - underside, 1])
    if defect == "duplicate-underside":
        lintel.faces = np.vstack((lintel.faces, lintel.faces[1]))
    elif defect == "flipped-side":
        lintel.faces[0] = lintel.faces[0, ::-1]
    elif defect == "split-cyclic-duplicate":
        duplicate = trimesh.Trimesh(lintel.triangles[1], [[1, 2, 0]], process=False)
        lintel = trimesh.util.concatenate([lintel, duplicate])
    parts = [lintel.apply_translation([0, (top + underside) / 2, 0])]
    if hearth:
        parts.append(trimesh.creation.box([1, bottom, 1]).apply_translation([0, bottom / 2, 0]))
    scene.add_world("alcove", "alcove", np.eye(4), trimesh.util.concatenate(parts), {})
    row, = check(scene, [dict(kind="support", parent="alcove", child="stove")])["rows"]
    assert row["passed"] is passes
    if passes:
        assert row["stable"]
    expected = 0 if passes else bottom - top
    assert row["gap_m"] == pytest.approx(expected, abs=1e-9)
    assert row["p01_m"] == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize("solids,sheets,expected_gap", [
    pytest.param([(0, .8)], [(.495, False, 1)], -.5, id="open-face-in-solid"),
    pytest.param([(0, .8), (.497, 1)], [(.60, False, 1)], -.7, id="open-face-above-cut"),
    pytest.param([(.497, 1)], [(.4, False, 1)], -.7, id="open-face-in-cavity"),
    pytest.param([(.497, 1), (.493, .495)], [], -.7, id="thin-shelf"),
    pytest.param([(0, .8), (.1, .9)], [(.495, False, 2)], -.6, id="duplicate-down-in-solids"),
    pytest.param([], [(.495, False, 2), (.60, True, 2)], -.3, id="duplicate-open-sheets"),
    pytest.param([(0, .8), (.1, .9)], [(.95, False, 1)], -.6, id="stray-down-after-exits"),
    pytest.param([(0, .8)], [(.60, False, 1)], -.5, id="down-above-cut-in-solid"),
])
def test_grazing_requires_clear_air_above_deck(solids, sheets, expected_gap):
    scene = room(("box", [0, .4, 0], [.2, .2, .2]))
    parts = []
    for bottom, top in [(.2, .3), *solids]:
        block = trimesh.creation.box([1, top - bottom, 1])
        parts.append(block.apply_translation([0, (bottom + top) / 2, 0]))
    for patch_y, upward, copies in sheets:
        vertices = [[-1, patch_y, -1], [1, patch_y, -1], [0, patch_y, 1]]
        face = [0, 2, 1] if upward else [0, 1, 2]
        parts.append(trimesh.Trimesh(vertices, [face] * copies, process=False))
    scene.add_world("case", "case", np.eye(4), trimesh.util.concatenate(parts), {})
    row, = check(scene, [dict(kind="support", parent="case", child="box")])["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(expected_gap)
    assert row["p01_m"] == pytest.approx(expected_gap)


def test_first_exit_below_lintel_with_flipped_side():
    scene = room(("box", [0, .4, 0], [.2, .2, .2]))
    solid = trimesh.creation.box([1, .8, 1]).apply_translation([0, .4, 0])
    lintel = trimesh.creation.box([1, .2, 1]).apply_translation([0, 1.1, 0])
    lintel.faces[0] = lintel.faces[0, ::-1]
    scene.add_world("case", "case", np.eye(4), trimesh.util.concatenate([solid, lintel]), {})
    row, = check(scene, [dict(kind="support", parent="case", child="box")])["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.5, abs=1e-9)
    assert row["p01_m"] == pytest.approx(-.5, abs=1e-9)


def test_support_rejects_box_straddling_upward_open_deck():
    scene = room(("box", [0, .05, 0], [.2, .2, .2]))
    deck = trimesh.Trimesh([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], [[0, 2, 1]], process=False)
    scene.add_world("deck", "deck", np.eye(4), deck, {})
    row, = check(scene, [dict(kind="support", parent="deck", child="box")])["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.05)


def test_support_rejects_box_penetrating_tabletop():
    scene = room(("table", [0, .79, 0], [1, .02, 1]),
                 ("box", [0, .85, 0], [.2, .2, .2]))
    row = check(scene, [dict(kind="support", parent="table", child="box")])["rows"][0]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.05)


@pytest.mark.parametrize("bottom", [.30, .005])
def test_submerged_box_cannot_rest_on_block_underside(bottom):
    scene = room(("block", [0, .4, 0], [1, .8, 1]),
                 ("box", [0, bottom + .1, 0], [.2, .2, .2]))
    row = check(scene, [dict(kind="support", parent="block", child="box")])["rows"][0]
    assert not row["passed"]
    if bottom == .005:
        assert row["gap_m"] < -.5
    assert row["gap_m"] == pytest.approx(bottom - .8)
    assert row["p01_m"] == pytest.approx(bottom - .8)


@pytest.mark.parametrize("shelf_centers", [(), (.65,), (.65, 1.15)])
def test_enclosing_block_hides_flush_internal_deck(shelf_centers):
    scene = room(("box", [0, .4, 0], [.2, .2, .2]))
    block = trimesh.creation.box([1, .8, 1]).apply_translation([0, .4, 0])
    deck = trimesh.creation.box([2, .1, 2]).apply_translation([0, .25, 0])
    parts = [block, deck]
    for y in shelf_centers:
        parts.append(trimesh.creation.box([1, .1, 1]).apply_translation([0, y, 0]))
    scene.add_world("base", "base", np.eye(4), trimesh.util.concatenate(parts), {})
    row, = check(scene, [dict(kind="support", parent="base", child="box")])["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.5)
    assert row["p01_m"] == pytest.approx(-.5)


def test_crossbar_does_not_hide_penetration_into_post():
    scene = room(("box", [-.6, .9, 0], [.2, .2, .2]))
    deck = trimesh.creation.box([2, .1, 1]).apply_translation([0, .75, 0])
    post = trimesh.creation.box([.4, 1.5, .4]).apply_translation([0, .75, 0])
    bar = trimesh.creation.box([1, .1, .4]).apply_translation([0, 1.05, 0])
    scene.add_world("base", "base", np.eye(4), trimesh.util.concatenate([deck, post, bar]), {})
    edges = [dict(kind="support", parent="base", child="box")]
    assert check(scene, edges)["passed"]
    reference = deepcopy(scene)
    scene.instances["box"].transform[0, 3] = 0
    row, = check(scene, edges, reference=reference)["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.7)
    assert row["p01_m"] == pytest.approx(-.7)


def test_shared_diagonals_do_not_double_count_shelf_hits():
    scene = room(("box", [0, .9, 0], [.5, .4, .5]))
    deck = trimesh.creation.box([1, .1, 1]).apply_translation([0, .65, 0])
    shelf = trimesh.creation.box([1, .1, 1]).apply_translation([0, 1.25, 0])
    # The two shelf faces have opposite diagonals through pixel centers.
    scene.add_world("case", "case", np.eye(4), trimesh.util.concatenate([deck, shelf]), {})
    row, = check(scene, [dict(kind="support", parent="case", child="box")])["rows"]
    assert row["passed"] and row["patch"] == 128 * 128
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)


def test_settle_clears_partition_end_when_normal_move_exceeds_limit():
    scene = room(("partition", [0, 1, 0], [.1, 2, 2]),
                 ("cube", [0, .3, 1.28], [.6, .6, .6]))
    _, audit = settle(scene, ["cube"])
    assert audit["before"]["collisions"]
    assert audit["after"]["passed"]
    assert audit["shifts"]["cube"] == pytest.approx([0, 0, .022])


def test_horizontal_contact_with_backing_wall():
    scene = room(("panel", [.1, 1, 0], [.2, .6, .6]))
    walls = [trimesh.creation.box([.1, 2, 2]).apply_translation([x, 1, 0])
             for x in (-.05, .55)]
    scene.add_world("walls", "walls", np.eye(4), trimesh.util.concatenate(walls), {})
    edge = dict(kind="contact", parent="walls", child="panel", normal=[1, 0, 0])
    row = check(scene, [edge])["rows"][0]
    assert row["passed"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)


def test_tilted_contact_with_non_unit_normal():
    scene = room(("base", [0, -.05, 0], [1, .1, 1]),
                 ("box", [0, .105, 0], [.2, .2, .2]))
    rotation = trimesh.transformations.rotation_matrix(-np.pi / 4, [0, 0, 1])
    for instance in scene.instances.values():
        instance.transform = rotation @ instance.transform
    edge = dict(kind="contact", parent="base", child="box", normal=[2, 2, 0])
    row, = check(scene, [edge])["rows"]
    assert row["passed"]
    assert row["gap_m"] == pytest.approx(.005)


@pytest.mark.parametrize("x,overhang", [(0, False), (-.5, False), (.5, False), (-.5, True)])
def test_support_on_mixed_winding_open_plane(x, overhang):
    scene = room(("box", [x, .1, 0], [.2, .2, .2]))
    plane = trimesh.Trimesh([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]],
                            [[0, 2, 1], [0, 2, 3]], process=False)
    if overhang:
        shelf = trimesh.creation.box([2, .1, 2]).apply_translation([0, .65, 0])
        # The post crosses the cut away from the child's footprint.
        post = trimesh.creation.box([.1, 1, .1]).apply_translation([.8, .5, .8])
        plane = trimesh.util.concatenate([plane, shelf, post])
    scene.add_world("plane", "plane", np.eye(4), plane, {})
    row, = check(scene, [dict(kind="support", parent="plane", child="box")])["rows"]
    assert row["passed"] and row["stable"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)


def test_reversed_patch_does_not_override_upward_open_faces_above():
    scene = room(("box", [0, .1, 0], [.2, .2, .2]))
    # Opposite open faces above the cut do not form a closed shelf.
    sheets = [trimesh.Trimesh([[-1, y, -1], [1, y, -1], [0, y, 1]], [face], process=False)
              for y, face in [(0, [0, 1, 2]), (.5, [0, 1, 2]), (.6, [0, 2, 1])]]
    scene.add_world("plane", "plane", np.eye(4), trimesh.util.concatenate(sheets), {})
    row, = check(scene, [dict(kind="support", parent="plane", child="box")])["rows"]
    assert not row["passed"] and row["gap_m"] is None


@pytest.mark.parametrize("x", [-.5, .5])
@pytest.mark.parametrize("deck_mode", ["none", "indexed", "soup", "glb_soup"])
def test_support_on_mixed_winding_open_plane_above_lower_deck(x, deck_mode, tmp_path):
    scene = room(("box", [x, .1, 0], [.2, .2, .2]))
    plane = trimesh.Trimesh([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]],
                            [[0, 2, 1], [0, 2, 3]], process=False)
    parts = [plane]
    if deck_mode != "none":
        deck = trimesh.creation.box([2, .1, 2]).apply_translation([0, -.55, 0])
        if "soup" in deck_mode:
            verts = deck.triangles.reshape(-1, 3)
            deck = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=False)
        parts.append(deck)
    mesh = trimesh.util.concatenate(parts)
    if deck_mode == "glb_soup":
        glb_path = tmp_path / "plane_deck.glb"
        mesh.export(glb_path)
        mesh = trimesh.load(glb_path, force="mesh")
    scene.add_world("plane", "plane", np.eye(4), mesh, {})
    row, = check(scene, [dict(kind="support", parent="plane", child="box")])["rows"]
    assert row["passed"] and row["stable"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-6)


def test_support_on_downward_wound_open_plane():
    scene = room(("box", [0, .1, 0], [.2, .2, .2]))
    plane = trimesh.Trimesh([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], [[0, 1, 2]])
    scene.add_world("plane", "plane", np.eye(4), plane, {})
    assert check(scene, [dict(kind="support", parent="plane", child="box")])["passed"]


@pytest.mark.parametrize("case", [
    "split_post", "triangle_soup", "soup_split_post",
    "degenerate_face", "glb_split_post",
    "soup_split_post_flipped_x", "soup_split_post_flipped_single",
    "glb_split_post_flipped_x", "soup_post_with_vertical_quad", "glb_post_with_vertical_quad",
])
def test_submerged_post_rejected_for_soup_glb_flipped_and_attached_quad(case, tmp_path):
    def as_soup(mesh):
        verts = mesh.triangles.reshape(-1, 3)
        faces = np.arange(len(verts)).reshape(-1, 3)
        return trimesh.Trimesh(verts, faces, process=False)

    scene = room(("box", [.4, .9, 0], [.2, .2, .2]))
    deck = trimesh.creation.box([1.4, .1, 1]).apply_translation([0, .75, 0])
    if "split_post" in case:
        lower = trimesh.creation.box([.4, .45, .4]).apply_translation([0, 1.025, 0])
        upper = trimesh.creation.box([.4, .45, .4]).apply_translation([0, 1.475, 0])
        if case.endswith("_flipped_x"):
            idx = np.flatnonzero(lower.face_normals[:, 0] > .5)
            lower.faces[idx] = lower.faces[idx, ::-1]
        elif case.endswith("_flipped_single"):
            lower.faces[7] = lower.faces[7, ::-1]
        if "soup_" in case:
            lower, upper = as_soup(lower), as_soup(upper)
        mesh = trimesh.util.concatenate([deck, lower, upper])
    elif "vertical_quad" in case:
        post = as_soup(trimesh.creation.box([.4, .9, .4]).apply_translation([0, 1.25, 0]))
        quad = trimesh.Trimesh([[-.2, 1.7, -.2], [.2, 1.7, -.2], [.2, 1.9, -.2], [-.2, 1.9, -.2]],
                               [[0, 2, 1], [0, 3, 2]], process=False)
        mesh = trimesh.util.concatenate([deck, post, quad])
    elif case == "degenerate_face":
        post = trimesh.creation.box([.4, .9, .4]).apply_translation([0, 1.25, 0])
        post = trimesh.Trimesh(post.vertices, np.vstack([post.faces, [[0, 0, 1]]]), process=False)
        mesh = trimesh.util.concatenate([deck, post])
    else:
        post = trimesh.creation.box([.4, .9, .4]).apply_translation([0, 1.25, 0])
        mesh = trimesh.util.concatenate([deck, as_soup(post)])
    if case.startswith("glb_"):
        glb_path = tmp_path / f"{case}.glb"
        mesh.export(glb_path)
        mesh = trimesh.load(glb_path, force="mesh")
    scene.add_world("base", "base", np.eye(4), mesh, {})
    edges = [dict(kind="support", parent="base", child="box")]
    assert check(scene, edges)["passed"]
    reference = deepcopy(scene)
    scene.instances["box"].transform[0, 3] = 0
    row, = check(scene, edges, reference=reference)["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.9, abs=1e-4)


@pytest.mark.parametrize("dx", [0.0, 1.0, 100.0])
def test_locally_flipped_post_faces_remain_translation_invariant(dx):
    deck = trimesh.creation.box([1.4, .1, 1]).apply_translation([0, .75, 0])
    post = trimesh.creation.box([.4, .9, .4]).apply_translation([0, 1.25, 0])
    idx = np.flatnonzero(post.face_normals[:, 0] > .5)
    post.faces[idx] = post.faces[idx, ::-1]
    mesh = trimesh.util.concatenate([deck, post]).apply_translation([dx, 0, 0])
    scene = room(("box", [dx, .9, 0], [.2, .2, .2]))
    scene.add_world("base", "base", np.eye(4), mesh, {})
    row, = check(scene, [dict(kind="support", parent="base", child="box")])["rows"]
    assert not row["passed"]
    assert row["gap_m"] == pytest.approx(-.9)


def test_duplicate_downward_open_triangle_is_not_closed_solid():
    deck = trimesh.creation.box([1.4, .1, 1]).apply_translation([0, .75, 0])
    dup = trimesh.Trimesh([[-.5, 1.5, -.5], [.5, 1.5, -.5], [0, 1.5, .5]],
                          [[0, 1, 2], [0, 1, 2]], process=False)
    scene = room(("box", [0, .9, 0], [.2, .2, .2]))
    scene.add_world("base", "base", np.eye(4), trimesh.util.concatenate([deck, dup]), {})
    row, = check(scene, [dict(kind="support", parent="base", child="box")])["rows"]
    assert row["passed"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)


def test_chain_and_clearance():
    scene = room(("a", [.34, .6, 0], [.4, .4, .4]),
                 ("b", [.73, .6, 0], [.4, .4, .4]),
                 ("wall", [1.3, .6, 0], [.1, 1, 1]))
    boxes = walk_clearance([[0, 1.34, z] for z in (-.2, 0, .2)])
    fixed, log = settle(scene, ["a", "b"], clearance=boxes)
    assert log["before"]["collisions"] and log["before"]["blocked"]
    assert log["after"]["passed"]
    assert set(log["shifts"]) == {"a", "b"}
    assert scene.instances["a"].transform[0, 3] == .34
    assert fixed.instances["wall"].transform[0, 3] == 1.3
    assert not settle(fixed, ["a", "b"], clearance=boxes)[1]["shifts"]


def test_seat_multiple_objects_without_support_edges():
    depths = [.01, .015, .02, .025, .03, .035, .04, .01]
    items = [(f"item{i}", [i, .5-depth, 0], [.4, 1, .4]) for i, depth in enumerate(depths)]
    scene = room(*items, ("slab", [3.5, -.1, 0], [10, .2, 2]))
    _, log = settle(scene, [uid for uid, _, _ in items])
    assert len(log["before"]["collisions"]) == len(items)
    assert log["after"]["passed"] and not log["after"]["collisions"]
    for i, depth in enumerate(depths):
        assert log["shifts"][f"item{i}"] == pytest.approx([0, depth + .002, 0])


def test_seat_leaves_embedded_object_for_horizontal_separation():
    scene = room(("cabinet", [0, .5, 0], [1, 1, 1]),
                 ("item", [.55, .94, 0], [.2, .08, .2]))
    _, log = settle(scene, ["item"])
    assert log["after"]["passed"]
    assert log["shifts"]["item"] == pytest.approx([.052, 0, 0])


def test_seat_ignores_equal_bottom_glb_roundoff(tmp_path):
    world = World()
    with world.group("Base"):
        world.box([0, .05, 0], [1, .1, 1], "334455")
    with world.group("Item"):
        world.box([.55, .25, 0], [.2, .5, .2], "334455")
    world.save(tmp_path)
    scene = Scene.load(tmp_path)
    assert -1e-9 < scene.instances["Base"].world_mesh().bounds[0, 1] < 0
    assert scene.instances["Item"].world_mesh().bounds[0, 1] == 0
    _, log = settle(scene, ["Item"])
    assert log["after"]["passed"]
    assert log["shifts"]["Item"] == pytest.approx([.052, 0, 0])


@pytest.mark.parametrize("box_y, declared, limit, box_lift", [
    (1.14, False, .12, .064),
    (1.16, False, .12, .044),
    (1.14, True, .12, .064),
    (1.14, True, .064, .064),
    (1.166, True, .12, .042),
])
def test_seat_lifts_movable_table_and_box_together(box_y, declared, limit, box_lift):
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("table", [0, .46, 0], [1, 1, 1]),
                 ("box", [0, box_y, 0], [.4, .4, .4]))
    edges = [dict(kind="support", parent="table", child="box")] if declared else []
    _, log = settle(scene, ["table", "box"], edges, limit=limit)
    assert len(log["before"]["collisions"]) == (2 if box_y < 1.16 else 1)
    assert log["after"]["passed"]
    assert log["shifts"]["table"] == pytest.approx([0, .042, 0])
    assert log["shifts"]["box"] == pytest.approx([0, box_lift, 0])


def test_seat_skips_declared_stack_when_cumulative_lift_exceeds_limit():
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("table", [0, .46, 0], [1, 1, 1]),
                 ("box", [0, 1.14, 0], [.4, .4, .4]))
    edges = [dict(kind="support", parent="table", child="box")]
    # The initial .02 support correction fits, but the additional .044 does not.
    _, log = settle(scene, ["table", "box"], edges, limit=.063)
    assert log["after"]["collisions"] == [("table", "floor")]
    assert log["shifts"] == {"box": pytest.approx([0, .02, 0])}


@pytest.mark.parametrize("plinth_width", [0, .2])
def test_seat_separates_adjacent_cabinets_without_lifting_grounded_one(plinth_width):
    boxes = [("sunk", [-plinth_width, .46, 0], [1, 1, 1]),
             ("tall", [.99, .9, 0], [1, 1.8, 1])]
    edges = []
    if plinth_width:
        boxes.append(("plinth", [.4, .03, 0], [plinth_width, .14, 1]))
        edges.append(dict(kind="attach", parent="sunk", child="plinth"))
    scene = room(("floor", [0, -.1, 0], [5, .2, 4]), *boxes)
    fixed, log = settle(scene, [uid for uid, _, _ in boxes], edges, limit=.65)
    assert log["after"]["passed"]
    sunk = fixed.instances["sunk"].world_mesh().bounds
    tall = fixed.instances["tall"].world_mesh().bounds
    assert sunk[0, 1] == pytest.approx(.002)
    assert tall[0, 1] == pytest.approx(0)
    assert tall[0, 0] > sunk[1, 0] + plinth_width


@pytest.mark.parametrize("p, q", [
    # The sloping face starts at 10 mm, but reaches the common XZ region at 30 mm.
    ([(0, 0, 0), (2, 0, 0), (0, 0, 2)], [(1, .01, -1), (3, .01, -1), (1, .05, 1)]),
    # One vertical face, then crossing and coplanar pairs of vertical faces.
    ([(0, 0, -1), (0, 0, 1), (0, -.01, 0)], [(-1, .03, 0), (1, .03, 0), (0, .03, 1)]),
    ([(0, 0, -1), (0, 0, 1), (0, -.01, 0)], [(-1, .03, 0), (1, .03, 0), (0, .04, 0)]),
    ([(0, 0, -1), (0, 0, 1), (0, -.01, 0)], [(0, .03, -1), (0, .03, 1), (0, .04, 0)]),
])
def test_lift_intersects_at_clipped_face_boundary(p, q):
    base = trimesh.Trimesh(p, [[0, 1, 2]], process=False)
    load = trimesh.Trimesh(q, [[0, 1, 2]], process=False)
    assert not _lift_intersects(base, load, .029999)
    assert _lift_intersects(base, load, .03)
    assert _lift_intersects(base, load, .1)
    assert not _lift_intersects(load, base, .1)


@pytest.mark.parametrize("offset", [[0, 0, 0], [-1, 0, -1]])
def test_lift_intersects_translated_coplanar_vertical_faces(offset):
    p = [(1, 0, 1), (2, 0, 3), (1, -.01, 1)]
    q = [(1.25, .03, 1.5), (1.75, .03, 2.5), (1.25, .04, 1.5)]
    base = trimesh.Trimesh(p, [[0, 1, 2]], process=False).apply_translation(offset)
    load = trimesh.Trimesh(q, [[0, 1, 2]], process=False).apply_translation(offset)
    assert not _lift_intersects(base, load, .029999)
    assert _lift_intersects(base, load, .04)


@pytest.mark.parametrize("thickness, declared, lift", [
    (.06, False, .042),
    (.06, True, .04),
    (.015, False, .042),  # The stool protrudes 5 mm above the tabletop.
])
@pytest.mark.parametrize("locked", [False, True])
def test_lift_leaves_stool_under_table_grounded(thickness, declared, lift, locked):
    center = .90 + thickness/2
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("table", [0, center, 0], [1, thickness, 1]),
                 ("stool", [0, .46, 0], [.4, .92, .4]))
    # Feet sink 40 mm below the floor. The stool overlaps the underside by 20 mm.
    top = scene.instances["table"].parts["table"]
    legs = [trimesh.creation.box([.08, .94, .08]).apply_translation([x, .43 - center, z])
            for x in (-.4, .4) for z in (-.4, .4)]
    top.mesh = trimesh.util.concatenate([top.mesh, *legs])
    edges = [dict(kind="support", parent="floor", child="table")] if declared else []
    movable = ["table"] if locked else ["table", "stool"]
    fixed, log = settle(scene, movable, edges)
    assert log["before"]["collisions"] == [("table", "floor"), ("stool", "table")]
    assert log["shifts"] == {"table": pytest.approx([0, lift, 0])}
    assert fixed.instances["stool"].world_mesh().bounds[0, 1] == pytest.approx(0)
    assert log["after"]["passed"]


@pytest.mark.parametrize("declared, lift", [(False, .042), (True, .04)])
@pytest.mark.parametrize("locked", [False, True])
def test_lift_respects_flush_book_on_thin_tabletop(declared, lift, locked):
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("leg", [-.35, .45, 0], [.1, .98, .1]),
                 ("table", [0, .95, 0], [1, .02, 1]),
                 ("book", [0, .965, 0], [.2, .01, .3]))
    edges = [dict(kind="attach", parent="leg", child="table")]
    if declared:
        edges.append(dict(kind="support", parent="floor", child="leg"))
    movable = ["leg", "table"] if locked else ["leg", "table", "book"]
    fixed, log = settle(scene, movable, edges)
    if locked:
        assert not log["shifts"]
        assert log["after"]["collisions"] == [("leg", "floor")]
        return
    assert log["after"]["passed"]
    for uid in ("leg", "table"):
        assert log["shifts"][uid] == pytest.approx([0, lift, 0])
    assert log["shifts"]["book"] == pytest.approx([0, lift + .002, 0])
    table = fixed.instances["table"].world_mesh().bounds
    book = fixed.instances["book"].world_mesh().bounds
    assert book[0, 1] >= table[1, 1]


def rimmed_table_with_book(thickness, height, rim_height, gap, book_z):
    surface = .94 + thickness
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("leg", [-.35, .45, 0], [.1, .98, .1]),
                 ("table", [0, .94 + thickness/2, 0], [1, thickness, 1]),
                 ("book", [0, surface + gap + height/2, book_z], [.2, height, .3]))
    deck = scene.instances["table"].parts["table"]
    rim = trimesh.creation.box([1, rim_height, .04])
    rim.apply_translation([0, (thickness + rim_height)/2, -.48])
    deck.mesh = trimesh.util.concatenate([deck.mesh, rim])
    edges = [dict(kind="attach", parent="leg", child="table")]
    return scene, edges


@pytest.mark.parametrize("locked", [False, True])
def test_lift_sunk_book_touching_rim_uses_deck_contact(locked):
    scene, edges = rimmed_table_with_book(.02, .01, .16, -.002, -.31)
    movable = ["leg", "table"] if locked else ["leg", "table", "book"]
    fixed, log = settle(scene, movable, edges, limit=.65)
    assert ("book", "table") in log["after"]["collisions"]
    if locked:
        assert not log["shifts"]
        assert ("leg", "floor") in log["after"]["collisions"]
    else:
        assert ("leg", "floor") not in log["after"]["collisions"]
        for uid in ("leg", "table"):
            assert log["shifts"][uid] == pytest.approx([0, .042, 0])
        assert log["shifts"]["book"] == pytest.approx([0, .046, 0])
        assert fixed.instances["book"].world_mesh().bounds[0, 1] == pytest.approx(.96 + .042 + .002)


@pytest.mark.parametrize("gap, seat, carried", [(0, .002, .042), (-.002, .004, .046)])
def test_rim_edge_contact_does_not_support_book(gap, seat, carried):
    scene, edges = rimmed_table_with_book(.02, .03, .02, gap, -.31)
    # The book and rim share only the line z = -.46 in XZ.
    plans, _ = _seat(scene, {"book": 0}, [("book", "table")], edges, [0.], .65)
    assert plans == [{0: pytest.approx(seat)}]

    _, log = settle(scene, ["leg", "table", "book"], edges, limit=.65)
    assert log["shifts"]["table"] == pytest.approx([0, .042, 0])
    assert log["shifts"]["book"] == pytest.approx([0, carried, 0])


def test_seat_sunk_book_from_deck_below_rim():
    scene, edges = rimmed_table_with_book(.02, .03, .02, -.002, 0)
    _, log = settle(scene, ["book"], edges, limit=.65)
    assert log["shifts"]["book"] == pytest.approx([0, .004, 0])
    assert log["after"]["passed"]


def test_settle_again_lifts_flush_book_from_deck_below_rim():
    scene, edges = rimmed_table_with_book(.02, .03, .02, 0, 0)
    fixed, _ = settle(scene, ["leg", "table", "book"], edges, limit=.65)
    _, again = settle(fixed, ["book"], edges, limit=.65)
    assert ("book", "table") in again["before"]["collisions"]
    assert again["shifts"]["book"][1] == pytest.approx(.002)
    assert again["after"]["passed"]


def test_settle_again_keeps_book_on_locked_rimmed_table():
    scene, edges = rimmed_table_with_book(.001, .0005, .16, 0, -.31)
    fixed, log = settle(scene, ["leg", "table", "book"], edges, limit=.65)
    assert log["shifts"]["book"] == pytest.approx([0, .042, 0])
    _, again = settle(fixed, ["book"], edges, limit=.65)
    assert not again["shifts"]
    assert again["after"]["collisions"] == [("book", "table")]


@pytest.mark.parametrize("declared, lift", [(False, .042), (True, .04)])
@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("limit", [.12, .65])
@pytest.mark.parametrize("thickness, height, rim_height, gap, book_z", [
    (.02, .01, .02, 0, 0),
    (.02, .01, .02, 1e-6, 0),
    (.001, .0005, .02, 1e-6, 0),  # The entire contact interval ends before 2 mm.
    (.02, .01, .16, 0, 0),
    (.02, .01, .16, 1e-6, 0),
    (.001, .0005, .16, 0, -.31),
    (.001, .0005, .16, 1e-6, -.31),
])
def test_lift_respects_thin_book_below_table_rim(declared, lift, locked, limit, thickness,
                                                 height, rim_height, gap, book_z):
    surface = .94 + thickness
    scene, edges = rimmed_table_with_book(thickness, height, rim_height, gap, book_z)
    if declared:
        edges.append(dict(kind="support", parent="floor", child="leg"))
    movable = ["leg", "table"] if locked else ["leg", "table", "book"]
    fixed, log = settle(scene, movable, edges, limit=limit)
    # The book touches the inner rim face even with a micron of air above the deck.
    if book_z == -.31:
        assert ("book", "table") in log["before"]["collisions"]
        assert ("book", "table") in log["after"]["collisions"]
    elif gap:
        assert log["before"]["collisions"] == [("leg", "floor")]
    if locked:
        assert not log["shifts"]
        assert ("leg", "floor") in log["after"]["collisions"]
    else:
        assert ("leg", "floor") not in log["after"]["collisions"]
        if gap and book_z == 0:
            assert log["after"]["passed"]
        for uid in movable:
            assert log["shifts"][uid] == pytest.approx([0, lift, 0])
        table = fixed.instances["table"].world_mesh().bounds
        book = fixed.instances["book"].world_mesh().bounds
        assert np.all(table[0, ::2] <= book[0, ::2]) and np.all(book[1, ::2] <= table[1, ::2])
        assert book[0, 1] == pytest.approx(surface + lift + gap, abs=1e-9)
        if book_z == -.31 and limit == .65:
            # Without a new lift, separation must still keep the book on the deck.
            _, again = settle(fixed, movable, edges, limit=limit)
            assert not again["shifts"]


def test_separation_moves_carried_book_with_table_away_from_wall():
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("table", [0, .46, 0], [1, 1, 1]),
                 ("book", [.38, .965, 0], [.2, .01, .3]),
                 ("wall", [.4, .5, 0], [.4, .6, 2]))
    _, log = settle(scene, ["table", "book"], limit=.65)
    assert log["after"]["passed"]
    assert log["shifts"]["table"] == pytest.approx([-.302, .042, 0])
    assert log["shifts"]["book"] == pytest.approx([-.302, .044, 0])


@pytest.mark.parametrize("depth", [.006, .006001])
def test_sunk_book_uses_local_deck_height_and_lift_cap(depth):
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("table", [0, .36, 0], [1, 1, 1]),
                 ("book", [0, .865-depth, 0], [.2, .01, .3]))
    deck = scene.instances["table"].parts["table"]
    rim = trimesh.creation.box([1, .16, .04]).apply_translation([0, .58, -.48])
    deck.mesh = trimesh.util.concatenate([deck.mesh, rim])
    _, log = settle(scene, ["table", "book"], limit=.65)
    # 142 mm of table lift + 6 mm of penetration + 2 mm of clearance.
    if depth == .006:
        assert log["after"]["passed"]
        assert log["shifts"]["table"] == pytest.approx([0, .142, 0])
        assert log["shifts"]["book"] == pytest.approx([0, .15, 0])
    else:
        assert not log["shifts"]
        assert log["after"]["collisions"] == log["before"]["collisions"]


def test_declared_support_freezes_stranded_top_during_separation():
    # Only declared support can initiate this lift, deeper than the seating range.
    scene = room(("floor", [0, -.3, 0], [4, .6, 4]),
                 ("base", [0, .3, 0], [1, 1, 1]),
                 ("locked", [0, 1, 0], [.6, .4, .6]),
                 ("top", [0, 1.4, 0], [.4, .4, .4]))
    edges = [dict(kind="support", parent="floor", child="base")]
    clearance = [[[.1, 1.3, -.3], [.4, 1.5, .3]]]
    _, log = settle(scene, ["base", "top"], edges, clearance, limit=.65)
    assert log["before"]["blocked"] == {"top": [0]}
    assert not log["shifts"]
    assert log["after"]["blocked"] == {"top": [0]}


@pytest.mark.parametrize("parent, child", [("locked_leg", "shelf"), ("shelf", "locked_leg")])
def test_seat_freezes_top_through_locked_attachment(parent, child):
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("base", [0, .46, 0], [1, 1, 1]),
                 ("locked_leg", [-.4, 1.16, 0], [.1, .4, .1]),
                 ("shelf", [0, 1.41, 0], [1, .1, 1]),
                 ("top", [.25, 1.66, 0], [.4, .4, .4]))
    edges = [dict(kind="attach", parent=parent, child=child)]
    clearance = [[[.35, 1.5, -.3], [.6, 1.7, .3]]]
    _, log = settle(scene, ["base", "shelf", "top"], edges, clearance)
    assert log["before"]["blocked"] == {"top": [0]}
    assert not log["shifts"]
    assert log["after"]["blocked"] == {"top": [0]}


@pytest.mark.parametrize("depth, locked_middle", [
    (.147, False),  # The table needs .149 m, but the middle needs .151 m.
    (.149, False),  # The table itself needs .151 m.
    (.04, True),    # A locked middle also strands the movable top.
])
def test_seat_freezes_entire_stack_but_repairs_unrelated_chair(depth, locked_middle):
    scene = room(("floor", [0, -.1, 0], [8, .2, 4]),
                 ("table", [0, .5-depth, 0], [2, 1, 2]),
                 ("middle", [0, 1.2-depth, 0], [.6, .4, .6]),
                 ("top", [0, 1.6-depth, 0], [.4, .4, .4]),
                 ("chair", [2, .46, 0], [.5, 1, .5]))
    movable = ["table", "top", "chair"]
    if not locked_middle:
        movable.append("middle")
    # Only the top obstructs the reserved space, tempting separation to slide it off.
    clearance = [[[.1, 1.4, -.3], [.4, 1.6, .3]]]
    fixed, log = settle(scene, movable, clearance=clearance, limit=.65)
    assert log["before"]["blocked"] == {"top": [0]}
    assert log["shifts"] == {"chair": pytest.approx([0, .042, 0])}
    assert log["after"]["collisions"] == [("table", "floor")]
    for uid in ("table", "middle", "top"):
        np.testing.assert_array_equal(fixed.instances[uid].transform, scene.instances[uid].transform)


def test_seat_caps_inferred_lift_even_with_shallow_initial_penetration():
    scene = room(("floor", [0, -.1, 0], [5, .2, 4]),
                 ("table", [0, .36, 0], [2, 1, 2]),
                 ("box", [0, 1.04, 0], [.4, .4, .4]))
    # The box would need .164 m to clear the lifted table.
    fixed, log = settle(scene, ["table", "box"], limit=.65)
    assert not log["shifts"]
    assert log["after"]["collisions"] == log["before"]["collisions"]
    table = fixed.instances["table"].world_mesh().bounds
    box = fixed.instances["box"].world_mesh().bounds
    assert np.all(table[0, ::2] <= box[0, ::2]) and np.all(box[1, ::2] <= table[1, ::2])


def test_seat_open_frame_independent_of_blocked_box_in_opening():
    scene = room(("floor", [0, -.1, 0], [4, .2, 4]),
                 ("frame", [0, .46, 0], [1.6, 1, .6]),
                 ("stand", [0, .49, 0], [.6, .98, .6]),
                 ("box", [0, 1.16, 0], [.4, .4, .4]),
                 ("shelf", [0, 1.42, 0], [.6, .1, .6]))
    scene.instances["frame"].original_collision = trimesh.util.concatenate([
        trimesh.creation.box([.1, 1, .6]).apply_translation([x, 0, 0])
        for x in (-.75, .75)])
    # The box is flush with the frame's bounds, but only touches the stand.
    _, log = settle(scene, ["frame", "box"])
    assert log["after"]["collisions"] == [("box", "stand")]
    assert set(log["shifts"]) == {"frame"}
    assert log["shifts"]["frame"] == pytest.approx([0, .042, 0])


def test_seat_splits_blocked_stack_from_independent_stack():
    scene = room(("floor", [0, -.1, 0], [6, .2, 4]),
                 ("table", [1, .46, 0], [1, 1, 1]),
                 ("blocked", [-1, .46, 0], [1, 1, 1]),
                 ("box", [1, 1.16, 0], [.4, .4, .4]),
                 ("load", [-1, 1.16, 0], [.4, .4, .4]),
                 ("top", [1, 1.56, 0], [.4, .4, .4]),
                 ("shelf", [-1, 1.43, 0], [1, .1, 1]))
    _, log = settle(scene, ["table", "blocked", "box", "load", "top"])
    assert log["after"]["collisions"] == [("blocked", "floor")]
    assert set(log["shifts"]) == {"table", "box", "top"}
    assert log["shifts"]["top"] == pytest.approx([0, .046, 0])


@pytest.mark.parametrize("width, limit, expected", [
    (.19, .05, .04),  # Centered, but covers less than half the footprint.
    (.2, .045, .04),
    (.2, .05, .048),
])
def test_support_and_seat_share_movement_limit(width, limit, expected):
    scene = room(("base", [0, -.1, 0], [2, .2, 2]),
                 ("lip", [0, -.094, 0], [width, .2, .5]),
                 ("item", [0, .46, 0], [.4, 1, .4]))
    edges = [dict(kind="support", parent="base", child="item")]
    _, log = settle(scene, ["item"], edges, limit=limit)
    assert log["shifts"]["item"] == pytest.approx([0, expected, 0])
    assert log["after"]["relations"][0]["passed"]
    assert log["after"]["passed"] == (expected == .048)


def test_seat_splits_batch_when_shelf_blocks_one_lift():
    scene = room(("slab", [0, -.1, 0], [4, .2, 3]),
                 ("a", [-.5, .46, 0], [.4, 1, .4]),
                 ("b", [.5, .46, 0], [.4, 1, .4]),
                 ("shelf", [-.5, 1.03, 0], [.6, .1, .6]))
    _, log = settle(scene, ["a", "b"])
    assert set(log["shifts"]) == {"b"}
    assert log["shifts"]["b"] == pytest.approx([0, .042, 0])
    assert log["after"]["collisions"] == [("a", "slab")]


def test_seat_uses_largest_lift_for_free_rigid_component():
    scene = room(("base", [0, -.1, 0], [4, .2, 4]),
                 ("a", [0, .46, 0], [.4, 1, .4]),
                 ("b", [.35, .49, 0], [.4, 1, .4]))
    edges = [dict(kind="attach", parent="a", child="b")]
    assert not settle(scene, ["a"], edges)[1]["shifts"]
    _, log = settle(scene, ["a", "b"], edges)
    for uid in ("a", "b"):
        assert log["shifts"][uid] == pytest.approx([0, .042, 0])
    assert log["after"]["collisions"] == [("b", "a")]
    assert log["after"]["relations"][0]["passed"]


def test_seat_accepts_initial_lift_at_cap():
    scene = room(("base", [0, -.1, 0], [4, .2, 4]),
                 ("item", [0, .352, 0], [.4, 1, .4]))
    _, log = settle(scene, ["item"], limit=.65)
    assert log["shifts"]["item"] == pytest.approx([0, .15, 0])
    assert log["after"]["passed"] is True


@pytest.mark.parametrize("depth, limit", [(.04, .041), (.149, .65)])
def test_seat_respects_lift_limits(depth, limit):
    scene = room(("base", [0, -.1, 0], [4, .2, 4]),
                 ("item", [0, .5-depth, 0], [.4, 1, .4]))
    _, log = settle(scene, ["item"], limit=limit)
    assert log["after"]["collisions"] and not log["shifts"]


@pytest.mark.parametrize("gap", [-.025, .05])
def test_creation_rigid_support(gap, tmp_path):
    w = World()
    for uid, y, h in [("Base", -.1, .2), ("Box", .25+gap, .5), ("Tag", .55+gap, .1)]:
        with w.group(uid):
            w.box([0, y, 0], [.6, h, .6], "334455")
    w.save(tmp_path)
    original = Scene.load(tmp_path)
    edges = [dict(kind="support", parent="Base", child="Box"),
             dict(kind="attach", parent="Box", child="Tag")]
    anchored, log = settle(original, ["Box"], edges)
    assert not log["shifts"] and not log["after"]["passed"]
    corrected, log = settle(original, ["Box", "Tag"], edges)
    assert not log["before"]["passed"] and log["after"]["passed"]
    for key in ("Box", "Tag"):
        assert np.allclose(log["shifts"][key], [0, -gap, 0])
    corrected.save(tmp_path/"fixed")
    reloaded = Scene.load(tmp_path/"fixed")
    assert inspect(reloaded, ["Box", "Tag"], edges, reference=original)["passed"]


def test_unresolvable_and_invalid_constraints():
    scene = room(("a", [0, 0, 0], [1, 1, 1]), ("b", [0, 0, 0], [1, 1, 1]))
    _, log = settle(scene, ["a"], limit=.02)
    assert not log["after"]["passed"] and not log["shifts"]
    with pytest.raises(ValueError):
        settle(scene, ["unknown"])
    with pytest.raises(ValueError):
        settle(scene, ["a"], clearance=[[[0, 0, 0], [0, -1, 1]]])
    with pytest.raises(ValueError):
        settle(scene, ["a"], limit=np.nan)
    scene.instances["b"].collision = False
    assert inspect(scene, ["a"])["passed"]


def test_no_new_damage_and_unchanged_collision_override():
    scene = room(("base", [0, -.1, 0], [2, .2, 2]),
                 ("item", [0, .25, 0], [.4, .4, .4]),
                 ("stop", [0, .018, 0], [.2, .02, .2]))
    item = scene.instances["item"]
    item.original_collision = trimesh.creation.box([.4, .4, .4])
    fixed, log = settle(scene, ["item"], [dict(kind="support", parent="base", child="item")])
    assert not log["shifts"] and not log["after"]["passed"]
    assert fixed.instances["item"].original_collision is not item.original_collision
    assert np.array_equal(item.original_collision.vertices,
                          fixed.instances["item"].original_collision.vertices)


def test_open_frame_is_not_an_obstruction():
    scene = room(("frame", [0, 0, 0], [1, 1, 1]))
    mesh = trimesh.util.concatenate([
        trimesh.creation.box([.1, 2, .2]).apply_translation([x, 1, 0])
        for x in (-.6, .6)])
    scene.instances["frame"].parts["frame"].mesh = mesh
    route = walk_clearance([[0, 1.34, -1], [0, 1.34, 1]])
    assert inspect(scene, ["frame"], clearance=route)["passed"]
    scene.instances["frame"].original_collision = trimesh.creation.box([1, 2, .2])
    assert "frame" in inspect(scene, ["frame"], clearance=route)["blocked"]
    with pytest.raises(ValueError):
        walk_clearance([])


def test_settle_separates_l_corner_cushion_along_support_and_contact_normals():
    # Cushion sits flush on seat (y=0.5) AND flush against backrest (z=0.5), so neither +Y alone
    # nor -Z alone separates it; the declared support+contact normal sum [0, +0.002, -0.002] does.
    seat = trimesh.creation.box([1.0, .5, 1.0]).apply_translation([0, .25, 0])
    back = trimesh.creation.box([1.0, .8, .2]).apply_translation([0, .9, .6])
    chair = trimesh.util.concatenate([seat, back])
    scene = room(("cushion", [0, .7, .3], [.4, .4, .4]))
    scene.add_world("chair", "chair", np.eye(4), chair, {})
    edges = [
        dict(kind="support", parent="chair", child="cushion"),
        dict(kind="contact", parent="chair", child="cushion", normal=[0, 0, -1]),
    ]
    _, log = settle(scene, ["cushion"], edges)
    assert ("chair", "cushion") in log["before"]["collisions"]
    assert log["after"]["passed"]
    assert log["after"]["collisions"] == []
    assert log["shifts"]["cushion"] == pytest.approx([0, .002, -.002], abs=1e-5)

    # A cushion supporting a locked dependent must NOT be corner-nudged out from under it.
    s2 = room(("cushion", [0, .7, .3], [.4, .4, .4]), ("locked", [0, .953, .3], [.12, .1, .12]))
    s2.add_world("chair", "chair", np.eye(4), chair, {})
    edges2 = [*edges, dict(kind="support", parent="cushion", child="locked")]
    _, log2 = settle(s2, ["cushion"], edges2)
    assert log2["shifts"] == {}

    # Cumulative corner nudge + horizontal separation must never exceed per-axis limit.
    s3 = room(("A", [-.198, 0, -.11], [.2, .2, .2]),
              ("B", [0, 0, 0], [.2, .2, .2]),
              ("C", [-.194, 0, .11], [.2, .2, .2]))
    _, log3 = settle(s3, ["B"], [dict(kind="contact", parent="A", child="B", normal=[1, 0, 0])], limit=.005)
    for shift in log3["shifts"].values():
        assert all(abs(v) <= .005 + 1e-9 for v in shift)


@pytest.mark.parametrize("unindexed", [(), (1, 2), (1,), (2,)],
                         ids=["indexed", "unindexed", "lower-unindexed", "upper-unindexed"])
def test_abutting_overhead_masonry_does_not_enclose_hearth_stove(unindexed):
    # GLB chart splits hide the original indices. The two upper courses share
    # an entire cap, including its perimeter and triangulation diagonal.
    scene = room(("HearthStove", [0, .502013, 0], [.6, 1, .6]))
    blocks = [trimesh.creation.box([2, h, 1]).apply_translation([0, y, 0])
              for y, h in [(-.1, .2), (1.75, .5), (2.371, .742)]]
    for index in unindexed:
        blocks[index].unmerge_vertices()
    masonry = trimesh.util.concatenate(blocks)
    triangles, labels = _support_triangles(masonry, np.eye(3))
    assert len(triangles) == len(labels) == 36 and not labels.any()
    scene.add_world("Fireplace", "Fireplace", np.eye(4), masonry, {})
    edge = dict(kind="support", parent="Fireplace", child="HearthStove")
    row, = check(scene, [edge])["rows"]
    assert row["gap_m"] == pytest.approx(.002013, abs=1e-7)
    assert row["passed"] and row["stable"]


def _block(size, center):
    return trimesh.creation.box(size).apply_translation(center)


def _stem_and_canopy(offset=0., trim_y=None):
    parts = [_block([.02, .16, .02], [0, .08, 0]),
             _block([.16, .08, .12], [offset, .20, 0])]
    if trim_y is not None:
        # A thin branch extends well beyond the canopy, shifting the AABB.
        start = .01 if trim_y < .16 else .08
        parts.append(_block([.24, .002, .003], [start + .12, trim_y, 0]))
    return trimesh.util.concatenate(parts)


def _assert_stability(deck, child, expected):
    gap, _, stable, count = _surface(deck, child, [0, 1, 0])
    assert gap == pytest.approx(0, abs=1e-9) and count >= 3
    assert stable is expected


@pytest.mark.parametrize("trim_y", [.035, .060, .2])
@pytest.mark.parametrize("subdivide", [False, True])
def test_light_trim_does_not_tip_balanced_canopy(trim_y, subdivide):
    deck = _block([.2, .1, .2], [0, -.05, 0])
    child = _stem_and_canopy(trim_y=trim_y)
    assert child.bounds[:, 0].mean() > .01
    _assert_stability(deck, child.subdivide() if subdivide else child, True)


@pytest.mark.parametrize("angle", [0, 37, 45, 90])
@pytest.mark.parametrize("shift", [(0, 0, 0), (3.25, -.7, -1.6)])
@pytest.mark.parametrize("offset, expected", [(0, True), (.06, False)])
def test_stability_under_world_transforms(angle, shift, offset, expected):
    deck = _block([.24, .1, .18], [0, -.05, 0])
    child = _stem_and_canopy(offset=offset, trim_y=.035)
    pose = trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0])
    pose[:3, 3] = shift
    _assert_stability(deck.apply_transform(pose), child.apply_transform(pose), expected)


@pytest.mark.parametrize("shape", ["wide", "disconnected", "concave"])
def test_deck_outside_contact_patch_cannot_support_cantilever(shape):
    if shape == "wide":
        deck = _block([4, .1, 4], [0, -.05, 0])
    else:
        parts = [_block([.06, .1, .24], [x, -.05, 0]) for x in (0, .18)]
        if shape == "concave":
            parts.append(_block([.12, .1, .04], [.09, -.05, .10]))
        deck = trimesh.util.concatenate(parts)
    _assert_stability(deck, _stem_and_canopy(offset=.06), False)


def test_overhanging_box_is_unstable():
    scene = room(("table", [0, -.05, 0], [1, .1, 1]),
                 ("box", [.52, .1, 0], [.2, .2, .2]))
    row, = check(scene, [dict(kind="support", parent="table", child="box")])["rows"]
    assert row["patch"] >= 3 and not row["stable"] and not row["passed"]


@pytest.mark.parametrize("overhang, expected", [(.0005, True), (.0008, False)])
def test_stability_tolerance_from_sampled_hull(overhang, expected):
    # The outermost grid center is about 0.39 mm inside the table edge.
    table = _block([.2, .1, .2], [-.1, -.05, 0])
    box = _block([.2, .2, .2], [overhang, .1, 0])
    _assert_stability(table, box, expected)


def test_wire_frame_centers_bounds_but_cannot_balance_heavy_block():
    deck = _block([.4, .1, .4], [0, -.05, 0])
    frame = [_block([.12, .002, .002], [-.08, y, 0]) for y in (.17, .23)]
    frame.append(_block([.002, .058, .002], [-.139, .20, 0]))
    child = trimesh.util.concatenate([_stem_and_canopy(offset=.06), *frame])
    np.testing.assert_allclose(child.bounds[:, [0, 2]].mean(0), 0, atol=1e-12)
    _assert_stability(deck, child, False)


@pytest.mark.parametrize("split, inverted", [(True, False), (False, True), (True, True)])
def test_closed_shells_contribute_absolute_volume(split, inverted):
    from scenon.core.layout import _center_of_mass

    large = _block([2, 2, 2], [0, 0, 0])
    small = _block([1, 1, 1], [9, 3, -9])
    if inverted:
        small.invert()
    mesh = trimesh.util.concatenate([large, small])
    if split:
        mesh.unmerge_vertices()
        assert not mesh.is_watertight
    vertices, faces = mesh.vertices.copy(), mesh.faces.copy()
    # Masses are 8 and 1. Project onto the Z, X axes.
    np.testing.assert_allclose(_center_of_mass(mesh, np.eye(3)[[2, 0, 1]]), [-1, 1])
    np.testing.assert_array_equal(mesh.vertices, vertices)
    np.testing.assert_array_equal(mesh.faces, faces)


def test_open_component_switches_entire_mesh_to_area_weighting():
    from scenon.core.layout import _center_of_mass

    cube = _block([2, 2, 2], [0, 0, 0])
    sheet = trimesh.Trimesh([[9, 0, 1], [9, 3, 1], [9, 0, 5]], [[0, 1, 2]], process=False)
    # The sheet has area 6 and centroid (9, 1, 7/3). The cube has area 24.
    for part in (sheet, sheet.subdivide()):
        mesh = trimesh.util.concatenate([cube, part])
        np.testing.assert_allclose(_center_of_mass(mesh, np.eye(3)), [1.8, .2])


def test_center_of_mass_degenerate_and_missing_geometry():
    from scenon.core.layout import _center_of_mass

    line = trimesh.Trimesh([[0, 0, 0], [1, 2, 0], [4, 8, 0]], [[0, 1, 2]], process=False)
    np.testing.assert_allclose(_center_of_mass(line, np.eye(3)), [2, 4])
    assert _center_of_mass(trimesh.Trimesh(), np.eye(3)) is None
    assert _center_of_mass(trimesh.Trimesh(line.vertices, [], process=False), np.eye(3)) is None
    line.vertices[0, 0] = np.nan
    assert _center_of_mass(line, np.eye(3)) is None


def test_suspended_foot_counts_toward_patch_but_cannot_prevent_tipping():
    deck = _block([.4, .1, .4], [0, -.05, 0])
    child = trimesh.util.concatenate([
        _block([.02, .16, .02], [0, .08, 0]),
        _block([.02, .153, .02], [.12, .0835, 0]),
        _block([.16, .08, .12], [.06, .20, 0]),
    ])
    patch = []
    gap, _, stable, count = _surface(deck, child, [0, 1, 0], patch_out=patch)
    assert gap == pytest.approx(0, abs=1e-9)
    assert count == len(patch)
    assert min(p[0] for p in patch) < .01 and max(p[0] for p in patch) > .11
    assert not stable


@pytest.mark.parametrize("dx", range(9))
def test_tiny_closed_shells_keep_volume_weighting_at_world_offsets(dx):
    from scenon.core.layout import _center_of_mass

    small = _block([.0001] * 3, [dx, 0, 0])
    large = _block([.0002] * 3, [dx + .009, 0, 0])
    mesh = trimesh.util.concatenate([small, large])
    # The 1:8 volume ratio puts the center 8 mm from the smaller cube.
    np.testing.assert_allclose(_center_of_mass(mesh, np.eye(3)), [dx + .008, 0],
                               rtol=0, atol=1e-12)


def test_reversed_face_is_repaired_for_mass_without_changing_input(monkeypatch):
    import sys
    from scenon.core.layout import _center_of_mass

    monkeypatch.setitem(sys.modules, "networkx", None)
    large = _block([2, 2, 2], [0, 0, 0])
    small = _block([1, 1, 1], [9, 0, 0])
    small.faces[0] = small.faces[0, ::-1]
    mesh = trimesh.util.concatenate([large, small])
    assert mesh.is_watertight and not mesh.is_winding_consistent
    faces = mesh.faces.copy()
    np.testing.assert_allclose(_center_of_mass(mesh, np.eye(3)), [1, 0])
    np.testing.assert_array_equal(mesh.faces, faces)


@pytest.mark.parametrize("angle", [0, 10, 14, 15, 16, 20, 30, 37, 45])
@pytest.mark.parametrize("offset, expected", [(.006, True), (.012, False)])
def test_narrow_stem_under_wide_canopy(angle, offset, expected):
    scene = room(("deck", [0, -.05, 0], [2, .1, 2]))
    child = trimesh.util.concatenate([
        _block([.02, .16, .02], [0, .08, 0]),
        _block([1.2, .08, 1.2], [offset, .20, 0]),
    ])
    pose = trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0])
    scene.add_world("canopy", "canopy", pose, child, {})
    row, = check(scene, [dict(kind="support", parent="deck", child="canopy")])["rows"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)
    assert row["patch"] >= 3
    assert row["stable"] is expected and row["passed"] is expected


@pytest.mark.parametrize("angle", [0, 15, 30, 44, 45])
def test_two_narrow_grounded_feet_stay_stable_at_45_deg(angle):
    scene = room(("deck", [0, -.05, 0], [3, .1, 3]))
    child = trimesh.util.concatenate([
        _block([.016, .16, .016], [-.16, .08, 0]),
        _block([.016, .16, .016], [.15, .08, 0]),
        _block([.06, .153, .06], [0, .0835, 0]),
        _block([1.2, .08, 1.2], [0, .20, 0]),
    ])
    pose = trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0])
    scene.add_world("canopy", "canopy", pose, child, {})
    row, = check(scene, [dict(kind="support", parent="deck", child="canopy")])["rows"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)
    assert row["stable"] and row["passed"]


@pytest.mark.parametrize("angle", [0, 15, 30, 45])
@pytest.mark.parametrize("width, foot", [(1.2, .016), (1.6, .02)])
def test_hovering_center_foot_cannot_hide_narrow_grounded_foot(angle, width, foot):
    scene = room(("deck", [0, -.05, 0], [3, .1, 3]))
    child = trimesh.util.concatenate([
        _block([foot, .16, foot], [.15, .08, 0]),
        _block([.06, .153, .06], [0, .0835, 0]),
        _block([width, .08, width], [0, .20, 0]),
    ])
    pose = trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0])
    scene.add_world("canopy", "canopy", pose, child, {})
    row, = check(scene, [dict(kind="support", parent="deck", child="canopy")])["rows"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-9)
    assert not row["stable"]
    assert not row["passed"]


@pytest.mark.parametrize("angle", [0, 44, 44.5, 45, 45.5, 46, 90])
@pytest.mark.parametrize("step_h, plat_w, glb_roundtrip", [
    (.01, .06, False),
    (.05, .016, True),
    (.051, .016, False),
    (.10, .016, False),
    (.152, .016, True),
    (.152, .20, False),
    (.159, .016, True),
])
def test_stepped_deck_narrow_grounded_foot_rejects_hovering_center_foot(angle, step_h, plat_w, glb_roundtrip):
    import io
    parent = trimesh.util.concatenate([
        _block([3, .1, 3], [0, -.05, 0]),
        _block([plat_w, step_h, plat_w], [.15, step_h / 2, 0]),
    ])
    foot_h = .16 - step_h
    child = trimesh.util.concatenate([
        _block([.016, foot_h, .016], [.15, step_h + foot_h / 2, 0]),
        _block([.06, .153, .06], [0, .0835, 0]),
        _block([1.2, .08, 1.2], [0, .20, 0]),
    ])
    if glb_roundtrip:
        parent = trimesh.load(io.BytesIO(parent.export(file_type="glb")), file_type="glb", force="mesh", process=False)
        child = trimesh.load(io.BytesIO(child.export(file_type="glb")), file_type="glb", force="mesh", process=False)
    pose = trimesh.transformations.rotation_matrix(np.radians(angle), [0, 1, 0])
    scene = Scene()
    scene.add_world("parent", "parent", pose, parent, {})
    scene.add_world("child", "child", pose, child, {})
    row, = check(scene, [dict(kind="support", parent="parent", child="child")])["rows"]
    assert row["gap_m"] == pytest.approx(0, abs=1e-5 if glb_roundtrip else 1e-9)
    assert not row["stable"]
    assert not row["passed"]
