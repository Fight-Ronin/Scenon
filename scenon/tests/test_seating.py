"""Local support faces, rigid loads and conservative seating guards."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh as tm

from scenon.create.bind import sanitize_uid
from scenon.create.seating import _penetration_pairs, _support_heights, seat_shallow_floor_dips
from scenon.tests.test_batch_author import _compile_seating


def _box(low, high, radius=.2, x=0., z=0.):
    return tm.creation.box(bounds=[[x-radius, low, z-radius], [x+radius, high, z+radius]])


def _edge(parent, child, kind="support", **kw):
    return dict(kind=kind, parent=parent, child=child, **kw)


def _seat(meshes, relations, *, observation=None, spec=None, ghosts=()):
    meshes = {"Floor": _box(-.2, 0., 4.), **meshes}
    instances = {u: SimpleNamespace(world_mesh=lambda m=m: m, collision=u not in ghosts)
                 for u, m in meshes.items()}
    if spec is None:
        spec = dict(groups=[dict(uid=u, at=[0., 0., 0.]) for u in meshes])
    original = deepcopy(spec)
    scene = SimpleNamespace(instances=instances)
    result, lifts = seat_shallow_floor_dips(spec, scene, observation or {}, dict(relations=relations))
    assert spec == original
    for group, old in zip(result["groups"], original["groups"], strict=True):
        uid = sanitize_uid(group["uid"])
        if uid in lifts:
            assert group["at"] == [0., lifts[uid], 0.]
        else:
            assert group == old
    return lifts


@pytest.mark.parametrize("parent", ["Fireplace", "WallNorth"])
def test_multilevel_hearth_keeps_chimney_fixed(parent):
    hearth = _box(0., .16, .8)
    chimney = _box(.16, 2.5, .25, z=-.54)
    mantel = _box(1.43, 1.55, .6)
    masonry = tm.util.concatenate([hearth, chimney, mantel])
    vertices = masonry.vertices.copy()
    stove = _box(.16 - .00616, 1.1)
    assert _penetration_pairs(parent, masonry, "Stove", stove)
    lifts = _seat({parent: masonry, "Stove": stove}, [_edge(parent, "Stove")])
    assert lifts == pytest.approx({"Stove": .00666})
    np.testing.assert_array_equal(masonry.vertices, vertices)
    raised = stove.copy().apply_translation([0., lifts["Stove"], 0.])
    assert raised.bounds[0, 1] == pytest.approx(.1605)
    assert not _penetration_pairs(parent, masonry, "Stove", raised)
    assert _seat({parent: masonry, "Stove": raised}, [_edge(parent, "Stove")]) == {}


def test_compiled_hearth_rebuild_is_stable(tmp_path):
    hearth = dict(uid="Hearth", at=[0., 0., 0.], parts=[
        dict(op="box", at=[0., .08, 0.], size=[1.6, .16, 1.6]),
        dict(op="box", at=[0., 1.33, -.55], size=[1.2, 2.34, .4])])
    stove = dict(uid="Stove", at=[0., .55384, 0.], parts=[dict(op="box", size=[.4, .8, .4])])
    scene, lifts = _compile_seating(tmp_path, [hearth, stove], [_edge("Hearth", "Stove")])
    assert lifts == pytest.approx({"Stove": .00666}, abs=1e-6)
    base, load = (scene.instances[u].world_mesh() for u in ("Hearth", "Stove"))
    assert load.bounds[0, 1] == pytest.approx(.1605, abs=1e-6)
    assert not _penetration_pairs("Hearth", base, "Stove", load)


@pytest.mark.parametrize("floor_dip", [0., .012])
def test_table_lamp_moves_nested_load_and_reverse_attachment(floor_dip):
    meshes = dict(Table=_box(-floor_dip, .8, .6), Reading_Lamp=_box(.795, 1.2),
                  Cap=_box(1.2, 1.25, .12), Trim=_box(1.25, 1.29, .08),
                  Twin=_box(.8, 1., .08, x=.4))
    edges = [_edge("Floor", "Table"), _edge("Table", "Reading_Lamp"), _edge("Table", "Twin"),
             _edge("Reading_Lamp", "Cap"), _edge("Trim", "Cap", "attach")]
    lifts = _seat(meshes, edges)
    base = floor_dip + .0005 if floor_dip else 0.
    expected = dict.fromkeys(["Reading_Lamp", "Cap", "Trim"], base + .0055)
    if base:
        expected.update(Table=base, Twin=base)
    assert lifts == pytest.approx(expected)
    assert meshes["Reading_Lamp"].bounds[0, 1] + lifts["Reading_Lamp"] == pytest.approx(.8005 + base)


@pytest.mark.parametrize("reverse", [False, True])
def test_stacked_loads_retry_blocked_lift(reverse):
    # The upper load overhangs its own support and initially blocks the lower one.
    meshes = dict(Base=_box(0., .8), Lower=_box(.795, 1.1),
                  Shelf=_box(0., 1.107, .1, x=.4), Upper=_box(1.102, 1.3, .25, x=.2))
    edges = [_edge("Base", "Lower"), _edge("Shelf", "Upper")]
    lifts = _seat(meshes, edges[::-1] if reverse else edges)
    assert lifts == pytest.approx(dict(Lower=.0055, Upper=.0055))


@pytest.mark.parametrize("dip", [.035, .02002, .0004, 0., -.0005])
def test_deep_boundary_or_floating_load_stays_put(dip):
    meshes = dict(Table=_box(0., .8, .6), Lamp=_box(.8-dip, 1.1))
    assert _seat(meshes, [_edge("Table", "Lamp")]) == {}


def test_dip_at_limit_and_raw_uid():
    spec = dict(groups=[dict(uid=u, at=[0., 0., 0.]) for u in ("Table", "Red Lamp")])
    meshes = dict(Table=_box(0., .8, .6), Red_Lamp=_box(.78, 1.1))
    assert _seat(meshes, [_edge("Table", "Red Lamp")], spec=spec) == pytest.approx({"Red_Lamp": .0205})


@pytest.mark.parametrize("block", ["ceiling", "overhang", "beam", "side"])
def test_insufficient_clearance_or_remaining_parent_penetration(block):
    table = _box(0., .8, .6)
    meshes = dict(Table=table, Lamp=_box(.795, 1.1))
    observation = {}
    if block == "ceiling":
        observation = dict(has_ceiling=True, ceiling_y=1.11)
    elif block == "overhang":
        meshes["Table"] = tm.util.concatenate([table, _box(1.102, 1.3)])
    elif block == "beam":
        meshes["Beam"] = _box(1.102, 1.3)
    else:
        meshes["Table"] = tm.util.concatenate([table, _box(.8, 1.6, .1, x=.28)])
    assert _seat(meshes, [_edge("Table", "Lamp")], observation=observation) == {}


def test_footprint_over_void_requires_real_intersection():
    table = _box(0., .8, .1)
    lamp = tm.util.concatenate([_box(.795, 1.1, .08, x=x) for x in (-.3, .3)])
    assert _support_heights(table, lamp) == []
    assert _seat(dict(Table=table, Lamp=lamp), [_edge("Table", "Lamp")]) == {}


@pytest.mark.parametrize("top", [.805, .810])
def test_raised_patch_between_feet_is_not_support(top):
    table = tm.util.concatenate([_box(0., .8, .6), _box(.8, top, .1)])
    lamp = tm.util.concatenate([_box(.795, 1.1, .08, x=x) for x in (-.3, .3)])
    assert _support_heights(table, lamp) == pytest.approx([.8])
    assert _seat(dict(Table=table, Lamp=lamp), [_edge("Table", "Lamp")]) == pytest.approx({"Lamp": .0055})


def test_lower_deck_cannot_leave_a_foot_inside_a_step():
    table = tm.util.concatenate([_box(0., .8, .6), _box(.8, .805, .1, x=.3)])
    lamp = tm.util.concatenate([_box(.795, 1.1, .08, x=x) for x in (-.3, .3)])
    assert _support_heights(table, lamp) == pytest.approx([.8, .805])
    assert _seat(dict(Table=table, Lamp=lamp), [_edge("Table", "Lamp")]) == pytest.approx({"Lamp": .0105})


def test_clip_triangle_rejects_empty_corner_and_interpolates_height():
    face = tm.Trimesh([[0., .8, 0.], [0., .8, 1.], [1., .82, 0.]], [[0, 1, 2]], process=False)
    assert _support_heights(face, _box(.798, 1., .05, x=.8, z=.8)) == []
    assert max(_support_heights(face, _box(.798, 1., .05, x=.2, z=.2))) == pytest.approx(.805)


@pytest.mark.parametrize("edge", [_edge("Lamp", "Table", "attach"), _edge("Lamp", "Table"),
                                  _edge("Wall North", "Lamp", "attach"), _edge("Lamp", "Ceiling"),
                                  _edge("Lamp", "Missing", "attach"), _edge("Missing", "Lamp"),
                                  _edge("Lamp", "Other", "contact"),
                                  _edge("Other", "Lamp", "contact", normal=[0, 1, 0])])
def test_pinned_or_crossing_load_cannot_move(edge):
    meshes = dict(Table=_box(0., .8, .6), Lamp=_box(.795, 1.1), Other=_box(.9, 1., x=1.),
                  Ceiling=_box(2., 2.2, 2.))
    assert _seat(meshes, [_edge("Table", "Lamp"), edge]) == {}


@pytest.mark.parametrize("bad", ["missing", "pose", "ghost_parent", "ghost_child"])
def test_requires_valid_assembly_and_solid_endpoints(bad):
    meshes = dict(Table=_box(0., .8, .6), Lamp=_box(.795, 1.1), Cap=_box(1.1, 1.2))
    groups = [dict(uid=u, at=[0., 0., 0.]) for u in meshes]
    if bad == "missing":
        groups.pop()
    if bad == "pose":
        groups[-1]["at"] = [0., None, 0.]
    ghosts = {"ghost_parent": ["Table"], "ghost_child": ["Lamp"]}.get(bad, [])
    assert _seat(meshes, [_edge("Table", "Lamp"), _edge("Lamp", "Cap")],
                 spec=dict(groups=groups), ghosts=ghosts) == {}


@pytest.mark.parametrize("top,allowed", [(.797, True), (.79, False)])
def test_other_support_must_stay_in_range(top, allowed):
    meshes = dict(Left=_box(0., .8, .15, x=-.2), Right=_box(0., top, .15, x=.2),
                  Tray=_box(.795, .88, .4))
    lifts = _seat(meshes, [_edge("Left", "Tray"), _edge("Right", "Tray")])
    assert lifts == pytest.approx({"Tray": .0055} if allowed else {})


def test_other_collider_cannot_gain_a_new_penetrating_component():
    pillar = _box(.9, 1.4, .1, x=.28)
    beam = _box(1.102, 1.2)
    meshes = dict(Table=_box(0., .8, .6), Lamp=_box(.795, 1.1), Frame=pillar)
    edges = [_edge("Table", "Lamp")]
    assert _seat(meshes, edges) == pytest.approx({"Lamp": .0055})
    meshes["Frame"] = tm.util.concatenate([pillar, beam])
    assert _seat(meshes, edges) == {}


@pytest.mark.parametrize("parent,base", [("Floor", -.005), ("Table", .795)])
def test_lift_rejects_contained_thin_solid_but_allows_boundary_touch(parent, base):
    meshes = dict(Lamp=_box(base, 1.1), Beam=_box(1.102, 1.10208, .1))
    if parent == "Table":
        meshes["Table"] = _box(0., .8, .6)
    edges = [_edge(parent, "Lamp")]
    original = meshes["Lamp"].vertices.copy()
    assert _seat(meshes, edges) == {}
    np.testing.assert_array_equal(meshes["Lamp"].vertices, original)
    meshes["Beam"] = _box(1.1 + .0055, 1.2, .1)
    assert _seat(meshes, edges) == pytest.approx({"Lamp": .0055})


@pytest.mark.parametrize("edge", [_edge("Lamp", "Missing", "attach"), _edge("Missing", "Lamp"),
                                  _edge("Lamp", "Missing", "contact", normal=[0, 1, 0])])
def test_unresolved_relation_pins_floor_dip(edge):
    meshes = dict(Lamp=_box(-.005, 1.1))
    assert _seat(meshes, [_edge("Floor", "Lamp"), edge]) == {}


def test_floor_and_fitted_carpet():
    meshes = dict(Floor=_box(-.2, -.01, 3.), Mat=_box(-.01, 0., .6),
                  Chair=_box(-.005, 1.), Stool=_box(-.018, .7, x=1.))
    lifts = _seat(meshes, [_edge("Mat", "Chair"), _edge("Floor", "Stool")])
    assert lifts == pytest.approx(dict(Chair=.0055, Stool=.0085))
