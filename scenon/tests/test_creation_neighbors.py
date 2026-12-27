from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip("manifold3d")
from scenon.core.scene import Scene
from scenon.creation.construct import World
from scenon.creation.neighbors import inspect
from scenon.creation.selective import select


@pytest.fixture
def room(tmp_path):
    w = World()
    with w.group("A"):
        w.box((0, .45, 0), (1, .1, 1), "443322")
        for x in [-.43, .43]:
            w.box((x, .2, 0), (.09, .4, .12), "443322")
    with w.group("B"):
        w.box((0, .6, 0), (.3, .2, .3), "ffbb33")
    with w.group("C"):
        w.box((0, .2, 0), (.2, .1, .2), "aa8822")
    with w.group("D"):
        w.box((1, .58, 0), (.1, .6, 1), "bb55ff")
    w.save(tmp_path)
    return Scene.load(tmp_path)


def shift(s, uid, v):
    t = deepcopy(s)
    t.instances[uid].transform[:3, 3] += v
    return t


def test_support_and_bridge(room):
    assert inspect(room, shift(room, "B", [.22, 0, 0]))["passed"]
    assert inspect(room, shift(room, "C", [.2, 0, 0]))["passed"]
    slide = inspect(room, shift(room, "B", [.55, 0, 0]))
    assert not slide["passed"] and "lost support" in slide["rows"][0]["reasons"]
    lift = inspect(room, shift(room, "B", [0, .06, 0]))
    assert "lost contact" in lift["rows"][0]["reasons"]


def test_destination_and_containment(room):
    # C is inside the table bounds but outside its actual solid.
    trial = shift(room, "C", [.4, 0, 0])
    assert not inspect(room, trial)["passed"]
    assert not inspect(room, shift(room, "B", [.86, 0, 0]))["passed"]
    embedded = shift(room, "B", [0, -.035, 0])
    assert not inspect(embedded, shift(embedded, "B", [0, -.02, 0]))["passed"]
    assert inspect(embedded, room)["passed"]


def test_backoff_and_carried_contact(room):
    motion = {"B": [0, -.025, 0]}
    plain, _ = select(room, [], motion, lambda *_: [])
    assert not inspect(room, plain)["passed"]
    safe, steps = select(room, [], motion, lambda *_: [], neighbors=True)
    assert 0 < steps[0]["fraction"] < 1
    assert inspect(room, safe)["passed"]
    for k in ["A","B","C","D"]:
        room.instances[k].transform[:3,3] += [0, 0, .01]
    both = shift(shift(room, "B", [0, .1, 0]), "A", [0, .1, 0])
    assert not any(r["pair"] == ["A","B"] for r in inspect(room, both)["rows"])


def test_wall_and_unknown_geometry(room):
    close = shift(room, "B", [.8, 0, 0])
    assert not inspect(close, shift(close, "B", [-.04, 0, 0]))["passed"]
    assert inspect(close, shift(close, "B", [0, 0, .04]))["passed"]
    mesh = next(iter(room.instances["B"].parts.values())).mesh
    mesh.update_faces(np.arange(len(mesh.faces)-1))
    assert "unverified solid" in inspect(room, shift(room, "B", [.1, 0, 0]))["rows"][0]["reasons"]
    with pytest.raises(ValueError):
        inspect(room, Scene())
