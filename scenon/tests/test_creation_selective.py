import numpy as np
import pytest

from scenon.core.scene import Scene
from scenon.creation.construct import World
from scenon.creation.selective import groups, prepare, select


@pytest.fixture
def setup(tmp_path):
    w = World()
    for uid, pos in (("Desk", (0, .4, 0)), ("A", (-.25, .85, 0)),
                     ("B", (.25, .85, 0)), ("Cap", (-.25, .95, 0)), ("C", (2, .05, 0))):
        with w.group(uid):
            w.box(pos, [1, .8, 1] if uid == "Desk" else [.1]*3, "5f9393")
    w.save(tmp_path)
    edges = [dict(kind="attach", parent="A", child="Cap")]
    edges.extend(dict(kind="support", parent="Desk", child=k) for k in ("A", "B"))
    return Scene.load(tmp_path), edges


def x(s, uid):
    return s.instances[uid].transform[0, 3]


def test_coupling(setup):
    scene, edges = setup
    assert groups(scene, edges, ["Cap", "B"]) == [["A", "Cap"], ["B"]]
    assert groups(scene, edges[::-1], ["B", "Desk", "Cap"]) == [["A", "B", "Cap", "Desk"]]
    assert prepare(scene, edges, {"Cap": [1, 2, 0]}) == [{"A": [1, 0, 0], "Cap": [1, 0, 0]}]


def test_retention_and_control(setup):
    scene, edges = setup
    moves = {k: [.1, 0, 0] for k in ("C", "B", "Cap")}
    def review(trial, step):
        assert x(trial, "A") == pytest.approx(.1)
        assert x(trial, "Cap") == pytest.approx(.1)
        if "B" in step["requested"]:
            return ["blocked"]
        assert x(trial, "B") == 0
        return []
    final, log = select(scene, edges, moves, review)
    assert [s["accepted"] for s in log] == [True, False, True]
    assert x(final, "C") == pytest.approx(.1) and x(scene, "C") == 0
    control, rows = select(scene, edges, moves, review, batch=True)
    assert len(rows) == 1 and x(control, "C") == 0


def test_local_backoff_and_conflict(setup):
    scene, edges = setup
    final, log = select(scene, edges, {"A": [-.6, 0, 0], "C": [1, 0, 0]}, lambda *_: [])
    assert 0 < log[0]["fraction"] < 1 and x(final, "C") == 1
    final, log = select(scene, edges, {"A": [.2, 0, 0], "Cap": [.1, 0, 0]}, None)
    assert not log[0]["accepted"] and x(final, "A") == 0


def test_errors_and_isolation(setup):
    scene, edges = setup
    for moves in ({"Z": [1, 0, 0]}, {"B": [np.nan, 0, 0]}, {"C": [1]}):
        with pytest.raises(ValueError):
            select(scene, edges, moves, None)
    with pytest.raises(ValueError):
        select(scene, edges, {"C": [1, 0, 0]}, lambda *_: None)
    def mutate(trial, step):
        trial.instances["A"].transform[0, 3] = 1
        return []
    final, _ = select(scene, edges, {"C": [1, 0, 0]}, mutate)
    assert x(final, "A") == x(scene, "A") == 0
    assert select(scene, edges, {}, None)[1] == []


def test_cannot_silently_discard_rigid_member(setup):
    scene, edges = setup
    edges.append(dict(kind="attach", parent="Cap", child="C"))
    moves = {"C": [.1, 0, 0], "B": [.1, 0, 0]}
    assert groups(scene, edges, moves) == [["A", "C", "Cap"], ["B"]]
    result, steps = select(scene, edges, moves, lambda _, row: ["occluded"] if "C" in row["requested"] else [])
    assert set(steps[0]["applied"]) == {"C", "Cap", "A"}
    assert x(result, "C") == x(result, "Cap") == x(result, "A") == 0
    assert x(result, "B") == pytest.approx(.1)


def test_later_review_sees_earlier_success(setup):
    scene, edges = setup
    def review(trial, step):
        if step["index"] == 2 and x(trial, "A") > .05:
            return ["joint change blocks the camera"]
        return []
    final, steps = select(scene, edges, {"B": [.2, 0, 0], "A": [.1, 0, 0]}, review)
    assert x(final, "A") == pytest.approx(.1) and x(final, "B") == 0
    assert steps[1]["reasons"] == ["joint change blocks the camera"]


def test_zero_motion_and_invalid_source(setup):
    scene, edges = setup
    _, steps = select(scene, edges, {"Cap": [0, .2, 0]}, None)
    assert not steps[0]["accepted"] and not steps[0]["applied"]
    scene.instances["B"].transform[1, 3] += .1
    with pytest.raises(ValueError, match="invalid baseline"):
        select(scene, edges, {"C": [1, 0, 0]}, None)
