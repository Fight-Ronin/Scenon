"""Scenon 8.0.3 tests: 4 fault-injection cases (missing, overlap, lock-coupling, blocked), resume & Review.html."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import trimesh

from scenon.core.json_io import read, write
from scenon.core.layout import settle
from scenon.core.scene import Scene
from scenon.create.compile import check_walk_corridor, compile_spec
from scenon.create.frame import evaluation_partition
from scenon.create.refine import (
    _critique_prompt,
    _try_deterministic_settle,
    apply_spec_edit,
    check_edit_permission,
    diagnose,
    engineering_acceptance,
    locked_dependency_chain,
    r0_fingerprint,
    refine_scene,
)
from scenon.create.refine_gates import _failed_relation_details
from scenon.creation.observe import Capture
from scenon.delivery.review import review
from scenon.tests.test_create import _make_synthetic_capture


@pytest.mark.parametrize("flag", ["probe_ok", "route_reachable", "walk_reachable"])
def test_acceptance_checks_explicit_gate_failures_even_with_zero_count(flag):
    final = dict(hard_failures=0, passed_hard=True)
    summary = dict(final_hard_failures=0, final_diagnosis=final)
    (summary if flag == "walk_reachable" else final)[flag] = False
    result = engineering_acceptance(summary)
    assert result["engineering_passed"] is False and result["reason"]


def _base_obs():
    return {
        "floor_bounds": [-2.5, 2.5, -2.5, 2.5],
        "ceiling_y": 2.6,
        "has_ceiling": True,
        "geometry_sample_frames": [],
        "key_views": [{"frame": 0, "eye": [0, 1.5, 2.0], "at": [0, 0.7, -0.5], "up": [0, 1, 0], "fov": 60}],
        "partition": {"fit": [], "guard": [], "test": []},
    }


def _anime_room_spec(extra_groups=()):
    return {
        "groups": [
            {
                "uid": "Floor",
                "at": [0, 0, 0],
                "parts": [{"op": "box", "at": [0, -0.1, 0], "size": [5.0, 0.2, 5.0], "color": "#c8b89d", "family": "wood"}],
            },
            {
                "uid": "Cabinet",
                "at": [1.2, 0, -0.8],
                "parts": [{"op": "box", "at": [0, 0.45, 0], "size": [0.8, 0.9, 0.5], "color": "#8f6542", "family": "wood"}],
            },
            *extra_groups,
        ],
        "lighting": {"sun": [-35, 40, 0], "sun_energy": 1.3, "lights": []},
    }


def _world_room_spec(extra_assets=None, extra_instances=(), items=()):
    assets = {
        "FloorSlab": {"parts": [{"op": "box", "color": "#c8b89d", "size": [5.0, 0.2, 5.0], "at": [0, -0.1, 0]}]},
        "CabAsset": {"pitch": 0.04, "parts": [{"op": "box", "color": "#8f6542", "size": [0.8, 0.9, 0.5], "at": [0, 0.45, 0]}]},
        **(extra_assets or {}),
    }
    instances = [
        {"id": "Floor", "asset": "FloorSlab", "at": [0, 0, 0], "yaw": 0},
        {"id": "Cabinet", "asset": "CabAsset", "at": [1.2, 0, -0.8], "yaw": 0},
        *extra_instances,
    ]
    return {
        "room": {"assets": assets, "instances": instances},
        "rig": {"lights": [["Key", [0, 2.2, 0.5], "fff2dc", 4.0, 7.0, True, 0.35]]},
        "items": list(items) or ["Cabinet"],
        "guide": [[t * 2.5, -0.5, 1.5, 1.5 - 0.1 * t, 0, 0.8, -0.8, 60] for t in range(8)]
        + [[20.0, -0.5, 1.5, 1.5, 0, 0.8, -0.8, 60]],
    }


@pytest.mark.parametrize("style", ["toon", "lowpoly"])
def test_fault_1_missing_object_restored_by_agent(tmp_path, style):
    """Fault 1 (漏件): Missing bound object is diagnosed, restored via Agent upsert, rebuilt and accepted."""
    obs = _base_obs()
    binding = {
        "intent": "Keep cabinet fixed, red box movable.",
        "style": style,
        "objects": [
            {"uid": "Cabinet", "role": "locked", "origin": "observed", "evidence": ["f000"],
             "anchor_xyz": [1.2, 0.45, -0.8], "base_y": 0.0, "span_xyz": [0.8, 0.9, 0.5]},
            {"uid": "RedBox", "role": "editable", "origin": "observed", "evidence": ["f000"],
             "anchor_xyz": [-1.2, 0.25, -0.5], "base_y": 0.0, "span_xyz": [0.4, 0.4, 0.4]},
        ],
        "relations": [],
        "walk_task": {"description": "walk", "start_xz": [-0.3, 1.6], "end_xz": [-0.3, -1.6]},
    }
    # Inject fault: RedBox is missing from v0.
    spec = _anime_room_spec() if style == "toon" else _world_room_spec(
        extra_assets={"SideLamp": {"pitch": 0.04, "parts": [{"op": "box", "color": "#d6c49a", "size": [0.3, 0.6, 0.3], "at": [0, 0.3, 0]}]}},
        extra_instances=[{"id": "SideLamp", "asset": "SideLamp", "at": [-1.8, 0, 1.2], "yaw": 0}],
        items=["SideLamp"],
    )
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, style)
    d0 = diagnose(scene_dir, obs, binding, style)
    assert d0["missing_bound"] == ["RedBox"]
    assert not d0["passed_hard"]

    calls = {"n": 0}

    def runner(prompt, images, model, usage):
        calls["n"] += 1
        assert "RedBox" in prompt
        if style == "toon":
            return json.dumps({"edits": [{
                "op": "upsert",
                "uid": "RedBox",
                "group": {
                    "uid": "RedBox",
                    "at": [-1.2, 0, -0.5],
                    "parts": [{"op": "box", "at": [0, 0.2, 0], "size": [0.4, 0.4, 0.4], "color": "#c84b3a", "family": "wood"}],
                },
            }]})
        return json.dumps({"edits": [{
            "op": "upsert",
            "uid": "RedBox",
            "asset_name": "RedBoxAsset",
            "asset": {"pitch": 0.04, "parts": [{"op": "box", "color": "#c84b3a", "size": [0.4, 0.4, 0.4], "at": [0, 0.2, 0]}]},
            "instance": {"id": "RedBox", "asset": "RedBoxAsset", "at": [-1.2, 0, -0.5], "yaw": 0},
            "movable": True,
        }]})

    _, final_dir, summary = refine_scene(spec, scene_dir, obs, binding, style, tmp_path / "work", runner=runner)
    assert calls["n"] == 1
    assert summary["v0_hard_failures"] >= 1
    assert summary["final_hard_failures"] == 0
    assert summary["stop_reason"] == "fixed_by_agent"
    assert "RedBox" in Scene.load(final_dir).instances


def test_fault_2_cabinet_overlap_fixed_by_deterministic_settle(tmp_path):
    """Fault 2 (穿柜): Box intersecting locked cabinet is separated by deterministic layout.settle() in 0 LLM calls."""
    obs = _base_obs()
    binding = {
        "intent": "Keep cabinet locked, red box movable without clipping.",
        "style": "toon",
        "objects": [
            {"uid": "Cabinet", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "RedBox", "role": "editable", "origin": "observed", "evidence": ["f000"]},
        ],
        "relations": [],
        "walk_task": {"description": "walk", "start_xz": [-0.5, 1.6], "end_xz": [-0.5, -1.6]},
    }
    # Cabinet spans x in [0.8, 1.6], z in [-1.05, -0.55]. Put RedBox centered at [0.75, 0, -0.8] -> 15 cm penetration!
    spec = _anime_room_spec(extra_groups=[{
        "uid": "RedBox",
        "at": [0.75, 0, -0.8],
        "parts": [{"op": "box", "at": [0, 0.2, 0], "size": [0.4, 0.4, 0.4], "color": "#c84b3a", "family": "wood"}],
    }])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    d0 = diagnose(scene_dir, obs, binding, "toon")
    assert d0["collisions"], "Expected injected cabinet-box collision"

    def fail_if_called(*args, **kwargs):
        raise AssertionError("LLM should not be called when layout.settle solves the overlap deterministically")

    _, final_dir, summary = refine_scene(spec, scene_dir, obs, binding, "toon", tmp_path / "work", runner=fail_if_called)
    assert summary["stop_reason"] == "fixed_by_settle"
    assert summary["final_hard_failures"] == 0
    assert summary["refused_edits"] == []  # P0 #1: locked Cabinet must not pollute refused_edits when RedBox settles.
    assert diagnose(final_dir, obs, binding, "toon")["collisions"] == []


def test_settle_moves_only_editable_box_against_static_cabinet_in_wall(tmp_path):
    obs = _base_obs()
    binding = {
        "intent": "Move the box clear of the built-in cabinet.",
        "objects": [{"uid": "Cabinet", "role": "static"}, {"uid": "Box", "role": "editable"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    # The cabinet spans x = [.8, 1.6]. Its back intersects Walls and its front intersects Box.
    spec = _anime_room_spec([
        {"uid": "Walls", "at": [1.6, 0, 0],
         "parts": [{"op": "box", "at": [0, 1.3, 0], "size": [.2, 2.6, 5]}]},
        {"uid": "Box", "at": [.75, 0, -.8],
         "parts": [{"op": "box", "at": [0, .2, 0], "size": [.4, .4, .4]}]},
    ])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    diag = diagnose(scene_dir, obs, binding, "toon")
    assert {"Cabinet", "Walls"} <= set(diag["locked"])
    assert diag["editable"] == ["Box"]
    assert diag["collisions"] == [["Box", "Cabinet"]]
    for op in ("move", "upsert", "remove"):
        ok, reason = check_edit_permission({"op": op, "uid": "Cabinet"}, set(diag["locked"]), [])
        assert not ok and "locked" in reason

    fixed, final_dir, summary = refine_scene(
        spec, scene_dir, obs, binding, "toon", tmp_path / "work",
        runner=lambda *args: pytest.fail("Expected deterministic separation"))
    assert summary["stop_reason"] == "fixed_by_settle"
    assert [e["uid"] for e in summary["accepted_edits"]] == ["Box"]
    assert fixed["groups"][:-1] == spec["groups"][:-1]
    assert diagnose(final_dir, obs, binding, "toon")["collisions"] == []


def test_settle_protects_reachable_doorway(tmp_path):
    obs = _base_obs()
    walk = {"start_xz": [0, 1.5], "end_xz": [0, -1.5]}
    movable = ["Shelf", "BoxA", "BoxB"]
    groups = [
        {"uid": uid, "at": [x, 0, z], "parts": [{"op": "box", "at": [0, .5, 0], "size": [width, 1, depth]}]}
        for uid, x, z, width, depth in [
            ("Left", -1.53, 0, 2.10, .2), ("Right", 2.2, 0, .6, .2),
            ("Shelf", .72, 0, .6, 1), ("BoxA", 1.02, -.26, .6, .48), ("BoxB", 1.02, .26, .6, .48),
        ]
    ]
    binding = {
        "intent": "Separate the boxes from the shelf and keep the doorway clear.",
        "objects": [{"uid": g["uid"], "role": "editable" if g["uid"] in movable else "locked"} for g in groups],
        "walk_task": walk,
    }
    spec = _anime_room_spec(groups)
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    diag = diagnose(scene_dir, obs, binding, "toon")
    assert diag["route_reachable"] and diag["clearance_boxes"] and len(diag["collisions"]) == 2

    # Moving one shelf into the doorway costs less than moving both boxes.
    unguarded, audit = settle(Scene.load(scene_dir), movable, limit=.65)
    assert not audit["after"]["collisions"]
    assert not check_walk_corridor(unguarded, **walk, observation=obs)["reachable"]

    with patch("scenon.create.refine.settle_layout", wraps=settle) as solver:
        _, final_dir, summary = refine_scene(
            spec, scene_dir, obs, binding, "toon", tmp_path / "work",
            runner=lambda *args: pytest.fail("Expected deterministic separation"))
    assert solver.call_args.kwargs["clearance"] == diag["clearance_boxes"]
    assert summary["stop_reason"] == "fixed_by_settle"
    after = diagnose(final_dir, obs, binding, "toon")
    assert after["route_reachable"] and not after["collisions"]


def test_diagnose_exempts_only_attached_overlap_and_checks_drift(tmp_path):
    obs = _base_obs()
    attach = {"kind": "attach", "parent": "Cabinet", "child": "Fixture"}
    support = {"kind": "support", "parent": "Cabinet", "child": "Box"}
    binding = {
        "intent": "Keep the fixture mounted and the box on the cabinet.",
        "objects": [{"uid": "Cabinet", "role": "locked"}, {"uid": "Fixture", "role": "editable"},
                    {"uid": "Box", "role": "editable"}],
        "relations": [attach, support],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec(extra_groups=[
        {"uid": uid, "at": [x, .87, -.8],
         "parts": [{"op": "box", "at": [0, .15, 0], "size": [.2, .3, .2]}]}
        for uid, x in [("Fixture", 1.4), ("Box", 1.)]
    ])
    scene_dir = compile_spec(spec, tmp_path / "mounted", binding, "toon")
    diag = diagnose(scene_dir, obs, binding, "toon")
    assert diag["collisions"] == [["Box", "Cabinet"]]
    assert diag["relation_failures"] == [support]
    assert diag["hard_failures"] == 2

    spec["groups"][2]["at"][1] += .4
    drifted = compile_spec(spec, tmp_path / "drifted", binding, "toon")
    diag = diagnose(drifted, obs, binding, "toon", reference=Scene.load(scene_dir))
    assert attach in diag["relation_failures"]


@pytest.fixture
def mounted_fixture(monkeypatch):
    fixture = {"uid": "Fixture", "at": [1.2, .87, -.8],
               "parts": [{"op": "box", "at": [0, .1, 0], "size": [.3, .2, .1]}]}
    binding = {
        "intent": "Keep the fixture mounted on the movable cabinet.",
        "objects": [{"uid": uid, "role": "editable"} for uid in ("Cabinet", "Fixture")],
        "relations": [{"kind": "attach", "parent": "Cabinet", "child": "Fixture"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    # Give every proposal enough depth gain to pass unless a hard gate vetoes it.
    scores = iter(i / 20 for i in range(20))
    monkeypatch.setattr("scenon.create.refine._depth_metrics",
                        lambda *args, **kwargs: {"mean_score": next(scores)})
    return fixture, binding


@pytest.mark.parametrize("static_uid", ["Fixture", "Cabinet"])
def test_tier_b_refuses_static_fixture_and_attached_object(tmp_path, mounted_fixture, static_uid):
    fixture, binding = mounted_fixture
    for obj in binding["objects"]:
        if obj["uid"] == static_uid:
            obj["role"] = "static"
    spec = _anime_room_spec([fixture])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    edits = [{"op": "move", "uid": uid, "delta": [.1, 0, 0]} for uid in ("Fixture", "Cabinet")]
    fixed, _, summary = refine_scene(
        spec, scene_dir, _base_obs(), binding, "toon", tmp_path / "work", max_rounds=1,
        runner=lambda *args: json.dumps({"edits": edits}))
    assert [e["uid"] for e in summary["refused_edits"]] == ["Fixture", "Cabinet"]
    assert fixed == spec


def test_settle_skips_incomplete_attachment_but_applies_independent_shift(tmp_path, mounted_fixture):
    fixture, binding = mounted_fixture
    box = {"uid": "Box", "at": [.75, 0, -.8],
           "parts": [{"op": "box", "at": [0, .2, 0], "size": [.4, .4, .4]}]}
    spec = _anime_room_spec([fixture, box])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    reference = Scene.load(scene_dir)

    def check(path):
        return diagnose(path, _base_obs(), binding, "toon", reference=reference)

    diag = check(scene_dir)
    shifts = {"Cabinet": [.1, 0, 0], "Fixture": [1e-5, 0, 0], "Box": [-.2, 0, 0]}
    with patch("scenon.create.refine.settle_layout", return_value=(reference, {"shifts": shifts})), \
            patch("scenon.create.refine.compile_spec", wraps=compile_spec) as build:
        fixed, after, edits, refused, _ = _try_deterministic_settle(
            spec, scene_dir, diag, binding, "toon", check, diag)
    build.assert_called_once()
    assert [e["uid"] for e in edits] == ["Box"]
    assert fixed["groups"][1:3] == spec["groups"][1:3]
    assert after["passed_hard"] and not refused


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("restore", [False, True])
def test_attachment_drift_uses_first_accepted_pair(tmp_path, mounted_fixture, resume, restore):
    fixture, binding = mounted_fixture
    spec = _anime_room_spec([] if restore else [fixture])
    work = tmp_path / "work"
    scene_dir = compile_spec(spec, work, binding, "toon")

    def upsert(dx):
        group = {**fixture, "at": [1.2 + dx, .87, -.8]}
        return {"op": "upsert", "uid": "Fixture", "group": group}

    first = [upsert(0)] if restore else []
    first.append(upsert(8e-6))
    second = upsert(16e-6)
    if resume:
        # Resume from the last output, including a sub-tolerance change in the
        # same round as restoration. Neither is the original attachment pose.
        spec, scene_dir, _ = refine_scene(
            spec, scene_dir, _base_obs(), binding, "toon", work, max_rounds=1, polish=True,
            runner=lambda *args: json.dumps({"edits": first}))
    edits = [second] if resume else [*first, second]
    fixed, _, summary = refine_scene(
        spec, scene_dir, _base_obs(), binding, "toon", work, max_rounds=2 if resume else 1,
        resume=resume, polish=True, runner=lambda *args: json.dumps({"edits": edits}))
    assert [e["group"] for e in summary["accepted_edits"]] == [e["group"] for e in first]
    assert fixed["groups"][-1] == first[-1]["group"]
    rejected, = summary["history"][-1]["rejected"]
    assert rejected["group"] == second["group"] and "attach" in rejected["reason"]
    assert summary["final_hard_failures"] == 0


def test_final_diagnosis_rechecks_drift_in_resumed_checkpoint(tmp_path, mounted_fixture):
    fixture, binding = mounted_fixture
    spec = _anime_room_spec([fixture])
    work = tmp_path / "work"
    scene_dir = compile_spec(spec, work, binding, "toon")
    refine_scene(spec, scene_dir, _base_obs(), binding, "toon", work, max_rounds=1,
                 polish=True, runner=lambda *args: '{"edits":[]}')

    # Simulate an older checkpoint whose cached diagnosis missed cumulative drift.
    checkpoint = work / "rounds/r1/spec.json"
    drifted = read(checkpoint)
    drifted["groups"][-1]["at"][0] += 16e-6
    write(checkpoint, drifted)
    with pytest.raises(ValueError, match="round 1 geometry digest mismatch"):
        refine_scene(spec, scene_dir, _base_obs(), binding, "toon", work, max_rounds=1, resume=True)

    # Even a matching geometry digest cannot replace the final independent diagnosis.
    from scenon.core.glb import geometry_digest
    record = checkpoint.with_name("record.json")
    cached = read(record)
    cached["after"]["geometry_sha256"] = geometry_digest(compile_spec(drifted, tmp_path / "old", binding, "toon"))
    write(record, cached)
    _, _, summary = refine_scene(spec, scene_dir, _base_obs(), binding, "toon", work,
                                 max_rounds=1, resume=True, runner=lambda *args: pytest.fail("Expected resume"))
    assert summary["history"][0]["after"]["passed_hard"]
    assert summary["final_hard_failures"] == 1


@pytest.mark.parametrize("uid", ["Cabinet", "Fixture"])
def test_attached_creation_rejects_baked_yaw_and_reshape_but_allows_translation(tmp_path, mounted_fixture, uid):
    fixture, binding = mounted_fixture
    spec = _anime_room_spec([fixture])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    group = next(g for g in spec["groups"] if g["uid"] == uid)
    part = group["parts"][0]
    edits = [{"op": "upsert", "uid": uid, "group": {**group, **change}}
             for change in ({"yaw": 90}, {"parts": [{**part, "size": [.2, *part["size"][1:]]}]},
                            {"parts": [part, {**part, "size": [.05, .05, .05]}]})]
    _, _, summary = refine_scene(
        spec, scene_dir, _base_obs(), binding, "toon", tmp_path / "work", max_rounds=1,
        polish=True, runner=lambda *args: json.dumps({"edits": edits}))
    assert not summary["accepted_edits"]
    rejected = summary["history"][0]["rejected"]
    assert len(rejected) == len(edits) and all("attach" in e["reason"] for e in rejected)

    moved = apply_spec_edit(spec, {"op": "move", "uid": "Cabinet", "delta": [.1, .2, .3]},
                            "toon", binding["relations"])
    moved_dir = compile_spec(moved, tmp_path / "moved", binding, "toon")
    diag = diagnose(moved_dir, _base_obs(), binding, "toon", reference=Scene.load(scene_dir))
    assert diag["relation_failures"] == [] and diag["hard_failures"] == 0


def _mounted_world_spec(fixture):
    return _world_room_spec(
        extra_assets={"Mount": {"pitch": .04, "parts": [{**fixture["parts"][0], "color": "#998877"}]}},
        extra_instances=[{"id": "Fixture", "asset": "Mount", "at": fixture["at"], "yaw": 0}],
        items=["Cabinet", "Fixture"])


@pytest.mark.parametrize("style", ["lowpoly", "voxel"])
def test_attachment_rejects_reshaped_world_parent(tmp_path, mounted_fixture, style):
    fixture, binding = mounted_fixture
    spec = _mounted_world_spec(fixture)
    reference = Scene.load(compile_spec(spec, tmp_path / "v0", binding, style))
    spec["room"]["assets"]["CabAsset"]["parts"][0]["size"][0] = .6
    changed = compile_spec(spec, tmp_path / "changed", binding, style)
    diag = diagnose(changed, _base_obs(), binding, style, reference=reference)
    assert diag["relation_failures"] == binding["relations"]


@pytest.mark.parametrize("style", ["toon", "lowpoly"])
def test_seating_preserves_precise_attachment_offsets(tmp_path, mounted_fixture, style):
    fixture, binding = mounted_fixture
    spec = _anime_room_spec([fixture]) if style == "toon" else _mounted_world_spec(fixture)
    rows = spec["groups"] if style == "toon" else spec["room"]["instances"]
    rows[1]["at"] = [1.20004, -.03127, -.8]
    rows[2]["at"] = [1.52006, .83873, -.8]
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, style)
    fixed, _, summary = refine_scene(
        spec, scene_dir, _base_obs(), binding, style, tmp_path / "work", max_rounds=1,
        runner=lambda *args: pytest.fail("Expected deterministic seating"))
    assert summary["stop_reason"] == "fixed_by_settle"
    assert summary["final_hard_failures"] == 0
    repaired = fixed["groups"] if style == "toon" else fixed["room"]["instances"]
    for old, new in zip(rows[1:], repaired[1:], strict=True):
        assert new["at"][::2] == old["at"][::2]
        assert new["at"][1] - old["at"][1] == pytest.approx(.03327, abs=1e-6)


def test_refine_seats_sunk_chairs_without_agent(tmp_path):
    chairs = [
        {"uid": f"Chair{i}", "at": [-1.2, -depth, i - 1],
         "parts": [{"op": "box", "at": [0, .4, 0], "size": [.4, .8, .4]}]}
        for i, depth in enumerate([.01, .015, .04])
    ]
    # This mounted back overlaps its chair and must follow the same lift.
    back = {"uid": "Back", "at": [-1.2, .7, -1],
            "parts": [{"op": "box", "at": [0, .2, 0], "size": [.4, .4, .1]}]}
    spec = _anime_room_spec(extra_groups=[*chairs, back])
    binding = {
        "intent": "Seat the chairs without moving the cabinet.",
        "objects": [{"uid": "Cabinet", "role": "locked"}]
                   + [{"uid": g["uid"], "role": "editable"} for g in [*chairs, back]],
        "relations": [{"kind": "attach", "parent": "Chair0", "child": "Back"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")

    def fail_if_called(*args, **kwargs):
        pytest.fail("Expected deterministic seating without an agent call")

    fixed, _, summary = refine_scene(spec, scene_dir, _base_obs(), binding, "toon", tmp_path / "work",
                                     runner=fail_if_called)
    assert summary["v0_hard_failures"] == len(chairs)
    assert summary["stop_reason"] == "fixed_by_settle"
    assert summary["final_hard_failures"] == 0
    assert not summary["refused_edits"]
    positions = {g["uid"]: g["at"] for g in fixed["groups"]}
    for chair in chairs:
        x, _, z = chair["at"]
        assert positions[chair["uid"]] == [x, pytest.approx(.002, abs=1e-7), z]
    assert positions["Back"] == [-1.2, pytest.approx(.712, abs=1e-7), -1]


@pytest.mark.parametrize("plinth_width", [0, .2])
def test_refine_separates_adjacent_cabinets_without_lifting_grounded_one(tmp_path, plinth_width):
    groups = [{
        "uid": "Tall", "at": [1.99, 0, -.8],
        "parts": [{"op": "box", "at": [0, .9, 0], "size": [.8, 1.8, .5]}],
    }]
    edges = []
    if plinth_width:
        groups.append({"uid": "Plinth", "at": [1.5, -.04, -.8],
                       "parts": [{"op": "box", "at": [0, .07, 0], "size": [plinth_width, .14, .5]}]})
        edges.append({"kind": "attach", "parent": "Cabinet", "child": "Plinth"})
    spec = _anime_room_spec(groups)
    spec["groups"][1]["at"] = [1.2 - plinth_width, -.04, -.8]
    binding = {
        "intent": "Seat the two cabinets side by side.",
        "objects": [{"uid": g["uid"], "role": "editable"} for g in spec["groups"][1:]],
        "relations": edges,
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    fixed, _, summary = refine_scene(
        spec, scene_dir, _base_obs(), binding, "toon", tmp_path / "work",
        runner=lambda *args: pytest.fail("Expected deterministic separation"))
    assert summary["stop_reason"] == "fixed_by_settle"
    assert summary["final_hard_failures"] == 0
    positions = {g["uid"]: g["at"] for g in fixed["groups"]}
    assert positions["Cabinet"][1] == pytest.approx(.002, abs=1e-7)
    assert positions["Tall"][1] == 0
    assert positions["Tall"][0] - positions["Cabinet"][0] > .8 + plinth_width


def test_refine_carries_flush_book_on_thin_tabletop(tmp_path):
    groups = [
        {"uid": "Leg", "at": [-1.35, -.04, -.8],
         "parts": [{"op": "box", "at": [0, .49, 0], "size": [.1, .98, .1]}]},
        {"uid": "Table", "at": [-1, .94, -.8],
         "parts": [{"op": "box", "at": [0, .01, 0], "size": [1, .02, 1]}]},
        {"uid": "Book", "at": [-1, .96, -.8],
         "parts": [{"op": "box", "at": [0, .005, 0], "size": [.2, .01, .3]}]},
    ]
    spec = _anime_room_spec(groups)
    binding = {
        "intent": "Seat the table with its book.",
        "objects": [{"uid": g["uid"], "role": "editable"} for g in groups],
        "relations": [{"kind": "attach", "parent": "Leg", "child": "Table"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    _, final_dir, summary = refine_scene(
        spec, scene_dir, _base_obs(), binding, "toon", tmp_path / "work",
        runner=lambda *args: pytest.fail("Expected deterministic seating"))
    assert summary["stop_reason"] == "fixed_by_settle"
    fixed = Scene.load(final_dir)
    table = fixed.instances["Table"].world_mesh().bounds
    book = fixed.instances["Book"].world_mesh().bounds
    assert table[1, 1] == pytest.approx(1.002)
    assert book[0, 1] >= table[1, 1]


@pytest.mark.parametrize("stacked", [False, True])
def test_refine_seats_sunk_table_with_undeclared_flush_loads(tmp_path, stacked):
    groups = [
        {"uid": "Table", "at": [-1, -.04, -.8],
         "parts": [{"op": "box", "at": [0, .5, 0], "size": [1, 1, 1]}]},
        {"uid": "Box", "at": [-1, .96, -.8],
         "parts": [{"op": "box", "at": [0, .2, 0], "size": [.4, .4, .4]}]},
    ]
    if stacked:
        groups.extend([
            {"uid": "Top", "at": [-1, 1.36, -.8],
             "parts": [{"op": "box", "at": [0, .1, 0], "size": [.2, .2, .2]}]},
            {"uid": "Tag", "at": [-.9, 1.46, -.8],
             "parts": [{"op": "box", "at": [0, 0, 0], "size": [.04, .04, .04]}]},
        ])
    spec = _anime_room_spec(groups)
    binding = {
        "intent": "Seat the table with its boxes.",
        "objects": [{"uid": g["uid"], "role": "editable"} for g in groups],
        "relations": [{"kind": "attach", "parent": "Top", "child": "Tag"}] if stacked else [],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    fixed, _, summary = refine_scene(
        spec, scene_dir, _base_obs(), binding, "toon", tmp_path / "work",
        runner=lambda *args: pytest.fail("Expected deterministic seating"))
    assert summary["v0_hard_failures"] == 1
    assert summary["stop_reason"] == "fixed_by_settle"
    assert summary["final_hard_failures"] == 0
    shifts = {e["uid"]: e["delta"] for e in summary["accepted_edits"]}
    assert shifts["Table"] == pytest.approx([0, .042, 0], abs=1e-7)
    assert shifts["Box"] == pytest.approx([0, .044, 0], abs=1e-7)
    if stacked:
        assert shifts["Top"] == pytest.approx([0, .046, 0], abs=1e-7)
        assert shifts["Tag"] == pytest.approx(shifts["Top"])
    assert fixed["groups"][:2] == spec["groups"][:2]


def test_critique_prompt_includes_only_defect_world_bounds():
    scene = Scene()
    uids = ["Parent", "Child", "Blocker", "B", "A", "Unrelated", "Empty"]
    for x, uid in enumerate(uids):
        mesh = trimesh.Trimesh() if uid == "Empty" else trimesh.creation.box([1, 2, 3])
        pose = trimesh.transformations.translation_matrix([x, 1.23456, -1])
        scene.add_world(uid, uid, pose, mesh, {})
    diag = {
        "missing_bound": [], "locked": [], "collisions": [["A", "B"]],
        "blocking_uids": ["Blocker", "Empty", "Absent"],
        "relation_failures": [{"kind": "support", "parent": "Parent", "child": "Child"}],
    }
    args = (diag, {}, {"intent": "Repair the scene.", "objects": []}, "toon", 1)
    header = "Defect object world AABB bounds (meters):"
    assert header not in _critique_prompt(*args)
    prompt = _critique_prompt(*args, scene=scene)
    bounds = json.loads(prompt.split(header)[1].split("\n\n")[0])
    assert list(bounds) == sorted(uids[:5])
    for x, uid in enumerate(uids[:5]):
        assert bounds[uid] == {"min": [x - .5, .235, -2.5], "max": [x + .5, 2.235, .5]}
    # With no shared footprint there is no measurable gap.
    row, = json.loads(prompt.split("Failed relation diagnostics:\n")[1].split("\n\n")[0])
    assert row["gap_m"] is None and row["p01_m"] is None
    assert row["stable"] is False and row["patch"] == 0


@pytest.mark.parametrize("kind,at", [("support", [1.2, 1.5, -0.8]), ("contact", [2.2, 0.45, -0.8])])
def test_critique_prompt_measures_failed_relations_without_changing_diagnosis(tmp_path, kind, at):
    failure = {"kind": kind, "parent": "Cabinet", "child": "Box"}
    edge = {**failure, "normal": [1, 0, 0]} if kind == "contact" else failure.copy()
    target = {"anchor_xyz": [1.2, 1.0, -0.8], "span_xyz": [0.2, 0.2, 0.2]}
    binding = {
        "intent": "Place the box against the cabinet.",
        "objects": [{"uid": "Cabinet", "role": "static"}, {"uid": "Box", "role": "editable", **target}],
        "relations": [edge],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec([{"uid": "Box", "at": at, "parts": [{"op": "box", "size": [0.2] * 3}]}])
    scene_dir = compile_spec(spec, tmp_path, binding, "toon")
    diag = diagnose(scene_dir, _base_obs(), binding, "toon")
    args = (diag, spec, binding, "toon", 1)
    header = "Failed relation diagnostics:\n"
    assert header not in _critique_prompt(*args)
    prompt = _critique_prompt(*args, scene=Scene.load(scene_dir))
    row, = json.loads(prompt.split(header)[1].split("\n\n")[0])
    assert row.pop("patch") > 0
    assert row == {**failure, **target, "gap_m": 0.5, "p01_m": 0.5, "stable": True}
    assert diag["relation_failures"] == [failure]


def test_critique_prompt_measures_only_distinct_valid_failures():
    scene = Scene()
    for uid, y in (("Base", 0), ("Box", 1.04)):
        pose = trimesh.transformations.translation_matrix([0, y, 0])
        scene.add_world(uid, uid, pose, trimesh.creation.box(), {})
    support = {"kind": "support", "parent": "Base", "child": "Box"}
    contact = {**support, "kind": "contact"}
    failures = [contact, {**support, "child": "Absent"}, {**support, "parent": "Box"},
                {**support, "kind": "attach"}, support, support.copy()]
    diag = {"missing_bound": [], "locked": [], "relation_failures": failures}
    binding = {"intent": "Seat the box.", "objects": [],
               "relations": [support, {**contact, "normal": [0, 0, 0]}]}
    prompt = _critique_prompt(diag, {}, binding, "toon", 1, scene=scene)
    row, = json.loads(prompt.split("Failed relation diagnostics:\n")[1].split("\n\n")[0])
    assert row.pop("patch") > 0
    assert row == {**support, "gap_m": .04, "p01_m": .04, "stable": True}


@pytest.mark.parametrize("normal", [[10**20, 0, 0], [1e155, 0, 0]])
def test_failed_relation_details_skips_missing_endpoints_and_measures_large_normal(normal):
    from scenon.create.refine_gates import _valid_contact_normal
    scene = Scene()
    for uid, x in (("Base", 0), ("Box", 1.04)):
        pose = trimesh.transformations.translation_matrix([x, 0, 0])
        scene.add_world(uid, uid, pose, trimesh.creation.box(), {})
    contact = {"kind": "contact", "parent": "Base", "child": "Box"}
    binding = {"objects": [], "relations": [{**contact, "normal": normal},
                                            {**contact, "normal": [10**400, 0, 0]}]}
    failures = [None, {"kind": "support"}, {**contact, "parent": []}, {**contact, "child": {}}, contact]
    row, = _failed_relation_details(scene, failures, binding)
    assert row.pop("patch") > 0
    assert row == {**contact, "gap_m": .04, "p01_m": .04, "stable": True}
    # Boundary threshold: strict > 1e-6 Euclidean norm, overflow-safe and identical to author.py.
    from scenon.create.author import _grounded_context_lines
    assert not _valid_contact_normal({"normal": [1e-6, 0, 0]})
    assert not _valid_contact_normal({"normal": [1e-309, 0, 0]})
    assert _valid_contact_normal({"normal": [8e-7, 8e-7, 0]})
    assert _valid_contact_normal({"normal": [1e155, 0, 0]})
    for edge_nrm in ([1e-6, 1.5e-14, 0], [1e-6, 0, 0], [8e-7, 8e-7, 0], [1e155, 0, 0]):
        rel = {**contact, "normal": edge_nrm}
        author_has = "relations:" in _grounded_context_lines({}, {"relations": [rel]})
        assert _valid_contact_normal(rel) is author_has
    assert _failed_relation_details(scene, [contact], {"objects": [], "relations": [{**contact, "normal": [1e-6, 0, 0]}]}) == []


def test_critique_prompt_serializes_nonfinite_measurements_as_null():
    scene = Scene()
    for uid in ("Base", "Box"):
        scene.add_world(uid, uid, trimesh.transformations.identity_matrix(), trimesh.creation.box(), {})
    failure = {"kind": "support", "parent": "Base", "child": "Box"}
    diag = {"missing_bound": [], "locked": [], "relation_failures": [failure]}
    binding = {"intent": "Seat the box.", "objects": []}
    with patch("scenon.core.placement._surface", return_value=(float("nan"), float("-inf"), False, 0)):
        prompt = _critique_prompt(diag, {}, binding, "toon", 1, scene=scene)
    row, = json.loads(prompt.split("Failed relation diagnostics:\n")[1].split("\n\n")[0])
    assert row["gap_m"] is None and row["p01_m"] is None


def test_tier_b_caps_round_at_six_and_refreshes_locks_and_relations(tmp_path):
    uids = [f"Post{i}" for i in range(7)]
    binding = {
        "intent": "Restore the fixed posts along the floor.",
        "objects": [{"uid": uid, "role": "locked"} for uid in uids],
        "relations": [{"kind": "attach", "parent": "Floor", "child": uid} for uid in uids],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec()
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")

    def runner(prompt, *args):
        assert "propose 1 to 6" in prompt and "Defect object world AABB bounds (meters):" in prompt
        return json.dumps({"edits": [
            {"op": "upsert", "uid": uid, "group": {
                "uid": uid, "at": [-1, 0, .5 * i - 1.5],
                "parts": [{"op": "box", "at": [0, .5, 0], "size": [.2, 1, .2]}],
            }} for i, uid in enumerate(uids)
        ]})

    with patch("scenon.create.refine.check_edit_permission", wraps=check_edit_permission) as permission:
        _, _, summary = refine_scene(spec, scene_dir, _base_obs(), binding, "toon", tmp_path / "work",
                                    max_rounds=1, runner=runner)
    assert [e["uid"] for e in summary["accepted_edits"]] == uids[:6]
    assert summary["history"][0]["after"]["missing_bound"] == uids[6:]
    assert permission.call_count == 6
    for i, call in enumerate(permission.call_args_list):
        _, locked, relations = call.args
        assert locked == {"Floor", *uids[:i]}
        assert relations == binding["relations"][:i]


def test_p0_deep_overlap_with_locked_falls_through_to_tier_b(tmp_path):
    """P0 #1 regression: Editable box deeply embedded inside locked cabinet (>0.65m settle limit) must reach Tier B."""
    obs = _base_obs()
    binding = {
        "intent": "Keep cabinet locked, move red box clear.",
        "style": "toon",
        "objects": [
            {"uid": "Cabinet", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "RedBox", "role": "editable", "origin": "observed", "evidence": ["f000"]},
        ],
        "relations": [{"parent": "Cabinet", "child": "RedBox", "kind": "contact"}],  # Also exercises P2 #8 missing normal.
        "walk_task": {"description": "walk", "start_xz": [-0.5, 1.6], "end_xz": [-0.5, -1.6]},
    }
    # Deeply embed a wide 1.2m box right inside locked Cabinet (requires >0.65m shift to clear).
    spec = _anime_room_spec(extra_groups=[{
        "uid": "RedBox",
        "at": [1.2, 0, -0.8],
        "parts": [{"op": "box", "at": [0, 0.3, 0], "size": [1.2, 0.6, 1.2], "color": "#c84b3a", "family": "wood"}],
    }])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    calls = {"n": 0}

    def tier_b_runner(*args, **kwargs):
        calls["n"] += 1
        return json.dumps({"edits": [{"op": "move", "uid": "RedBox", "delta": [-2.4, 0.0, 0.0]}]})

    _, final_dir, summary = refine_scene(spec, scene_dir, obs, binding, "toon", tmp_path / "work", runner=tier_b_runner)
    assert calls["n"] == 1
    assert summary["stop_reason"] == "fixed_by_agent"
    assert summary["final_hard_failures"] == 0
    assert diagnose(final_dir, obs, binding, "toon")["collisions"] == []


@pytest.mark.parametrize("legacy_policy", [None, 2])
def test_resume_discards_checkpoint_from_old_policy(tmp_path, legacy_policy):
    obs = _base_obs()
    binding = {
        "intent": "Keep the cabinet fixed",
        "objects": [{"uid": "Cabinet", "role": "static"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec()
    scene_dir = compile_spec(spec, tmp_path, binding, "toon")
    refine_scene(spec, scene_dir, obs, binding, "toon", tmp_path, max_rounds=0)
    r0 = tmp_path / "rounds/r0"
    current = r0_fingerprint(None, binding, "toon", observation=obs)
    assert current["policy_version"] == 3
    legacy = read(r0 / "meta.json")
    if legacy_policy is None:
        del legacy["policy_version"]
    else:
        legacy["policy_version"] = legacy_policy
    write(r0 / "meta.json", legacy)
    record = tmp_path / "rounds/r1/record.json"
    record.parent.mkdir()
    write(record, {"fingerprint": legacy})
    stale_spec = read(r0 / "spec.json")
    stale_spec["groups"][1]["at"][0] = -1.2
    write(r0 / "spec.json", stale_spec)
    write(r0 / "diagnosis.json", {"editable": ["Cabinet"], "locked": ["Floor"]})

    resumed, _, _ = refine_scene(spec, scene_dir, obs, binding, "toon", tmp_path, max_rounds=0, resume=True)
    assert resumed == spec
    assert "Cabinet" in read(r0 / "diagnosis.json")["locked"]
    assert read(r0 / "meta.json") == current
    assert not record.exists()


def test_interrupted_r0_diagnosis_invalidates_previous_checkpoint(tmp_path, monkeypatch):
    obs = _base_obs()
    binding = {
        "intent": "Move the cabinet",
        "objects": [{"uid": "Cabinet", "role": "editable"}],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec()
    work = tmp_path / "work"
    scene_dir = compile_spec(spec, work, binding, "toon")
    refine_scene(spec, scene_dir, obs, binding, "toon", work, max_rounds=0)
    r0 = work / "rounds/r0"
    assert (r0 / "meta.json").is_file()

    # Even with an unchanged fingerprint, a fresh draft must invalidate the old diagnosis.
    spec["groups"][1]["at"] = [-1.2, 0, -0.8]
    scene_dir = compile_spec(spec, work, binding, "toon")

    def interrupt(path, doc):
        if path == r0 / "diagnosis.json":
            assert read(r0 / "spec.json") == spec
            raise OSError("interrupted")
        write(path, doc)

    with monkeypatch.context() as patch:
        patch.setattr("scenon.create.refine.write", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            refine_scene(spec, scene_dir, obs, binding, "toon", work, max_rounds=0)
    assert not (r0 / "meta.json").exists()
    refine_scene(spec, scene_dir, obs, binding, "toon", work, max_rounds=0, resume=True)
    assert (r0 / "meta.json").is_file()
    assert read(r0 / "diagnosis.json") == diagnose(scene_dir, obs, binding, "toon")


def test_p1_world_shared_asset_overwrite_and_stale_resume_guard(tmp_path):
    """P1 #4 & #5 regressions: World upsert cannot overwrite a locked instance's asset; fresh r0 clears stale r1."""
    obs = _base_obs()
    binding = {
        "intent": "Keep cabinet locked, restore red box.",
        "style": "lowpoly",
        "objects": [
            {"uid": "Cabinet", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "RedBox", "role": "editable", "origin": "observed", "evidence": ["f000"]},
        ],
        "relations": [],
        "walk_task": {"description": "walk", "start_xz": [-0.5, 1.6], "end_xz": [-0.5, -1.6]},
    }
    spec = _world_room_spec(
        extra_assets={"SideLamp": {"pitch": 0.04, "parts": [{"op": "box", "color": "#d6c49a", "size": [0.3, 0.6, 0.3], "at": [0, 0.3, 0]}]}},
        extra_instances=[{"id": "SideLamp", "asset": "SideLamp", "at": [-1.8, 0, 1.2], "yaw": 0}],
        items=["SideLamp"],
    )
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "lowpoly")

    # Malicious/buggy Agent tries to overwrite CabAsset (used by locked Cabinet!) when upserting RedBox.
    def hijack_runner(*args, **kwargs):
        return json.dumps({"edits": [{
            "op": "upsert",
            "uid": "RedBox",
            "asset_name": "CabAsset",
            "asset": {"pitch": 0.04, "parts": [{"op": "box", "color": "#ff0000", "size": [0.1, 0.1, 0.1], "at": [0, 0.05, 0]}]},
            "instance": {"id": "RedBox", "asset": "CabAsset", "at": [-1.2, 0, -0.5], "yaw": 0},
            "movable": True,
        }]})

    work = tmp_path / "work"
    _, _, summary = refine_scene(spec, scene_dir, obs, binding, "lowpoly", work, max_rounds=1, runner=hijack_runner)
    assert summary["accepted_edits"] == []
    assert any("CabAsset" in r["reason"] for r in summary["refused_edits"])

    # P1 #5: Fresh run (resume=False) with modified r0 spec must clear stale r1 and not reuse old round records.
    spec2 = json.loads(json.dumps(spec))
    spec2["room"]["instances"][2]["at"] = [-1.7, 0, 1.1]
    scene_dir2 = compile_spec(spec2, tmp_path / "v0_b", binding, "lowpoly")
    calls = {"n": 0}

    def fix_runner(*args, **kwargs):
        calls["n"] += 1
        return json.dumps({"edits": [{
            "op": "upsert",
            "uid": "RedBox",
            "asset_name": "RedBoxUnique",
            "asset": {"pitch": 0.04, "parts": [{"op": "box", "color": "#c84b3a", "size": [0.4, 0.4, 0.4], "at": [0, 0.2, 0]}]},
            "instance": {"id": "RedBox", "asset": "RedBoxUnique", "at": [-1.2, 0, -0.5], "yaw": 0},
            "movable": True,
        }]})

    _, _, summary2 = refine_scene(spec2, scene_dir2, obs, binding, "lowpoly", work, max_rounds=1, resume=False, runner=fix_runner)
    assert calls["n"] == 1
    assert summary2["final_hard_failures"] == 0


def test_all_fixed_scene_still_reports_broken_support(tmp_path):
    support = {"kind": "support", "parent": "Cabinet", "child": "Box"}
    binding = {
        "objects": [{"uid": "Cabinet", "role": "static"}, {"uid": "Box", "role": "locked"}],
        "relations": [support],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec([{
        "uid": "Box", "at": [1.2, 1.5, -0.8], "parts": [{"op": "box", "size": [0.2] * 3}],
    }])
    scene_dir = compile_spec(spec, tmp_path, binding, "toon")
    diag = diagnose(scene_dir, _base_obs(), binding, "toon")
    assert diag["editable"] == [] and diag["collisions"] == []
    assert diag["relation_failures"] == [support]


def test_multihop_dependency_reaching_static_child_refuses_edits(tmp_path):
    relations = [
        {"kind": "support", "parent": "Cabinet", "child": "Tray"},
        {"kind": "attach", "parent": "Mount", "child": "Tray"},
        {"kind": "support", "parent": "Mount", "child": "Fixture"},
    ]
    binding = {
        "objects": [{"uid": uid, "role": "static" if uid == "Fixture" else "editable"}
                    for uid in ("Cabinet", "Tray", "Mount", "Fixture")],
        "relations": relations,
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec([
        {"uid": uid, "at": [1.2, y, -0.8], "parts": [{"op": "box", "size": [0.2] * 3}]}
        for uid, y in (("Tray", 1.0), ("Mount", 1.2), ("Fixture", 1.4))
    ])
    scene_dir = compile_spec(spec, tmp_path, binding, "toon")
    diag = diagnose(scene_dir, _base_obs(), binding, "toon")
    assert not diag["probe_ok"]
    for op in ("move", "upsert", "remove"):
        ok, reason = check_edit_permission({"op": op, "uid": "Cabinet"}, set(diag["locked"]), relations)
        assert not ok and "Cabinet --support--> Tray --attach--> Mount --support--> Fixture" in reason


@pytest.mark.parametrize("role", ["locked", "static"])
def test_support_permissions_follow_parent_to_child_only(tmp_path, role):
    support = {"kind": "support", "parent": "Cabinet", "child": "Box"}
    binding = {
        "intent": "Keep the box on the cabinet.",
        "objects": [{"uid": "Cabinet", "role": role}, {"uid": "Box", "role": "editable"}],
        "relations": [support],
        "walk_task": {"start_xz": [0, 1.5], "end_xz": [0, -1.5]},
    }
    spec = _anime_room_spec([{
        "uid": "Box", "at": [1.2, .9, -.8],
        "parts": [{"op": "box", "at": [0, .2, 0], "size": [.4, .4, .4]}],
    }])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    diag = diagnose(scene_dir, _base_obs(), binding, "toon")
    assert "Cabinet" in diag["locked"]
    for op in ("move", "upsert"):
        assert check_edit_permission({"op": op, "uid": "Box"}, set(diag["locked"]), [support]) == (True, None)

    binding["objects"] = [{"uid": "Cabinet", "role": "editable"}, {"uid": "Box", "role": role}]
    diag = diagnose(scene_dir, _base_obs(), binding, "toon")
    ok, reason = check_edit_permission({"op": "move", "uid": "Cabinet"}, set(diag["locked"]), [support])
    assert not ok and "Cabinet --support--> Box" in reason


def test_critique_prompt_explains_attach_and_directional_support():
    prompt = _critique_prompt({"missing_bound": [], "locked": []}, {}, {"intent": "", "objects": []}, "toon", 1)
    assert all(term in prompt.lower() for term in ("attach", "bidirectional", "support", "parent", "child", "static"))
    rejected = [{"op": "move", "uid": "Pot", "delta": [0.0, 0.0, 0.22], "reason": "Introduced new collision"}]
    r2 = _critique_prompt({"missing_bound": [], "locked": []}, {}, {"intent": "", "objects": []}, "toon", 2,
                          prior_rejected=rejected)
    assert "Previously rejected edits" in r2 and "Introduced new collision" in r2


def test_fault_3_locked_coupling_refused_with_causal_chain(tmp_path):
    """Fault 3 (锁定件联动): Moving a Pot supporting a locked OrangeTree is refused with exact causal chain."""
    relations = [{"parent": "Pot", "child": "OrangeTree", "kind": "support"}]
    chain = locked_dependency_chain("Pot", relations, {"OrangeTree"})
    assert chain == ["Pot", "--support-->", "OrangeTree"]
    ok, reason = check_edit_permission({"op": "move", "uid": "Pot", "delta": [0.2, 0, 0]}, {"OrangeTree"}, relations)
    assert not ok
    assert "Pot --support--> OrangeTree" in reason

    # End-to-end refine test: Pot overlaps locked Cabinet, but Pot supports locked OrangeTree -> must refuse & fast-stop.
    obs = _base_obs()
    binding = {
        "intent": "Keep OrangeTree and Cabinet locked; FreeBox is movable.",
        "style": "toon",
        "objects": [
            {"uid": "Cabinet", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "OrangeTree", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "Pot", "role": "editable", "origin": "observed", "evidence": ["f000"]},
            {"uid": "FreeBox", "role": "editable", "origin": "observed", "evidence": ["f000"]},
        ],
        "relations": relations,
        "walk_task": {"description": "walk", "start_xz": [-0.5, 1.6], "end_xz": [-0.5, -1.6]},
    }
    spec = _anime_room_spec(extra_groups=[
        {
            "uid": "Pot",
            "at": [0.75, 0, -0.8],
            "parts": [{"op": "box", "at": [0, 0.15, 0], "size": [0.35, 0.3, 0.35], "color": "#b86b43", "family": "ceramic"}],
        },
        {
            "uid": "OrangeTree",
            "at": [0.75, 0.3, -0.8],
            "parts": [{"op": "box", "at": [0, 0.4, 0], "size": [0.3, 0.8, 0.3], "color": "#4f8a42", "family": "foliage"}],
        },
        {
            "uid": "FreeBox",
            "at": [-1.5, 0, -0.8],
            "parts": [{"op": "box", "at": [0, 0.2, 0], "size": [0.4, 0.4, 0.4], "color": "#c84b3a", "family": "wood"}],
        },
    ])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    final_spec, _, summary = refine_scene(spec, scene_dir, obs, binding, "toon", tmp_path / "work", max_rounds=2)
    assert summary["stop_reason"] == "refused_lock_conflict"
    assert summary["rounds_executed"] == 1  # Fast-stopped on round 1 without wasting round 2.
    assert any("OrangeTree" in r["reason"] for r in summary["refused_edits"])
    # Locked OrangeTree and its coupled Pot stayed untouched at exact initial position.
    by_uid = {g["uid"]: g["at"] for g in final_spec["groups"]}
    assert by_uid["OrangeTree"] == [0.75, 0.3, -0.8]
    assert by_uid["Pot"] == [0.75, 0, -0.8]


def test_fault_4_blocked_corridor_cleared_and_resume_works(tmp_path):
    """Fault 4 (堵路) + Mid-loop Resume: Unreachable doorway is diagnosed and cleared without shrinking capsule."""
    obs = _base_obs()
    binding = {
        "intent": "Keep partition walls locked, move BlockingChair to clear doorway.",
        "style": "toon",
        "objects": [
            {"uid": "Cabinet", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "PartitionLeft", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "PartitionRight", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "BlockingChair", "role": "editable", "origin": "observed", "evidence": ["f000"]},
        ],
        "relations": [],
        "walk_task": {"description": "doorway pass", "start_xz": [0.0, 1.5], "end_xz": [0.0, -1.5]},
    }
    # Partition walls seal z=0 everywhere EXCEPT doorway x in [-0.45, +0.45]; BlockingChair plugs x=0, z=0!
    spec = _anime_room_spec(extra_groups=[
        {
            "uid": "PartitionLeft",
            "at": [-1.45, 0, 0.0],
            "parts": [{"op": "box", "at": [0, 1.1, 0], "size": [2.0, 2.2, 0.2], "color": "#ddd6cc", "family": "matte"}],
        },
        {
            "uid": "PartitionRight",
            "at": [1.45, 0, 0.0],
            "parts": [{"op": "box", "at": [0, 1.1, 0], "size": [2.0, 2.2, 0.2], "color": "#ddd6cc", "family": "matte"}],
        },
        {
            "uid": "BlockingChair",
            "at": [0.0, 0, 0.0],
            "parts": [{"op": "box", "at": [0, 0.4, 0], "size": [0.55, 0.8, 0.55], "color": "#c27d4e", "family": "wood"}],
        },
    ])
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")
    d0 = diagnose(scene_dir, obs, binding, "toon")
    assert not d0["route_reachable"]
    assert "BlockingChair" in d0["blocking_uids"]

    calls = {"n": 0}

    def agent_move_chair(prompt, images, model, usage):
        calls["n"] += 1
        assert "BlockingChair" in prompt
        # The first diagonal clips the left jamb. The second clears it with room to spare.
        return json.dumps({"edits": [dict(op="move", uid="BlockingChair", delta=[dx, 0., 1.2])
                                     for dx in (-1.2, -.4)]})

    work = tmp_path / "work"
    _, final_dir, summary = refine_scene(spec, scene_dir, obs, binding, "toon", work, runner=agent_move_chair)
    assert summary["final_hard_failures"] == 0
    assert "wall plane" in summary["history"][0]["rejected"][0]["reason"]
    assert summary["accepted_edits"][0]["delta"] == [-.4, 0., 1.2]
    assert diagnose(final_dir, obs, binding, "toon")["route_reachable"]

    # Verify --resume reuses completed rounds without calling the Agent again.
    calls_before = calls["n"]
    _, _, resumed = refine_scene(spec, scene_dir, obs, binding, "toon", work, resume=True, runner=agent_move_chair)
    assert calls["n"] == calls_before
    assert resumed["final_hard_failures"] == 0

    # Regression: grazing multi-triangle blocker offset off the centerline (so `inside` is False and edge-dist runs).
    grazing = _anime_room_spec(extra_groups=[
        {
            "uid": "PartitionLeft",
            "at": [-1.45, 0, 0.0],
            "parts": [{"op": "box", "at": [0, 1.1, 0], "size": [2.0, 2.2, 0.2], "color": "#ddd6cc", "family": "matte"}],
        },
        {
            "uid": "PartitionRight",
            "at": [1.45, 0, 0.0],
            "parts": [{"op": "box", "at": [0, 1.1, 0], "size": [2.0, 2.2, 0.2], "color": "#ddd6cc", "family": "matte"}],
        },
        {
            "uid": "GrazingPost",
            "at": [0.22, 0, 0.0],
            "parts": [{"op": "box", "at": [0, 0.5, 0], "size": [0.24, 1.0, 0.24], "color": "#886644", "family": "wood"}],
        },
    ])
    g_dir = compile_spec(grazing, tmp_path / "grazing", binding, "toon")
    corridor = check_walk_corridor(Scene.load(g_dir), [0.0, 1.5], [0.0, -1.5], obs)
    assert not corridor["reachable"]
    assert "GrazingPost" in corridor["blocking_uids"]


def test_monotonic_gate_rejects_regression(tmp_path):
    """Candidate edit introducing a new collision must be rejected while preserving v0."""
    obs = _base_obs()
    binding = {
        "intent": "Restore missing box without hitting cabinet.",
        "style": "toon",
        "objects": [
            {"uid": "Cabinet", "role": "locked", "origin": "observed", "evidence": ["f000"]},
            {"uid": "RedBox", "role": "editable", "origin": "observed", "evidence": ["f000"]},
        ],
        "relations": [],
        "walk_task": {"description": "walk", "start_xz": [-0.5, 1.6], "end_xz": [-0.5, -1.6]},
    }
    spec = _anime_room_spec()
    scene_dir = compile_spec(spec, tmp_path / "v0", binding, "toon")

    # Bad Agent puts RedBox directly inside Cabinet (fixes missing_bound, but breaks collisions!).
    def bad_runner(*args, **kwargs):
        return json.dumps({"edits": [{
            "op": "upsert",
            "uid": "RedBox",
            "group": {
                "uid": "RedBox",
                "at": [1.2, 0, -0.8],
                "parts": [{"op": "box", "at": [0, 0.2, 0], "size": [0.4, 0.4, 0.4], "color": "#c84b3a", "family": "wood"}],
            },
        }]})

    _, _, summary = refine_scene(spec, scene_dir, obs, binding, "toon", tmp_path / "work", max_rounds=1, runner=bad_runner)
    assert summary["accepted_edits"] == []
    assert summary["history"][0]["rejected"]


def test_review_html_studio_design_and_xss_safety():
    cfg = {
        "style": "ink",
        "intent": "Make <script>alert(1)</script> comic room",
        "notes": "Grounded 5/5 <img onerror=x>",
        "locked": ["Floor", "Lock<x>"],
        "editable": ["RedBox"],
        "triangles": 42700,
    }
    rep = {
        "bake": {"triangles": 42700},
        "frames": ["Views/00.png", "Views/01&x'y.png", "a\\", ", alert(1)//"],
        "probe_intersections": {"before": [], "after": []},
        "save": {
            "groups": 12, "pieces": 24, "editable": 4, "bodies": 10,
            "moved": ["RedBox"], "shift": [0.1, 0, 0], "pid": 1001,
            "height": 1.65, "radius": 0.18,
            "routes": [{"id": "spawn", "requested": 2.4, "metres": 2.4, "max_lateral_m": 0.002}],
        },
        "reopen": {"pid": 1002},
    }
    html = review(cfg, rep)
    assert "<script>alert(1)</script>" not in html
    assert "<img onerror=x>" not in html
    assert "#f06a50" in html  # Ink accent color
    assert "VIEW 01 / 04" in html
    assert "Download Godot Project" in html
    assert "<kbd>Tab</kbd>" in html
    # P1 #2: FRAMES JS array must be valid JSON-escaped strings (no backslash breakout or raw &).
    assert 'const FRAMES = ["Views/00.png", "Views/01\\u0026x\'y.png", "a\\\\", ", alert(1)//"];' in html
    # P1 #3: Offline file:// Copy fallback present.
    assert "execCommand('copy')" in html
    # P2 #10: Accessible filmstrip role matches aria-pressed buttons.
    assert 'role="group"' in html

    # Also verify no-render fallback branch cleanly.
    rep_headless = {**rep, "frames": []}
    html_headless = review(cfg, rep_headless)
    assert "Headless Physics" in html_headless


def test_walk_corridor_passes_standard_75cm_doorway_without_shrinking_capsule(tmp_path):
    """A 75 cm residential doorway clears an unshrunk 0.18 m capsule; a 48 cm gap stays blocked."""
    def _doorway_spec(gap_width):
        half_gap = gap_width / 2.0
        return _anime_room_spec(extra_groups=[
            {
                "uid": "LeftWall",
                "at": [-(half_gap + 1.0), 0, 0.0],
                "parts": [{"op": "box", "at": [0, 1.1, 0], "size": [2.0, 2.2, 0.2], "color": "#ddd", "family": "matte"}],
            },
            {
                "uid": "RightWall",
                "at": [+(half_gap + 1.0), 0, 0.0],
                "parts": [{"op": "box", "at": [0, 1.1, 0], "size": [2.0, 2.2, 0.2], "color": "#ddd", "family": "matte"}],
            },
        ])

    binding = {"objects": [], "relations": [], "walk_task": {"start_xz": [0.0, 1.5], "end_xz": [0.0, -1.5]}}
    wide_dir = compile_spec(_doorway_spec(0.75), tmp_path / "wide", binding, "toon")
    assert check_walk_corridor(Scene.load(wide_dir), [0.0, 1.5], [0.0, -1.5], _base_obs())["reachable"]
    narrow_dir = compile_spec(_doorway_spec(0.48), tmp_path / "narrow", binding, "toon")
    assert not check_walk_corridor(Scene.load(narrow_dir), [0.0, 1.5], [0.0, -1.5], _base_obs())["reachable"]


def test_failed_relation_details_reports_centers_for_unstable_support():
    scene = Scene()
    scene.add_world("Vase", "Vase", trimesh.transformations.translation_matrix([0.2, 0.5, 0.3]),
                    trimesh.creation.box([0.2, 0.2, 0.2]), {})
    # Asymmetric top overhangs far in -Z so base contact hull misses XZ bbox center.
    stem = trimesh.creation.box([0.04, 0.1, 0.04]).apply_translation([0.2, 0.65, 0.34])
    bloom = trimesh.creation.box([0.2, 0.1, 0.4]).apply_translation([0.2, 0.75, 0.20])
    scene.add_world("Bouquet", "Bouquet", np.eye(4), trimesh.util.concatenate([stem, bloom]), {})
    failure = {"kind": "support", "parent": "Vase", "child": "Bouquet"}
    row, = _failed_relation_details(scene, [failure], {"objects": [], "relations": [failure]})
    assert row["stable"] is False and row["patch"] > 0
    assert row["child_center_xz"] == pytest.approx([.2, .2])
    assert row["contact_center_xz"] == pytest.approx([.2, .34], abs=.002)
    prompt = _critique_prompt(
        {"missing_bound": [], "locked": [], "relation_failures": [failure]},
        {}, {"intent": "Fix bouquet.", "objects": [], "relations": [failure]}, "toon", 1, scene=scene,
    )
    assert "stable=false" in prompt and "upsert" in prompt

    # Out-of-range gaps (including just outside [-0.008, 0.009] before rounding) omit center hints.
    for offset in (-0.00804, 0.00904):
        s_edge = Scene()
        s_edge.add_world("Vase", "Vase", trimesh.transformations.translation_matrix([0.2, 0.5, 0.3]),
                         trimesh.creation.box([0.2, 0.2, 0.2]), {})
        s_edge.add_world("Bouquet", "Bouquet", trimesh.transformations.translation_matrix([0.0, offset, 0.0]),
                         trimesh.util.concatenate([stem, bloom]), {})
        r_edge, = _failed_relation_details(s_edge, [failure], {"objects": [], "relations": [failure]})
        assert "child_center_xz" not in r_edge

    # Deep penetration (-0.2 m) with stable=False must NOT attach center-alignment hint.
    s2 = Scene()
    s2.add_world("Base", "Base", np.eye(4), trimesh.creation.box([1, .5, 1]), {})
    s2.add_world("Box", "Box", trimesh.transformations.translation_matrix([.6, .3, 0]),
                 trimesh.creation.box([.5, .5, .5]), {})
    f2 = {"kind": "support", "parent": "Base", "child": "Box"}
    r2, = _failed_relation_details(s2, [f2], {"objects": [], "relations": [f2]})
    assert r2["gap_m"] < -0.05 and "child_center_xz" not in r2


def test_ceiling_coverage_and_critique_warning():
    from scenon.create.refine_gates import ceiling_coverage

    scene = Scene()
    scene.add_world("Floor", "Floor", trimesh.transformations.translation_matrix([0, -0.1, 0]),
                    trimesh.creation.box([4.0, 0.2, 4.0]), {})
    # Outdoor / non-bool has_ceiling returns None.
    assert ceiling_coverage(scene, {"has_ceiling": False, "ceiling_y": 2.6}) is None
    assert ceiling_coverage(scene, {"has_ceiling": 1, "ceiling_y": 2.6}) is None
    # Indoor with no ceiling reports 0.0 coverage.
    cov0 = ceiling_coverage(scene, {"has_ceiling": True, "ceiling_y": 2.6})
    assert cov0 == {"coverage": 0.0, "covered_m2": 0.0, "floor_m2": 16.0, "uncovered_m2": 16.0}
    # Half-covering ceiling slab reports 0.5 coverage (also tolerating non-finite/bool ceiling_y).
    scene.add_world("Ceiling", "Ceiling", trimesh.transformations.translation_matrix([-1.0, 2.7, 0]),
                    trimesh.creation.box([2.0, 0.2, 4.0]), {"collision": False})
    cov_half = ceiling_coverage(scene, {"has_ceiling": True, "ceiling_y": True})
    assert cov_half["coverage"] == pytest.approx(0.5) and cov_half["uncovered_m2"] == pytest.approx(8.0)
    prompt_warn = _critique_prompt({"missing_bound": [], "locked": [], "ceiling_coverage": 0.677},
                                   {}, {"intent": "Fix.", "objects": []}, "toon", 1)
    assert "Ceiling enclosure warning" in prompt_warn and "67.70%" in prompt_warn
    prompt_ok = _critique_prompt({"missing_bound": [], "locked": [], "ceiling_coverage": 0.99},
                                 {}, {"intent": "Fix.", "objects": []}, "toon", 1)
    assert "Ceiling enclosure warning" not in prompt_ok
    # Empty mesh, hanging light bar, clamped ceiling_y=0, sub-0.95 rounding, and huge 10**400 integers.
    scene.add_world("Empty", "Empty", np.eye(4), trimesh.Trimesh(), {})
    assert ceiling_coverage(scene, {"has_ceiling": True, "ceiling_y": 10**400})["coverage"] == pytest.approx(0.5)
    assert "Ceiling enclosure warning" not in _critique_prompt(
        {"missing_bound": [], "locked": [], "ceiling_coverage": 10**400}, {}, {"intent": "Fix.", "objects": []}, "toon", 1,
    )
    s_low = Scene()
    s_low.add_world("Floor", "Floor", trimesh.transformations.translation_matrix([0, -0.1, 0]),
                    trimesh.creation.box([4.0, 0.2, 4.0]), {})
    s_low.add_world("Ceiling", "Ceiling", trimesh.transformations.translation_matrix([0, 1.6, 0]),
                    trimesh.creation.box([4.0, 0.2, 4.0]), {"collision": False})
    assert ceiling_coverage(s_low, {"has_ceiling": True, "ceiling_y": 0})["coverage"] == pytest.approx(1.0)
    s_fix = Scene()
    s_fix.add_world("Floor", "Floor", trimesh.transformations.translation_matrix([0, -0.1, 0]),
                    trimesh.creation.box([4.0, 0.2, 4.0]), {})
    s_fix.add_world("Ceiling", "Ceiling", trimesh.transformations.translation_matrix([0, 2.7, 0]),
                    trimesh.creation.box([3.79984, 0.2, 4.0]), {"collision": False})
    s_fix.add_world("LightBar", "LightBar", trimesh.transformations.translation_matrix([1.94, 2.0, 0]),
                    trimesh.creation.box([0.12, 0.2, 2.0]), {"collision": False})
    assert ceiling_coverage(s_fix, {"has_ceiling": True, "ceiling_y": 2.6})["coverage"] < 0.95
    # Exact 95% (4.75 / 5.0) must not false-warn due to float epsilon, while 0.9499 displays 94.99%.
    s_95 = Scene()
    s_95.add_world("Floor", "Floor", trimesh.transformations.translation_matrix([0, -0.1, 0]),
                   trimesh.creation.box([5.0, 0.2, 4.0]), {})
    s_95.add_world("Ceiling", "Ceiling", trimesh.transformations.translation_matrix([0, 2.7, 0]),
                   trimesh.creation.box([4.75, 0.2, 4.0]), {"collision": False})
    assert ceiling_coverage(s_95, {"has_ceiling": True, "ceiling_y": 2.6})["coverage"] == 0.95
    p_9499 = _critique_prompt({"missing_bound": [], "locked": [], "ceiling_coverage": 0.9499},
                              {}, {"intent": "Fix.", "objects": []}, "toon", 1)
    assert "94.99%" in p_9499 and "95.0%" not in p_9499


def test_checkpoint_invalidation_is_confined(tmp_path):
    spec = _anime_room_spec()
    binding = dict(intent="Keep cabinet", objects=[dict(uid="Cabinet", role="static")],
                   walk_task=dict(start_xz=[0, 1.5], end_xz=[0, -1.5]))
    scene = compile_spec(spec, tmp_path, binding, "toon")
    work = tmp_path / "work"
    rounds = work / "rounds"

    def invalidate():
        refine_scene(spec, scene, _base_obs(), binding, "toon", work, max_rounds=0)

    keep = ["reports", "renders", "recovery", "r01", "r1.old"]
    for name in [*keep, "r1", "r25"]:
        (rounds/name).mkdir(parents=True)
        (rounds/name/"marker").write_text(name)
    invalidate()
    assert not (rounds/"r1").exists() and not (rounds/"r25").exists()
    for name in keep:
        assert (rounds/name/"marker").read_text() == name

    external = tmp_path/"external"
    (external/"r2").mkdir(parents=True)
    marker = external/"r2/marker"
    marker.write_text("safe")
    (rounds/"r2").mkdir()
    for link in [rounds/"r3", rounds/"r2/link", rounds/"r0/link"]:
        link.symlink_to(external, target_is_directory=True)
        with pytest.raises(ValueError):
            invalidate()
        assert marker.read_text() == "safe" and (rounds/"r2").exists()
        link.unlink()
    rounds.rename(work/"saved")
    rounds.symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError):
        invalidate()
    assert marker.read_text() == "safe" and not (external/"r0").exists()


@pytest.fixture
def exposure_scene(tmp_path):
    cap = _make_synthetic_capture(tmp_path / "cap")
    obs = _base_obs()
    obs.update(partition=evaluation_partition(Capture(cap).poses), t_canon=np.eye(4).tolist(),
               capture_dir=str(cap))
    obs["key_views"][0]["image"] = str(cap / "images/frame_0000.jpg")
    binding = dict(intent="Keep cabinet", objects=[dict(uid="Cabinet", role="editable")],
                   exposure_frames=dict(color=[0], walk=[1], tracking=[]),
                   walk_task=dict(start_xz=[0, 1.5], end_xz=[0, -1.5]))
    return cap, obs, binding


def test_heldout_requires_stage1_geometry_provenance(tmp_path, exposure_scene):
    cap, obs, binding = exposure_scene
    del obs["geometry_sample_frames"]
    scene = compile_spec(_anime_room_spec(), tmp_path, binding, "toon")
    result = diagnose(scene, obs, binding, "toon", capture_dir=cap, include_test=True)
    assert result["depth_score"] is not None and result["heldout_test_score"] is None
    assert result["heldout"]["exposure_complete"] is False
    assert result["heldout"]["reason"] == "Missing Stage 1 geometry exposure provenance"
    assert result["heldout"]["scored_ids"] == []


@pytest.mark.parametrize("source", [None, "camera_fallback", "observed"])
def test_legacy_exposure_unavailable(tmp_path, exposure_scene, source):
    cap, obs, binding = exposure_scene
    if source:
        binding["walk_task"].update(start_source=source, end_source=source)
    scene = compile_spec(_anime_room_spec(), tmp_path, binding, "toon")

    def score():
        return diagnose(scene, obs, binding, "toon", capture_dir=cap, include_test=True)

    assert score()["heldout_test_score"] is not None
    del binding["exposure_frames"]
    legacy = score()
    assert legacy["depth_score"] is not None and legacy["heldout_test_score"] is None
    assert legacy["heldout"]["reason"] == "Missing exposure provenance"
    assert legacy["heldout"]["exposure_complete"] is False


def test_accepted_round_exposure_survives_replay(tmp_path, exposure_scene):
    cap, obs, binding = exposure_scene
    spec = _anime_room_spec()
    cabinet = spec["groups"].pop()
    scene = compile_spec(spec, tmp_path, binding, "toon")
    args = spec, scene, obs, binding, "toon", tmp_path
    options = dict(capture_dir=cap, max_rounds=1, resume=True)
    images = [Path(obs["key_views"][0]["image"]), tmp_path / "extra.jpg"]

    def restore(prompt, shown, model, usage):
        assert shown == images
        return json.dumps({"edits": [dict(op="upsert", uid="Cabinet", group=cabinet)]})

    refine_scene(*args, capture_dir=cap, max_rounds=0)
    baseline = tmp_path / "rounds/r0/exposures.json"
    before = read(baseline)
    _, _, first = refine_scene(*args, **options, render_images=images, runner=restore)
    assert first["accepted_edits"] and first["heldout_test_score"] is None
    record = read(tmp_path / "rounds/r1/record.json")
    assert record["exposure_complete"] is False
    assert record["exposure_frames"]["refinement"] == [0]

    # Replay must also work if the r0 ledger predates this accepted round.
    write(baseline, before)
    _, _, resumed = refine_scene(*args, **options, render_images=[], runner=lambda *a: pytest.fail("reran agent"))
    assert resumed["accepted_edits"] == first["accepted_edits"]
    assert resumed["heldout_test_score"] is None
    assert resumed["heldout"]["exposure_complete"] is False
    assert resumed["heldout"]["exclusions"]["refinement"] == [0]
    assert read(baseline)["complete"] is False
    assert read(baseline)["frames"]["refinement"] == [0]


def test_unknown_refinement_exposure_survives_resume(tmp_path):
    spec = _anime_room_spec()
    binding = dict(intent="Keep cabinet", objects=[dict(uid="Cabinet", role="static")],
                   exposure_frames=dict(color=[], walk=[], tracking=[]),
                   walk_task=dict(start_xz=[0, 1.5], end_xz=[0, -1.5]))
    scene = compile_spec(spec, tmp_path, binding, "toon")
    obs = _base_obs()
    obs["key_views"][0]["image"] = str(tmp_path/"key.jpg")
    obs["partition"]["test"] = [2]
    args = spec, scene, obs, binding, "toon", tmp_path
    refine_scene(*args, max_rounds=0, render_images=[tmp_path/"key.jpg", tmp_path/"unknown.jpg"])
    _, _, summary = refine_scene(*args, max_rounds=0, resume=True)
    assert summary["heldout"]["reason"] == "Missing exposure provenance"
    assert summary["heldout"]["exclusions"]["refinement"] == [0]


@pytest.mark.parametrize("case", ["flush", "penetration", "open", "attach", "prop"])
def test_component_collision_gate(tmp_path, case):
    from scenon.create import refine_gates

    # The second wall component makes the aggregate AABBs overlap even at a flush seam.
    a, b = ("Desk", "Stool") if case == "prop" else ("Fireplace", "Walls")
    pair = [a, b]
    left = trimesh.creation.box()
    if case == "open":
        left.update_faces(np.arange(len(left.faces) - 1))
    wall = trimesh.creation.box().apply_translation([1 if case == "flush" else .949, 0, 0])
    return_wall = trimesh.creation.box().apply_translation([0, 0, 2])
    scene = Scene()
    scene.add_world(a, None, np.eye(4), left, {})
    scene.add_world(b, None, np.eye(4), trimesh.util.concatenate([wall, return_wall]), {})
    relations = [dict(kind="attach", parent=a, child=b)] if case == "attach" else []
    binding = dict(objects=[], relations=relations, walk_task=dict(start_xz=[0, 1], end_xz=[0, -1]))
    with (patch.object(Scene, "load", return_value=scene),
          patch.object(refine_gates, "geometry_digest", return_value="synthetic"),
          patch.object(refine_gates, "_has_valid_probe", return_value=True),
          patch.object(refine_gates, "check_walk_corridor",
                       return_value=dict(reachable=True, blocking_uids=[], clearance_boxes=[]))):
        diag = diagnose(tmp_path, {}, binding, "genshin", reference=scene)
    assert diag["raw_intersections"] == [pair]
    detail, = diag["intersection_details"]
    component, = detail["components"]
    assert component["component_ids"] and component["evidence"]
    blocking = case in ("penetration", "open", "prop")
    assert diag["collisions"] == ([pair] if blocking else [])
    assert diag["hard_failures"] == int(blocking)
    if case == "flush":
        assert diag["architectural_contacts"] == [pair] and component["volume_m3"] == 0
    elif case == "attach":
        assert diag["attachment_exemptions"] == [pair] and "rigid" in detail["exemption_reason"]
    elif case == "open":
        assert diag["unresolved_intersections"] == [pair] and component["volume_m3"] is None
    else:
        assert diag["confirmed_penetrations"] == [pair]
        assert component["volume_m3"] == pytest.approx(.051)
        assert component["signed_overlap_m"] == pytest.approx([.051, 1, 1])
        assert diag["prop_collisions"] == ([pair] if case == "prop" else [])


@pytest.mark.parametrize("depth_mm,closed,kind", [
    (.000206, True, "boundary"), (.5, True, "boundary"), (3., True, "penetration"),
    (7., True, "penetration"), (51., True, "penetration"), (.000206, False, "unresolved"),
])
def test_component_seam_measurements(depth_mm, closed, kind):
    from scenon.create.geometry import collision_diagnostics

    left = trimesh.creation.box()
    if not closed:
        left.update_faces(np.arange(len(left.faces) - 1))
    right = trimesh.creation.box().apply_translation([1 - depth_mm / 1000, 0, 0])
    diag = collision_diagnostics({"Floor": left, "Panel": right})
    pair = [["Floor", "Panel"]]
    assert diag["raw_intersections"] == pair
    component, = diag["intersection_details"][0]["components"]
    assert component["classification"] == kind
    assert component["signed_overlap_m"] == pytest.approx([depth_mm / 1000, 1, 1])
    assert component["volume_m3"] == (pytest.approx(depth_mm / 1000) if closed else None)
    assert diag["architectural_contacts"] == (pair if kind == "boundary" else [])
    assert diag["confirmed_penetrations"] == (pair if kind == "penetration" else [])
    assert diag["unresolved_intersections"] == (pair if kind == "unresolved" else [])
    assert diag["collisions"] == (pair if kind != "boundary" else [])


@pytest.mark.parametrize("wall_first", [True, False])
def test_horse_artwork_settles_inside_east_wall(wall_first):
    from copy import deepcopy
    from scenon.create.refine_gates import enclosure_violation

    scene = Scene()
    wall = trimesh.creation.box(bounds=[[5.152, 0, -1.336], [5.292, 2.792, 6.524]])
    west = wall.copy().apply_translation([-7.227, 0, 0])
    art = trimesh.creation.box(bounds=[[5.073, 1.124, -.884], [5.152 + .000055 / 1000, 1.688, -.434]])
    items = [("Walls", trimesh.util.concatenate([wall, west])), ("HorseArtwork", art)]
    for uid, mesh in items if wall_first else reversed(items):
        scene.add_world(uid, None, np.eye(4), mesh, {})
    floor = [-2.648, 5.155, -2.427, 6.524]
    fixed, audit = settle(scene, ["HorseArtwork"], floor_bounds=floor, limit=.65)
    dx, dy, dz = audit["shifts"]["HorseArtwork"]
    assert -.005 <= dx < 0 and dy == dz == 0 and audit["after"]["passed"]
    assert fixed.instances["HorseArtwork"].world_mesh().bounds[1, 0] <= 5.152
    binding = dict(objects=[dict(uid="HorseArtwork", role="editable", origin="observed")])
    assert enclosure_violation(scene, fixed, binding, floor) is None
    escaped = deepcopy(scene)
    escaped.instances["HorseArtwork"].transform[0, 3] += .221
    assert "floor" in enclosure_violation(scene, escaped, binding, floor)
    assert "wall" in enclosure_violation(scene, escaped, binding, None)
    diag = dict(missing_bound=[], locked=["Walls"], collisions=[["Walls", "HorseArtwork"]], floor_bounds=floor)
    prompt = _critique_prompt(diag, {}, dict(binding, intent="Repair"), "genshin", 1, scene)
    bounds = json.loads(prompt.split("Defect object world AABB bounds (meters):\n")[1].split("\n\n")[0])
    contact, = bounds["HorseArtwork"]["wall_contacts"]
    assert contact["inward_normal"] == [-1, 0, 0]
    assert contact["depth_m"] == pytest.approx(.000055 / 1000)


@pytest.mark.parametrize("style", ["toon", "genshin"])
def test_missing_observed_upsert_must_fit_room(tmp_path, style):
    obs = dict(_base_obs(), floor_bounds=[-3, 3, -3, 3], ceiling_y=2.7)
    spec = _anime_room_spec([dict(uid="WallEast", at=[2.45, 1.35, 0],
                                  parts=[dict(op="box", size=[.1, 2.7, 6])])])
    spec["groups"][0]["parts"][0]["size"] = [6, .2, 6]
    binding = dict(intent="Restore box", style=style, relations=[],
                   objects=[dict(uid="Cabinet", role="editable"),
                            dict(uid="Box", role="editable", origin="observed")],
                   walk_task=dict(start_xz=[0, 1], end_xz=[0, -1]))
    scene = compile_spec(spec, tmp_path / "draft", binding, style)
    part = dict(op="box", at=[0, .2, 0], size=[.4, .4, .4])
    positions = [[8, 5, 6], [-2.9, 0, 0], [-1, 2.5, 0], [-1, -1, 0], [2.75, 0, 0], [-1, 0, 0]]
    edits = [dict(op="upsert", uid="Box", group=dict(uid="Box", at=p, parts=[part])) for p in positions]
    with patch("scenon.create.refine.agent.request", return_value=json.dumps(dict(edits=edits))):
        _, _, report = refine_scene(spec, scene, obs, binding, style, tmp_path / "work", max_rounds=1)
    assert report["v0_hard_failures"] == 1 and report["final_hard_failures"] == 0
    accepted, = report["accepted_edits"]
    assert accepted["group"]["at"] == positions[-1]
    reasons = [edit["reason"] for edit in report["history"][0]["rejected"]]
    expected = ["floor bounds", "floor bounds", "ceiling plane", "floor plane", "wall plane"]
    assert all(label in reason for label, reason in zip(expected, reasons, strict=True))


def test_diagonal_repair_checks_full_wall_interval():
    from scenon.create.refine_gates import enclosure_violation

    def scene_at(position):
        scene = Scene()
        scene.add_world("Walls", None, np.eye(4), trimesh.creation.box([.1, 2, 2]), {})
        pose = trimesh.transformations.translation_matrix(position)
        scene.add_world("Box", None, pose, trimesh.creation.box([.4] * 3), {})
        return scene

    binding = dict(objects=[dict(uid="Box", role="editable")])
    before = scene_at([-.75, 0, 2.25])
    assert "wall" in enclosure_violation(before, scene_at([.75, 0, 0]), binding, None)
    # On these paths the three overlap intervals have no common time.
    assert enclosure_violation(before, scene_at([.75, 0, 1]), binding, None) is None
    assert enclosure_violation(before, scene_at([.75, 3, 0]), binding, None) is None
    # Flush contact is allowed, but moving through the panel from that contact is not.
    flush = scene_at([0, 0, 1.2])
    assert enclosure_violation(before, flush, binding, None) is None
    assert "wall" in enclosure_violation(flush, scene_at([0, 0, -1.5]), binding, None)


def test_repair_cannot_reduce_collisions_by_leaving_floor(tmp_path):
    spec = _anime_room_spec([dict(uid="Box", at=[1.55, 0, -.8],
                             parts=[dict(op="box", at=[0, .1, 0], size=[.2, .2, .2])])])
    obs = dict(_base_obs(), floor_bounds=[-2.5, 1.65, -2.5, 2.5])
    binding = dict(intent="Keep box inside", objects=[dict(uid="Cabinet", role="locked"),
                   dict(uid="Box", role="editable", origin="observed")], relations=[],
                   walk_task=dict(start_xz=[-1, 1], end_xz=[-1, -1]))
    scene = compile_spec(spec, tmp_path / "draft", binding, "toon")
    edits = [dict(op="move", uid="Box", delta=[dx, 0, 0]) for dx in (.25, -.95)]
    with patch("scenon.create.refine.agent.request", return_value=json.dumps(dict(edits=edits))):
        _, _, summary = refine_scene(spec, scene, obs, binding, "toon", tmp_path / "work", max_rounds=1)
    assert "floor bounds" in summary["history"][0]["rejected"][0]["reason"]
    assert summary["accepted_edits"][0]["delta"] == [-.95, 0, 0]
    assert summary["final_hard_failures"] == 0


def test_visual_offenders_reach_author_repair_amid_locked_collisions(tmp_path):
    groups = [dict(uid=uid, collider=False, at=[x, 0, z],
                   parts=[dict(op="box", at=[0, .05, 0], size=[.1, .1, .1])])
              for uid, x, z in [("SideTablePlant", 1, 1), ("SideTableKeepsakes", 1, 1.07)]]
    groups.append(dict(uid="FixedBox", at=[1.2, 0, -.8],
                       parts=[dict(op="box", at=[0, .1, 0], size=[.1, .2, .1])]))
    spec = _anime_room_spec(groups)
    binding = dict(intent="Separate decorations", style="genshin", relations=[],
                   objects=[dict(uid="Cabinet", role="locked"), dict(uid="FixedBox", role="locked")],
                   walk_task=dict(start_xz=[-1, 1], end_xz=[-1, -1]))
    scene = compile_spec(spec, tmp_path/"draft", binding, "genshin")
    move = dict(op="move", uid="SideTablePlant", delta=[0, 0, -.05])
    with (patch("scenon.create.refine_gates._has_valid_probe", return_value=True),
          patch("scenon.create.refine.agent.request", return_value=json.dumps(dict(edits=[move]))) as repair):
        _, _, summary = refine_scene(spec, scene, _base_obs(), binding, "genshin", tmp_path/"work", max_rounds=1)
    repair.assert_called_once()
    assert summary["v0_hard_failures"] == 2
    assert summary["final_diagnosis"]["collisions"] == [["Cabinet", "FixedBox"]]
    assert summary["accepted_edits"][0]["source"] == "agent"


@pytest.mark.parametrize("yaw", [0, 30])
@pytest.mark.parametrize("mm", [.000206, .250, .500, .500001, 3.])
def test_closed_seam_classification_is_rotation_independent(mm, yaw):
    from scenon.create.geometry import collision_diagnostics

    rotate = trimesh.transformations.rotation_matrix(np.deg2rad(yaw), [0, 1, 0])
    a = trimesh.creation.box().apply_transform(rotate)
    b = trimesh.creation.box().apply_translation([1 - mm/1000, 0, 0]).apply_transform(rotate)
    diag = collision_diagnostics({"A": a, "B": b})
    hit, = diag["intersection_details"][0]["components"]
    assert hit["volume_m3"] == pytest.approx(mm/1000)
    assert hit["classification"] == ("boundary" if mm <= .5 else "penetration")
    assert diag["raw_intersections"] == [["A", "B"]]
    assert diag["collisions"] == diag["confirmed_penetrations"] == ([] if mm <= .5 else [["A", "B"]])


@pytest.mark.parametrize("center", [0., .49975])
def test_thin_buried_solid_blocks_even_close_to_surface(center):
    from scenon.create.geometry import collision_diagnostics

    inner = trimesh.creation.box([.0004, .4, .3]).apply_translation([center, 0, 0])
    diag = collision_diagnostics({"Inner": inner, "Outer": trimesh.creation.box()})
    hit, = diag["intersection_details"][0]["components"]
    assert hit["classification"] == "penetration" and hit["volume_m3"] == pytest.approx(inner.volume)
    assert diag["raw_intersections"] == diag["confirmed_penetrations"] == diag["collisions"] == [["Inner", "Outer"]]


@pytest.mark.parametrize("format", ["indexed", "welded", "triangles"])
def test_components_keep_abutting_ceiling_shells(format):
    from scenon.core.collision import components

    boxes = [trimesh.creation.box(bounds=[[lo, 3.078, -.867], [hi, 3.228, 9.569]])
             for lo, hi in [(-3.018, -2.9700), (-2.9700, 2.788)]]
    mesh = trimesh.util.concatenate(boxes)
    if format == "welded":
        mesh.merge_vertices()
    if format == "triangles":
        mesh.unmerge_vertices()
    parts = components(mesh)
    assert len(parts) == 2 and all(p.is_watertight and p.is_volume and len(p.faces) == 12 for p in parts)
    assert sorted(p.volume for p in parts) == pytest.approx(sorted(p.volume for p in boxes))


def test_components_preserve_open_box():
    from scenon.core.collision import components

    box = trimesh.creation.box()
    box.update_faces(np.arange(11))
    box.unmerge_vertices()
    part, = components(box)
    assert len(part.faces) == 11 and not part.is_watertight


@pytest.mark.parametrize("ceiling_mesh", [False, True])
def test_horse_artwork_repair_stays_between_floor_and_ceiling(tmp_path, ceiling_mesh):
    def slab(uid, lo, hi):
        lo, hi = np.array(lo), np.array(hi)
        return dict(uid=uid, parts=[dict(op="box", at=((lo + hi)/2).tolist(), size=(hi - lo).tolist())])

    groups = [slab("Floor", [-2.648, -.2, -2.427], [5.155, 0, 6.524]),
              slab("Walls", [5.152, 0, -1.336], [5.292, 2.792, 6.524]),
              slab("HorseArtwork", [5.075, 1.124, -.884], [5.154, 1.688, -.434])]
    obs = dict(_base_obs(), floor_bounds=[-2.648, 5.155, -2.427, 6.524], ceiling_y=2.792)
    if ceiling_mesh:
        groups.append(slab("Ceiling", [-2.648, 2.792, -2.427], [5.155, 2.972, 6.524]))
        del obs["ceiling_y"]
    spec = dict(groups=groups)
    binding = dict(intent="Keep artwork", style="genshin", objects=[
        dict(uid="HorseArtwork", role="editable", origin="observed")],
        relations=[], walk_task=dict(start_xz=[0, 1], end_xz=[0, -1]))
    scene = compile_spec(spec, tmp_path/"draft", binding, "genshin")
    edits = [dict(op="move", uid="HorseArtwork", delta=d) for d in ([0, 2, 0], [0, -2, 0], [-.004, 0, 0])]
    with (patch("scenon.create.refine.settle_layout", return_value=(None, {"shifts": {}})),
          patch("scenon.create.refine_gates._has_valid_probe", return_value=True),
          patch("scenon.create.refine.agent.request", return_value=json.dumps(dict(edits=edits)))):
        _, _, report = refine_scene(spec, scene, obs, binding, "genshin", tmp_path/"work", max_rounds=1)
    assert report["v0_hard_failures"] == 1 and report["final_hard_failures"] == 0
    up, down = report["history"][0]["rejected"]
    assert "ceiling plane" in up["reason"] and "floor plane" in down["reason"]
    accepted, = report["accepted_edits"]
    assert accepted["delta"] == [-.004, 0, 0]
