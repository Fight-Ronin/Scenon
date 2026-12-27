"""Native inputs, fail-closed publishing and an optional real engine smoke test."""
import json
import os
from subprocess import CompletedProcess
from zipfile import ZipFile

import numpy as np
import pytest
import trimesh as tm

from scenon.core.json_io import read, write
from scenon.core.styles import runtime_profile
from scenon.core.scene import Instance, Part, Scene
from scenon.delivery.build import check_endpoint, deliver, launch
from scenon.delivery.config import prepare


def room(path, grouped=False):
    scene = Scene(grouped=grouped)
    for uid, at, size in [("Ground", [0, -.1, 0], [5, .2, 5]),
                          ("Seat", [1, .3, 0], [.6]*3), ("Other", [-1, .3, 0], [.6]*3)]:
        pose = tm.transformations.translation_matrix(at)
        mesh = tm.creation.box(size)
        if grouped:
            parts = {uid + "_wood": Part(mesh, {"family": "wood"})}
            scene.instances[uid] = Instance("Box", pose, parts)
        else:
            scene.add_world(uid, "Box", pose, mesh, {}, mesh if uid == "Seat" else None)
    scene.save(path)
    return scene


def settings(path, **extra):
    data = dict(views=[dict(eye=[0, 1.6, 1.5], at=[0, 1, 0])], editable=["Seat"],
                player=dict(feet=[0, .035, 1.5], at=[0, 1.5, -1], height=1.7, radius=.2, walk_m=2),
                locked=["Ground"], probe=dict(uid="Seat", shift=[.1, 0, 0]))
    write(path, {**data, **extra})
    return path


@pytest.mark.parametrize("style", ["lowpoly", "voxel", "ink", "toon"])
def test_portable_source(tmp_path, style):
    grouped = style in ("ink", "toon")
    folder = tmp_path / ("Scene" if grouped else {"lowpoly": "LowPoly", "voxel": "Voxel"}[style])
    room(folder, grouped)
    (folder / "random.gd").write_text("Never include input scripts")
    source = tmp_path / "Source"
    _, config, models = prepare(folder, source, style, settings(tmp_path / "options.json"))
    assert config["objects"]["Seat"]["center"] == pytest.approx([1, .3, 0])
    assert config["objects"]["Seat"]["original_collision"] == (not grouped)
    assert not (source / "random.gd").exists()
    assert len(models) == (1 if grouped else 2)
    assert all(path.read_bytes() == (folder / path.name).read_bytes() for path in models)
    _, rebuilt, _ = prepare(source, tmp_path / "Copy", style)
    assert config == rebuilt
    with pytest.raises(ValueError):
        prepare(source, tmp_path / "Wrong", "ink" if style != "ink" else "toon")


def test_guide_and_style_selection(tmp_path):
    room(tmp_path / "Voxel")
    meta = tmp_path / "effective"
    meta.mkdir()
    write(meta / "items.json", ["Seat"])
    write(meta / "guide.json", [[t, 0, 1.5, 1-t, 0, 1, -3, 61] for t in range(3)])
    _, cfg, _ = prepare(tmp_path, tmp_path / "Result", "voxel")
    assert cfg["probe"]["uid"] == "Seat"
    assert cfg["player"]["walk_m"] == 1
    assert cfg["routes"] == [{"id": "guide-2", "from": [0, 0], "to": [0, -1]}]
    with pytest.raises(ValueError, match="Wrong native"):
        prepare(tmp_path / "Voxel", tmp_path / "Other", "lowpoly")


@pytest.mark.parametrize("change", [
    {"locked": ["Seat"]}, {"locked": ["absent"]}, {"editable": []},
    {"probe": {"uid": "Seat", "shift": [0, 0, 0]}},
    {"relations": [{"parent": "Seat", "child": "ghost", "kind": "attach"}]},
    {"routes": [{"id": "spawn", "to": [0, 1]}]}, {"objects": {}},
])
def test_reject_bad_request_before_publish(tmp_path, change):
    room(tmp_path / "LowPoly")
    with pytest.raises(ValueError):
        deliver(tmp_path, tmp_path / "Out", "lowpoly", "missing",
                settings=settings(tmp_path / "options.json", **change))
    assert not (tmp_path / "Out").exists()


def test_block_new_intersections_without_editing_the_source(tmp_path):
    scene = room(tmp_path)
    with pytest.raises(ValueError, match="intersections"):
        check_endpoint(scene, {"moved": ["Seat"], "shift": [-2, 0, 0]})
    np.testing.assert_array_equal(scene.instances["Seat"].transform[:3, 3], [1, .3, 0])


def test_fatal_even_if_godot_exits_zero(tmp_path, monkeypatch):
    result = CompletedProcess([], 0, stdout="SCRIPT ERROR: invalid call\nBAKE PASS {}")
    monkeypatch.setattr("scenon.delivery.build.subprocess.run", lambda *a, **kw: result)
    with pytest.raises(RuntimeError, match="Godot bake failed"):
        launch("godot", tmp_path, "bake", [], "BAKE PASS ")


@pytest.mark.skipif(not os.getenv("GODOT"), reason="Set GODOT to run archive and physics tests")
@pytest.mark.parametrize("style", ["lowpoly", "voxel", "ink", "toon"])
def test_engine(tmp_path, style):
    root = tmp_path / "Input Scene"
    room(root, style in ("ink", "toon"))
    out = tmp_path / "Published"
    options = settings(tmp_path / "options.json", intent="<script>unsafe()</script>",
                       relations=[{"kind": "support", "parent": "Seat", "child": "Other"}])
    data = deliver(root, out, style, os.environ["GODOT"], settings=options)
    with ZipFile(out / "Game.zip") as archive:
        profile = runtime_profile(style)
        assert json.loads(archive.read("Game/world.json"))["style_profile"] == profile
        assert "style_profile" not in read(out / "Source/delivery.json")
        review = (out / "Review.html").read_text()
        assert profile["label"] in review and f'--accent: {profile["accent_color"]};' in review
        assert {"Game/project.godot", "Game/Walk.tscn", "Game/Atelier.scn"} <= set(archive.namelist())
        assert not any(".godot/" in p for p in archive.namelist())
    assert data["save"]["moved"] == ["Seat", "Other"]
    assert data["save"]["pid"] != data["reopen"]["pid"]
    assert data["reopen"]["save_roundtrip"]
    assert not data["frames"] and len(data["save"]["routes"]) == 2
    assert "<script>unsafe()" not in (out / "Review.html").read_text()
    assert read(out / "verified.json")["style"] == style
    with pytest.raises(FileExistsError):
        deliver(root, out, style, os.environ["GODOT"], settings=options)


@pytest.mark.skipif(not os.getenv("GODOT"), reason="Set GODOT to test a blocked route")
def test_blocked_route(tmp_path):
    root = tmp_path / "Voxel"
    room(root)
    options = settings(tmp_path / "options.json", routes=[{"id":"blocked", "from":[1,1], "to":[1,-1]}])
    with pytest.raises(RuntimeError, match="Route failed"):
        deliver(root, tmp_path / "Out", "voxel", os.environ["GODOT"], settings=options)
    assert not (tmp_path / "Out").exists()
