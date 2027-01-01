"""End-to-end outdoor delivery packaging and stylization integration checks."""
from pathlib import Path
from zipfile import ZipFile

import pytest

from scenon.core.json_io import read
from scenon.create.compile import build_delivery_settings
from scenon.delivery.build import deliver
from scenon.tests.test_genshin_delivery import godot
from scenon.tests.test_outdoor_horizon import _garden


@pytest.mark.parametrize("has_ceiling", [False, True])
def test_deliver_outdoor_horizon_packaging_and_indoor_isolation(tmp_path: Path, godot, has_ceiling: bool):
    scene = _garden(textured=False)
    scene_dir = tmp_path / "scene"
    scene.save(scene_dir)

    matched = {"eye": [-1.8, 1.5, 1.8], "at": [0.0, 0.8, 0.0], "up": [0, 1, 0], "fov": 55.0}
    obs = {
        "has_ceiling": has_ceiling,
        "floor_bounds": [-2.5, 2.5, -2.5, 2.5],
        "key_views": [matched],
    }
    binding = {
        "intent": "Outdoor horizon delivery integration test",
        "style": "toon",
        "style_reason": "test",
        "walk_task": {"start_xz": [-1.4, 1.4], "end_xz": [-1.4, -1.4], "description": "walk"},
        "objects": [{"uid": "Seat", "role": "editable", "origin": "observed", "tracked_confirmed": True}],
        "relations": [{"parent": "Floor", "child": "Seat", "kind": "support"}],
        "probe": {"uid": "Seat", "shift_hint": [0.1, 0.0, 0.0]},
    }
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    settings_path = build_delivery_settings(
        scene_dir, obs, binding, "toon", work_dir, strict_route=False, archived_views=[matched],
    )
    settings = read(settings_path)
    if has_ceiling:
        assert "outdoor_horizon" not in settings
    else:
        assert "outdoor_horizon" in settings
        assert settings["outdoor_horizon"]["ground_color"] == "a28c77"
        assert settings["outdoor_horizon"]["source_part"] == "Lawn"

    out_dir = tmp_path / ("indoor_out" if has_ceiling else "outdoor_out")
    deliver(scene_dir, out_dir, "toon", godot, settings=settings_path, render=False)
    with ZipFile(out_dir / "Game.zip") as zf:
        names = set(zf.namelist())
        assert ("Game/horizon.gd" in names) is (not has_ceiling)
    saved = read(out_dir / "Source" / "delivery.json")
    assert ("outdoor_horizon" in saved) is (not has_ceiling)
    assert not saved.get("reflection_probe")
