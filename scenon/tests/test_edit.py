"""Offline edit plans against real Creation meshes and headless Godot."""
import errno
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from scenon.cli import main
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.core.style_spec import load_style_spec
from scenon.create import agent, assets, edit_io
from scenon.create.author import compile_spec, validate_ground_mounts
from scenon.create.bind import binding_fingerprint
from scenon.create.edit import _disjoint, edit_world
from scenon.create.looks import ORGANIC_PART_GUIDANCE
from scenon.create.restyle import restyle_world
from scenon.creation.restyle import assert_geometry_preserved, current_style_spec
from scenon.delivery import build
from scenon.style.packs import PACKS
from scenon.tests.test_genshin_delivery import godot
from scenon.tests.test_restyle import _fixture, _tree, _verified


THEME = dict(version=1, id="orchard", label="Orchard", description="Peach light over moss", base_style="genshin",
             palette=["#f1c79d", "#c4d6ac", "#804528"], materials={"oak_planks": {"tint_hex": "#804528"}},
             lighting={"sun_color": "#ffad82", "ambient": .31})
MOVE = dict(op="move", uid="Cabinet", delta=[0, 0, .25])
ROTATE = dict(op="rotate", uid="Cabinet", delta_yaw=25)
TREE = dict(op="upsert", uid="Sapling", mount="floor", group=dict(uid="Sapling", at=[-1.2, 0, 1], yaw=10, parts=[
    dict(op="branch", path=[[0, 0, 0], [0, .9, 0]], r0=.08, r1=.04, family="wood"),
    dict(op="canopy", at=[0, 1, 0], size=[.8, .7, .8], density=2, family="foliage"),
    dict(op="rock", at=[.22, .1, .1], size=[.24, .2, .25], crispness=.5, family="matte")]))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected live model or hero generation")

    monkeypatch.setattr(agent, "codex_executable", forbidden)
    monkeypatch.setattr(assets, "_cloud", forbidden)
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        # Sandboxed Godot lacks Keychain access. Only the temporary projects use the system PEM.
        launch = build.launch

        def with_system_ca(engine, game, *args, **kwargs):
            override = game / "override.cfg"
            override.write_text('[network]\ntls/certificate_bundle_override="/etc/ssl/cert.pem"\n')
            try:
                return launch(engine, game, *args, **kwargs)
            finally:
                override.unlink()

        monkeypatch.setattr(build, "launch", with_system_ca)


def _runner(**plan):
    return lambda *args: json.dumps(plan)


def _work(root, style="genshin", outdoor=False):
    work = _fixture(root, style, outdoor=outdoor)
    obs = read(work / "stage1_observation.json")
    obs.update(t_canon=np.eye(4).tolist(), calibration_sha256="c" * 64)
    binding = read(work / "stage2_binding.json")
    binding["objects"][0]["mount"] = "floor"
    binding["calibration_sha256"] = obs["calibration_sha256"]
    binding["binding_sha256"] = binding_fingerprint(binding, obs)
    write(work / "stage1_observation.json", obs)
    write(work / "stage2_binding.json", binding)
    return work


def _inventory(work, *names):
    obs = read(work / "stage1_observation.json")
    obs["key_views"] = [dict(obs["key_views"][0], frame=i, image=name) for i, name in enumerate(names)]
    binding = read(work / "stage2_binding.json")
    binding["binding_sha256"] = binding_fingerprint(binding, obs)
    write(work / "stage1_observation.json", obs)
    write(work / "stage2_binding.json", binding)


def _turn(work, dest, **plan):
    return edit_world(work, dest, "Edit this space", skip_deliver=True, runner=_runner(**plan))


def _groups(work):
    return {g["uid"]: g for g in read(work / "stage3_spec.json")["groups"]}


def _geometry(scene, uid):
    obj = scene.instances[uid]
    return obj.transform.tobytes(), obj.world_mesh().triangles.tobytes()


def test_command_registration_and_arguments(capsys):
    for args in ([], ["edit"]):
        result = subprocess.run([sys.executable, "-B", "-m", "scenon", *args, "--help"], check=True,
                                text=True, capture_output=True)
        if args:
            assert "--prompt" in result.stdout
        else:
            assert re.search(r"(?m)^\s+edit\b", result.stdout)
    with pytest.raises(SystemExit) as exc:
        main(["edit", "from", "to"])
    assert exc.value.code == 2 and "--prompt" in capsys.readouterr().err
    with patch("scenon.create.edit.edit_world", return_value=dict(scene_dir="scene", review_html="review")) as call:
        main(["edit", "from", "to", "--prompt", "sunset", "--style", "endfield", "--style-spec", "cyberpunk",
              "--mood", "night", "--work-dir", "next", "--hero-cache", "heroes", "--model", "test",
              "--godot", "engine", "--render", "--skip-deliver"])
        call.assert_called_once_with(Path("from"), Path("to"), "sunset", style="endfield", style_spec="cyberpunk",
                                     mood="night", out_work=Path("next"), hero_cache=Path("heroes"), model="test",
                                     godot="engine", render=True, skip_deliver=True)
        assert capsys.readouterr().out.strip() == "scene"
        main(["edit", "from", "to", "--prompt", "sunset"])
        assert capsys.readouterr().out.strip() == "review"


def test_paths_prompt_and_native_checkpoint(tmp_path):
    work = _fixture(tmp_path / "work", "lowpoly")
    dest = tmp_path / "new"
    for prompt in ("  ", None, 123):
        with pytest.raises(ValueError, match="prompt"):
            edit_world(work, dest, prompt, skip_deliver=True)
    for dst, out in [(work / "nested", None), (tmp_path, None), (dest, dest / "nested"),
                     (dest / "nested", dest), (dest, work), (dest, work / "nested")]:
        with pytest.raises(ValueError, match="disjoint"):
            edit_world(work, dst, "test", out_work=out, skip_deliver=True)
    existing = tmp_path / "exists"
    existing.mkdir()
    for dst, out in [(existing, None), (dest, existing)]:
        with pytest.raises(FileExistsError):
            edit_world(work, dst, "test", out_work=out, skip_deliver=True)
    with pytest.raises(ValueError, match="native World"):
        edit_world(work, dest, "test", skip_deliver=True)
    assert not dest.exists()


def test_case_aliases_and_unresolved_output_tails(tmp_path):
    work = _work(tmp_path / "scenon", "toon")
    alias = tmp_path / "SCENON"
    nested = alias / "anew"
    dest, out = tmp_path / "New", tmp_path / "NEW" / "work"
    if alias.exists() and alias.samefile(work):
        for dst, checkpoint in [(nested, None), (dest, nested), (dest, out), (out, dest)]:
            with pytest.raises(ValueError, match="disjoint"):
                edit_world(work, dst, "edit", out_work=checkpoint, skip_deliver=True)
        assert not (work / "anew").exists() and not dest.exists()
    else:
        assert _disjoint(work, nested) and _disjoint(dest, out)
        with patch("scenon.create.edit_io._case_insensitive", return_value=True):
            assert not _disjoint(dest, out)


def test_hero_cache_disjoint_from_both_outputs(tmp_path):
    work = _work(tmp_path / "source", "toon")
    dest, out = tmp_path / "game", tmp_path / "next"
    for cache in (dest, out, dest / "cache", out / "cache", tmp_path):
        with pytest.raises(ValueError, match="disjoint"):
            edit_world(work, dest, "test", out_work=out, hero_cache=cache, skip_deliver=True)
    link = tmp_path / "cache"
    link.symlink_to(work, target_is_directory=True)
    with pytest.raises(ValueError, match="Unsafe path"):
        edit_world(work, dest, "test", hero_cache=link, skip_deliver=True)
    assert not dest.exists() and not out.exists()


def test_no_linked_views_or_changed_binding(tmp_path):
    work = _work(tmp_path / "source", "toon")
    (work / "views").mkdir()
    image = work / "views/private.jpg"
    _inventory(work, image.name)
    image.symlink_to(work / "stage3_spec.json")
    with pytest.raises(ValueError, match="Unsafe path"):
        _turn(work, tmp_path / "dest", edits=[])
    image.unlink()
    path = work / "stage2_binding.json"
    write(path, dict(read(path), relations=[], objects=[dict(uid="Cabinet", role="locked")]))
    with pytest.raises(ValueError, match="fingerprint"):
        _turn(work, tmp_path / "dest", edits=[])


@pytest.mark.parametrize("inherited", [True, False])
def test_view_and_theme_swaps_during_request(tmp_path, inherited):
    work = _work(tmp_path / "source")
    folder = work if inherited else tmp_path
    (work / "views").mkdir()
    photo, tile, style = work / "views/a.jpg", folder / "wood.png", folder / "style.json"
    _inventory(work, photo.name)
    Image.new("RGB", (8, 8), "#fedcba").save(photo)
    Image.new("RGB", (16, 16), "#123456").save(tile)
    write(style, dict(THEME, materials=dict(oak_planks=dict(albedo=tile.name))))
    digest = load_style_spec(style).spec_sha256
    originals = {path: path.read_bytes() for path in (photo, tile, style)}
    private = tmp_path / "private"
    private.write_bytes(b"private data")

    def swap(message, images, *args):
        for path in originals:
            path.unlink()
            path.symlink_to(private)
        assert len(images) == 1 and not images[0].is_relative_to(work)
        assert images[0].read_bytes() == originals[photo]
        return '{"edits":[]}'

    result = edit_world(work, tmp_path / "dest", "test", style_spec=None if inherited else style,
                        runner=swap, skip_deliver=True)
    out = Path(result["out_work"])
    assert digest == result["style_spec_sha256"] == load_style_spec(out / "theme").spec_sha256
    assert (out / "views" / photo.name).read_bytes() == originals[photo]
    name = "tiles/" + sha256(originals[tile]).hexdigest()[:16] + ".png"
    assert read(out / "theme/style.json")["materials"]["oak_planks"]["albedo"] == name
    assert (out / "theme" / name).read_bytes() == originals[tile]


def test_changed_theme_digest_stops_before_request(tmp_path):
    work = _work(tmp_path / "source", "toon")
    style = tmp_path / "style.json"
    write(style, THEME)
    validated = load_style_spec(style)
    write(style, dict(THEME, label="Changed"))
    with patch("scenon.create.looks.load_style_spec", return_value=validated), patch.object(agent, "request") as call:
        with pytest.raises(ValueError, match="Style changed"):
            edit_world(work, tmp_path / "dest", "test", style_spec=style, skip_deliver=True)
        call.assert_not_called()


def test_theme_and_replay_checkpoint(tmp_path, godot):
    work = _work(tmp_path / "v0")
    views = work / "views"
    views.mkdir()
    _inventory(work, *(f"view_{i:02d}_f{i:03d}.jpg" for i in range(7)))
    for i in range(7):
        Image.new("RGB", (8, 8), (i, 32, 10)).save(views / f"view_{i:02d}_f{i:03d}.jpg")
    source = _tree(work)
    first, second = tmp_path / "v1", tmp_path / "v2"

    def runner(prompt, images, model, usage):
        assert "Peach sunset" in prompt and ORGANIC_PART_GUIDANCE in prompt
        assert all(s in prompt for s in ("bounds_min", "bounds_max", "walk_task", "locked", "relations"))
        assert all(k in prompt for pack in PACKS.values() for k in pack.RECIPES)
        assert model == "offline" and [p.name for p in images] == [f"view_{i:02d}_f{i:03d}.jpg" for i in (0, 2, 4, 6)]
        usage.append(dict(tokens=118))
        return json.dumps(dict(summary="Warm sunset", style_spec=THEME, mood="golden", edits=[]))

    usage = []
    result = edit_world(work, tmp_path / "unused", "Peach sunset", out_work=first, skip_deliver=True,
                        model="offline", usage=usage, runner=runner)
    assert result["usage"] is usage and usage == [dict(tokens=118)]
    assert result["summary"] == "Warm sunset" and result["mood"] == "golden"
    assert result == read(first / "edit_report.json")
    assert result["style_spec_sha256"] == load_style_spec(first / "theme").spec_sha256
    assert current_style_spec("genshin") is None
    settings = read(first / "delivery_settings.json")
    assert settings["sun_color"] == "ffad82" and settings["mood"] == "golden"
    assert settings["reflection_probe"] and settings["interior_bounds"] == [-2.5, 2.5, 0, 2.6, -2.5, 2.5]
    assert (first / "creation_build/world.glb").read_bytes() != (work / "creation_build/world.glb").read_bytes()
    old, new = Scene.load(work / "creation_build"), Scene.load(result["scene_dir"])
    assert_geometry_preserved(old, new)
    assert all(_geometry(old, k) == _geometry(new, k) for k in old.instances)
    assert _tree(work) == source and not (tmp_path / "unused").exists()
    assert len(list((first / "views").iterdir())) == 7 and not any(p.is_symlink() for p in first.rglob("*"))
    turn = edit_world(first, tmp_path / "unused", "Move the cabinet and plant a tree", out_work=second,
                      skip_deliver=True, runner=_runner(edits=[MOVE, TREE]))
    assert turn["applied_edits"] == [MOVE, TREE], turn
    assert turn["style_spec_sha256"] == result["style_spec_sha256"] == load_style_spec(second / "theme").spec_sha256
    assert read(second / "delivery_settings.json")["views"] == settings["views"]
    assert turn["mood"] == read(second / "delivery_settings.json")["mood"] == "golden"
    assert _groups(second)["Cabinet"]["at"] == [1.2, 0, -.55]
    obs, binding = read(second / "stage1_observation.json"), read(second / "stage2_binding.json")
    assert binding["calibration_sha256"] == obs["calibration_sha256"]
    assert binding["binding_sha256"] == binding_fingerprint(binding, obs)
    added = next(row for row in binding["objects"] if row["uid"] == "Sapling")
    assert added["role"] == "editable" and added["mount"] == "floor" and added["edit_origin"] == "invented"
    assert "Sapling" in read(second / "delivery_settings.json")["editable"]
    validate_ground_mounts(Scene.load(turn["scene_dir"]), binding, compiled=True)
    replay = restyle_world(second, tmp_path / "replay", style="endfield", godot=godot)
    assert replay["geometry_preserved"] and replay["route_preserved"]


def test_explicit_overrides_cross_style_and_no_build(tmp_path):
    work = _work(tmp_path / "source", "toon")
    assert not (work / "creation_build").exists()

    def runner(message, *args):
        assert "roughness_scale" not in message
        return json.dumps(dict(style_spec=THEME, mood="golden", edits=[ROTATE]))

    result = edit_world(work, tmp_path / "out", "rotate", style_spec="cyberpunk", mood="night",
                        skip_deliver=True, runner=runner)
    assert (result["style"], result["style_spec_id"], result["mood"]) == ("endfield", "cyberpunk", "night")
    out = Path(result["out_work"])
    assert load_style_spec(out / "theme").spec_sha256 == load_style_spec("cyberpunk").spec_sha256
    assert _groups(out)["Cabinet"]["yaw"] == 25
    with pytest.raises(ValueError, match="conflicts"):
        edit_world(work, tmp_path / "bad", "theme", style="genshin", style_spec="cyberpunk", skip_deliver=True)
    next_turn = edit_world(out, tmp_path / "again", "switch", style="ink", runner=_runner(edits=[]), skip_deliver=True)
    assert next_turn["style"] == "ink" and next_turn["style_spec_id"] is None


@pytest.mark.parametrize("slot", ["albedo", "normal", "orm"])
def test_disallow_generated_texture_paths(tmp_path, slot):
    work = _work(tmp_path / "work", "toon")
    bad = dict(THEME, materials={"oak_planks": {slot: "../../private.jpg"}})
    with pytest.raises(ValueError, match="local textures"):
        _turn(work, tmp_path / "new", style_spec=bad)
    assert not (tmp_path / "new_work").exists()


@pytest.mark.parametrize(("bad", "error"), [
    ("{broken", "Expecting property name"),
    ('{"mood":"day"} trailing broken', "Extra data"),
    ('{"edits":[{"op":"move","uid":"Cabinet"}', "Expecting"),
    ('{"mood":"day","mood":"night"}', "Duplicate JSON fields"),
    ('{"edits":[{"delta":[0,NaN,0]}]}', "Out of range"),
    ('```json\n{"edits":[]}\n``` trailing', "Expecting value"),
    (json.dumps(dict(style_spec=dict(THEME, materials={"fake": {}}))), "Unknown material ID 'fake'"),
    ('{"mood":"midnight"}', "mood must"),
    ('{"edits":[1]}', "at most 12"),
    (json.dumps(dict(edits=[MOVE] * 13)), "at most 12"),
    ('{"unexpected":true}', "Expected an object"),
])
def test_single_repair(tmp_path, bad, error):
    work = _work(tmp_path / "source", "toon")
    calls = []

    def runner(message, *args):
        calls.append(message)
        return bad if len(calls) == 1 else '```json\n{"mood":"golden"}\n```'

    result = edit_world(work, tmp_path / "out", "golden", runner=runner, skip_deliver=True)
    assert result["mood"] == "golden" and len(calls) == 2 and error in calls[1]
    with patch.object(agent, "request", return_value=bad) as call, pytest.raises(ValueError):
        edit_world(work, tmp_path / "bad", "again", skip_deliver=True)
    assert call.call_count == 2


def test_atomic_permissions_and_rollback(tmp_path):
    work = _fixture(tmp_path / "work", "toon")
    binding = read(work / "stage2_binding.json")
    binding["objects"][0].update(mount="floor")
    spec = read(work / "stage3_spec.json")
    for uid, role, at in [("Chest", "locked", [-1, 0, -.8]), ("Vase", "editable", [-1, .9, -.8]),
                          ("Lid", "static", [-1, 1.15, -.8]), ("Bench", "editable", [1, 0, 1])]:
        binding["objects"].append(dict(uid=uid, role=role))
        height = .9 if uid == "Chest" else .25
        part = dict(op="box", size=[.4, height, .4], at=[0, height / 2, 0])
        spec["groups"].append(dict(uid=uid, at=at, parts=[part]))
    binding.update(probe=dict(uid="Bench"), relations=[dict(kind="support", parent="Chest", child="Vase"),
                                                       dict(kind="attach", parent="Lid", child="Vase")])
    write(work / "stage2_binding.json", binding)
    write(work / "stage3_spec.json", spec)
    before = Scene.load(compile_spec(spec, work, binding, "toon"))
    edits = [dict(MOVE, uid="Chest"), dict(op="remove", uid="Vase"), dict(ROTATE, uid="Lid"),
             dict(TREE, uid="Floor"), dict(MOVE, delta=[-2.2, 0, 0]), dict(MOVE, delta=[0, .4, 0]),
             MOVE, ROTATE, dict(op="remove", uid="Bench"), dict(op="remove", uid="!"),
             dict(op="upsert", uid="Bad", group=dict(parts=[dict(op="bad")]))]
    report = _turn(work, tmp_path / "dest", edits=edits)
    assert [e["uid"] for e in report["refused_edits"]] == ["Chest", "Vase", "Lid", "Floor"]
    assert "attach" in report["refused_edits"][1]["reason"]
    assert report["applied_edits"] == edits[6:9]
    reasons = [r["reason"] for r in report["rejected_edits"]]
    assert len(reasons) == 4 and "collision" in reasons[0] and "Floating" in reasons[1]
    out = Path(report["out_work"])
    groups, after = _groups(out), Scene.load(report["scene_dir"])
    assert groups["Cabinet"]["at"] == [1.2, 0, -.55] and groups["Cabinet"]["yaw"] == 25
    assert all(_geometry(before, k) == _geometry(after, k) for k in ("Chest", "Lid", "Floor"))
    saved = read(out / "stage2_binding.json")
    assert "probe" not in saved and all(o["uid"] not in ("Bench", "Bad") for o in saved["objects"])
    assert "Bench" not in after.instances and "Bad" not in groups
    assert _turn(out, tmp_path / "next", edits=[MOVE])["applied_edits"] == [MOVE]


def test_real_headless_outdoor_delivery(tmp_path, godot, monkeypatch):
    work = _work(tmp_path / "source", outdoor=True)
    dest = tmp_path / "game"
    markers = []
    launch = build.launch

    def checked(engine, game, script, args, marker, **kwargs):
        stats = launch(engine, game, script, args, marker, **kwargs)
        markers.append(marker.strip())
        return stats

    monkeypatch.setattr(build, "launch", checked)
    result = edit_world(work, dest, "Add a tree in the peach orchard", godot=godot, render=False,
                        runner=_runner(style_spec=THEME, edits=[TREE]))
    assert result["applied_edits"] == [TREE] and result["mood"] == "day"
    assert markers == ["BAKE PASS", "VERIFY PASS", "VERIFY PASS"]
    assert result["out_work"] is None and Path(result["scene_dir"]).is_dir()
    assert Path(result["review_html"]) == dest / "Review.html" and (dest / "Review.html").stat().st_size
    assert result == read(dest / "edit_report.json")
    assert load_style_spec(dest).spec_sha256 == result["style_spec_sha256"]
    assert not (dest / "stage2_binding.json").exists()
    _verified(result["delivery"])
    with ZipFile(dest / "Game.zip") as archive:
        assert archive.testzip() is None and "Game/horizon.gd" in archive.namelist()
        config = json.loads(archive.read("Game/world.json"))
        assert config["outdoor_horizon"]["safe_radius"] > 0 and "reflection_probe" not in config
        assert "Sapling" in config["editable"]


def test_hero_replacement_rollback_removal_and_untextured_replay(tmp_path):
    work = _fixture(tmp_path / "source", "genshin")
    binding, spec = read(work / "stage2_binding.json"), read(work / "stage3_spec.json")
    binding["objects"].append(dict(uid="SecondCabinet", role="editable", label="cabinet", mount="floor"))
    for i, uid in enumerate(["Cabinet", "SecondCabinet"]):
        group = dict(uid=uid, at=[1.2 - i * 2.4, 0, -.8], parts=[
            dict(op="box", size=[1.4, .58, .44], at=[0, .29, 0], family="wood")])
        if i:
            spec["groups"].append(group)
        else:
            spec["groups"][1] = group
    write(work / "stage2_binding.json", binding)
    write(work / "stage3_spec.json", spec)
    root = compile_spec(spec, work, binding, "genshin")
    heroes = assets.resolve_asset_plan(spec, root, read(work / "stage1_observation.json"), binding, work)
    assert set(heroes.sources) == {"Cabinet", "SecondCabinet"}
    compile_spec(spec, work, binding, "genshin", asset_plan=heroes)
    upsert = dict(op="upsert", uid="SecondCabinet", group=group)
    bad = dict(op="upsert", uid="Cabinet", group=dict(group, uid="Cabinet", at=group["at"]))
    result = _turn(work, tmp_path / "first", edits=[bad, upsert, MOVE])
    assert result["applied_edits"] == [upsert, MOVE] and len(result["rejected_edits"]) == 1
    first = Path(result["out_work"])
    pins = read(first / "asset_plan.json")["assets"]
    assert pins["Cabinet"]["source_sha256"] == heroes.data["assets"]["Cabinet"]["source_sha256"]
    assert pins["SecondCabinet"]["route"] == assets.FALLBACK
    assert Scene.load(result["scene_dir"]).instances["SecondCabinet"].world_mesh().bounds[1, 1] == pytest.approx(.58)
    result = _turn(first, tmp_path / "second", edits=[dict(op="remove", uid="Cabinet")])
    assert "Cabinet" not in read(Path(result["out_work"]) / "asset_plan.json")["assets"]
    toon = edit_world(first, tmp_path / "flat", "Make it toon", style="toon", skip_deliver=True,
                      runner=_runner(edits=[]))
    assert not (Path(toon["out_work"]) / "asset_plan.json").exists()
    assert _turn(toon["out_work"], tmp_path / "again", edits=[ROTATE])["applied_edits"] == [ROTATE]


def test_explicit_theme_copies_tiles_and_inherits_without_source(tmp_path):
    folder = tmp_path / "theme"
    (folder / "tiles").mkdir(parents=True)
    tile = folder / "tiles/wood.png"
    Image.new("RGB", (16, 16), "#987654").save(tile)
    write(folder / "style.json", dict(THEME, materials=dict(oak_planks=dict(albedo="tiles/wood.png"))))
    before = load_style_spec(folder)
    result = edit_world(_work(tmp_path / "source"), tmp_path / "out", "Use this wood", style_spec=folder,
                        runner=_runner(edits=[]), skip_deliver=True)
    tile.unlink()
    out = Path(result["out_work"])
    assert load_style_spec(out / "theme").spec_sha256 == before.spec_sha256
    assert _turn(out, tmp_path / "local", edits=[MOVE])["style_spec_sha256"] == before.spec_sha256


def _with_hat(tmp_path):
    work = _fixture(tmp_path / "source", "toon")
    binding, spec = read(work / "stage2_binding.json"), read(work / "stage3_spec.json")
    binding["objects"].append(dict(uid="Hat", role="editable", mount="object"))
    binding["relations"].append(dict(kind="support", parent="Cabinet", child="Hat"))
    spec["groups"].append(dict(uid="Hat", at=[1.2, .9, -.8],
                               parts=[dict(op="box", at=[0, .1, 0], size=[.2, .2, .2])]))
    write(work / "stage2_binding.json", binding)
    write(work / "stage3_spec.json", spec)
    return work, binding


def test_cannot_remove_only_support_parent(tmp_path):
    work, binding = _with_hat(tmp_path)
    remove = dict(op="remove", uid="Cabinet")
    result = _turn(work, tmp_path / "dest", edits=[remove])
    reason = "Cannot remove support parent 'Cabinet' while supported child(ren) ['Hat'] remain"
    assert result["rejected_edits"] == [dict(remove, reason=reason)] and not result["applied_edits"]
    out = Path(result["out_work"])
    assert read(out / "stage2_binding.json") == binding
    assert _groups(out) == _groups(work)


def test_can_remove_one_of_two_support_parents(tmp_path):
    work, binding = _with_hat(tmp_path)
    spec = read(work / "stage3_spec.json")
    binding["objects"].append(dict(uid="Stand", role="editable", mount="floor"))
    binding["relations"].append(dict(kind="support", parent="Stand", child="Hat"))
    spec["groups"][-1]["at"] = [1.61, .9, -.8]
    spec["groups"].append(dict(uid="Stand", at=[1.82, 0, -.8],
                               parts=[dict(op="box", at=[0, .45, 0], size=[.4, .9, .5])]))
    write(work / "stage2_binding.json", binding)
    write(work / "stage3_spec.json", spec)
    remove = dict(op="remove", uid="Cabinet")
    result = _turn(work, tmp_path / "dest", edits=[remove])
    assert result["applied_edits"] == [remove], result
    saved = read(Path(result["out_work"]) / "stage2_binding.json")
    assert saved["relations"] == binding["relations"][1:]


def test_existing_mount_validation_and_reseating(tmp_path):
    work, _ = _with_hat(tmp_path)
    hat = dict(op="upsert", uid="Hat", group=_groups(work)["Hat"], mount="floor")
    grounded = dict(hat, group=dict(hat["group"], at=[-1.2, 0, 1]))
    edits = [dict(TREE, mount=None), dict(hat, mount="invalid"), hat, grounded, MOVE]
    result = _turn(work, tmp_path / "dest", edits=edits)
    assert result["applied_edits"] == [grounded, MOVE]
    invalid_new, invalid_existing, floating = result["rejected_edits"]
    assert all("Invalid mount" in e["reason"] for e in (invalid_new, invalid_existing))
    assert "Floating" in floating["reason"]
    out = Path(result["out_work"])
    binding = read(out / "stage2_binding.json")
    assert binding["objects"][1]["mount"] == "floor" and binding["relations"] == []
    assert _groups(out)["Hat"]["at"] == [-1.2, 0, 1]


def test_removal_prunes_relations_and_rejects_new_floating_groups(tmp_path):
    work, binding = _with_hat(tmp_path)
    floating = dict(TREE, group=dict(TREE["group"], at=[1, 1, 1]))
    result = _turn(work, tmp_path / "dest", edits=[floating, dict(op="remove", uid="Hat"), MOVE])
    assert "Floating" in result["rejected_edits"][0]["reason"]
    saved = read(Path(result["out_work"]) / "stage2_binding.json")
    assert saved["relations"] == [] and saved["objects"] == [binding["objects"][0]]
    assert result["applied_edits"][-1] == MOVE


def test_upsert_seats_only_the_dipping_floor_prop(tmp_path):
    work = _work(tmp_path / "garden", outdoor=True)
    before = Scene.load(work / "creation_build")
    branch = dict(TREE["group"]["parts"][0], path=[[0, -.01, 0], [0, .9, 0]])
    tree = dict(TREE, group=dict(TREE["group"], parts=[branch]))
    result = _turn(work, tmp_path / "dest", edits=[tree])
    applied, = result["applied_edits"]
    assert not result["rejected_edits"]
    assert applied["group"]["at"] == _groups(Path(result["out_work"]))["Sapling"]["at"]
    assert applied["group"]["at"] != tree["group"]["at"]
    after = Scene.load(result["scene_dir"])
    assert all(_geometry(before, uid) == _geometry(after, uid) for uid in before.instances)
    # The shared seater leaves half a millimetre of contact clearance.
    assert after.instances["Sapling"].world_mesh().bounds[0, 1] == pytest.approx(0, abs=.00051)
    assert _groups(Path(result["out_work"]))["Sapling"]["at"][1] == pytest.approx(.0105, abs=1e-5)


def test_collision_repair_uses_attempted_and_current_world_bounds(tmp_path):
    work = _work(tmp_path / "garden", "toon", outdoor=True)
    collision = dict(TREE, group=dict(TREE["group"], at=[1.2, 0, -.8]))
    calls = []

    def runner(message, images, model, usage):
        calls.append(message)
        assert model == "offline"
        usage.append(dict(turn=len(calls)))
        if len(calls) == 1:
            return json.dumps(dict(edits=[collision, MOVE]))
        assert not images and "stage3_spec" not in message and "PendantLamp" not in message
        row, = json.loads(message.splitlines()[-1])
        assert "collision" in row["rejected_edit"].pop("reason")
        assert row["rejected_edit"] == collision
        assert set(row["attempted_bounds"]) == {"Cabinet", "Sapling"}
        assert row["attempted_bounds"]["Cabinet"] == [[.8, 0, -1.05], [1.6, .9, -.55]]
        assert row["current_bounds"]["Cabinet"] == [[.8, 0, -.8], [1.6, .9, -.3]]
        return json.dumps(dict(edits=[TREE]))

    result = edit_world(work, tmp_path / "dest", "Plant a tree and move the cabinet", model="offline",
                        skip_deliver=True, runner=runner, max_edit_repairs=1)
    assert len(calls) == 2 and result["usage"] == [dict(turn=1), dict(turn=2)]
    assert result["applied_edits"] == [MOVE, TREE] and not result["rejected_edits"]
    groups = _groups(Path(result["out_work"]))
    assert groups["Cabinet"]["at"] == [1.2, 0, -.55] and groups["Sapling"]["at"] == TREE["group"]["at"]


def test_malformed_repair_keeps_accepted_state_and_rejection(tmp_path):
    work = _work(tmp_path / "garden", "toon")
    floating = dict(TREE, group=dict(TREE["group"], at=[1, 1, 1]))
    replies = iter([json.dumps(dict(edits=[MOVE, floating])), json.dumps(dict(edits=[TREE])) + " broken"])
    result = edit_world(work, tmp_path / "dest", "edit", skip_deliver=True,
                        runner=lambda *args: next(replies), max_edit_repairs=1)
    assert result["applied_edits"] == [MOVE] and next(replies, None) is None
    rejected, = result["rejected_edits"]
    assert rejected["uid"] == "Sapling" and "Floating" in rejected["reason"]
    assert "Sapling" not in _groups(Path(result["out_work"]))


def test_live_default_repairs_only_rejections_and_rechecks_placement(tmp_path):
    work = _work(tmp_path / "garden", "toon")
    floating = dict(TREE, group=dict(TREE["group"], at=[1, 1, 1]))
    refused = dict(op="remove", uid="Floor")
    responses = [dict(edits=[refused, floating, dict(MOVE, delta=[0, .2, 0])]),
                 dict(edits=[ROTATE, dict(TREE, mount="wall"), floating, MOVE, MOVE])]
    with patch.object(agent, "request", side_effect=map(json.dumps, responses)) as request:
        result = edit_world(work, tmp_path / "dest", "edit", skip_deliver=True)
    assert request.call_count == 2 and "Floor" not in request.call_args.args[0]
    assert result["applied_edits"] == [MOVE] and len(result["refused_edits"]) == 1
    rejected, = result["rejected_edits"]
    assert "Floating" in rejected["reason"] and rejected["uid"] == "Sapling"
    assert "Sapling" not in _groups(Path(result["out_work"]))


def test_native_endfield_hero_remains_replayable_in_genshin(tmp_path, godot):
    work = _work(tmp_path / "work", "endfield")
    binding, spec = read(work / "stage2_binding.json"), read(work / "stage3_spec.json")
    spec["groups"][1]["parts"][0].update(size=[1.4, .58, .44], at=[0, .29, 0])
    write(work / "stage3_spec.json", spec)
    root = compile_spec(spec, work, binding, "endfield")
    heroes = assets.resolve_asset_plan(spec, root, read(work / "stage1_observation.json"), binding, work)
    assert heroes.data["assets"]["Cabinet"]["asset_id"] == "ef_sideboard_low_01"
    compile_spec(spec, work, binding, "endfield", asset_plan=heroes)
    converted = _turn(work, tmp_path / "a", style_spec=THEME)
    assert_geometry_preserved(Scene.load(root), Scene.load(converted["scene_dir"]))
    pin = read(Path(converted["out_work"]) / "asset_plan.json")["assets"]["Cabinet"]
    assert pin["route"] == assets.LOCAL and pin["library_style"] == "endfield"
    assert pin["asset_id"] == "ef_sideboard_low_01" and "cache_hashes" not in pin
    assert pin["source_sha256"] == heroes.data["assets"]["Cabinet"]["source_sha256"]
    moved = _turn(converted["out_work"], tmp_path / "b", edits=[MOVE])
    assert moved["applied_edits"] == [MOVE]
    restored = restyle_world(moved["out_work"], tmp_path / "c", style="endfield", godot=godot)
    assert restored["hero_count"] == 1 and restored["geometry_preserved"]


def test_walk_and_probe_regressions_do_not_poison_next_edit(tmp_path):
    work = _fixture(tmp_path / "source", "toon")
    binding = read(work / "stage2_binding.json")
    binding["objects"].append(dict(uid="Floor", role="static"))
    write(work / "stage2_binding.json", binding)
    barrier = dict(uid="Barrier", at=[0, 0, 1.5], parts=[dict(op="box", at=[0, .7, 0], size=[1.7, 1.4, 1.7])])
    edits = [dict(op="upsert", uid="Barrier", group=barrier), dict(op="remove", uid="Cabinet"), MOVE]
    result = _turn(work, tmp_path / "dest", edits=edits)
    assert result["applied_edits"] == [MOVE]
    blocked, probe = result["rejected_edits"]
    assert "walk route" in blocked["reason"] and "probe" in probe["reason"]
    assert "Barrier" not in _groups(Path(result["out_work"]))


def test_upsert_primitives_and_sanitized_uid(tmp_path):
    work = _work(tmp_path / "source", "ink")
    group = dict(uid="Garden Lantern", at=[-1.25, 0, 1], parts=[
        dict(op="box", at=[0, .1, 0], size=[.4, .2, .4]),
        dict(op="rod", a=[0, .2, 0], b=[0, .65, 0], r=.04),
        dict(op="loft", at=[0, .7, 0], size=[.3, .1, .3], profile=[[0, .6, .6], [1, 1, 1]], r=.2),
        dict(op="ball", at=[0, .85, 0], radii=[.11, .11, .11], family="emissive"),
        dict(op="pipe", path=[[-.14, .75, 0], [-.14, 1, 0], [.14, 1, 0], [.14, .75, 0]], r=.02)])
    result = _turn(work, tmp_path / "out", edits=[dict(op="upsert", uid=group["uid"], group=group)])
    assert not result["rejected_edits"]
    assert _groups(Path(result["out_work"]))["Garden_Lantern"]["parts"] == group["parts"]
    assert "Garden_Lantern" in Scene.load(result["scene_dir"]).instances


def test_repair_preserves_original_upsert_parts_and_drops_superseded_failure(tmp_path):
    work = _work(tmp_path / "source", "toon")
    bad_tree = dict(TREE, group=dict(TREE["group"], at=[1.2, 0, -.8]))
    repaired_as_box = dict(op="upsert", uid="Sapling", mount="floor",
                           group=dict(uid="Sapling", at=[-1.1, 0, .9], yaw=15,
                                      parts=[dict(op="box", at=[0, .2, 0], size=[.3, .4, .3])]))
    replies = iter([json.dumps(dict(edits=[bad_tree])), json.dumps(dict(edits=[repaired_as_box]))])
    res = edit_world(work, tmp_path / "d1", "plant", skip_deliver=True,
                     runner=lambda *a: next(replies), max_edit_repairs=1)
    assert res["applied_edits"][0]["group"]["parts"] == TREE["group"]["parts"]
    assert res["applied_edits"][0]["group"]["at"] == [-1.1, 0, .9]

    # Earlier rejected upsert superseded by later accepted upsert for same UID must not overwrite it.
    good_tree = dict(TREE, group=dict(TREE["group"], at=[-1.2, 0, 1.0]))
    calls = []
    def r2(prompt, images, model, usage):
        calls.append(prompt)
        return json.dumps(dict(edits=[bad_tree, good_tree]))
    res2 = edit_world(work, tmp_path / "d2", "plant", skip_deliver=True, runner=r2, max_edit_repairs=1)
    assert len(calls) == 1 and res2["applied_edits"] == [good_tree] and len(res2["rejected_edits"]) == 1


def test_unthemed_archived_mood_and_max_edit_repairs_bound(tmp_path):
    work = _work(tmp_path / "source", "toon")
    write(work / "delivery_settings.json", dict(mood="night"))
    res = _turn(work, tmp_path / "dest", edits=[MOVE])
    assert res["mood"] == "night" and read(Path(res["out_work"]) / "delivery_settings.json")["mood"] == "night"
    with pytest.raises(ValueError, match="max_edit_repairs must be 0 or 1"):
        edit_world(work, tmp_path / "dest2", "edit", skip_deliver=True, runner=_runner(), max_edit_repairs=2)


def test_staged_input_digest_mismatch_raises(tmp_path, monkeypatch):
    from scenon.delivery import build as delivery_build

    work = _work(tmp_path / "source", "toon")
    (work / "views").mkdir(exist_ok=True)
    _inventory(work, "v0.jpg")
    (work / "views" / "v0.jpg").write_bytes(b"frame-bytes")
    def tamper_view(prompt, images, model, usage):
        images[0].write_bytes(b"tampered")
        return json.dumps(dict(edits=[]))
    with pytest.raises(ValueError, match="Staged file integrity mismatch"):
        edit_world(work, tmp_path / "dest_v", "edit", skip_deliver=True, runner=tamper_view)

    # Staged prior style.json tampering must fail checkpoint persistence.
    themed = _work(tmp_path / "themed", "genshin")
    write(themed / "style.json", THEME)
    def tamper_prior_style(prompt, images, model, usage):
        for p in (tmp_path / "dest_s_work").parent.glob("scenon-edit-*/theme/style.json"):
            p.write_text('{"tampered":true}')
        return json.dumps(dict(edits=[]))
    with pytest.raises(ValueError, match="Staged file integrity mismatch"):
        edit_world(themed, tmp_path / "dest_s", "edit", skip_deliver=True, runner=tamper_prior_style)

    # Generated style.json tampering right after validation (before _request returns) must fail persistence.
    from scenon.create import looks as create_looks
    real_resolve = create_looks.resolve_theme
    def tamper_after_validate(style_arg, spec_arg, **kwargs):
        resolved = real_resolve(style_arg, spec_arg, **kwargs)
        if spec_arg is not None and Path(spec_arg).name.startswith("style_"):
            Path(spec_arg).write_text('{"tampered_post_validate":true}')
        return resolved
    with monkeypatch.context() as mp:
        mp.setattr(create_looks, "resolve_theme", tamper_after_validate)
        with pytest.raises(ValueError, match="Staged file integrity mismatch"):
            edit_world(work, tmp_path / "dest_pv", "autumn theme", skip_deliver=True, runner=_runner(style_spec=THEME))

    # Generated style.json tampering before delivery copy must fail digest verification.
    monkeypatch.setattr("scenon.create.edit.godot_executable", lambda g: Path("/bin/echo"))
    def tamper_on_deliver(source, dest, style, engine, settings=None, render=False):
        dest.mkdir(parents=True, exist_ok=True)
        style_file = next(source.parent.parent.glob("style_*.json"))
        assert style_file.is_file()
        style_file.write_text('{"tampered":true}')
        return {}
    monkeypatch.setattr(delivery_build, "deliver", tamper_on_deliver)
    with pytest.raises(ValueError, match="Staged file integrity mismatch"):
        edit_world(work, tmp_path / "dest_g", "autumn theme", runner=_runner(style_spec=THEME),
                   out_work=tmp_path / "next")
    assert not (tmp_path / "dest_g").exists() and not (tmp_path / "next").exists()


def test_canonical_uid_supersession_and_duplicate_uid_repairs(tmp_path):
    work = _work(tmp_path / "source", "toon")
    # 1) Failed upsert with raw UID "Garden Lantern" superseded by accepted sanitized "Garden_Lantern" ops
    #    must not be passed to repair or resurrect the removed object.
    bad_raw = dict(op="upsert", uid="Garden Lantern", mount="floor",
                   group=dict(uid="Garden Lantern", at=[1.2, 0, -.8], yaw=0,
                              parts=[dict(op="box", at=[0, .3, 0], size=[.4, .6, .4])]))
    good_clean = dict(op="upsert", uid="Garden_Lantern", mount="floor",
                      group=dict(uid="Garden_Lantern", at=[-1.2, 0, 1.0], yaw=0,
                                 parts=[dict(op="box", at=[0, .3, 0], size=[.4, .6, .4])]))
    remove_clean = dict(op="remove", uid="Garden_Lantern")
    calls = []
    def r1(prompt, images, model, usage):
        calls.append(prompt)
        return json.dumps(dict(edits=[bad_raw, good_clean, remove_clean]))
    res1 = edit_world(work, tmp_path / "d1", "clean", skip_deliver=True, runner=r1, max_edit_repairs=1)
    assert len(calls) == 1
    assert [e["op"] for e in res1["applied_edits"]] == ["upsert", "remove"]
    assert len(res1["rejected_edits"]) == 1 and res1["rejected_edits"][0]["uid"] == "Garden Lantern"
    assert "Garden_Lantern" not in _groups(Path(res1["out_work"]))

    # 2) Two failing edits on the same UID that both succeed on repair must leave zero rejected_edits.
    bad_m1 = dict(op="move", uid="Cabinet", delta=[4.0, 0, 0])
    bad_m2 = dict(op="move", uid="Cabinet", delta=[4.0, 0, 0])
    fix_m1 = dict(op="move", uid="Cabinet", delta=[0, 0, .1])
    fix_m2 = dict(op="move", uid="Cabinet", delta=[0, 0, .1])
    replies = iter([json.dumps(dict(edits=[bad_m1, bad_m2])), json.dumps(dict(edits=[fix_m1, fix_m2]))])
    res2 = edit_world(work, tmp_path / "d2", "nudge twice", skip_deliver=True,
                      runner=lambda *a: next(replies), max_edit_repairs=1)
    assert res2["rejected_edits"] == [] and len(res2["applied_edits"]) == 2



def test_only_declared_views_ever_reach_request_or_checkpoint(tmp_path):
    work = _work(tmp_path / "source", "toon")
    _inventory(work, "second.jpg", "first.jpg")
    (work / "views").mkdir()
    for name in ("first.jpg", "private.jpg", "second.jpg"):
        (work / "views" / name).write_bytes(name.encode())

    def inspect(prompt, images, *args):
        assert [path.read_bytes() for path in images] == [b"second.jpg", b"first.jpg"]
        assert {p.name for p in images[0].parent.iterdir()} == {"first.jpg", "second.jpg"}
        return '{"edits":[]}'

    result = edit_world(work, tmp_path / "dest", "keep", skip_deliver=True, runner=inspect)
    out = Path(result["out_work"])
    assert {p.name for p in (out / "views").iterdir()} == {"first.jpg", "second.jpg"}
    assert not list(out.rglob("private.jpg"))
    manifest = read(out / "checkpoint_manifest.json")
    assert list(manifest["view_digests"]) == ["second.jpg", "first.jpg"]
    assert manifest["version"] == read(out / "create_report.json")["manifest_version"] == 1


@pytest.mark.parametrize("name", ["../secret.jpg", "nested/private.jpg", r"sub\private.jpg", "/private.jpg"])
def test_unsafe_view_inventory(tmp_path, name):
    work = _work(tmp_path / "work", "toon")
    _inventory(work, name)
    with patch.object(agent, "request") as request, pytest.raises(ValueError, match="Unsafe"):
        _turn(work, tmp_path / "out", edits=[])
    request.assert_not_called()


@pytest.mark.parametrize("count, size", [(1, (8 << 20) + 1), (5, 8 << 20)])
def test_view_budgets_checked_before_staging(tmp_path, count, size):
    work = _work(tmp_path / "work", "toon")
    (work / "views").mkdir()
    names = [f"{i}.jpg" for i in range(count)]
    _inventory(work, *names)
    for name in names:
        with (work / "views" / name).open("wb") as f:
            f.truncate(size)
    with pytest.raises(ValueError, match="byte budget"):
        edit_io._stage_inputs(work, tmp_path, None)
    assert not (tmp_path / "views").exists()


@pytest.mark.parametrize("name", ["stage1_observation.json", "stage2_binding.json", "stage3_spec.json",
                                  "creation_build/world.glb", "creation_build/world.json", "asset_plan.json",
                                  "views/a.jpg", "theme/style.json"])
def test_manifest_rejects_tampering_before_edit_or_restyle(tmp_path, name):
    work = _work(tmp_path / "source", "toon")
    _inventory(work, "a.jpg")
    (work / "views").mkdir()
    (work / "views/a.jpg").write_bytes(b"original")
    first = Path(_turn(work, tmp_path / "first", style_spec=THEME)["out_work"])
    path = first / name
    if path.suffix == ".json":
        write(path, dict(read(path), label="changed"))
    else:
        path.write_bytes(b"changed")
    with patch.object(agent, "request") as request:
        with pytest.raises(ValueError, match="digest"):
            _turn(first, tmp_path / "second", edits=[])
        request.assert_not_called()
    with pytest.raises(ValueError, match="digest"):
        restyle_world(first, tmp_path / "third", style="endfield")


def test_missing_accepted_glb_requires_exact_recompile(tmp_path, monkeypatch):
    from scenon.create import author

    work = _work(tmp_path / "work", "toon")
    first = Path(_turn(work, tmp_path / "a", edits=[])["out_work"])
    (first / "creation_build/world.glb").unlink()
    assert _turn(first, tmp_path / "b", edits=[MOVE])["applied_edits"] == [MOVE]

    def changed(*args, **kwargs):
        root = compile_spec(*args, **kwargs)
        (root / "world.glb").write_bytes(b"different")
        return root

    monkeypatch.setattr(author, "compile_spec", changed)
    with patch.object(agent, "request") as request, pytest.raises(ValueError, match="geometry digest"):
        _turn(first, tmp_path / "c", edits=[])
    request.assert_not_called()
    with pytest.raises(ValueError, match="geometry digest"):
        restyle_world(first, tmp_path / "d", style="toon")


@pytest.mark.parametrize("relative", ["views/poison.png", "rounds/r0/meta.json"])
def test_theme_cannot_write_to_checkpoint_namespaces(tmp_path, relative):
    tile = tmp_path / "external" / relative
    tile.parent.mkdir(parents=True)
    Image.new("RGB", (8, 8), "#fedcba").save(tile, "PNG")
    write(tmp_path / "external/style.json", dict(THEME, materials={"oak_planks": {"albedo": relative}}))
    theme = load_style_spec(tmp_path / "external")
    output = tmp_path / "output"
    edit_io._write_theme(output, theme)
    assert {p.name for p in output.iterdir()} == {"theme"}
    name = "tiles/" + sha256(tile.read_bytes()).hexdigest()[:16] + ".png"
    assert read(output / "theme/style.json")["materials"]["oak_planks"]["albedo"] == name
    assert (output / "theme" / name).read_bytes() == tile.read_bytes()
    assert load_style_spec(output / "theme").spec_sha256 == theme.spec_sha256


def test_local_move_preserves_created_external_theme_and_alive(tmp_path):
    from scenon.create.pipeline import create_world
    from scenon.tests.test_create import _make_synthetic_capture, _stub_runner

    work, style = tmp_path / "work", tmp_path / "external.json"
    tile = tmp_path / "wood.png"
    Image.new("RGB", (16, 16), "#987654").save(tile)
    write(style, dict(THEME, materials={"oak_planks": {"albedo": tile.name}}, atmosphere=dict(density=.45)))
    expected = load_style_spec(style).spec_sha256
    create_world(_make_synthetic_capture(tmp_path / "capture"), tmp_path / "unused", "Room", style_spec=style,
                 alive=True, skip_deliver=True, runner=_stub_runner("toon"), refine_rounds=0, work_dir=work)
    tile.unlink()
    style.unlink()
    assert load_style_spec(work / "theme").spec_sha256 == expected
    settings = read(work / "delivery_settings.json")
    write(work / "delivery_settings.json", dict(settings, atmosphere={}, interactions=[{"uid": "stale"}]))
    move = dict(MOVE, uid="RedBox")
    result = _turn(work, tmp_path / "edited", edits=[move])
    assert result["applied_edits"] == [move]
    out = Path(result["out_work"])
    assert result["style_spec_sha256"] == load_style_spec(out / "theme").spec_sha256 == expected
    cfg = read(out / "delivery_settings.json")
    manifest, report = read(out / "checkpoint_manifest.json"), read(out / "create_report.json")
    assert cfg["alive"] is manifest["alive"] is report["alive"] is True
    assert cfg["atmosphere"]["density"] == .45 and all(r["uid"] != "stale" for r in cfg["interactions"])
    assert manifest["geometry_sha256"] == report["accepted_geometry_sha256"]
    assert manifest["style_spec_sha256"] == report["style_spec_sha256"] == expected
    (out / "theme/style.json").unlink()
    with pytest.raises(ValueError, match="Missing checkpoint StyleSpec"):
        _turn(out, tmp_path / "again", edits=[])


def test_object_upsert_needs_real_parent_and_floor_needs_surface(tmp_path):
    work = _work(tmp_path / "work", "toon")
    box = dict(op="box", at=[0, .1, 0], size=[.2, .2, .2])
    floating = dict(op="upsert", uid="Hat", mount="object", group=dict(at=[1.2, 1.6, -.8], parts=[box]))
    support = dict(kind="support", parent="Cabinet")
    seated = dict(floating, relation=support, group=dict(at=[1.2, .9, -.8], parts=[box]))
    outside = dict(floating, mount="floor", group=dict(at=[5, 0, 0], parts=[box]))
    result = _turn(work, tmp_path / "dest", edits=[
        floating, dict(floating, relation=support), dict(floating, relation=dict(support, kind="attach")),
        outside, seated])
    assert result["applied_edits"] == [seated], result
    reasons = [r["reason"] for r in result["rejected_edits"]]
    assert len(reasons) == 4 and "relation" in reasons[0]
    assert all("support" in reason for reason in reasons[1:])


def test_second_publication_failure_preserves_competing_directory(tmp_path, monkeypatch):
    work = _work(tmp_path / "source", "toon")
    dest, out = tmp_path / "game", tmp_path / "next"
    monkeypatch.setattr("scenon.create.edit.godot_executable", lambda _: "unused")

    def deliver(source, staged, *args, **kwargs):
        assert staged != dest and not dest.exists()
        staged.mkdir()
        out.mkdir()
        return {}

    monkeypatch.setattr(build, "deliver", deliver)
    with pytest.raises(FileExistsError):
        edit_world(work, dest, "keep", runner=_runner(edits=[]), out_work=out)
    assert not dest.exists() and out.is_dir() and not list(out.iterdir())


def test_edit_timeout_is_concise_and_transactional(tmp_path, monkeypatch, capsys):
    work = _work(tmp_path / "source", "toon")
    dest, out = tmp_path / "dest", tmp_path / "out"
    monkeypatch.setattr("scenon.create.edit.godot_executable", lambda _: "unused")
    monkeypatch.setattr(agent, "request", lambda *args, **kwargs: '{"edits":[]}')

    def timeout(source, staged, *args, **kwargs):
        staged.mkdir()
        raise subprocess.TimeoutExpired(["godot", "--script", "private"], 17)

    monkeypatch.setattr(build, "deliver", timeout)
    with pytest.raises(SystemExit) as error:
        main(["edit", str(work), str(dest), "--prompt", "keep", "--work-dir", str(out)])
    message = capsys.readouterr().err
    assert error.value.code == 2 and "Godot delivery timed out after 17 seconds" in message
    assert "Traceback" not in message and "private" not in message
    assert not dest.exists() and not out.exists()


@pytest.mark.parametrize("changed", ["request", "crop", "sheet", "glb"])
def test_checkpoint_rechecks_cache_after_replay(tmp_path, changed):
    from scenon.create.edit import _save_assets
    from scenon.creation.hero import AssetPlan

    cache, stage = tmp_path / "cache", tmp_path / "stage"
    blobs = {name: name.encode() for name in ("crop", "sheet", "glb")}
    hashes = {name: sha256(data).hexdigest() for name, data in blobs.items()}
    request = dict(crop=hashes["crop"], provider="offline")
    key = sha256(assets._canonical(request)).hexdigest()
    row = dict(route=assets.CLOUD, asset_id=key, cache_hashes=hashes, source_sha256=hashes["glb"])
    assets._publish(cache, row, (blobs, request))
    raw, _ = assets._cached(cache, key, hashes)
    plan = AssetPlan.freeze(dict(assets={"Cabinet": row}), {"Cabinet": raw})
    if changed == "request":
        write(cache / "requests" / key, dict(request=dict(request, provider="changed"), hashes=hashes))
    else:
        (cache / hashes[changed]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="cache"):
        _save_assets(stage, {}, plan, cache, plan.data)
    assert not (stage / "asset_plan.json").exists()


def test_restyle_audit_failure_does_not_publish(tmp_path, monkeypatch):
    work, dest = _work(tmp_path / "work"), tmp_path / "restyled"

    def delivered(source, staged, *args, **kwargs):
        assert staged != dest and not dest.exists()
        (staged / "Source").mkdir(parents=True)
        return {}

    def fail_audit(path, data):
        assert path.name == "restyle_asset_plan.json" and not dest.exists()
        raise OSError("could not persist audit")

    monkeypatch.setattr(build, "deliver", delivered)
    monkeypatch.setattr(assets, "_atomic", fail_audit)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    with pytest.raises(OSError, match="persist audit"):
        restyle_world(work, dest, style="genshin", hero_provider=object())
    assert not dest.exists()


def test_repair_never_reattaches_changed_view(tmp_path):
    work = _work(tmp_path / "work", "toon")
    _inventory(work, "a.jpg")
    (work / "views").mkdir()
    (work / "views/a.jpg").write_bytes(b"trusted")
    calls = []

    def swap(prompt, images, *args):
        calls.append(prompt)
        images[0].write_bytes(b"changed")
        return "malformed"

    with pytest.raises(ValueError, match="integrity mismatch"):
        edit_world(work, tmp_path / "out", "edit", runner=swap, skip_deliver=True)
    assert len(calls) == 1 and not (tmp_path / "out_work").exists()


@pytest.mark.parametrize("name", ["world.glb", "world.json"])
def test_changed_build_during_delivery_cannot_be_sealed(tmp_path, monkeypatch, name):
    work, dest, out = _work(tmp_path / "input", "toon"), tmp_path / "dest", tmp_path / "next"

    def swap(source, staged, *args, **kwargs):
        staged.mkdir()
        (source / name).write_bytes(b"changed")
        return {}

    monkeypatch.setattr(build, "deliver", swap)
    monkeypatch.setattr("scenon.create.edit.godot_executable", lambda _: "unused")
    with pytest.raises(ValueError, match="geometry digest"):
        edit_world(work, dest, "edit", runner=_runner(edits=[]), out_work=out)
    assert not dest.exists() and not out.exists()


@pytest.mark.parametrize("folder", ["views", "rounds", "creation_build", "world_build", "hero_cache"])
def test_legacy_theme_cannot_read_private_tiles(tmp_path, folder):
    work = _work(tmp_path / "legacy")
    tile = work / folder / "private.jpg"
    tile.parent.mkdir(exist_ok=True)
    Image.new("RGB", (8, 8), "#608070").save(tile)
    write(work / "style.json", dict(THEME, materials={"oak_planks": {"albedo": f"{folder}/private.jpg"}}))
    before = _tree(work)
    with patch("scenon.core.style_spec._tile") as decode, patch.object(agent, "request") as request:
        with pytest.raises(ValueError, match="private checkpoint"):
            _turn(work, tmp_path / "dest", edits=[])
        decode.assert_not_called()
        request.assert_not_called()
    assert _tree(work) == before and set(tmp_path.iterdir()) == {work}


@pytest.mark.parametrize("relative", ["style.json", ".", "custom/style.json", "views/style.json",
                                      "ancestor", "hardlink"])
def test_explicit_checkpoint_theme_blocks_private_tiles_before_read(tmp_path, relative):
    from scenon.create.pipeline import create_world

    work = _work(tmp_path / "work")
    path = tmp_path / "style.json" if relative == "ancestor" else work / relative
    if relative == "hardlink":
        path = work / "style.json"
    style = path / "style.json" if path.is_dir() else path
    style.parent.mkdir(exist_ok=True)
    tile = work / "views/private.jpg"
    tile.parent.mkdir(exist_ok=True)
    Image.new("RGB", (8, 8), "#608070").save(tile)
    name = "private.jpg" if style.parent == tile.parent else "views/private.jpg"
    if relative == "ancestor":
        name = "work/views/private.jpg"
    if relative == "hardlink":
        name = "tiles/link.jpg"
        (work / "tiles").mkdir()
        (work / name).hardlink_to(tile)
    if style.parent.name == "custom":
        (style.parent / "views").mkdir()
        (style.parent / name).hardlink_to(tile)
    write(style, dict(THEME, materials={"oak_planks": {"albedo": name}}))
    before = _tree(work)
    dest = tmp_path / "dest"
    with patch("scenon.core.style_spec._tile") as decode, patch.object(agent, "request") as request:
        with pytest.raises(ValueError, match="private checkpoint"):
            edit_world(work, dest, "edit", skip_deliver=True, style_spec=path)
        with pytest.raises(ValueError, match="private checkpoint"):
            restyle_world(work, dest, style_spec=path)
        with pytest.raises(ValueError, match="private checkpoint"):
            create_world(tmp_path / "unused", dest, "create", work_dir=work, style_spec=path)
        decode.assert_not_called()
        request.assert_not_called()
    assert _tree(work) == before
    assert set(tmp_path.iterdir()) == ({work, style} if relative == "ancestor" else {work})


@pytest.mark.parametrize("change", ["modify", "delete", "symlink"])
def test_native_collision_mesh_is_required_and_sealed(tmp_path, change):
    from scenon.core.glb import geometry_digest

    work = _fixture(tmp_path / "work", "lowpoly")
    obs, binding, spec, *_ = edit_io.checkpoint_inputs(work)
    root = compile_spec(spec, work, binding, "lowpoly")
    scene = Scene.load(root)
    cabinet = scene.instances["Cabinet"]
    cabinet.original_collision = cabinet.parts["Cabinet"].mesh.copy()
    scene.save(root)
    collision = root / "Room.collision.glb"
    edit_io.save_manifest(work, obs, binding, spec, None, False, {}, asset_plan_used=False,
                          accepted_geometry=geometry_digest(root), view_digests={})
    assert edit_io.checkpoint_inputs(work).manifest
    if change == "modify":
        with collision.open("ab") as stream:
            stream.write(b" ")
    else:
        collision.unlink()
        if change == "symlink":
            collision.symlink_to(root / "Room.glb")
    with pytest.raises(ValueError, match="geometry digest|Room.collision.glb"):
        restyle_world(work, tmp_path / "dest", style="voxel")


def test_legacy_edit_report_without_version_is_not_a_manifest_marker(tmp_path):
    work = _work(tmp_path / "work", "toon")
    write(work / "edit_report.json", dict(status="ok", applied_edits=[]))
    assert edit_io.checkpoint_inputs(work).manifest is None
    edited = Path(_turn(work, tmp_path / "first", edits=[])["out_work"])
    (edited / "checkpoint_manifest.json").unlink()
    (edited / "create_report.json").unlink()
    with pytest.raises(ValueError, match="Missing checkpoint manifest"):
        edit_io.checkpoint_inputs(edited)


@pytest.mark.parametrize("name", ["stage1_observation", "stage2_binding", "create_report", "edit_report"])
@pytest.mark.parametrize("marker", ["checkpoint_version", "manifest_version"])
def test_explicit_format_markers_require_manifest(tmp_path, name, marker):
    write(tmp_path / f"{name}.json", {marker: 1})
    with pytest.raises(ValueError, match="Missing checkpoint manifest"):
        edit_io.load_manifest(tmp_path)


@pytest.mark.parametrize(("style", "name"), [("lowpoly", "Room.glb"), ("voxel", "manifest.json")])
def test_manifest_checks_native_build_before_restyle(tmp_path, style, name):
    from scenon.create.pipeline import create_world
    from scenon.create.refine_gates import geometry_digest
    from scenon.tests.test_create import _make_synthetic_capture, _stub_runner

    work = tmp_path / "work"
    report = create_world(_make_synthetic_capture(tmp_path / "cap"), tmp_path / "unused", "Room",
                          work_dir=work, style=style, refine_rounds=0, runner=_stub_runner(style), skip_deliver=True)
    root = Path(report["scene_dir"])
    assert read(work / "checkpoint_manifest.json")["geometry_sha256"] == geometry_digest(root)
    with (root / name).open("ab") as stream:
        stream.write(b" ")
    with patch.object(build, "deliver") as deliver, pytest.raises(ValueError, match="geometry digest"):
        restyle_world(work, tmp_path / "dest", style=style)
    deliver.assert_not_called()


def test_null_geometry_and_missing_manifest_cannot_downgrade_edit(tmp_path):
    work = _work(tmp_path / "work", "toon")
    edited = Path(_turn(work, tmp_path / "first", edits=[])["out_work"])
    manifest = edited / "checkpoint_manifest.json"
    (edited / "create_report.json").unlink()
    write(manifest, dict(read(manifest), geometry_sha256=None))
    with patch.object(agent, "request") as request:
        with pytest.raises(ValueError, match="geometry_sha256"):
            _turn(edited, tmp_path / "second", edits=[])
        manifest.unlink()
        with pytest.raises(ValueError, match="Missing checkpoint manifest"):
            _turn(edited, tmp_path / "second", edits=[])
        request.assert_not_called()
    with pytest.raises(ValueError, match="Missing checkpoint manifest"):
        restyle_world(edited, tmp_path / "restyle", style="ink")


def test_missing_build_cannot_hide_recompiled_metadata_drift(tmp_path, monkeypatch):
    from scenon.create import author

    source = _work(tmp_path / "source", "toon")
    work = Path(_turn(source, tmp_path / "first", edits=[])["out_work"])
    (work / "creation_build").rename(tmp_path / "archived")

    def changed(*args, **kwargs):
        root = compile_spec(*args, **kwargs)
        with (root / "world.json").open("ab") as stream:
            stream.write(b" ")
        return root

    monkeypatch.setattr(author, "compile_spec", changed)
    with patch.object(agent, "request") as request, pytest.raises(ValueError, match="geometry digest"):
        _turn(work, tmp_path / "second", edits=[])
    request.assert_not_called()


def test_rollback_restores_directory_swapped_at_rename(tmp_path, monkeypatch):
    dest, out = tmp_path / "game", tmp_path / "next"
    rename = edit_io._rename_new
    out.mkdir()

    def race(source, target):
        if source == dest:
            dest.rename(tmp_path / "displaced")
            dest.mkdir()
            (dest / "other").write_bytes(b"competing writer")
        rename(source, target)

    monkeypatch.setattr(edit_io, "_rename_new", race)
    with pytest.raises(FileExistsError):
        with edit_io.publication(dest, out) as (_, _, staged):
            staged.mkdir()
            (staged / "ours").touch()
    assert (dest / "other").read_bytes() == b"competing writer"
    assert (tmp_path / "displaced/ours").exists()
    assert not list(tmp_path.glob("scenon-*"))


def test_plain_restyle_never_replaces_empty_destination(tmp_path, monkeypatch):
    work, dest = _work(tmp_path / "source", "toon"), tmp_path / "dest"
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    competing = []

    def delivered(source, staged, *args, **kwargs):
        assert staged != dest
        staged.mkdir()
        dest.mkdir()
        competing.append(dest.stat())
        return {}

    monkeypatch.setattr(build, "deliver", delivered)
    with pytest.raises(FileExistsError):
        restyle_world(work, dest, style="ink")
    with pytest.raises(FileExistsError):
        restyle_world(work, dest, style="ink")
    assert len(competing) == 1 and dest.stat().st_ino == competing[0].st_ino and not list(dest.iterdir())


def test_exclusive_rename_survives_race_after_precheck(tmp_path):
    source, dest = tmp_path / "stage", tmp_path / "dest"
    source.mkdir()
    dest.mkdir()
    before = dest.stat()
    with pytest.raises(FileExistsError) as caught:
        edit_io._rename_new(source, dest)
    assert (caught.value.errno, caught.value.filename) == (errno.EEXIST, str(dest))
    with patch("os.path.lexists", return_value=False), pytest.raises(FileExistsError) as raced:
        edit_io._rename_new(source, dest)
    assert (raced.value.errno, raced.value.filename) == (errno.EEXIST, str(dest))
    assert source.exists() and dest.stat().st_ino == before.st_ino


def test_windows_rename_race_reports_target(tmp_path):
    source, dest = tmp_path / "stage", tmp_path / "dest"
    error = FileExistsError(errno.EEXIST, "already exists", str(source))
    with patch.object(sys, "platform", "win32"), patch.object(Path, "rename", side_effect=error):
        with pytest.raises(FileExistsError) as caught:
            edit_io._rename_new(source, dest)
    assert (caught.value.errno, caught.value.filename) == (errno.EEXIST, str(dest))


def _mounted_box(uid, mount, center, size=(.2, .2, .2)):
    return dict(op="upsert", uid=uid, mount=mount,
                group=dict(uid=uid, at=center, parts=[dict(op="box", at=[0, 0, 0], size=list(size))]))


@pytest.mark.parametrize(("mount", "at"), [("wall", [-2.35, 1, 1]), ("ceiling", [-1, 2.45, 1])])
def test_new_and_remounted_props_require_surface(tmp_path, mount, at):
    work = _work(tmp_path / "source", "toon")
    if mount == "wall":
        spec = read(work / "stage3_spec.json")
        spec["groups"].append(_mounted_box("WallWest", "floor", [-2.5, 1.25, 0], [.1, 2.5, 5])["group"])
        write(work / "stage3_spec.json", spec)
    floating = [_mounted_box(uid, mount, [-1, 1, 1]) for uid in ("Sign", "Cabinet")]
    flush = _mounted_box("Sign", mount, at)
    result = _turn(work, tmp_path / "dest", edits=[*floating, flush])
    assert result["applied_edits"] == [flush], result
    assert len(result["rejected_edits"]) == 2
    assert all(f"Floating {mount}" in row["reason"] for row in result["rejected_edits"])


def test_floor_cabinet_can_be_remounted_flush_to_wall(tmp_path):
    work = _work(tmp_path / "source", "toon")
    spec = read(work / "stage3_spec.json")
    spec["groups"].append(_mounted_box("WallDivider", "floor", [-1.5, 1, 0], [.1, 2, 1.5])["group"])
    write(work / "stage3_spec.json", spec)
    cabinet = _mounted_box("Cabinet", "wall", [-1.35, 1.5, 0])
    result = _turn(work, tmp_path / "dest", edits=[cabinet])
    assert result["applied_edits"] == [cabinet] and not result["rejected_edits"], result
    assert read(Path(result["out_work"]) / "stage2_binding.json")["objects"][0]["mount"] == "wall"
    pull = dict(MOVE, delta=[.4, 0, 0])
    second = _turn(Path(result["out_work"]), tmp_path / "second", edits=[pull])
    assert not second["applied_edits"] and "Floating wall" in second["rejected_edits"][0]["reason"]
    assert _groups(Path(second["out_work"]))["Cabinet"] == cabinet["group"]


def test_new_attachment_between_existing_props_establishes_rigid_frame(tmp_path):
    work, _ = _with_hat(tmp_path)
    hat = _mounted_box("Hat", "wall", [1.7, .6, -.8])
    hat["relation"] = dict(kind="attach", parent="Cabinet")
    result = _turn(work, tmp_path / "dest", edits=[hat])
    assert result["applied_edits"] == [hat] and not result["rejected_edits"], result
    out = Path(result["out_work"])
    assert read(out / "stage2_binding.json")["relations"] == [dict(hat["relation"], child="Hat")]
    slide = dict(hat, group=dict(hat["group"], at=[1.7, .35, -.8]))
    second = _turn(out, tmp_path / "second", edits=[slide])
    assert not second["applied_edits"] and "attach" in second["rejected_edits"][0]["reason"]


def test_ceiling_contact_does_not_satisfy_distant_attachment(tmp_path):
    work = _work(tmp_path / "source", "toon")
    lamp = _mounted_box("CeilingLamp", "ceiling", [-1, 2.5, 1])
    distant = dict(lamp, relation=dict(kind="attach", parent="Cabinet"))
    result = _turn(work, tmp_path / "dest", edits=[distant, lamp])
    assert result["applied_edits"] == [lamp], result
    assert "attachment parent Cabinet" in result["rejected_edits"][0]["reason"]


def test_indoor_envelope_does_not_supply_missing_mount_surfaces(tmp_path):
    work = _work(tmp_path / "source", "toon")
    spec = read(work / "stage3_spec.json")
    spec["groups"] = [g for g in spec["groups"] if g["uid"] != "Ceiling"]
    write(work / "stage3_spec.json", spec)
    sign = _mounted_box("Sign", "wall", [-2.4, 1, 1])
    lamp = _mounted_box("CeilingLamp", "ceiling", [-1, 2.5, 1])
    result = _turn(work, tmp_path / "dest", edits=[sign, lamp])
    assert not result["applied_edits"] and len(result["rejected_edits"]) == 2, result
    assert all(f"Floating {row['mount']}" in row["reason"] for row in result["rejected_edits"])


def test_outdoor_ceiling_mount_needs_overhead_parent(tmp_path):
    work = _work(tmp_path / "source", "toon", outdoor=True)
    frame = _mounted_box("Canopy", "floor", [-1, 1, 1], [.5, 2, .5])
    frame["group"]["parts"].extend([
        dict(op="box", at=[.5, 1, 0], size=[.5, .1, .5])])
    lamp = _mounted_box("Lamp", "ceiling", [-.5, 1.85, 1])
    attached = dict(lamp, relation=dict(kind="attach", parent="Canopy"))
    unattached = _mounted_box("Lamp", "ceiling", [-.5, 2.5, 1])
    distant = dict(unattached, relation=attached["relation"])
    result = _turn(work, tmp_path / "dest", edits=[frame, unattached, distant, attached])
    assert result["applied_edits"] == [frame, attached], result
    assert len(result["rejected_edits"]) == 2
    assert all("Floating ceiling" in row["reason"] for row in result["rejected_edits"])


def test_wall_mount_checks_finite_panel_contact(tmp_path):
    work = _work(tmp_path / "source", "toon")
    spec = read(work / "stage3_spec.json")
    spec["groups"].append(_mounted_box("WallDivider", "floor", [-1.5, 1, 0], [.1, 2, 1.5])["group"])
    write(work / "stage3_spec.json", spec)
    outside = _mounted_box("Sign", "wall", [-1.33, 1.5, 1.25])
    flush = _mounted_box("Sign", "wall", [-1.33, 1.5, 0])
    result = _turn(work, tmp_path / "dest", edits=[outside, flush])
    assert result["applied_edits"] == [flush], result
    assert "Floating wall" in result["rejected_edits"][0]["reason"]


def test_area_rug_never_becomes_its_own_support(tmp_path):
    work = _work(tmp_path / "source", "toon")
    rug = _mounted_box("AreaRug", "floor", [-1.25, .01, 1], [1.6, .02, 1.6])
    first = _turn(work, tmp_path / "dest", edits=[rug])
    assert first["applied_edits"] == [rug], first
    second = _turn(first["out_work"], tmp_path / "again", edits=[MOVE])
    assert second["applied_edits"] == [MOVE], second


def test_rotate_offset_root_uses_live_world_bounds_like_walk_gd(tmp_path):
    work, _ = _with_hat(tmp_path)
    spec = read(work / "stage3_spec.json")
    cabinet = next(g for g in spec["groups"] if g["uid"] == "Cabinet")
    cabinet["at"] = [0, 0, 0]
    cabinet["parts"][0]["at"] = [1, .45, 0]
    spec["groups"][-1]["at"] = [1.15, .9, 0]
    write(work / "stage3_spec.json", spec)
    edits = [MOVE, dict(ROTATE, delta_yaw=90)]
    result = _turn(work, tmp_path / "dest", edits=edits)
    assert result["applied_edits"] == edits, result
    groups = _groups(Path(result["out_work"]))
    assert groups["Cabinet"]["at"] == pytest.approx([1, 0, 1.25])
    assert groups["Hat"]["at"] == pytest.approx([1, .9, .10])
    assert groups["Cabinet"]["yaw"] == groups["Hat"]["yaw"] == 90
    # Godot keeps selected.position fixed and rotates the hat's +X offset toward -Z.
    objects = Scene.load(result["scene_dir"]).instances
    assert objects["Cabinet"].world_mesh().bounds.mean(0) == pytest.approx([1, .45, .25])
    assert objects["Hat"].world_mesh().bounds.mean(0) == pytest.approx([1, 1, .10])


def test_rotate_carries_offset_support_and_rigid_attachment(tmp_path):
    work, binding = _with_hat(tmp_path)
    spec = read(work / "stage3_spec.json")
    spec["groups"][-1].update(at=[1.35, .9, -.8], yaw=15)
    spec["groups"].append(dict(uid="Badge", at=[1.35, 1, -.69],
                               parts=[dict(op="box", at=[.025, 0, 0], size=[.1, .05, .02])]))
    binding["relations"].append(dict(kind="attach", parent="Hat", child="Badge"))
    binding["objects"].append(dict(uid="Badge", role="editable", mount="object"))
    write(work / "stage2_binding.json", binding)
    write(work / "stage3_spec.json", spec)
    turn = dict(ROTATE, delta_yaw=90)
    result = _turn(work, tmp_path / "dest", edits=[turn])
    assert result["applied_edits"] == [turn], result
    groups = _groups(Path(result["out_work"]))
    assert groups["Cabinet"]["at"] == [1.2, 0, -.8]
    assert groups["Hat"]["at"] == pytest.approx([1.2, .9, -.95])
    assert groups["Badge"]["at"] == pytest.approx([1.31, 1, -.95])
    assert [groups[uid]["yaw"] for uid in ("Cabinet", "Hat", "Badge")] == [90, 105, 90]
