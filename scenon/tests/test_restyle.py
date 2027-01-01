"""Offline replay contracts and clean-project Godot checks. GPU cases use the host fixture."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from scenon.cli import main
from scenon.core.glb import digest, load_glb
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.core.styles import MOODS
from scenon.create import agent, assets, author, bind, pipeline, refine
from scenon.create.restyle import _check_diagnostics, _interior_bounds, restyle_world
from scenon.creation.restyle import (TO_ENDFIELD, TO_GENSHIN, _same_triangles,
                                     assert_geometry_preserved, translate_spec)
from scenon.delivery.build import TEMPLATES, deliver, launch
from scenon.delivery.config import validate, validate_interior_bounds
from scenon.style.packs import PACKS
from scenon.tests.test_genshin_delivery import _extract, forward_plus, forward_plus_device, godot
from scenon.tests.test_refine import _anime_room_spec, _base_obs, _world_room_spec


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
DINING = OUTPUTS / "creation85a_v4/dining/work_genshin"
LIVING = OUTPUTS / "creation85a_v4/living/work_genshin"
INDUSTRIAL = OUTPUTS / "creation85b_endfield/dining_e2e/work_endfield"
INDEX_SHA = "8301e37252d13e34b24b478604750eea0f83c8f6c0ce8d0e593f139c8047f3c5"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("Restyle attempted authoring or fresh asset resolution")
    monkeypatch.setenv("HOME", str(tmp_path))
    for module, name in [(agent, "request"), (pipeline, "create_world"), (bind, "bind_intent"),
                         (author, "author_and_compile"), (refine, "refine_scene"), (assets, "_cloud"),
                         (assets, "resolve_asset_plan")]:
        monkeypatch.setattr(module, name, forbidden)


def _tree(root):
    return {p.relative_to(root): (p.stat().st_mtime_ns, digest(p) if p.is_file() else None)
            for p in root.rglob("*") if "__pycache__" not in p.parts}


def _archive_available(work):
    if not work.is_dir():
        pytest.skip(f"Calibrated checkpoint unavailable: {work}")


def _fixture(root, style="toon", *, outdoor=False):
    root.mkdir()
    spec = _world_room_spec() if style in ("lowpoly", "voxel") else _anime_room_spec()
    if "groups" in spec:
        if not outdoor:
            spec["groups"].append(dict(uid="Ceiling", parts=[
                dict(op="box", at=[0, 2.7, 0], size=[5., .2, 5.], family="matte", color="#eee4d0")]))
        spec["groups"].extend([
            dict(uid="PendantLamp", collider=False,
                 parts=[dict(op="ball", at=[0, 2.3, 0], radii=.12, family="emissive", color="#52d9e8")]),
            dict(uid="Window", collider=False,
                 parts=[dict(op="box", at=[-2, 1.3, 0], size=[.1, 1., 1.], family="glass")]),
        ])
        spec["lighting"]["lights"] = [
            dict(at=[0, 2.2, 0], energy=1., size=.2), dict(at=[-1.8, 1.3, 0], energy=1., size=1.2)]
    obs = dict(_base_obs(), has_ceiling=not outdoor)
    binding = dict(style=style, intent="Keep the cabinet editable", objects=[dict(uid="Cabinet", role="editable")],
                   relations=[], walk_task=dict(start_xz=[0, 1.5], end_xz=[0, -1.5]))
    write(root/"stage1_observation.json", obs)
    write(root/"stage2_binding.json", binding)
    write(root/"stage3_spec.json", spec)
    if style in PACKS:
        author.compile_spec(spec, root, binding, style)
    return root


def _verified(report):
    assert report["save"]["pid"] != report["reopen"]["pid"]
    assert report["save"]["passed"] and report["reopen"]["passed"]
    assert report["reopen"]["save_roundtrip"] and all(row["passed"] for row in report["save"]["routes"])


@pytest.mark.parametrize("work", [DINING, LIVING, INDUSTRIAL], ids=["dining", "living", "industrial"])
@pytest.mark.parametrize("style", list(MOODS))
def test_archive_zero_agent_calls_and_strict_replay(work, style, godot, tmp_path, capsys):
    _archive_available(work)
    before = _tree(work)
    library = _tree(assets.BUNDLED)
    out = tmp_path/"public"
    night = work == DINING and style == "endfield"
    if work == DINING and style in ("toon", "endfield"):
        args = ["restyle", str(work), str(out), "--style", style, "--godot", godot]
        main(args + (["--mood", "night"] if night else []))
        assert capsys.readouterr().out.strip() == str(out.resolve()/"Review.html")
    else:
        result = restyle_world(work, out, style=style, godot=godot)
        assert result["usage"] == [] and result["geometry_preserved"] and result["route_preserved"]
        assert result["hero_count"] == (3 if work == LIVING else 10)
    assert before == _tree(work)
    assert library == _tree(assets.BUNDLED) and digest(assets.BUNDLED/"index.json") == INDEX_SHA
    _verified(read(out/"verified.json"))
    reference = Scene.load(work/"creation_build")
    target = Scene.load(out/"Source")
    assert_geometry_preserved(reference, target)
    settings = read(out/"Source/delivery.json")
    archived = read(work/"delivery_settings.json")
    for k in ("player", "routes", "editable", "locked", "relations", "probe", "views"):
        assert settings[k] == archived[k]
    with ZipFile(out/"Game.zip") as z:
        assert z.read("Game/walk.gd") == (TEMPLATES/"walk.gd").read_bytes()
        assert ("Game/mood.gd" in z.namelist()) == night
        for name in ("Game/world.json", "Game/project.godot"):
            assert (b"reflection_intensity" in z.read(name)) == night
        if night:
            assert b"res://mood.gd" in z.read("Game/Walk.tscn")
            assert settings["mood"] == "night" and settings["reflection_probe"]
            assert settings["interior_bounds"] == [-2.648, 5.155, 0, 2.792, -2.427, 6.524]
        else:
            assert not {"mood", "reflection_probe", "interior_bounds"}.intersection(settings)
            assert z.read("Game/Walk.tscn") == (TEMPLATES/"Walk.tscn").read_bytes()
    if style in PACKS:
        assert target.settings["texture_manifest"]["version"] == PACKS[style].VERSION
        if style == "endfield" and work in (DINING, LIVING):
            doc, _ = load_glb(out/"Source/world.glb")
            distinct = ({"Bookcase_matte": 52, "BirdArtwork_matte": 13, "HorseArtwork_matte": 8}
                        if work == DINING else {"WallClock_matte": 2, "PatternedRug_fabric": 11,
                                                "NorthPicture_matte": 5, "EastPicture_matte": 4})
            for prefix, count in distinct.items():
                factors = {tuple(m["pbrMetallicRoughness"]["baseColorFactor"][:3])
                           for m in doc["materials"] if m["name"].startswith(prefix + "_")}
                assert len(factors) == count, prefix
        if style == "genshin" and work != INDUSTRIAL:
            assert digest(work/"creation_build/world.glb") == digest(out/"Source/world.glb")
            assert reference.settings["lights"] == target.settings["lights"]
            assert reference.settings["texture_manifest"]["images"] == target.settings["texture_manifest"]["images"]
    else:
        doc, _ = load_glb(out/"Source/world.glb")
        assert not doc.get("textures") and not doc.get("images")
        assert all("COLOR_0" in p["attributes"] for m in doc["meshes"] for p in m["primitives"])


@pytest.mark.parametrize("style", ["toon", "ink", "lowpoly", "voxel"])
def test_reject_unsupported_artwork_style(tmp_path, style, capsys):
    work = _fixture(tmp_path/"input", style)
    out = tmp_path/"out"
    with pytest.raises(ValueError, match="--project-artwork.*genshin or endfield"):
        restyle_world(work, out, style=style, project_artwork=True)
    with pytest.raises(SystemExit) as exc:
        main(["restyle", str(work), str(out), "--style", style, "--project-artwork"])
    assert exc.value.code == 2 and "--project-artwork requires" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("style", ["lowpoly", "voxel"])
def test_world_route_boundary(style, tmp_path, godot):
    work = _fixture(tmp_path/"creation")
    out = tmp_path/"out"
    with pytest.raises(ValueError, match="native World.*topology"):
        restyle_world(work, out, style=style)
    assert not out.exists()
    native = _fixture(tmp_path/"native", "lowpoly")
    with pytest.raises(ValueError, match="native World"):
        restyle_world(native, out, style="ink")
    result = restyle_world(native, out, style=style, godot=godot)
    assert not result["geometry_preserved"]
    _verified(result["delivery"])


@pytest.mark.parametrize("origin", ["ink", "toon"])
@pytest.mark.parametrize("style", list(MOODS))
def test_procedural_three_file_replay_without_substitution(tmp_path, godot, origin, style):
    work = _fixture(tmp_path/"in", origin)
    result = restyle_world(work, tmp_path/"out", style=style, godot=godot)
    assert result["hero_count"] == 0 and result["geometry_preserved"]
    _verified(result["delivery"])


@pytest.mark.parametrize("style", list(MOODS))
@pytest.mark.parametrize("mood", ["day", "golden", "night"])
def test_initial_mood_archive(tmp_path, godot, style, mood):
    work = _fixture(tmp_path/"in", style)
    result = restyle_world(work, tmp_path/"out", style=style, mood=mood, godot=godot)
    _verified(result["delivery"])
    game = _extract(tmp_path/"out", tmp_path)
    config = read(game/"world.json")
    assert config["mood"] == mood
    assert ("interior_bounds" in config) == (style in PACKS)
    if style in PACKS:
        assert config["style_profile"]["env_defaults"]["reflection_intensity"] == (.65 if style == "genshin" else .90)
        assert digest(work/"creation_build/world.glb") == digest(tmp_path/"out/Source/world.glb")
    _cycle_script(game, godot, mood)


def test_probe_requires_observation_and_compiled_ceiling(tmp_path):
    scene = Scene.load(_fixture(tmp_path/"in", "genshin")/"creation_build")
    obs = _base_obs()
    assert _interior_bounds(scene, obs) is not None
    del obs["has_ceiling"]
    assert _interior_bounds(scene, obs) is None
    assert _interior_bounds(scene, dict(obs, has_ceiling=False)) is None
    del scene.instances["Ceiling"]
    assert _interior_bounds(scene, dict(obs, has_ceiling=True)) is None


def test_probe_requires_ceiling_over_floor(tmp_path):
    scene = Scene.load(_fixture(tmp_path/"in", "genshin")/"creation_build")
    scene.instances["Ceiling"].transform[0, 3] += 20
    assert _interior_bounds(scene, _base_obs()) is None


def test_outdoor_probe_disabled(tmp_path, godot):
    work = _fixture(tmp_path/"in", outdoor=True)
    for style in PACKS:
        result = restyle_world(work, tmp_path/style, style=style, mood="night", godot=godot)
        _verified(result["delivery"])
        assert "interior_bounds" not in read(tmp_path/style/"Source/delivery.json")


def _cycle_script(game, godot, initial):
    (game/"cycle.gd").write_text('''extends SceneTree
func _initialize():
    create_timer(5.).timeout.connect(func(): quit(1))
    check.call_deferred()
func rig(p):
    var env = p.cam.environment
    var data = [p.sun.basis, p.sun.light_energy, p.sun.light_color, env.ambient_light_energy,
        env.ambient_light_color, env.background_color, env.background_energy_multiplier,
        env.glow_intensity, env.tonemap_exposure]
    if env.sky:
        var sky = env.sky.sky_material
        data.append_array([sky.sky_top_color,sky.sky_horizon_color,sky.ground_horizon_color,sky.ground_bottom_color])
    for row in p.local_rig: data.append(row[0].light_energy)
    return data
func check():
    var p = load("res://Walk.tscn").instantiate()
    root.add_child(p)
    assert(p.headless and not p.reflection and p.mood == p.config.mood)
    assert(p.info.text.count("[M] Mood") == 1)
    p.refresh()
    assert(p.info.text.count("[M] Mood") == 1)
    var first = rig(p)
    var key = InputEventKey.new()
    key.keycode = KEY_M
    key.pressed = true
    p._unhandled_input(key)
    assert(first == rig(p) and p.mood == p.config.mood)
    p.apply_mood("day")
    var base = rig(p)
    assert(is_equal_approx(p.sun.light_energy, p.config.sun_energy))
    assert(p.local_rig[0][2] == "practical" and p.local_rig[1][2] == "window")
    for i in 5:
        for m in ["golden","night","day"]:
            p.apply_mood(m)
            var total = 0.
            for row in p.local_rig:
                assert(row[0].light_energy <= 1.40001)
                total += row[0].light_energy
            assert(total <= 3.20001)
            if m == "night": assert(p.sun.light_energy < .2 and p.cam.environment.ambient_light_energy >= .24)
            if m == "night": assert(p.local_rig[0][0].light_energy > 1. and p.local_rig[1][0].light_energy < .2)
            if m == "day": assert(rig(p) == base)
    p.apply_mood(p.config.mood)
    assert(first == rig(p) and p.undo.is_empty() and p.redo.is_empty())
    print("CYCLE PASS ", JSON.stringify(p.mood))
    quit()
''')
    assert launch(godot, game, "cycle", [], "CYCLE PASS ") == initial


def test_restyle_help_without_site_packages():
    text = subprocess.check_output([sys.executable, "-E", "-B", "-S", "-m", "scenon", "restyle", "--help"], text=True)
    assert "--mood {day,golden,night}" in text and "--style {genshin,endfield,toon,ink,lowpoly,voxel}" in text
    assert "--hero-cache DIR" in text
    assert "--hero-provider {none,tripo,meshy,http,command}" in text
    assert "--concept-provider {none,gemini,openai,http,command}" in text
    assert all(flag in text for flag in ("--hero-endpoint URL", "--hero-command CMD", "--cloud-heroes N",
                                         "--cloud-uids UID", "--replace-library-heroes"))
    assert not any(flag in text for flag in ("--model", "--resume", "--refine", "--hero-library", "--cloud-focal"))
    assert not re.search(r"--hero-(?:model-version|cloud-uids)\b", text)


def test_restyle_disjoint_destination(tmp_path):
    work = _fixture(tmp_path/"in")
    alias = tmp_path/"alias"
    alias.symlink_to(work)
    for dest in (work, tmp_path, work/"nested", alias/"new"):
        with pytest.raises(ValueError, match="disjoint|Unsafe"):
            restyle_world(work, dest, style="toon")
    with pytest.raises(FileExistsError):
        restyle_world(work, _fixture(tmp_path/"existing"), style="toon")
    (work/"asset_plan.json").symlink_to(work/"stage3_spec.json")
    with pytest.raises(ValueError, match="Unsafe"):
        restyle_world(work, tmp_path/"out", style="toon")


@pytest.mark.parametrize("source,target,table", [
    ("genshin", "endfield", TO_ENDFIELD), ("endfield", "genshin", TO_GENSHIN)])
def test_translate_all_pack_recipes(source, target, table):
    assert PACKS[source].RECIPES.keys() == table.keys()
    spec = dict(groups=[dict(uid="Object", parts=[dict(family=row[0], material_id=key)
                                                   for key, row in PACKS[source].RECIPES.items()])])
    original = deepcopy(spec)
    parts = translate_spec(spec, source, target, {"objects": []})["groups"][0]["parts"]
    assert spec == original
    for part, key in zip(parts, table, strict=True):
        expected = table[key]
        assert part.get("material_id") == expected
        assert PACKS[target].resolve(expected, part["family"], "Object") == expected
        if expected:
            assert part["family"] == PACKS[target].RECIPES[expected][0]
        else:
            assert "material_id" not in part and part["family"] == "leather"


@pytest.mark.parametrize("source,uid,family,key,expected", [
    ("genshin", "Floor", "fabric", "woven_rug", "ribbed_deck"),
    ("genshin", "Chair", "wood", "oak_planks", "anodized_slate"),
    ("genshin", "Ceiling", "matte", None, "cast_concrete"),
    ("genshin", "Sofa", "fabric", None, "technical_polymer"),
    ("genshin", "ChairCloth", "fabric", "linen_fabric", "carbon_weave"),
    ("genshin", "Seat", "leather", None, "technical_polymer"),
    ("endfield", "Floor", "fabric", "ribbed_deck", "oak_planks"),
    ("endfield", "Rug", "fabric", None, "woven_rug"),
    ("endfield", "Walls", "matte", "cast_concrete", "warm_plaster"),
    ("endfield", "Sofa", "leather", "technical_polymer", "linen_fabric"),
    ("toon", "Floor", "fabric", None, "ribbed_deck"),
])
def test_semantic_translation(source, uid, family, key, expected):
    target = "genshin" if source == "endfield" else "endfield"
    spec = dict(groups=[dict(uid=uid, parts=[dict(family=family, material_id=key)])])
    result = translate_spec(spec, source, target, dict(objects=[dict(uid=uid, material="fabric")]))
    part, = result["groups"][0]["parts"]
    assert (part["material_id"], part["family"]) == (expected, PACKS[target].RECIPES[expected][0])


@pytest.mark.parametrize("target", list(MOODS))
def test_scalar_and_unknown_material(target):
    spec = dict(groups=[dict(uid="Lamp", parts=[dict(family=k) for k in ("EMISSIVE", "glass", "unlit")])])
    parts = translate_spec(spec, "genshin", target, dict(objects=[]))["groups"][0]["parts"]
    assert all("material_id" not in p for p in parts)
    spec["groups"][0]["parts"][0]["material_id"] = "alien"
    with pytest.raises(ValueError, match="Unknown material_id"):
        translate_spec(spec, "genshin", target, dict(objects=[]))


@pytest.mark.parametrize("style", ["genshin", "endfield", "toon"])
def test_refinement_upsert_saves_replayable_materials(tmp_path, style):
    spec = _anime_room_spec()
    cabinet = deepcopy(spec["groups"][1])
    cabinet["parts"][0]["material_id"] = "alien"
    edit = dict(op="upsert", uid="Cabinet", group=cabinet)
    refined = refine.apply_spec_edit(spec, edit, style)
    binding = dict(objects=[], relations=[])
    author.compile_spec(refined, tmp_path, binding, style)
    path = tmp_path/"stage3_spec.json"
    write(path, refined)
    saved = read(path)
    translated = translate_spec(saved, style, "endfield", binding)
    assert "material_id" not in saved["groups"][1]["parts"][0]
    assert translated == translate_spec(spec, style, "endfield", binding)
    assert cabinet["parts"][0]["material_id"] == "alien"


def test_geometry_multisets_and_flags(tmp_path):
    triangles = np.arange(18, dtype=float).reshape(2, 3, 3)
    assert _same_triangles(triangles, np.roll(triangles[::-1], 1, axis=1), 1e-6)
    assert not _same_triangles(triangles, triangles[:, ::-1], 1e-6)
    assert not _same_triangles(triangles, np.repeat(triangles[:1], 2, axis=0), 1e-6)
    triangles[1, 0] = triangles[0, 0]
    perturbed = triangles.copy()
    perturbed[0, 0, 0] += 1e-7
    assert _same_triangles(triangles, perturbed, 1e-6)
    path = _fixture(tmp_path/"in", "endfield")/"creation_build"
    scene, changed = Scene.load(path), Scene.load(path)
    changed.instances["Cabinet"].shadow = False
    with pytest.raises(ValueError, match="flags"):
        assert_geometry_preserved(scene, changed)
    changed.instances["Cabinet"].shadow = True
    changed.instances["Cabinet"].transform[0, 3] += .001
    with pytest.raises(ValueError, match="transform"):
        assert_geometry_preserved(scene, changed)


def test_existing_collision_baseline():
    baseline = dict(missing_bound=[], route_reachable=True, probe_ok=True, attachment_exemptions=[],
                    collisions=[["FarWindow", "Sideboard"], ["Sideboard", "Walls"], ["StoneFireplace", "WoodStove"]],
                    relation_failures=[])
    _check_diagnostics(baseline, deepcopy(baseline))
    for changes in (dict(collisions=[["Table", "Chair"]]), dict(attachment_exemptions=[["A", "B"]]),
                    dict(relation_failures=[dict(kind="support", parent="A", child="B")]),
                    dict(route_reachable=False), dict(probe_ok=False), dict(missing_bound=["A"])):
        with pytest.raises(ValueError):
            _check_diagnostics(baseline, dict(baseline, **changes))


def test_pinned_hero_replay():
    _archive_available(DINING)
    binding, spec, plan = [read(DINING/(name+".json")) for name in ("stage2_binding", "stage3_spec", "asset_plan")]
    def replay(target):
        return assets.replay_asset_plan(plan, spec, binding, source_style="genshin", target_style=target)
    assert replay("genshin").data == plan
    for style in ("endfield", "toon", "ink"):
        result = replay(style)
        assert len(result.sources) == 10
        for uid, pin in plan["assets"].items():
            row = result.data["assets"][uid]
            for key in ("route", "normalization", "source_sha256", "asset_id"):
                assert row[key] == pin[key]
            if uid in result.sources and style == "endfield":
                assert row["industrial_override"]
    chair = plan["assets"]["DiningChair"]
    for changes in (dict(route=assets.CLOUD), dict(asset_id="missing"), dict(source_sha256="0"*64),
                    dict(normalization=dict(chair["normalization"], uniform_scale=2.))):
        plan["assets"]["DiningChair"] = dict(chair, **changes)
        with pytest.raises(ValueError):
            replay("endfield")


@pytest.mark.parametrize("change", ["fingerprint", "plan", "geometry", "missing_plan"])
def test_tamper_rejected_before_delivery(tmp_path, change, godot):
    _archive_available(DINING)
    work = tmp_path/"input"
    work.mkdir()
    for name in ("stage1_observation", "stage2_binding", "stage3_spec", "asset_plan", "create_report"):
        shutil.copyfile(DINING/(name+".json"), work/(name+".json"))
    shutil.copytree(DINING/"creation_build", work/"creation_build")
    if change == "fingerprint":
        path = work/"stage2_binding.json"
        write(path, dict(read(path), binding_sha256="0"*64))
    elif change == "missing_plan":
        (work/"asset_plan.json").unlink()
    elif change == "plan":
        path = work/"asset_plan.json"
        write(path, dict(read(path), assets={}))
    else:
        (work/"creation_build/world.glb").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="fingerprint|asset_plan|geometry digest"):
        restyle_world(work, tmp_path/"out", style="endfield", godot=godot)
    assert not (tmp_path/"out").exists()


@pytest.mark.parametrize("bounds", [None, [0]*5, [0, 2, 0, 1.7, 0, 5], [0, 4, 0, 13, 0, 3],
                                     [0, 3, 0, 3, 1, -2], [0, 51, 0, 3, 0, 3],
                                     [0, 2, 0, 3, False, 3], [0, 2, 0, np.inf, 0, 3]])
def test_invalid_bounds(bounds):
    with pytest.raises(ValueError):
        validate_interior_bounds(bounds)


def test_mood_contract(tmp_path):
    for style, moods in MOODS.items():
        assert tuple(moods) == ("day", "golden", "night")
        assert moods["day"].sun_energy is None and moods["day"].practical == 1.
        assert moods["night"].practical > moods["golden"].practical > 1
        with pytest.raises(FrozenInstanceError):
            moods["night"].practical = 0
        with pytest.raises(TypeError):
            MOODS[style]["day"] = moods["night"]
    for value in ("bad", None, [], 1):
        with pytest.raises(ValueError, match="mood"):
            validate(dict(mood=value), set())
    with pytest.raises(ValueError, match="interior_bounds"):
        validate(dict(reflection_probe=True), set())
    scene = Scene.load(_fixture(tmp_path/"in", "genshin")/"creation_build")
    assert _interior_bounds(scene, dict(_base_obs(), floor_bounds=[-2, 5, -4, 2])) == [-2, 2.5, 0, 2.6, -2.5, 2]
    assert _interior_bounds(scene, dict(_base_obs(), floor_bounds=[4, 5, 6, 7])) is None


def _frame_rgb(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((320, 180)), float) / 255


def _interactive(game, godot):
    (game/"interactive.gd").write_text('''extends SceneTree
func _initialize():
    create_timer(30.).timeout.connect(func(): quit(1))
    exercise.call_deferred()
func exercise():
    var p = load("res://Walk.tscn").instantiate()
    root.add_child(p)
    var key = InputEventKey.new()
    key.pressed = true
    key.keycode = KEY_M
    assert(not p.headless and p.mood == "day")
    var before = p.snapshot()
    p.film = true
    p._unhandled_input(key)
    p.film = false
    key.ctrl_pressed = true
    p._unhandled_input(key)
    key.ctrl_pressed = false
    key.echo = true
    p._unhandled_input(key)
    key.echo = false
    assert(p.mood == "day")
    for walking in [false,true]:
        if walking: p.walk_start()
        for expected in ["golden","night","day"]:
            p._unhandled_input(key)
            assert(p.mood == expected)
            var probes = p.find_children("*","ReflectionProbe",false,false)
            if p.config.get("reflection_probe",false):
                assert(probes.size() == 1 and probes[0] == p.reflection)
                assert(p.reflection.interior and p.reflection.box_projection)
                assert(p.reflection.update_mode == ReflectionProbe.UPDATE_ONCE)
                assert((p.reflection.cull_mask & p.ink.quad.layers) == 0)
                assert(p.get_world_3d().environment == p.cam.environment)
                var id = p.reflection.get_instance_id()
                for i in 26: RenderingServer.force_draw(false, 1./60.)
                assert(id == p.reflection.get_instance_id())
            else:
                assert(probes.is_empty())
        if walking: p.walk_stop()
    assert(p.snapshot() == before and p.undo.is_empty() and p.redo.is_empty())
    print("PLAY PASS yes")
    quit()
''')
    assert launch(godot, game, "interactive", [], "PLAY PASS ", render=True) == "yes"


@forward_plus
@pytest.mark.parametrize("work", [DINING, LIVING], ids=["dining", "living"])
@pytest.mark.parametrize("style", list(PACKS))
def test_forward_plus_review_moods(godot, tmp_path, work, style):
    _archive_available(work)
    frames = {}
    for mood in MOODS[style]:
        dest = tmp_path/mood
        report = restyle_world(work, dest, style=style, mood=mood, godot=godot, render=True)["delivery"]
        _verified(report)
        assert "Using Device #" in report["rendering_device"] and len(report["frames"]) == 8
        assert read(dest/"Source/delivery.json")["reflection_probe"]
        frames[mood] = np.stack([_frame_rgb(dest/name) for name in report["frames"]])
    day, golden, night = frames.values()
    luma = np.array([.2126, .7152, .0722])
    assert np.all((night @ luma).mean(axis=(1, 2)) > .045)
    assert (night @ luma).mean() < .95 * (day @ luma).mean()
    assert np.mean(abs(day - golden)) > .018
    def warmth(rgb):
        return (rgb[..., 0].mean() - rgb[..., 2].mean()) / rgb.mean()
    assert warmth(golden) > warmth(day) + .025
    assert warmth(golden) > warmth(night) + .08
    _interactive(_extract(tmp_path/"day", tmp_path), godot)


@forward_plus
@pytest.mark.parametrize("style", ["toon", "ink", "endfield"])
def test_forward_plus_outdoor_and_hotkey(godot, tmp_path, style):
    work = _fixture(tmp_path/"in", outdoor=True)
    out = tmp_path/"out"
    result = restyle_world(work, out, style=style, mood="day", render=True, godot=godot)
    assert result["delivery"]["frames"] and "interior_bounds" not in read(out/"Source/delivery.json")
    _interactive(_extract(out, tmp_path), godot)


@forward_plus
@pytest.mark.parametrize("style", list(PACKS))
def test_forward_plus_reflection_difference_and_repeat(godot, tmp_path, style):
    from scenon.creation.construct import World
    from scenon.tests.test_genshin_delivery import settings

    w = World(style)
    with w.group("Floor"):
        w.box([0, -.1, 0], [6, .2, 6], "eeeeee", "wood")
    with w.group("Ceiling"):
        w.box([0, 3.1, 0], [6, .2, 6], "eeeeee")
    with w.group("Walls"):
        for s in (-1, 1):
            w.box([s*3, 1.5, 0], [.1, 3, 6], "b6a690")
            w.box([0, 1.5, s*3], [6, 3, .1], "b6a690")
        w.box([1, 1.5, 2.8], [2, 2, .1], "52d9e8", "emissive")
    for x, uid, family in [(-1, "Seat", "metal"), (1, "Twin", "ceramic")]:
        with w.group(uid):
            w.ball([x, 1, 0], [.65]*3, "eeeeee", family, subdivisions=3)
    views = [dict(eye=[x, 1., 1.9], at=[x, 1., 0], fov=48) for x in (-1, 1)]
    w.save(tmp_path/"src", **dict(settings(), size=[384, 384], views=views, mood="day",
                                  interior_bounds=[-3, 3, 0, 3, -3, 3]))
    results = []
    for i, enabled in enumerate([False, True, True]):
        out = tmp_path/str(i)
        opts = tmp_path/"settings.json"
        write(opts, dict(reflection_probe=enabled))
        report = deliver(tmp_path/"src", out, style, godot, settings=opts, render=True)
        results.append(np.stack([_frame_rgb(out/name) for name in report["frames"]]))
    off, on, repeat = results
    assert np.mean(abs(on - repeat)) < .005
    assert np.mean(abs(on - off)) > np.mean(abs(on - repeat)) + .001
