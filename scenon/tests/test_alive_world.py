"""Opt-in atmosphere, interaction inference, packaging and native play tests."""
from dataclasses import asdict
import math
from pathlib import Path
import shutil
import sys
from unittest.mock import patch
from zipfile import ZipFile

import pytest
import trimesh as tm
from PIL import Image

from scenon.cli import main
from scenon.core.atmosphere import _tokens, infer_atmosphere, infer_interactions
from scenon.core.glb import load_glb, save_glb
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.core.style_spec import AtmosphereOverride, load_style_spec
from scenon.create.compile import attach_alive
from scenon.create.pipeline import create_world
from scenon.create.restyle import restyle_world
from scenon.creation.construct import World
from scenon.delivery import build
from scenon.delivery.config import validate, validate_atmosphere, validate_interactions
from scenon.tests.test_create import _make_synthetic_capture, _stub_runner
from scenon.tests.test_genshin_delivery import _extract, godot, settings
from scenon.tests.test_restyle import _fixture, _verified
from scenon.tests.test_style_spec import _document


@pytest.mark.parametrize("key,value", [
    ("preset", "pollen"), ("preset", []), ("density", -0.1), ("density", 2.1), ("wind", True),
    ("wind", 1.01), ("wind", math.nan), ("flicker", -1), ("flicker", math.inf), ("audio", 1),
    ("color", "ee22aa"), ("secondary_color", "#eefggg"), ("extra", 0), ("bounds", None),
    ("bounds", [0, 1, 0, 2, 0]), ("bounds", [0, 1, 0, 1, 0, 1]), ("bounds", [0, 201, 0, 2, 0, 1]),
    ("bounds", [0, 1, 0, 41, 0, 1]), ("bounds", [0, 1, 0, 2, 1, 1]), ("bounds", [0, 1, 0, 2, 0, math.inf]),
    ("bounds", [1e9, 1e9+1, 0, 2, 0, 1]), ("outdoor", 1),
])
def test_invalid_atmosphere(key, value):
    cfg = infer_atmosphere("genshin")
    with pytest.raises(ValueError):
        validate_atmosphere(dict(cfg, **{key: value}))
    if key in cfg and key not in ("audio", "outdoor"):
        del cfg[key]
        with pytest.raises(ValueError):
            validate_atmosphere(cfg)


@pytest.mark.parametrize("style,preset,options,density,wind,flicker", [
    ("genshin", "dust_motes", {}, .9, .25, 0.),
    ("genshin", "petals", dict(outdoor=True), 1., .55, 0.),
    ("genshin", "fireflies", dict(outdoor=True, mood="night"), 1., .35, 0.),
    ("endfield", "sparks", {}, .9, .15, .20),
    ("toon", "petals", dict(outdoor=True), .85, .30, 0.),
    ("ink", "dust_motes", {}, .85, .30, 0.),
    ("lowpoly", "dust_motes", {}, .85, .30, 0.),
    ("voxel", "petals", dict(outdoor=True), .85, .30, 0.),
])
def test_style_defaults(style, preset, options, density, wind, flicker):
    cfg = infer_atmosphere(style, **options)
    assert (cfg["preset"], cfg["density"], cfg["wind"], cfg["flicker"]) == (preset, density, wind, flicker)
    assert cfg.pop("audio") is False
    assert cfg.pop("outdoor") is options.get("outdoor", False)
    validate_atmosphere(cfg)


@pytest.mark.parametrize("name,preset,color,secondary,density,wind,flicker", [
    ("cyberpunk", "cyber_rain", "#00f0ff", "#8ab4f8", 1.15, .25, .35),
    ("medieval_tavern", "hearth_embers", "#ffb85d", "#ff6b2b", 1.1, .15, .7),
    ("ghibli_meadow", "petals", "#fff6e0", "#ffd6a5", 1.15, .55, 0.),
])
def test_theme_defaults(name, preset, color, secondary, density, wind, flicker):
    theme = load_style_spec(name)
    assert theme.atmosphere == AtmosphereOverride(preset, density, color, secondary, wind, flicker)
    cfg = infer_atmosphere(theme.base_style, theme_id=name, mood="night", outdoor=True)
    assert asdict(theme.atmosphere).items() <= cfg.items()
    validate_atmosphere(cfg)


@pytest.mark.parametrize("options", [
    dict(theme_id="cyberpunk"),
    dict(theme_atmosphere=dict(preset="cyber_rain", color="#11ffee", secondary_color="#aabbcc",
                               density=1.7, wind=.7, flicker=.8)),
])
def test_indoor_rain_becomes_sparks(options):
    rain = infer_atmosphere("genshin", outdoor=True, **options)
    assert rain["preset"] == "cyber_rain"
    assert infer_atmosphere("genshin", **options) == dict(rain, preset="sparks", outdoor=False)


def test_overrides_and_clamped_bounds(tmp_path):
    override = load_style_spec(_document(tmp_path, atmosphere=dict(color="#AAaaAA", wind=0, density=2))).atmosphere
    cfg = infer_atmosphere("genshin", theme_atmosphere=override, bounds=[-201, 203, 3, 3.2, 8, 8])
    assert cfg == dict(infer_atmosphere("genshin"), color="#aaaaaa", wind=0., density=2.,
                       bounds=[-99., 101., 2.35, 3.85, 7.5, 8.5])
    validate_atmosphere(cfg)
    row = infer_atmosphere("ink", bounds=[0, 1, -100, 100, 1, 2], theme_atmosphere={"wind": None, "flicker": .5})
    assert row["bounds"] == [0., 1., -20., 20., 1., 2.] and row["wind"] == .3 and row["flicker"] == .5
    for bad in ([], [0] * 5, [0, 1, 2, 3, 4, math.nan], [0, 1, 3, 2, 4, 5]):
        assert infer_atmosphere("ink", bounds=bad)["bounds"] == [-4., 4., 0., 3.2, -4., 4.]


@pytest.mark.parametrize("block", [None, [], {"audio": True}, {"preset": "wind"}, {"wind": 2}, {"density": -1},
                                   {"density": 2.01}, {"flicker": True}, {"flicker": -.01}, {"color": "fff"},
                                   {"secondary_color": "#12345z"}])
def test_invalid_theme_atmosphere(tmp_path, block):
    with pytest.raises(ValueError):
        load_style_spec(_document(tmp_path, atmosphere=block))


def test_token_priority_and_geometry():
    assert _tokens("CHAIR_01") == ("chair", "01")
    assert _tokens("LEDDeskLamp01") == ("led", "desk", "lamp", "01")
    assert "art" not in _tokens("HearthLamp")
    objects = {uid: {} for uid in ("DoorChairPiano", "ChairPiano", "HearthLamp", "Armchair", "Door", "DoorLamp",
                                   "Sculpture", "Art", "Lightweight", "Doorway", "Bookshelfish")}
    objects["CeilingLamp01"] = dict(center=[1, 1, 1], label="Paper lamp")
    lights = [dict(at=[1, 1, 2.5]), dict(at=[2, 2, 2]), dict(at=[1, 1, .9])]
    options = dict(theme_id="cyberpunk", locked=["Door", "Armchair", "HearthLamp"],
                   bounds_by_uid={"DoorChairPiano": [[-1, 0, -1], [1, 2, 1]], "ChairPiano": [0, 1, 2, 2.5, 0, 1]})
    rows = infer_interactions(objects, lights, **options)
    assert rows == infer_interactions(dict(reversed(objects.items())), lights, **options)
    assert [r["uid"] for r in rows] == sorted(r["uid"] for r in rows)
    found = {r["uid"]: r for r in rows}
    assert {k: v["kind"] for k, v in found.items()} == {
        "DoorChairPiano": "door", "ChairPiano": "seat", "CeilingLamp01": "lamp",
        "DoorLamp": "lamp", "Sculpture": "inspect"}
    assert found["CeilingLamp01"]["light_indices"] == [0, 2] and found["CeilingLamp01"]["label"] == "Paper lamp"
    assert found["DoorChairPiano"]["hinge_offset"] == [-1., 0., 0.]
    assert found["ChairPiano"]["seat_pos"] == [.5, 2.26, .5]
    assert math.isclose(math.hypot(*found["ChairPiano"]["face_dir"]), 1.)
    assert "neon" in found["Sculpture"]["caption"]
    validate_interactions(rows, objects, lights)
    seat, = infer_interactions({"Bench": {"center": [1, 2, 3]}}, [])
    assert seat["face_dir"] == [0., 0., 1.] and seat["seat_pos"] == [1., 2., 3.]


def test_garden_interactions_and_plurals():
    groups = {"lamp": ["PatioIngroundLights", "Lamps", "Sconces", "Lanterns"],
              "seat": ["Chairs", "Stools", "CHAIR_01"],
              "inspect": ["TableVase", "BlackPlanter", "Planters", "Fountain", "Bench", "Benches", "Well",
                          "Paintings", "Posters", "Sculptures", "Statues"]}
    expected = {uid: kind for kind, uids in groups.items() for uid in uids}
    objects = dict.fromkeys([*expected, "FoldingChairs", "FoldingChair", "GardenShed"], {})
    rows = infer_interactions(objects, [], locked=["GardenShed"], outdoor=True)
    assert {r["uid"]: r["kind"] for r in rows} == expected


def test_lamp_requires_emission_or_a_linked_light():
    uid = "PatioIngroundLights"
    objects = {uid: dict(center=[0, 0, 0])}
    row, = infer_interactions(objects, [], emissive_uids=frozenset(), theme_id="ghibli_meadow", outdoor=True)
    assert row["kind"] == "inspect" and "petal" in row["caption"]
    validate_interactions([row], objects, [])
    for emitters, lights, indices in [({uid}, [], []), (set(), [dict(at=[0, 1, 0])], [0]), (None, [], [])]:
        row, = infer_interactions(objects, lights, emissive_uids=emitters)
        assert row["kind"] == "lamp" and row["light_indices"] == indices


@pytest.mark.parametrize("surface,pbr,kind", [
    (dict(emissiveFactor=[0, 0, 0], emission="000000"), dict(emissiveFactor=[0, 0, 0]), "inspect"),
    (dict(family="emissive"), {}, "lamp"),
    (dict(emission="#ffda84"), {}, "lamp"),
    (dict(emissiveFactor=[0, .2, 0]), {}, "lamp"),
    (dict(emission_texture=0), {}, "inspect"),
    (dict(emissiveFactor=[0, 0, 0]), dict(emissiveFactor=[0, 0, .3]), "lamp"),
    ({}, dict(emissiveTexture=Image.new("RGB", (1, 1), "white")), "inspect"),
    ({}, dict(emissiveTexture=Image.new("RGB", (1, 1), "white"), emissiveFactor=[0.2, 0.0, 0.0]), "lamp"),
])
def test_attach_alive_checks_all_fixture_parts(tmp_path, surface, pbr, kind):
    world = World("genshin")
    with world.group("PatioIngroundLights"):
        world.box([0, 0, 0], [.3]*3, "888888", "matte")
        world.box([0, .2, 0], [.1]*3, "ffda84", "matte")
    world.save(tmp_path, lights=[])
    scene = Scene.load(tmp_path)
    _, bulb = scene.instances["PatioIngroundLights"].parts.values()
    bulb.material.update(surface)
    bulb.mesh.visual = tm.visual.TextureVisuals(material=tm.visual.material.PBRMaterial(**pbr))
    path = tmp_path / "delivery_settings.json"
    write(path, {})
    attach_alive(path, scene, tmp_path, style="genshin")
    row, = read(path)["interactions"]
    assert row["kind"] == kind


@pytest.mark.parametrize("uid,change", [
    ("Lamp", {"uid": "Missing"}), ("Lamp", {"kind": "switch"}), ("Lamp", {"label": "  "}),
    ("Lamp", {"label": "a"*81}), ("Lamp", {"light_indices": [0, 0]}), ("Lamp", {"light_indices": [1]}),
    ("Lamp", {"light_indices": [False]}), ("Lamp", {"light_indices": [-1]}), ("Lamp", {"extra": 7}),
    ("Door", {"open_deg": 0}), ("Door", {"open_deg": -171}), ("Door", {"hinge_offset": [1, 0, True]}),
    ("Chair", {"face_dir": [0]*3}), ("Chair", {"seat_pos": [0, math.inf, 0]}),
    ("Poster", {"caption": "a"*241}), ("Poster", {"caption": " "}),
])
def test_invalid_interactions(uid, change):
    row, = infer_interactions({uid: {}}, [])
    with pytest.raises(ValueError):
        validate_interactions([dict(row, **change)], {uid}, [{}])


def test_config_dispatch_and_locks():
    locked = ["Lamp", "Door", "Chair", "Poster"]
    ids = {"Floor", "Seat", "Twin", *locked}
    objects = dict.fromkeys(locked, {})
    rows = infer_interactions(objects, [])
    assert {r["kind"] for r in rows} == {"lamp", "door", "seat", "inspect"}
    assert infer_interactions(objects, [], locked=locked) == []
    cfg = dict(settings(), locked=locked, routes=[], relations=[], interactions=[])
    validate(cfg, ids)
    for row in rows:
        with pytest.raises(ValueError, match="locked"):
            validate_interactions([row], ids, [], locked=locked)
        with pytest.raises(ValueError, match="locked"):
            validate(dict(cfg, interactions=[row]), ids)
    for bad in (None, [None], [{}], [rows[0], rows[0]]):
        with pytest.raises(ValueError):
            validate(dict(cfg, locked=[], interactions=bad), ids)
    with pytest.raises(ValueError):
        validate(dict(cfg, atmosphere={}), ids)


def test_resources_and_archive(tmp_path, monkeypatch):
    names = {"atmosphere.gd", "interact.gd"}
    base = {str(p) for p, _ in build._resources(build.TEMPLATES)}
    assert not names & base
    walk = (build.TEMPLATES / "walk.gd").read_text()
    for name in names:
        assert f'load("res://{name}")' in walk and f'preload("res://{name}")' not in walk

    def fake_bake(engine, game, script, args, marker):
        (game / "Atelier.scn").touch()
        return dict(groups=0, pieces=0, triangles=0)

    monkeypatch.setattr(build, "launch", fake_bake)
    baseline = dict(style="ink", objects={}, parts={}, triangles=0)
    for index, extras in enumerate(({}, {"atmosphere": infer_atmosphere("ink"), "interactions": []},
                                    {"interactions": [{"uid": "Chair"}]},
                                    {"atmosphere": infer_atmosphere("ink"), "interactions": [{"uid": "Chair"}]})):
        enabled = {name for name, key in zip(("atmosphere.gd", "interact.gd"), ("atmosphere", "interactions"))
                   if extras.get(key)}
        files = build._resources(build.TEMPLATES, atmosphere=bool(extras.get("atmosphere")),
                                 interact=bool(extras.get("interactions")))
        assert {str(p) for p, _ in files} == base | enabled
        scratch = tmp_path / str(index)
        scratch.mkdir()
        archive = scratch / "Game.zip"
        build.bake(dict(baseline, **extras), [], "unused", scratch, archive)
        with ZipFile(archive) as z:
            if not index:
                original = z.namelist()
                assert not {"Game/" + name for name in names} & set(original)
                assert not {"atmosphere", "interactions"} & read(scratch / "Game/world.json").keys()
            assert z.namelist() == sorted(original + ["Game/" + name for name in enabled])
    missing = shutil.copytree(build.TEMPLATES, tmp_path / "templates", ignore=shutil.ignore_patterns(*names))
    monkeypatch.setattr(build, "TEMPLATES", missing)
    for key, name in (("atmosphere", "atmosphere.gd"), ("interactions", "interact.gd")):
        with pytest.raises(FileNotFoundError, match=name):
            build.bake({key: True}, [], "unused", tmp_path, tmp_path / "missing.zip")


@pytest.mark.parametrize("style", ["toon", "lowpoly"])
def test_create_opt_in_and_resume(tmp_path, style):
    capture = _make_synthetic_capture(tmp_path / "cap")
    opts = dict(style=style, runner=_stub_runner(style), refine_rounds=0, skip_deliver=True, work_dir=tmp_path/"work")
    defaults = []
    for alive in (False, True, False):
        report = create_world(capture, tmp_path/"out", "Room", resume=True, **opts, **({"alive": True} if alive else {}))
        cfg = read(Path(report["delivery_settings"]))
        assert report["alive"] is cfg["alive"] is alive
        assert read(tmp_path/"work/checkpoint_manifest.json")["alive"] is alive
        if alive:
            validate_atmosphere(cfg["atmosphere"])
            assert "AnchorLamp" in cfg["locked"]
            assert not set(cfg["locked"]).intersection(row["uid"] for row in cfg["interactions"])
        else:
            assert not {"atmosphere", "interactions"} & cfg.keys()
            defaults.append(Path(report["delivery_settings"]).read_bytes())
    assert defaults[0] == defaults[1]


def test_cli_alive_flag():
    for flags in ([], ["--alive"]):
        with patch("scenon.create.pipeline.create_world", return_value=dict(status="ok", scene_dir="out")) as create:
            main(["create", "capture", "out", "--intent", "Room", "--skip-deliver", *flags])
        with patch("scenon.create.restyle.restyle_world", return_value={"review_html": "ok"}) as replay:
            main(["restyle", "work", "out", "--style", "genshin", *flags])
        assert create.call_args.kwargs["alive"] is replay.call_args.kwargs["alive"] is bool(flags)


def test_restyle_opt_in(tmp_path, monkeypatch):
    work = _fixture(tmp_path/"work")
    captured = []

    def inspect(scene, dest, *args, settings, **kwargs):
        dest.mkdir()
        captured.append(read(settings))
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", inspect)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    restyle_world(work, tmp_path/"out", style="genshin", mood="night")
    restyle_world(work, tmp_path/"alive", style="genshin", mood="night", alive=True)
    default, enabled = captured
    assert not {"atmosphere", "interactions"} & default.keys()
    assert enabled.pop("atmosphere")["preset"] == "fireflies"
    assert {r["kind"] for r in enabled.pop("interactions")} >= {"door", "lamp"}
    assert enabled.pop("alive") is True and default.pop("alive") is False
    assert enabled == default


def _room(tmp_path, style):
    folder = tmp_path / "source"
    w = World(style)
    for name, center, size, family in [
        ("Floor", [0, -.1, 0], [7, .2, 6], "matte"),
        ("Chair", [1, .5, -.6], [.6, 1., .6], "wood"),
        ("Cabinet", [-1.4, 1., -1.5], [1., 2., .5], "wood"),
        ("StaticCabinet", [-2.6, 1., -1.5], [1., 2., .5], "wood"),
        ("Lamp", [1., 2., -.6], [.3]*3, "emissive"),
        ("SpareLamp", [2.8, 1.8, -1.5], [.3]*3, "emissive"),
        ("Plant", [-2., .35, .5], [.5, .7, .5], "foliage"),
        ("Poster", [0., 1.4, -2.], [1., .8, .05], "matte"),
    ]:
        with w.group(name):
            w.box(center, size, "ffda84", family)
    w.save(folder, lights=[dict(at=[1., 2.1, -.6], energy=.8), dict(at=[-2, 1, 1], energy=.45)])
    # The lamp gain must leave the glTF factor intact, even under mood changes.
    path = folder / "world.glb"
    doc, binary = load_glb(path)
    lamp, = [m for m in doc["materials"] if m["name"].startswith("Lamp_")]
    lamp["emissiveFactor"] = [.8, .4, .1]
    save_glb(path, doc, binary)
    path = tmp_path / "delivery_settings.json"
    write(path, dict(settings(), editable=["Chair", "Cabinet"], probe=dict(uid="Chair", shift=[.1, 0, 0]),
                     mood="night", size=[800, 450]))
    attach_alive(path, Scene.load(folder), folder, style=style, theme=load_style_spec(
        "medieval_tavern" if style == "genshin" else "cyberpunk"))
    return folder, path


@pytest.fixture(params=["genshin", "endfield"])
def alive_game(tmp_path, request, godot, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        # Sandboxed macOS cannot read the Keychain. Never ship the local PEM path.
        launch = build.launch

        def with_system_ca(engine, game, *args, **kwargs):
            override = game / "override.cfg"
            override.write_text('[network]\ntls/certificate_bundle_override="/etc/ssl/cert.pem"\n')
            try:
                return launch(engine, game, *args, **kwargs)
            finally:
                override.unlink()

        monkeypatch.setattr(build, "launch", with_system_ca)
    style = request.param
    folder, path = _room(tmp_path, style)
    dest = tmp_path / "delivery"
    report = build.deliver(folder, dest, style, godot, settings=path)
    _verified(report)
    for phase in ("save", "reopen"):
        row = report[phase]
        assert row["undo"] and row["redo"] and row["isolated"] and row["textures"]
    game = _extract(dest, tmp_path / "proof")
    cfg = read(game / "world.json")
    assert cfg["atmosphere"]["bounds"] == pytest.approx([-3.5, 3.5, -.2, 2.15, -3., 3.])
    assert cfg["atmosphere"]["preset"] == ("hearth_embers" if style == "genshin" else "sparks")
    assert {r["uid"]: r["light_indices"] for r in cfg["interactions"] if r["kind"] == "lamp"} == {
        "Lamp": [0], "SpareLamp": []}
    assert not (game / "override.cfg").exists()
    return game


def test_godot_alive_roundtrip(alive_game, godot):
    game = alive_game
    (game / "alive_probe.gd").write_text(_PROBE)
    assert build.launch(godot, game, "alive_probe", [], "ALIVE PASS ") == {"ok": True}


def test_godot_shipped_legacy_lamp_shaders(alive_game, godot):
    (alive_game / "legacy_lamp.gd").write_text(r'''extends SceneTree
func _initialize():
    create_timer(5).timeout.connect(func(): quit(1))
    probe.call_deferred()

func probe():
    var player = load("res://Walk.tscn").instantiate()
    root.add_child(player)
    var mesh = player.stage.get_node("SpareLamp").get_child(0)
    for path in ["res://facets.gdshader", "res://atelier.gdshader"]:
        var mat = ShaderMaterial.new()
        mat.shader = load(path)
        if path == "res://facets.gdshader":
            mat.set_shader_parameter("emission_color", Color.WHITE)
        else:
            mat.set_shader_parameter("family", 7)
            mat.set_shader_parameter("facet", Color.WHITE)
        mesh.set_surface_override_material(0, mat)
        for gain in [0.05, 1.0]:
            assert(player.interact_fx.trigger("SpareLamp"))
            assert(is_equal_approx(mat.get_shader_parameter("emission_gain"), gain))
    print('LEGACY PASS {"ok":true}')
    quit()
''')
    assert build.launch(godot, alive_game, "legacy_lamp", [], "LEGACY PASS ") == {"ok": True}


def test_godot_open_door_layout_across_processes(alive_game, godot, tmp_path):
    layout = tmp_path / "open-doors.json"
    (alive_game / "door_probe.gd").write_text(_DOOR_PROBE)
    saved = build.launch(godot, alive_game, "door_probe", ["save", layout], "DOOR PASS ")
    states = read(layout)
    for uid in ("Cabinet", "StaticCabinet"):
        original = saved["closed"][uid]
        assert states[uid][:3] == original[:3]
        assert abs(states[uid][3] - original[3]) < 1e-5
    reopened = build.launch(godot, alive_game, "door_probe", ["reopen", layout], "DOOR PASS ")
    assert reopened["pid"] != saved["pid"]
    assert reopened["closed"] == saved["closed"]


_DOOR_PROBE = r'''extends SceneTree
func _initialize():
    create_timer(5).timeout.connect(func(): quit(1))
    probe.call_deferred()

func probe():
    var args = OS.get_cmdline_user_args()
    var p = load("res://Walk.tscn").instantiate()
    root.add_child(p)
    var fx = p.interact_fx
    assert(p.can_edit("Cabinet") and not p.movable.has("StaticCabinet"))
    assert("StaticCabinet" not in p.config.locked)
    if args[0] == "reopen":
        assert(p.open_layout(args[1]))
    var closed = p.snapshot()
    assert(closed == p.last)
    for uid in ["Cabinet", "StaticCabinet"]:
        var door = p.stage.get_node(uid)
        var hinge = Vector3(-0.5, 0, 0)
        var pivot = door.transform * hinge
        assert(door.position == p.vec(closed[uid]) and door.rotation.y == closed[uid][3])
        assert(fx.trigger(uid))
        fx.settle()
        assert(absf(door.rotation.y - closed[uid][3] - deg_to_rad(55)) < 0.00001)
        assert((door.transform * hinge).is_equal_approx(pivot))
    if args[0] == "save":
        assert(p.store_layout(args[1]))
        assert(fx.active_count() == 2)
    else:
        var door = p.stage.get_node("Cabinet")
        p.choose(door)
        p.change(Vector3.RIGHT, deg_to_rad(20), 1)
        var edited = door.transform
        assert(door.position == p.vec(closed.Cabinet) + Vector3.RIGHT and fx.active_count() == 0)
        assert(is_equal_approx(door.rotation.y, deg_to_rad(20)))
        fx.trigger("Cabinet")
        fx.step(0.1)
        assert(door.rotation.y > deg_to_rad(20) and door.rotation.y < deg_to_rad(75))
        p.reverse(p.undo, p.redo)
        assert(p.snapshot() == closed)
        fx.trigger("Cabinet")
        fx.settle()
        p.reverse(p.redo, p.undo)
        assert(door.transform == edited and p.snapshot().Cabinet[4] == 1)
        fx.trigger("Cabinet")
        fx.settle()
        assert(is_equal_approx(door.rotation.y, deg_to_rad(75)))
        assert(p.open_layout(args[1]) and p.snapshot() == closed)
        fx.trigger("Cabinet")
        fx.settle()
        assert(is_equal_approx(door.rotation.y, deg_to_rad(55)))
    print("DOOR PASS ", JSON.stringify({"pid":OS.get_process_id(), "closed":closed}, "", true, true))
    quit()
'''


_PROBE = r'''extends SceneTree
func _initialize():
    create_timer(5).timeout.connect(func(): quit(1))
    probe.call_deferred()

func press(p, key):
    var e = InputEventKey.new()
    e.pressed = true
    e.keycode = key
    p._unhandled_input(e)

func probe():
    var p = load("res://Walk.tscn").instantiate()
    root.add_child(p)
    var a = p.atmosphere_fx
    var fx = p.interact_fx
    assert(a == p.get_node("Atmosphere") and fx == p.get_node("InteractRuntime"))
    assert(p.stage.get_child_count() == 8 and fx.active_count() == 0)
    assert(a.particle_count() >= 64 and a.particle_count() <= 120)
    assert(a.cast_shadow == GeometryInstance3D.SHADOW_CASTING_SETTING_OFF)
    var leaf = p.stage.get_node("Plant").get_child(0).get_active_material(0)
    assert(leaf.get_shader_parameter("family") == 5)
    assert(not a.cfg.outdoor and leaf.get_shader_parameter("wind_strength") == 0.0)
    a.step(0.1)
    assert(leaf.get_shader_parameter("wind_strength") == 0.0)
    a.cfg.outdoor = true
    a.step(0.1)
    assert(is_equal_approx(leaf.get_shader_parameter("wind_strength"), a.cfg.wind))
    var lights = p.get_children().filter(func(n): return n is OmniLight3D)
    var lamp = lights[0]
    var base = a.energies[lamp].base
    var late = OmniLight3D.new()
    p.add_child(late)
    late.position = p.stage.get_node("Lamp").position
    var b = a.cfg.bounds
    for preset in ["dust_motes", "petals", "fireflies", "cyber_rain", "hearth_embers", "sparks"]:
        a.cfg.preset = preset
        var before = a.sample_positions()
        a.step(0.4)
        assert(before != a.sample_positions())
        for pos in a.sample_positions():
            for i in 3:
                assert(pos[i] >= b[i*2] + 0.219 and pos[i] <= b[i*2+1] - 0.219)
        assert(absf(lamp.light_energy - base) <= base * a.cfg.flicker * 0.06001)
    assert(lamp.light_energy != base and late.light_energy != 1.0)
    press(p, KEY_V)
    assert(not a.visible and not a.is_enabled() and leaf.get_shader_parameter("wind_strength") == 0.0)
    assert(lamp.light_energy == base and late.light_energy == 1.0)
    press(p, KEY_V)
    assert(a.visible and a.is_enabled() and leaf.get_shader_parameter("wind_strength") > 0.0)
    a.step(0.1)
    p.film = true
    a.step(0.1)
    assert(lamp.light_energy == base and leaf.get_shader_parameter("wind_strength") == 0.0)
    p.film = false
    var mat = p.stage.get_node("Lamp").get_child(0).get_active_material(0)
    var glow = mat.get_shader_parameter("emission_factor")
    assert(glow != Vector3.ZERO and lamp.visible)
    # Authored link remains valid even if the light has moved out of proximity.
    lamp.position.x += 5.0
    assert(fx.trigger("Lamp") and fx.is_active("Lamp"))
    assert(not lamp.visible and late.visible and lights[1].visible)
    assert(is_equal_approx(mat.get_shader_parameter("emission_gain"), 0.05))
    assert(mat.get_shader_parameter("emission_factor") == glow)
    p.apply_mood("day")
    assert(is_equal_approx(mat.get_shader_parameter("emission_gain"), 0.05))
    var day_glow = mat.get_shader_parameter("emission_factor")
    fx.trigger("Lamp")
    assert(mat.get_shader_parameter("emission_gain") == 1.0)
    assert(mat.get_shader_parameter("emission_factor") == day_glow)
    p.apply_mood("night")
    assert(lamp.visible and late.visible and mat.get_shader_parameter("emission_factor") == glow)
    var spare = p.stage.get_node("SpareLamp")
    lamp.position = spare.position
    late.position = spare.position + Vector3.BACK * 1.5
    fx.trigger("SpareLamp")
    assert(lamp.visible and not late.visible and lights[1].visible)
    assert(is_equal_approx(spare.get_child(0).get_active_material(0).get_shader_parameter("emission_gain"), 0.05))
    fx.trigger("SpareLamp")
    assert(lamp.visible and late.visible)
    var legacy = ShaderMaterial.new()
    legacy.shader = Shader.new()
    legacy.shader.code = "shader_type spatial; uniform vec3 emission_factor; void fragment(){ EMISSION = emission_factor; }"
    legacy.set_shader_parameter("emission_factor", glow)
    spare.get_child(0).set_surface_override_material(0, legacy)
    fx.trigger("SpareLamp")
    assert(legacy.get_shader_parameter("emission_factor").is_equal_approx(glow * 0.05))
    fx.trigger("SpareLamp")
    assert(legacy.get_shader_parameter("emission_factor") == glow)
    var door = p.stage.get_node("Cabinet")
    var closed = door.transform
    fx.trigger("Cabinet")
    fx.step(0.1)
    assert(door.rotation.y > 0 and door.rotation.y < deg_to_rad(55))
    fx.settle()
    assert(is_equal_approx(door.rotation.y, deg_to_rad(55)))
    fx.trigger("Cabinet")
    fx.settle()
    assert(door.transform == closed)
    p.overlay.hide()
    p.point(Vector3(0, 1.4, -1), Vector3(0, 1.4, -2), Vector3.UP, 50)
    fx.step(0)
    assert(fx.nearest_target() == "Poster" and "[E]" in fx.get_prompt())
    press(p, KEY_E)
    assert(fx.current_caption() != "" and fx.card.is_visible_in_tree() and fx.prompt.is_visible_in_tree())
    assert(fx.card.get_parent() == p.get_node("InteractOverlay"))
    press(p, KEY_ESCAPE)
    assert(fx.current_caption() == "" and not fx.card.visible)
    p.cam.position.z = 10.0
    assert(fx.nearest_target() == "" and fx.trigger("Poster") and fx.card.is_visible_in_tree())
    fx.dismiss_modal_or_seat()
    for walk in [false, true]:
        if walk: p.walk_start()
        var cam = p.cam.transform
        var body = p.walker.transform if walk else null
        fx.trigger("Chair")
        assert(fx.has_modal_or_seat() and is_equal_approx(p.cam.position.y, 1.06))
        await physics_frame
        await physics_frame
        assert(is_equal_approx(p.cam.position.y, 1.06))
        press(p, KEY_ESCAPE)
        assert(not fx.has_modal_or_seat() and p.cam.transform == cam)
        if walk:
            assert(p.walker and p.walker.transform == body)
            p.walk_stop()
    var cam = p.cam.transform
    for uid in ["Lamp", "Cabinet", "Chair"]: fx.trigger(uid)
    fx.settle()
    assert(fx.active_count() == 3)
    fx.reset_all()
    assert(fx.active_count() == 0 and p.cam.transform == cam and door.transform == closed)
    assert(lamp.visible and late.visible and mat.get_shader_parameter("emission_factor") == glow)
    var film = load("res://Walk.tscn").instantiate()
    film.film = true
    film.config.atmosphere.audio = true
    var still = film.get_node("Atelier/Plant").get_child(0).get_active_material(0)
    film.config.atmosphere.outdoor = true
    root.add_child(film)
    assert(film.atmosphere_fx.bed == null)
    assert(still.get_shader_parameter("wind_strength") == 0.0)
    assert(film.interact_fx.trigger("Poster") and not film.get_node("InteractOverlay").visible)
    var points = film.atmosphere_fx.sample_positions()
    await process_frame
    assert(points == film.atmosphere_fx.sample_positions())
    assert(film.interact_fx.get_prompt() == "")
    print('ALIVE PASS {"ok":true}')
    quit()
'''


@pytest.mark.parametrize("style", ["genshin", "endfield"])
def test_zero_strength_theme_lamp_is_inspect_only(tmp_path, style):
    from scenon.creation.restyle import active_theme_pack

    theme = load_style_spec(_document(tmp_path, base_style=style, emissive=dict(strength=0.)))
    with active_theme_pack(theme):
        world = World(style)
        with world.group("Lamp"):
            world.box([0, 1, 0], [.2]*3, "ffda84", "emissive")
        world.save(tmp_path, lights=[])
    path = tmp_path / "settings.json"
    write(path, {})
    attach_alive(path, Scene.load(tmp_path), tmp_path, style=style, theme=theme)
    row, = read(path)["interactions"]
    assert row["kind"] == "inspect"


def test_swing_claims_shared_dependents_in_uid_order(tmp_path):
    world = World("toon")
    for i, uid in enumerate(["DoorC", "DoorB", "Load", "DoorA"]):
        with world.group(uid):
            world.box([i, 1, 0], [.2]*3, "888888", "wood")
    world.save(tmp_path)
    path = tmp_path / "settings.json"
    links = [dict(kind="support", parent=uid, child="Load") for uid in ("DoorB", "DoorA")]
    write(path, dict(relations=links))
    attach_alive(path, Scene.load(tmp_path), tmp_path, style="toon")
    assert [r["uid"] for r in read(path)["interactions"] if r["kind"] == "door"] == ["DoorA", "DoorC"]


def test_swing_excludes_indirect_locked_dependents(tmp_path):
    world = World("toon")
    for i, uid in enumerate(["Door", "Handle", "Load"]):
        with world.group(uid):
            world.box([i, 1, 0], [.2]*3, "888888", "wood")
    world.save(tmp_path)
    path = tmp_path / "settings.json"
    links = [dict(kind="attach", parent="Handle", child="Door"), dict(kind="support", parent="Handle", child="Load")]
    for locked in (["Load"], []):
        write(path, dict(locked=locked, relations=links))
        attach_alive(path, Scene.load(tmp_path), tmp_path, style="toon")
        assert [r["uid"] for r in read(path)["interactions"] if r["kind"] == "door"] == ([] if locked else ["Door"])


def test_godot_swing_carries_closure_and_switch_tracks_mood(alive_game, godot):
    (alive_game / "assembly.gd").write_text(r'''extends SceneTree
func _initialize():
    create_timer(5).timeout.connect(func(): quit(1))
    probe.call_deferred()

func probe():
    var p = load("res://Walk.tscn").instantiate()
    p.config.relations = [
        {"kind":"attach", "parent":"Cabinet", "child":"Plant"},
        {"kind":"support", "parent":"Plant", "child":"SpareLamp"}]
    p.headless = false
    root.add_child(p)
    var fx = p.interact_fx
    var door = p.stage.get_node("Cabinet")
    var handle = p.stage.get_node("Plant")
    var lamp = p.stage.get_node("SpareLamp")
    var fill = p.auto_lights.SpareLamp
    var closed = p.snapshot()
    var offset = door.transform.affine_inverse() * handle.transform
    var load_offset = door.transform.affine_inverse() * lamp.transform
    assert(fx.trigger("Cabinet"))
    fx.settle()
    assert(handle.transform.is_equal_approx(door.transform * offset))
    assert(lamp.transform.is_equal_approx(door.transform * load_offset))
    assert(fill.global_position.is_equal_approx(lamp.to_global(fill.get_meta("source_offset"))))
    assert(p.snapshot() == closed)
    assert(fx.trigger("Cabinet"))
    fx.settle()
    assert(p.snapshot() == closed)
    # UID remains authoritative when another light is closer.
    fill.position += Vector3.RIGHT * 5
    assert(fx.trigger("SpareLamp") and not fill.visible)
    p.apply_mood("golden")
    assert(fx.trigger("SpareLamp") and fill.visible)
    var mat = p.stage.get_node("Lamp").get_child(0).get_active_material(0)
    p.apply_mood("day")
    var day = mat.get_shader_parameter("emission_factor")
    assert(fx.trigger("Lamp"))
    p.apply_mood("night")
    assert(is_equal_approx(mat.get_shader_parameter("emission_gain"), 0.05))
    assert(fx.trigger("Lamp"))
    assert(mat.get_shader_parameter("emission_factor").is_equal_approx(day * p.config.presets.night.emissive))
    # Legacy material without an independent gain uniform.
    var old = ShaderMaterial.new()
    old.shader = Shader.new()
    old.shader.code = "shader_type spatial; uniform vec3 emission_factor; void fragment(){ EMISSION = emission_factor; }"
    old.set_shader_parameter("emission_factor", day)
    p.update_emission(old, 1.5)
    p.update_emission(old, null, 0.05)
    p.update_emission(old, 2.0)
    assert(old.get_shader_parameter("emission_factor").is_equal_approx(day * 0.10))
    p.update_emission(old, null, 1.0)
    assert(old.get_shader_parameter("emission_factor").is_equal_approx(day * 2.0))
    print('ASSEMBLY PASS {"ok":true}')
    quit()
''')
    assert build.launch(godot, alive_game, "assembly", [], "ASSEMBLY PASS ") == {"ok": True}
