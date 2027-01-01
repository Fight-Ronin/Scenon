"""Style isolation, optional archive resources and real Forward+ rendering."""
import json
import math
import os
import shutil
import sys
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest

from scenon.core.json_io import write
from scenon.core.styles import STYLES, runtime_profile, style_excludes_shader
from scenon.create.compile import compile_spec
from scenon.create.temporal import evaluate_temporal
from scenon.delivery import build


def test_lowpoly_tilt_shift_profile_only():
    for mood in (False, True):
        for style in STYLES:
            env = runtime_profile(style, mood_runtime=mood)["env_defaults"]
            if style == "lowpoly":
                assert env["tilt_shift_dof"] is True
            else:
                assert "tilt_shift_dof" not in env


def test_build_horizon_gating(tmp_path, monkeypatch):
    templates = shutil.copytree(build.TEMPLATES, tmp_path / "templates",
                                ignore=shutil.ignore_patterns("horizon.gd"))
    monkeypatch.setattr(build, "TEMPLATES", templates)
    indoor = dict(style="ink", objects={}, parts={}, triangles=0)
    outdoor = dict(indoor, outdoor_horizon=dict(center_xz=[0, 0], safe_radius=8, floor_y=0,
                                               ground_color="d6b589", tile_m=[1, 1], sky_ambient=.45))
    archive = tmp_path / "Game.zip"
    with pytest.raises(FileNotFoundError, match=r"^outdoor_horizon requires templates/horizon\.gd$"):
        build.bake(outdoor, [], "unused", tmp_path, archive)
    assert not archive.exists()

    baseline = {path for path, _ in build._resources(templates)}
    horizon = templates / "horizon.gd"
    horizon.write_text("extends RefCounted\n")
    assert {p for p, _ in build._resources(templates, horizon=False)} == baseline
    assert {p for p, _ in build._resources(templates, horizon=True)} == baseline | {horizon.relative_to(templates)}
    walk = (templates / "walk.gd").read_text()
    assert 'preload("res://horizon.gd")' not in walk
    assert 'if config.has("outdoor_horizon"):\n\t\tvar horizon=load("res://horizon.gd")' in walk

    def fake_bake(godot, game, script, args, marker):
        (game / "Atelier.scn").touch()
        return dict(groups=0, pieces=0, triangles=0)

    monkeypatch.setattr(build, "launch", fake_bake)
    expected = {"Game/" + p.as_posix() for p in baseline if not style_excludes_shader("ink", p.name)}
    expected.update({"Game/Atelier.scn", "Game/world.json"})
    for name, config, extra in (("indoor", indoor, set()), ("outdoor", outdoor, {"Game/horizon.gd"})):
        scratch = tmp_path / name
        scratch.mkdir()
        build.bake(config, [], "unused", scratch, archive)
        with ZipFile(archive) as z:
            assert z.namelist() == sorted(expected | extra)


def test_atelier_and_animation_shader_guards():
    atelier = "".join((build.TEMPLATES / "atelier.gdshader").read_text().split())
    fragment, light = atelier.partition("voidfragment(){")[2].split("voidlight(){")
    guard = "if(comic&&family!=3&&family!=4&&family<6){"
    fill = fragment.split("vec3ambient_fill=ALBEDO*vec3(.115,.125,.175);", 1)[1]
    indirect, emission = fill.split(guard, 1)[1].split("}", 1)
    assert indirect.count("triplanar_hatch(") == fragment.count("triplanar_hatch(") == 2
    assert "ambient_fill*=" in indirect and "+ambient_fill+" in emission
    assert guard in light
    hatch, diffuse = light.split(guard, 1)[1].split("}", 1)
    assert "lum_lit=clamp(shade*ATTENUATION,0.0,1.0)" in hatch
    assert "smoothstep(0.28,0.62,lum_lit)" in hatch and "smoothstep(0.06,0.30,lum_lit)" in hatch
    assert hatch.count("triplanar_hatch(") == light.count("triplanar_hatch(") == 2
    assert "shade*=" in hatch and "DIFFUSE_LIGHT+=shade*LIGHT_COLOR*ATTENUATION" in diffuse

    animation = "".join((build.TEMPLATES / "animation.gdshader").read_text().split())
    assert "if(graphic>0.0)" in animation and "TIME" not in animation
    fragment = animation.partition("voidfragment(){")[2]
    grain = fragment.partition("if(graphic>0.5){")[2].partition("}")[0]
    assert grain.count("paper_grain(") == fragment.count("paper_grain(") == 1
    assert fragment.index("paper_grain(") < fragment.index("ALBEDO=")


@pytest.fixture
def godot(tmp_path, monkeypatch):
    binary = os.environ.get("GODOT") or shutil.which("godot") or shutil.which("godot4")
    if not binary:
        pytest.skip("Set GODOT or put Godot on PATH to run Forward+ delivery tests")
    monkeypatch.setenv("HOME", str(tmp_path))
    return binary


def _compile_room(root, style):
    # The tall block sits close enough to cast its shadow onto the rear wall.
    boxes = {
        "Floor": ([0, -.1, 0], [8, .2, 7], "#d6b589"),
        "Wall": ([0, 2, -2.2], [8, 4, .2], "#eadbc9"),
        "Block": ([.9, .9, -1.62], [.68, 1.8, .68], "#c88364"),
        "Seat": ([-.85, .39, -.9], [.96, .78, .86], "#719e95"),
    }
    parts = {uid: [dict(op="box", at=at, size=size, color=color)] for uid, (at, size, color) in boxes.items()}
    if style == "ink":
        spec = dict(groups=[dict(uid=uid, pattern=0, parts=rows) for uid, rows in parts.items()],
                    lighting=dict(sun=[-45, 72, 0], sun_energy=1.1, ambient=.36,
                                  lights=[dict(at=[-1, 2.3, .5], energy=.55, range=5)]))
    else:
        room = dict(assets={uid: dict(parts=rows) for uid, rows in parts.items()},
                    instances=[dict(id=uid, asset=uid) for uid in parts])
        spec = dict(room=room, items=["Seat"], guide=[], rig=dict(lights=[]))
    source = compile_spec(spec, root, {"objects": []}, style)
    views = [dict(eye=[0, 1.55, 1.6], at=[0, 1, -1.5], fov=48),
             dict(eye=[-.85, 1.1, .1], at=[-.85, .6, -.9])]
    settings = root / "settings.json"
    write(settings, dict(views=views, size=[320, 180], sun_shadow=True, shadow_distance=9, sun_energy=1.1,
                         editable=["Seat"], locked=["Floor", "Wall"], probe=dict(uid="Seat", shift=[.1, 0, 0]),
                         player=dict(feet=[0, .035, 1.6], at=[0, 1.5, -1], height=1.65, radius=.18, walk_m=1.2)))
    return source, settings, views


def _check_device(report):
    device = report["rendering_device"]
    assert device and "Forward+" in device, device
    if sys.platform == "darwin":
        assert "Metal" in device, device


def test_ink_delivery_and_temporal_stability(tmp_path, godot):
    source, settings, _ = _compile_room(tmp_path, "ink")
    delivered = tmp_path / "delivered"
    build.deliver(source, delivered, "ink", godot, settings=settings)
    report = evaluate_temporal(delivered, tmp_path / "temporal", godot, size=(320, 180))
    _check_device(report)
    assert report["capture_cadence"] == "consecutive_frames"
    assert report["passed"] is True, report["failures"]


_SHADOW_PROBE = """extends SceneTree
func _initialize():
    probe.call_deferred()

func probe():
    var cam = Camera3D.new()
    cam.set_orthogonal(sqrt(2.0), .05, 5.)
    cam.position.z = 2.
    cam.environment = Environment.new()
    cam.environment.ambient_light_source = Environment.AMBIENT_SOURCE_DISABLED
    root.add_child(cam)
    var sun = DirectionalLight3D.new()
    sun.shadow_enabled = true
    sun.directional_shadow_max_distance = 5.
    root.add_child(sun)
    var card = MeshInstance3D.new()
    card.mesh = QuadMesh.new()
    card.mesh.size = Vector2(2., 2.)
    var mat = ShaderMaterial.new()
    mat.shader = load("res://atelier.gdshader")
    mat.set_shader_parameter("facet", Color.WHITE)
    mat.set_shader_parameter("extent", Vector3(2., 2., 0.))
    mat.set_shader_parameter("window_glow", 0.)
    card.material_override = mat
    root.add_child(card)
    var caster = MeshInstance3D.new()
    caster.mesh = BoxMesh.new()
    caster.mesh.size = Vector3(3., 3., .2)
    caster.position.z = .7
    caster.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
    root.add_child(caster)
    for mode in ["lit", "toon", "ink", "no_sun"]:
        caster.visible = mode != "lit"
        sun.visible = mode != "no_sun"
        mat.set_shader_parameter("comic", mode in ["ink", "no_sun"])
        for i in 8:
            await process_frame
            RenderingServer.force_draw(false, 1./60.)
        RenderingServer.force_sync()
        root.get_texture().get_image().save_png("res://" + mode + ".png")
    print("SHADOW PASS complete")
    quit()
"""


def test_gpu_ink_hatching_in_full_shadow(tmp_path, godot):
    game = tmp_path / "Game"
    game.mkdir()
    project = (build.TEMPLATES / "project.godot").read_text()
    (game / "project.godot").write_text(project.replace("1600", "256").replace("900", "256"))
    shutil.copy(build.TEMPLATES / "atelier.gdshader", game)
    (game / "probe.gd").write_text(_SHADOW_PROBE)
    report = {}
    build.launch(godot, game, "probe", [], "SHADOW PASS ", render=True, metadata=report)
    _check_device(report)

    def gray(mode):
        with Image.open(game / f"{mode}.png") as image:
            return np.asarray(image.convert("L"), dtype=float)

    lit, toon, ink = map(gray, ("lit", "toon", "ink"))
    assert lit.min() > toon.max() + 30
    np.testing.assert_allclose(ink, gray("no_sun"), atol=1)
    assert ink.mean() < toon.mean()

    # A sqrt(2) metre square puts both diagonal strokes on exact Fourier bins.
    # Check each frequency independently of the low-frequency pigment wash.
    def contrast(frame, frequency):
        spectrum = np.abs(np.fft.fft2(frame)) / frame.size
        return max(spectrum[frequency, frequency], spectrum[frequency, -frequency])

    for frequency in (18, 21):
        assert contrast(toon, frequency) < .25
        assert contrast(ink, frequency) > 1.


_DOF_PROBE = """extends SceneTree
func _initialize():
    probe.call_deferred()

func probe():
    var player = load("res://Walk.tscn").instantiate()
    root.add_child(player)
    var distances = []
    for i in player.config.views.size():
        player.show_view(i)
        var attrs = player.cam.attributes
        if not (attrs is CameraAttributesPractical and attrs.dof_blur_near_enabled and attrs.dof_blur_far_enabled):
            push_error("Expected practical camera attributes with both blur planes enabled")
            quit(1)
            return
        distances.append([attrs.dof_blur_near_distance, attrs.dof_blur_far_distance])
        if i == 0:
            player.walk_start()
            if not player.walker or attrs.dof_blur_near_enabled or attrs.dof_blur_far_enabled:
                push_error("Walk must disable both blur planes")
            player.walk_stop()
            if attrs.dof_blur_near_enabled or attrs.dof_blur_far_enabled:
                push_error("Walk exit restored blur without a preset")
            player.show_view(0)
            if not attrs.dof_blur_near_enabled or not attrs.dof_blur_far_enabled:
                push_error("Preset must restore blur before flying")
            var button = InputEventMouseButton.new()
            button.button_index = MOUSE_BUTTON_RIGHT
            button.pressed = true
            player._unhandled_input(button)
            if not player.fly or attrs.dof_blur_near_enabled or attrs.dof_blur_far_enabled:
                push_error("Fly must disable both blur planes")
            button.pressed = false
            player._unhandled_input(button)
            if player.fly or attrs.dof_blur_near_enabled or attrs.dof_blur_far_enabled:
                push_error("Fly exit restored blur without a preset")
    print("DOF PASS ", JSON.stringify(distances))
    quit()
"""


def test_lowpoly_tilt_shift_dof_delivery(tmp_path, godot):
    source, settings, views = _compile_room(tmp_path, "lowpoly")
    delivered = tmp_path / "delivered"
    report = build.deliver(source, delivered, "lowpoly", godot, settings=settings, render=True)
    _check_device(report)
    assert len(report["frames"]) == len(views)
    for frame in report["frames"]:
        with Image.open(delivered / frame) as image:
            assert image.format == "PNG" and image.size == (320, 180)
            dark, bright = image.convert("L").getextrema()
            assert dark < bright

    with ZipFile(delivered / "Game.zip") as archive:
        archive.extractall(tmp_path)
    game = tmp_path / "Game"
    (game / "probe.gd").write_text(_DOF_PROBE)
    distances = json.loads(build.launch(godot, game, "probe", [], "DOF PASS ", render=True))
    for view, planes in zip(views, distances, strict=True):
        focus = min(16., max(1.5, math.dist(view["eye"], view["at"])))
        assert planes == pytest.approx([max(.35, focus * .62), focus * 1.38])
