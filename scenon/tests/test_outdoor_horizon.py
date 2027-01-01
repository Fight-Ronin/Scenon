"""Outdoor delivery settings and real headless sky, basin and mood checks."""
from dataclasses import asdict
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import pytest
import trimesh as tm

from scenon.core.json_io import read, write
from scenon.core.scene import Instance, Part, Scene
from scenon.core.styles import MOODS, STYLES, runtime_profile
from scenon.create.compile import _outdoor_horizon, build_delivery_settings
from scenon.delivery.build import TEMPLATES, launch
from scenon.delivery.config import FIELDS, validate
from scenon.tests.test_delivery import settings
from scenon.tests.test_genshin_delivery import godot


HORIZON = dict(center_xz=[2.5, -1.5], safe_radius=12., floor_y=.015,
               ground_color="a28c77", tile_m=[2., .5], sky_ambient=.45)


def _garden(textured=False):
    scene = Scene(grouped=True)
    slab = tm.creation.box([5., .2, 5.])
    if textured:
        image = Image.new("RGB", (2, 1))
        image.putdata([(255, 128, 0), (0, 128, 255)])
        mat = tm.visual.material.PBRMaterial(baseColorFactor=[70, 108, 22, 255], baseColorTexture=image)
        slab.visual = tm.visual.TextureVisuals(uv=slab.vertices[:, ::2], material=mat)
    else:
        slab.visual.vertex_colors = [[90, 65, 45, 255], [94, 69, 49, 255]] * 4
    pose = tm.transformations.translation_matrix([0., -.085, 0.])
    scene.instances["Floor"] = Instance(None, pose, {"Lawn": Part(slab, dict(family="foliage", tile_m=[2., .5]))})
    seat = tm.transformations.translation_matrix([1., .315, 0.])
    scene.instances["Seat"] = Instance(None, seat, {"SeatPart": Part(tm.creation.box([.6]*3), {})})
    return scene


def _compile(tmp_path, observation, *, textured=False, far="at"):
    scene = _garden(textured)
    scene.save(tmp_path / "scene")
    matched = dict(eye=[0, 1.6, 2], at=[0, 1, 0], up=[0, 1, 0], fov=60)
    free = dict(matched)
    (matched if far == "eye" else free)[far] = [11.5, 50, 10.5]
    obs = dict(floor_bounds=[-3., 8., -6., 3.], key_views=[matched], **observation)
    binding = dict(intent="Keep the seat editable", objects=[dict(uid="Seat", role="editable")],
                   walk_task=dict(start_xz=[0, 1.5], end_xz=[0, -1.5]))
    path = build_delivery_settings(tmp_path / "scene", obs, binding, "genshin" if textured else "toon",
                                   tmp_path, strict_route=False, archived_views=[matched, free])
    data = read(path)
    validate(data, scene.instances.keys())
    return data


@pytest.mark.parametrize("obs", [{}, {"has_ceiling": True}, {"has_ceiling": None}, {"has_ceiling": 0}])
def test_indoor_omits_horizon(tmp_path, obs):
    assert "outdoor_horizon" not in _compile(tmp_path, obs)


@pytest.mark.parametrize("textured,far,color", [(False, "eye", "a28c77"), (True, "at", "68553b")])
def test_outdoor_settings(tmp_path, textured, far, color):
    data = _compile(tmp_path, {"has_ceiling": False}, textured=textured, far=far)
    # The far camera endpoint is (9, 12) from center in XZ. Texture channels
    # average to (0.5, linear(128), 0.5) before applying the linear glTF factor.
    assert data["outdoor_horizon"] == dict(HORIZON, safe_radius=17., ground_color=color, source_part="Lawn")


def test_radius_covers_floor_corners_and_transformed_parts():
    obs = dict(has_ceiling=False, floor_bounds=[-3, 5, -7, 3])
    scene = _garden()
    assert _outdoor_horizon(scene, obs, [])["safe_radius"] == round(math.hypot(4, 5) + 2., 3)
    seat = scene.instances["Seat"]
    seat.collision = False
    seat.mesh_frame = tm.transformations.translation_matrix([6., 0., 3.])
    seat.parts["Canopy"] = Part(tm.creation.box([4., 1., 2.]), {})
    h = _outdoor_horizon(scene, obs, [])
    assert h["safe_radius"] == 12.  # furthest corner (9, 4) relative to (1, -2)
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert h["center_xz"] == [3.25, .75]
    assert h["safe_radius"] == round(math.hypot(5.75, 3.25) + 2., 3)


def test_empty_scene_defaults_and_radius_limits():
    obs = {"has_ceiling": False}
    h = _outdoor_horizon(Scene(), obs, [])
    assert h == dict(center_xz=[0., 0.], safe_radius=6., floor_y=0., ground_color="7f9a54",
                     tile_m=[1., 1.], sky_ambient=.45)
    view = dict(eye=[198, 1, 0], at=[0, 1, 0])
    assert _outdoor_horizon(Scene(), obs, [view])["safe_radius"] == 200.
    with pytest.raises(ValueError, match=r"Outdoor scene exceeds supported outdoor_horizon safe_radius limit \(200m\)"):
        _outdoor_horizon(Scene(), obs, [dict(view, eye=[500, 1, 0])])


def test_walkable_floor_height_and_linear_gray():
    scene = _garden()
    floor = scene.instances["Floor"]
    floor.transform[1, 3] = -.1
    floor.parts["Lawn"].mesh.visual.vertex_colors = [55, 55, 55, 255]
    trim = tm.creation.box([5., .03, .1]).apply_translation([0., .115, 2.45])
    floor.parts["Trim"] = Part(trim, {})
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert h["floor_y"] == 0.0 and h["ground_color"] == "808080"
    floor.mesh_frame[1, 3] = -.1
    assert _outdoor_horizon(scene, {"has_ceiling": False}, [])["floor_y"] == -.10
    floor.mesh_frame[1, 3] = 0.
    del floor.parts["Trim"]
    floor.transform[1, 3] = -.15
    assert _outdoor_horizon(scene, {"has_ceiling": False}, [])["floor_y"] == -.05
    floor.transform[1, 3] = -1.2
    assert _outdoor_horizon(scene, {"has_ceiling": False}, [])["floor_y"] == 0.


@pytest.mark.parametrize("other_top,other_size", [(None, None), (1.20, 6.), (.20, 2.)])
def test_recessed_floor_with_trim_beats_centered_step(tmp_path, other_top, other_size):
    scene = _garden()
    floor = scene.instances["Floor"]
    floor.transform[1, 3] = -.20
    trim = tm.creation.box([5., .03, .1]).apply_translation([0., .115, 2.45])
    floor.parts["Trim"] = Part(trim, {})
    step = tm.creation.box([1., .10, 1.]).apply_translation([0., -.05, 0.])
    scene.instances["Step"] = Instance(None, np.eye(4), {"StepTop": Part(step, {})})
    if other_top is not None:
        scene.instances["FloorSlab"] = scene.instances.pop("Floor")
        other = tm.creation.box([other_size, .20, other_size])
        other.visual.vertex_colors = [55, 55, 55, 255]
        pose = tm.transformations.translation_matrix([0., other_top - .10, 0.])
        scene.instances["Floor"] = Instance(None, pose, {"Stone": Part(other, {"tile_m": 3.})})

    def check_floor(scene):
        h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
        assert h["floor_y"] == -.10
        assert (h["ground_color"], h["tile_m"], h["source_part"]) == ("a28c77", [2., .5], "Lawn")

    check_floor(scene)
    scene.save(tmp_path)
    check_floor(Scene.load(tmp_path))


def test_named_floor_priority_and_planner_fallback():
    scene = _garden()
    obs = {"has_ceiling": False}
    slab = scene.instances["FloorSlab"] = scene.instances.pop("Floor")
    stone = tm.creation.box([5., .2, 5.])
    stone.visual.vertex_colors = [55, 55, 55, 255]
    floor = scene.instances["Floor"] = Instance(None, np.eye(4), {"Stone": Part(stone, {"tile_m": 3.})})
    # Floor wins equal areas even when FloorSlab was inserted first.
    h = _outdoor_horizon(scene, obs, [])
    assert (h["floor_y"], h["source_part"]) == (.10, "Stone")
    floor.transform[1, 3] = slab.transform[1, 3] = 1.1
    platform = tm.creation.box([3., .2, 3.]).apply_translation([0., -.15, 0.])
    scene.instances["Platform"] = Instance(None, np.eye(4), {"PlatformTop": Part(platform, {})})
    h = _outdoor_horizon(scene, obs, [])
    assert h["floor_y"] == -.05
    assert (h["ground_color"], h["tile_m"], h["source_part"]) == ("808080", [3., 3.], "Stone")


@pytest.mark.parametrize("top,expected", [
    (1.0000004, (.10, "Stone")), (-1.0000004, (.10, "Stone")),
    (1.0, (1.0, "Lawn")), (-1.0, (-1.0, "Lawn")),
])
def test_named_floor_height_limits_before_rounding(top, expected):
    scene = _garden()
    scene.instances["Floor"].transform[1, 3] = top - .10
    slab = tm.creation.box([4., .2, 4.])
    slab.visual.vertex_colors = [55, 55, 55, 255]
    scene.instances["FloorSlab"] = Instance(None, np.eye(4), {"Stone": Part(slab, {})})
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert (h["floor_y"], h["source_part"]) == expected


def test_named_floor_priority_with_rotated_equal_area_slab():
    scene = _garden()
    slab = tm.creation.box([5., .2, 5.])
    slab.visual.vertex_colors = [55, 55, 55, 255]
    pose = tm.transformations.rotation_matrix(math.radians(9), [0., 1., 0.])
    scene.instances["FloorSlab"] = Instance(None, pose, {"Stone": Part(slab, {})})
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert (h["floor_y"], h["source_part"]) == (.015, "Lawn")


def test_unnamed_floor_uses_planner_height():
    scene = _garden()
    scene.instances["Platform"] = scene.instances.pop("Floor")
    assert _outdoor_horizon(scene, {"has_ceiling": False}, [])["floor_y"] == .015


def test_textured_vertex_modulation(tmp_path):
    scene = _garden(textured=True)
    visual = scene.instances["Floor"].parts["Lawn"].mesh.visual
    colors = np.array([[32, 64, 128, 255], [96, 192, 128, 255]] * 4, dtype=np.uint8)
    visual.vertex_attributes["color"] = colors
    scene.save(tmp_path)
    # Mean linear COLOR_0 (64, 128, 128)/255 multiplies the albedo and factor once.
    assert _outdoor_horizon(Scene.load(tmp_path), {"has_ceiling": False}, [])["ground_color"] == "343c28"
    visual.vertex_attributes["color"] = colors[:, :3] / 255.
    assert _outdoor_horizon(scene, {"has_ceiling": False}, [])["ground_color"] == "343c28"


@pytest.mark.parametrize("bounds", [
    None, "1234", [0, 1, 2], [0, 1, 2, 3, 4], [0, True, 1, 2], [0, 1, "1", 2],
    [0, math.inf, 1, 2], [math.nan, 1, 1, 2], [2, 1, 1, 2], [0, 1, 2, 1],
])
def test_invalid_floor_bounds(bounds):
    with pytest.raises(ValueError, match="Invalid observation floor_bounds"):
        _outdoor_horizon(Scene(), dict(has_ceiling=False, floor_bounds=bounds), [])


def test_compiler_rejects_invalid_center_and_mesh_bounds():
    with pytest.raises(ValueError, match="center_xz"):
        _outdoor_horizon(Scene(), dict(has_ceiling=False, floor_bounds=[10999., 11001., -1., 1.]), [])
    scene = _garden()
    scene.instances["Floor"].parts["Lawn"].mesh.vertices[0, 0] = math.inf
    with pytest.raises(ValueError, match="bounds"):
        _outdoor_horizon(scene, {"has_ceiling": False}, [])


def test_empty_parts_and_rounded_zero():
    scene = _garden()
    scene.instances["Empty"] = Instance(None, np.eye(4), {})
    empty = Part(tm.Trimesh(), {"tile_m": 20})
    scene.instances["EmptyMesh"] = Instance(None, np.eye(4), {"Void": empty})
    floor = scene.instances["Floor"]
    floor.parts = {"Void": empty, **floor.parts}
    scene.instances["Floor"].transform[1, 3] = -.10001
    h = _outdoor_horizon(scene, dict(has_ceiling=False, floor_bounds=(-1, .9999, -2, 1.9999)), [])
    assert h["center_xz"] == [0., 0.] and h["floor_y"] == 0.
    assert "-0.0" not in str(h)
    assert h["tile_m"] == [2., .5]
    assert "Empty" in scene.instances and "Void" in floor.parts


def test_floor_slab_factor_without_image():
    scene = _garden(textured=True)
    floor = scene.instances["FloorSlab"] = scene.instances.pop("Floor")
    mat = floor.parts["Lawn"].mesh.visual.material
    mat.baseColorTexture = None
    mat.baseColorFactor = np.array([1, 0, 1, 255], dtype=np.uint8)
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert h["ground_color"] == "0d000d"


@pytest.mark.parametrize("tile,expected", [
    (2.1234564, [2.123456, 2.123456]), ((.001, 40.), [.05, 40.]), (51., [50., 50.]),
    ([1., math.inf], [1., 1.]),
    ([2.], [1., 1.]), (-2, [1., 1.]), (True, [1., 1.]), (None, [1., 1.]),
])
def test_ground_alias_face_colors_and_tiles(tile, expected):
    scene = _garden()
    floor = scene.instances["gRoUnD"] = scene.instances.pop("Floor")
    floor.transform[1, 3] = .2
    mesh = tm.creation.box()
    mesh.visual.face_colors = [32, 96, 128, 255]
    floor.parts["Lawn"].material["family"] = "emissive"
    floor.parts["Stone"] = Part(mesh, {"tile_m": tile})
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert (h["ground_color"], h["tile_m"], h["floor_y"]) == ("63a5bc", expected, .3)


@pytest.mark.parametrize("material", [
    {"family": "emissive"}, {"family": "unlit"}, {"family": 7}, {"family": 9},
    {"unlit": True}, {"emission": "#000001"}, {"emission": "ff0000"},
])
def test_excluded_floor_uses_neutral_defaults(material):
    scene = _garden()
    scene.instances["Floor"].parts["Lawn"].material.update(material)
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert (h["ground_color"], h["tile_m"]) == ("7f9a54", [1., 1.])
    assert "source_part" not in h


def test_gltf_emission_and_black_world_emission():
    scene = _garden(textured=True)
    part = scene.instances["Floor"].parts["Lawn"]
    part.material["emission"] = "#000000"
    for strength in (.002, .0005):
        part.mesh.visual.material.emissiveFactor = [0., strength, 0.]
        h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
        assert (h["ground_color"], h["tile_m"]) == ("7f9a54", [1., 1.])
        assert "source_part" not in h
    part.mesh.visual.material.emissiveFactor = [0., 0., 0.]
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert (h["tile_m"], h["source_part"]) == ([2., .5], "Lawn")


def test_color_and_tile_come_from_same_part():
    scene = _garden()
    floor = scene.instances["Floor"]
    floor.parts = {"Bare": Part(tm.creation.box(), {"tile_m": 3.}), **floor.parts}
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert (h["ground_color"], h["tile_m"], h["source_part"]) == ("a28c77", [2., .5], "Lawn")
    del floor.parts["Lawn"]
    h = _outdoor_horizon(scene, {"has_ceiling": False}, [])
    assert (h["ground_color"], h["tile_m"]) == ("7f9a54", [3., 3.])
    assert "source_part" not in h


def test_tile_schema_minimum_round_trip(tmp_path):
    scene = _garden()
    scene.instances["Floor"].parts["Lawn"].material["tile_m"] = [.05, 2.]
    scene.save(tmp_path)
    h = _outdoor_horizon(Scene.load(tmp_path), {"has_ceiling": False}, [])
    assert h["tile_m"] == [.05, 2.]


@pytest.fixture
def config(tmp_path):
    return read(settings(tmp_path / "options.json", outdoor_horizon=HORIZON, routes=[], relations=[]))


def test_valid_horizon_and_probe_exclusion(config):
    assert "outdoor_horizon" in FIELDS
    ids = {"Seat", "Ground"}
    validate(config, ids)
    config["outdoor_horizon"].update(tile_m=[.05, 50], ground_color="#fAb123", floor_y=-1, sky_ambient=1)
    validate(config, ids)
    with pytest.raises(ValueError, match="reflection_probe cannot be used with outdoor_horizon"):
        validate(dict(config, reflection_probe=True), ids)


@pytest.mark.parametrize("bad", [None, [], False, dict(HORIZON, unknown=0),
                                 *[{k: v for k, v in HORIZON.items() if k != missing} for missing in HORIZON]])
def test_horizon_schema(config, bad):
    with pytest.raises(ValueError, match="outdoor_horizon"):
        validate(dict(config, outdoor_horizon=bad), {"Seat", "Ground"})


@pytest.mark.parametrize("key,value", [
    (key, value) for key, values in {
        "center_xz": [[0], [0, 0, 0], [0, math.inf], [True, 1], "00", [1e39, 0], [0, -10000.01]],
        "safe_radius": [1.99, 200.01, True, math.nan, "20"],
        "floor_y": [-1.01, 1.01, False, math.inf],
        "ground_color": ["#123", "1234567", "12345g", "##123456", 123456],
        "tile_m": [[.049, 1], [1, 50.1], [True, 1], [1, math.nan], 2],
        "sky_ambient": [-.01, 1.01, True, -math.inf, math.nan],
        "source_part": [None, 1, False, [], "", "   "],
    }.items() for value in values
])
def test_invalid_horizon_fields(config, key, value):
    config["outdoor_horizon"][key] = value
    with pytest.raises(ValueError):
        validate(config, {"Seat", "Ground"})


def test_reflection_guard_independent_of_rendering_device():
    # Headless Godot also lacks a rendering device, so check the outdoor guard itself.
    mood = (TEMPLATES / "mood.gd").read_text()
    guard = mood.split("func can_reflect():", 1)[1].split("\nfunc ", 1)[0]
    assert 'not config.has("outdoor_horizon")' in guard


@pytest.mark.parametrize("style,outdoor", [(key, True) for key in STYLES] + [(key, False) for key in MOODS])
def test_headless_horizon(tmp_path, godot, style, outdoor):
    _run_headless_horizon(tmp_path, godot, style, dict(HORIZON, ground_color="808080") if outdoor else None)


def test_headless_mixed_floor_parts(tmp_path, godot):
    scene = _garden()
    floor = scene.instances["Floor"]
    floor.parts["Lawn"].mesh.visual.vertex_colors = [55, 55, 55, 255]
    floor.parts = {"Bare": Part(tm.creation.box(), {"tile_m": 3.}), **floor.parts}
    obs = dict(has_ceiling=False, floor_bounds=[-3., 8., -6., 3.])
    h = _outdoor_horizon(scene, obs, [dict(eye=[12.5, 1.6, -1.5], at=[0., 1., 0.])])
    assert h["source_part"] == "Lawn"
    _run_headless_horizon(tmp_path, godot, "toon", h)


def _project(tmp_path, renderer="forward_plus"):
    game = tmp_path / "Game"
    game.mkdir()
    project = (TEMPLATES / "project.godot").read_text().replace('"forward_plus"', f'"{renderer}"')
    # Sandboxed macOS processes may lack Keychain access. Use the system PEM
    # bundle for these temporary projects so engine log checks stay strict.
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        project += '\n[network]\ntls/certificate_bundle_override="/etc/ssl/cert.pem"\n'
    (game / "project.godot").write_text(project)
    return game


def test_compatibility_shaders(tmp_path, godot):
    # Compile in isolation because the game's contour pass requires Forward+.
    game = _project(tmp_path, "gl_compatibility")
    shutil.copyfile(TEMPLATES / "horizon.gd", game / "horizon.gd")
    (game / "shaders.gd").write_text('''extends SceneTree
func _initialize():
    assert(RenderingServer.get_current_rendering_method() == "gl_compatibility")
    var horizon = load("res://horizon.gd")
    var sky = horizon.OutdoorSkyMaterial.new()
    assert(sky.shader.get_shader_uniform_list().size() >= 6)
    for param in ["sky_top_color", "sky_horizon_color", "ground_horizon_color", "ground_bottom_color"]:
        assert(sky.get_shader_parameter(param) == sky.get(param))
    for code in [horizon._TERRAIN_CEL_SHADER, horizon._TERRAIN_ATELIER_SHADER, horizon._TERRAIN_MATTE_SHADER]:
        var shader = Shader.new()
        shader.code = code
        assert(shader.get_mode() == Shader.MODE_SPATIAL and not shader.get_shader_uniform_list().is_empty())
    print("SHADERS PASS true")
    quit()
''')
    assert launch(godot, game, "shaders", [], "SHADERS PASS ") is True
    assert "WARNING:" not in (tmp_path / "shaders.log").read_text()


def _run_headless_horizon(tmp_path, godot, style, horizon):
    game = _project(tmp_path)
    profile = runtime_profile(style, mood_runtime=style in MOODS)
    cfg = dict(style=style, style_profile=profile, far=30., editable=[],
               views=[dict(eye=[0, 1.6, 2], at=[0, 1., 0])])
    files = ["walk.gd", "ink.gd", profile["surface_shader"][6:]]
    if profile["contour_shader"]:
        files.append(profile["contour_shader"][6:])
    if style in MOODS:
        files.append("mood.gd")
        cfg["presets"] = {k: {n: v for n, v in asdict(preset).items() if v is not None}
                          for k, preset in MOODS[style].items()}
    if horizon is not None:
        files.append("horizon.gd")
        cfg["outdoor_horizon"] = horizon
        cfg["interior_bounds"] = [-3, 3, 0, 3, -3, 3]
    for name in files:
        shutil.copyfile(TEMPLATES / name, game / name)
    write(game / "world.json", cfg)
    (game / "check.gd").write_text(_CHECK)
    assert launch(godot, game, "check", [], "HORIZON PASS ") == style
    assert "WARNING:" not in (tmp_path / "check.log").read_text()


_CHECK = '''extends SceneTree
func _initialize():
    create_timer(5.0).timeout.connect(func(): quit(1))
    check.call_deferred()

func check():
    var cfg = JSON.parse_string(FileAccess.get_file_as_string("res://world.json"))
    var p = load("res://mood.gd" if cfg.has("presets") else "res://walk.gd").new()
    p.name = "World"
    var stage = Node3D.new()
    stage.name = "Atelier"
    p.add_child(stage)
    var slab = Node3D.new()
    slab.name = "Floor"
    slab.set_meta("span", Vector3(5, 0.2, 5))
    stage.add_child(slab)
    var item = MeshInstance3D.new()
    var arrays = BoxMesh.new().surface_get_arrays(0)
    var colors0 = PackedColorArray()
    for i in arrays[Mesh.ARRAY_VERTEX].size():
        if p.profile.textured:
            colors0.append(Color8(32, 64, 128, 64) if i % 2 == 0 else Color8(96, 192, 128, 255))
        else:
            colors0.append(Color8(55, 55, 55))
    arrays[Mesh.ARRAY_COLOR] = colors0
    item.mesh = ArrayMesh.new()
    item.mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
    slab.add_child(item)
    var src = ShaderMaterial.new()
    src.shader = load(p.profile.surface_shader)
    src.set_shader_parameter("has_color", true)
    src.set_shader_parameter("selected", 1.0)
    if p.profile.world:
        src.set_shader_parameter("unlit", cfg.style == "voxel")
        src.set_shader_parameter("emission_color", Color.BLACK)
    else:
        src.set_shader_parameter("family", 5)
    if p.profile.textured:
        src.set_shader_parameter("shadow_tint", Color(p.profile.shadow_tint))
        src.set_shader_parameter("roughness", 0.73)
        src.set_shader_parameter("metallic", 0.17)
        if cfg.style == "endfield":
            src.set_shader_parameter("has_color", false)
            src.set_shader_parameter("normal_scale", 0.2)
        else:
            assert(src.get_shader_parameter("normal_scale") == null)
        src.set_shader_parameter("emission_factor", Vector3.ZERO)
        src.set_shader_parameter("facet", Color(0.3, 0.6, 0.2))
        src.set_shader_parameter("albedo_texture", GradientTexture1D.new())
        src.set_shader_parameter("albedo_uv", 1)
    item.set_surface_override_material(0, src)
    var bare
    if cfg.get("outdoor_horizon", {}).has("source_part"):
        item.name = "Mesh2"
        item.set_meta("part", "Lawn")
        bare = MeshInstance3D.new()
        bare.name = "Bare"
        bare.mesh = BoxMesh.new()
        var other = ShaderMaterial.new()
        other.shader = src.shader.duplicate()
        bare.set_surface_override_material(0, other)
        slab.add_child(bare)
        slab.move_child(bare, 0)
        var selector = load("res://horizon.gd").new()
        assert(selector._floor_shader(stage).mat == other)
        assert(selector._floor_shader(stage, "Missing").mat == other)
        assert(selector._floor_shader(stage, "Mesh2").mat == src)
        slab.name = "FloorSlab"
        var floor_node = Node3D.new()
        floor_node.name = "Floor"
        floor_node.set_meta("span", slab.get_meta("span"))
        stage.add_child(floor_node)
        bare.reparent(floor_node, false)
        assert(selector._floor_shader(stage, cfg.outdoor_horizon.source_part).mat == src)
        assert(selector._floor_shader(stage, "Mesh2").mat == src)
        assert(selector._floor_shader(stage, "Missing").mat == other)
        other.set_shader_parameter("family", 7)
        assert(selector._floor_shader(stage).mat == src)
        other.set_shader_parameter("family", 5)
    # Exercise the interactive emitter guard. Toon/Ink have no emission_factor.
    if cfg.has("presets") and not p.profile.textured:
        p.headless = false
        var lamp = MeshInstance3D.new()
        lamp.mesh = BoxMesh.new()
        var luminous = ShaderMaterial.new()
        luminous.shader = src.shader
        luminous.set_shader_parameter("family", 7)
        lamp.set_surface_override_material(0, luminous)
        slab.add_child(lamp)
    root.add_child(p)
    if cfg.style in ["toon", "ink"]:
        check_uniforms(p.ink.material.shader, ["outdoor_horizon"])
        assert(bool(p.ink.material.get_shader_parameter("outdoor_horizon")) == cfg.has("outdoor_horizon"))
    if cfg.has("presets") and not p.profile.textured:
        assert(p.emitters.is_empty())
        p.headless = true
    var env = p.cam.environment
    var basin = p.get_node_or_null("OutdoorHorizonBasin")
    if cfg.has("outdoor_horizon"):
        assert(basin and basin.get_parent() == p and not stage.has_node("OutdoorHorizonBasin"))
        assert(basin.cast_shadow == GeometryInstance3D.SHADOW_CASTING_SETTING_OFF)
        assert(p.cam.far >= cfg.outdoor_horizon.safe_radius / cos(PI / 64) + 172.0)
        assert(env.fog_enabled and env.fog_mode == Environment.FOG_MODE_DEPTH)
        assert(is_equal_approx(env.fog_depth_begin, 14.0) and env.fog_depth_end == 112.0)
        assert(is_equal_approx(env.fog_depth_curve, 1.15) and is_equal_approx(env.fog_density, 0.90))
        # All six styles now have sky radiance for aerial perspective, including Toon.
        assert(is_equal_approx(env.fog_aerial_perspective, 0.90) and env.fog_sky_affect == 0.0)
        var defaults = p.profile.env_defaults
        assert(env.background_mode == Environment.BG_SKY and env.sky)
        var sky = env.sky.sky_material
        assert(is_instance_of(sky, load("res://horizon.gd").OutdoorSkyMaterial))
        assert(sky.shader.get_mode() == Shader.MODE_SKY)
        assert("if (AT_CUBEMAP_PASS)" in sky.shader.code)
        check_uniforms(sky.shader, ["sky_top_color", "sky_horizon_color", "ground_horizon_color",
            "ground_bottom_color", "ground_color", "cloud_style"])
        check_sky(env, basin)
        assert(sky.get_shader_parameter("cloud_style") == (1.0 if cfg.style == "endfield" else 0.0))
        var ground = Color(cfg.outdoor_horizon.ground_color)
        assert(sky.get_shader_parameter("ground_color") == ground)
        if p.profile.textured:
            assert(sky.sky_top_color == Color(defaults.sky_top))
            assert(sky.sky_horizon_color == Color(defaults.sky_horizon))
            assert(sky.ground_bottom_color == Color(defaults.sky_ground).lerp(ground, 0.55))
            assert(sky.ground_horizon_color == Color(defaults.ground_horizon).lerp(sky.sky_horizon_color, 0.60))
            assert(env.ambient_light_source == Environment.AMBIENT_SOURCE_SKY)
            assert(is_equal_approx(env.ambient_light_sky_contribution, 0.45))
        else:
            assert(sky.sky_horizon_color == env.background_color)
            assert(sky.sky_top_color == load("res://horizon.gd")._zenith_from_bg(env.background_color))
            assert(sky.sky_top_color.v < env.background_color.v)
            assert(sky.ground_bottom_color == ground)
            assert(sky.ground_horizon_color == env.background_color.lerp(ground, 0.25))
            var ambient = Color(defaults.ambient_color).lerp(ground, 0.18)
            assert(env.ambient_light_color.is_equal_approx(ambient))
            assert(env.ambient_light_source == Environment.AMBIENT_SOURCE_COLOR)
        check_mesh(basin, src, p.profile)
        if bare:
            assert(basin.material_override.get_shader_parameter("family") == 5)
            bare.free()
    else:
        assert(not basin and not env.fog_enabled and not FileAccess.file_exists("res://horizon.gd"))
        assert((env.sky != null) == p.profile.textured)
    if cfg.has("presets"):
        if basin and p.profile.textured:
            p.headless = false
            assert(p.config.has("interior_bounds") and not p.can_reflect())
            p.headless = true
        var day = colors(env)
        for key in ["golden", "night"]:
            p.apply_mood(key)
            if cfg.has("outdoor_horizon"):
                assert(env.fog_light_color != day[0])
                check_sky(env, basin)
                var sky = env.sky.sky_material
                assert(colors(env)[1] != day[1] and colors(env)[2] != day[2])
                if p.profile.textured:
                    assert(sky.sky_top_color == Color(cfg.presets[key].sky_top))
                    assert(sky.sky_horizon_color == Color(cfg.presets[key].sky_horizon))
                else:
                    assert(sky.sky_horizon_color == Color(cfg.presets[key].background))
                    assert(sky.sky_top_color == load("res://horizon.gd")._zenith_from_bg(env.background_color))
                    var ambient = Color(cfg.presets[key].ambient_color)
                    assert(env.ambient_light_color == ambient.lerp(Color("808080"), 0.18))
                var current = colors(env)
                p.apply_mood(key)
                assert(colors(env) == current)
                load("res://horizon.gd").new().apply(p)
                assert(not is_instance_valid(basin) and colors(env) == current)
                basin = p.get_node("OutdoorHorizonBasin")
                check_sky(env, basin)
        p.apply_mood("day")
        assert(colors(env) == day)
        if basin:
            check_sky(env, basin)
            assert(env.ambient_light_color == p.daylight.ambient_color)
            assert(env.fog_light_color == p.daylight.fog_light_color)
    if basin:
        var horizon = load("res://horizon.gd").new()
        check_emission(horizon, p, src)
        var initial = colors(env)
        horizon.apply(p)
        assert(colors(env) == initial)
        assert(not is_instance_valid(basin) and p.has_node("OutdoorHorizonBasin"))
        horizon.apply(p)
        assert(colors(env) == initial)
        check_sky(env, p.get_node("OutdoorHorizonBasin"))
        if cfg.style == "genshin":
            check_far_plane(horizon, p)
    print("HORIZON PASS ", JSON.stringify(cfg.style))
    quit()

func check_uniforms(shader, names):
    # Request the parsed uniform list so Godot must compile the shader even on the dummy driver.
    var uniforms = {}
    for param in shader.get_shader_uniform_list():
        uniforms[param.name] = true
    for uniform_name in names:
        assert(uniforms.has(uniform_name), uniform_name)

func check_sky(env, basin):
    var sky = env.sky.sky_material
    for param in ["sky_top_color", "sky_horizon_color", "ground_horizon_color", "ground_bottom_color"]:
        assert(sky.get_shader_parameter(param) == sky.get(param))
    assert(env.fog_light_color == sky.sky_horizon_color)
    assert(basin.material_override.get_shader_parameter("horizon_mist") == env.fog_light_color)

func colors(env):
    var result = [env.fog_light_color]
    if env.sky:
        var sky = env.sky.sky_material
        result.append_array([sky.ground_bottom_color, sky.ground_horizon_color, sky.sky_top_color, sky.sky_horizon_color])
    result.append_array([env.ambient_light_color, env.ambient_light_energy, env.background_color])
    return result

func check_emission(horizon, p, src):
    var cases = [["family", 7], ["family", 9]]
    if p.profile.world:
        src.set_shader_parameter("unlit", false)
        cases = [["emission_color", Color(0.0, 0.0, 0.2)], ["unlit", true]]
        cases.append(["emission_color", Color(0.0005, 0, 0)])
    elif p.profile.textured:
        cases.append(["emission_factor", Vector3(0.0, 0.2, 0.0)])
        cases.append(["emission_factor", Vector3(0.0005, 0, 0)])
        src.set_shader_parameter("normal_scale", 0.8)
        var apron = horizon._terrain_material(horizon._floor_shader(p.stage), p.profile, Color("808080"))
        assert(is_equal_approx(apron.get_shader_parameter("normal_scale"), 0.8))
        assert(is_equal_approx(src.get_shader_parameter("normal_scale"), 0.8))
    for pair in cases:
        var original = src.get_shader_parameter(pair[0])
        src.set_shader_parameter(pair[0], pair[1])
        assert(horizon._floor_shader(p.stage).is_empty())
        var fallback = horizon._terrain_material(horizon._floor_shader(p.stage), p.profile, Color("808080"))
        assert(fallback is ShaderMaterial and not fallback.get_shader_parameter("use_albedo_tex"))
        assert(fallback.get_shader_parameter("base_meadow") == Color("808080"))
        assert(fallback.get_shader_parameter("albedo_texture") == null)
        src.set_shader_parameter(pair[0], original)
    assert(horizon._floor_shader(p.stage).mat == src)

func check_far_plane(horizon, p):
    # Second eye is 70 m off center and 70 m high.
    var reach = 70.0 + 72.0 / cos(PI / 64) + 2.0 + 125.0
    p.config.outdoor_horizon.safe_radius = 72.0
    p.config.views.append({"eye":[72.5, 70.0, -1.5], "at":[0, 1, 0]})
    p.config.views.append({"eye":[0, 2, 0], "at":[0, 1, 1]})
    p.cam.far = 30.0
    horizon.apply(p)
    assert(is_equal_approx(p.cam.environment.fog_depth_begin, 72.0 * 1.15))
    assert(p.cam.environment.fog_depth_end == 172.0)
    assert(p.cam.far + 0.0001 >= Vector2(reach, 70.0 - 0.011).length() + 45.0)
    check_uvs_and_tangents(p.get_node("OutdoorHorizonBasin").mesh.surface_get_arrays(0))
    # Below the basin, the tallest hill sets the vertical bound.
    p.config.player = {"feet":[2.5, -100.0, 68.5]}
    horizon.apply(p)
    assert(p.cam.far + 0.0001 >= Vector2(reach, 100.0 + 0.011 + 0.85).length() + 45.0)
    p.config.outdoor_horizon.safe_radius = 200.0
    p.config.outdoor_horizon.center_xz = [10000, -10000]
    p.config.outdoor_horizon.tile_m = [0.05, 0.05]
    p.cam.far = 20000.0
    horizon.apply(p)
    assert(p.cam.far == 20000.0)
    var arrays = p.get_node("OutdoorHorizonBasin").mesh.surface_get_arrays(0)
    check_uvs_and_tangents(arrays)
    check_guard(arrays, p.config.outdoor_horizon)
    for sample in [[14.46, 0.097, -0.47, 0.6, 0.6], [32.0, 0, 0, 1, 1],
                   [2.0, 30, 0, 0.05, 50], [2.0, -10000, 10000, 50, 0.05], [200, 0, 0, 0.05, 0.05]]:
        p.config.outdoor_horizon.safe_radius = sample[0]
        p.config.outdoor_horizon.center_xz = [sample[1], sample[2]]
        p.config.outdoor_horizon.tile_m = [sample[3], sample[4]]
        horizon.apply(p)
        arrays = p.get_node("OutdoorHorizonBasin").mesh.surface_get_arrays(0)
        check_uvs_and_tangents(arrays)
        check_guard(arrays, p.config.outdoor_horizon)

func check_mesh(basin, src, profile):
    var mat = basin.material_override
    assert(mat != src and src.get_shader_parameter("selected") == 1.0)
    assert(mat is ShaderMaterial and mat.shader != src.shader)
    assert(mat.shader.get_mode() == Shader.MODE_SPATIAL)
    check_uniforms(mat.shader, ["tile_m", "fade_inner", "fade_outer", "base_meadow", "vcol_inner",
        "use_albedo_tex", "albedo_texture", "horizon_mist", "outer_r", "floor_bounds"])
    assert(mat.get_shader_parameter("center_xz") == Vector2(2.5, -1.5))
    assert(mat.get_shader_parameter("tile_m") == Vector2(2.0, 0.5))
    assert(is_equal_approx(mat.get_shader_parameter("fade_inner"), 0.0))
    assert(is_equal_approx(mat.get_shader_parameter("fade_outer"), 4.5))
    assert(mat.get_shader_parameter("mist_start") == 47.0)
    assert(mat.get_shader_parameter("base_meadow") == Color("808080"))
    assert(mat.get_shader_parameter("use_albedo_tex") == profile.textured)
    if profile.key != "voxel":
        assert(mat.get_shader_parameter("floor_bounds") == Vector4(-0.5, -0.5, 0.5, 0.5))
    if profile.textured:
        for slot in ["facet", "shadow_tint", "family", "roughness", "metallic", "albedo_texture"]:
            assert(mat.get_shader_parameter(slot) == src.get_shader_parameter(slot))
        assert(src.get_shader_parameter("albedo_uv") == 1)
    if profile.key == "genshin":
        var expected = Vector3(64, 128, 128) / 255.0
        assert(mat.get_shader_parameter("vcol_inner").is_equal_approx(expected))
        assert(mat.shader.code.get_slice("void light()", 1) == src.shader.code.get_slice("void light()", 1))
        assert("void light()" in mat.shader.code)
    elif not profile.textured and not profile.world:
        assert(mat.get_shader_parameter("vcol_inner") == Vector3.ONE)
        assert("void light()" in mat.shader.code)
        assert(bool(mat.get_shader_parameter("comic")) == bool(profile.comic))
    else:
        assert(mat.get_shader_parameter("vcol_inner") == Vector3.ONE)
        assert("void light()" not in mat.shader.code)
        assert("diffuse_burley, specular_schlick_ggx" in mat.shader.code)
    var arrays = basin.mesh.surface_get_arrays(0)
    check_uvs_and_tangents(arrays)
    var start = 12.0 / cos(PI / 64) + 2.0
    assert(is_equal_approx(mat.get_shader_parameter("outer_r"), start + 125.0))
    var points = arrays[Mesh.ARRAY_VERTEX]
    var normals = arrays[Mesh.ARRAY_NORMAL]
    var flat = 0
    var rim = 0
    var peak = 0.0
    for i in points.size():
        var pos = points[i]
        assert(normals[i].y > 0.0)
        var xz = Vector2(pos.x, pos.z)
        assert(arrays[Mesh.ARRAY_TEX_UV][i] == xz / Vector2(2.0, 0.5))
        var radius = xz.distance_to(Vector2(2.5, -1.5))
        if radius <= start + 0.001:
            assert(is_equal_approx(pos.y, 0.011) and normals[i].y > 0.999)
            flat += 1
        elif radius >= start + 124.99:
            assert(is_equal_approx(pos.y, 0.011))
            rim += 1
        peak = maxf(peak, pos.y)
    assert(flat == 129 and rim == 64 and 0.35 < peak and peak <= 0.011 + 12.0 * 0.05)

func check_guard(arrays, h):
    var points = arrays[Mesh.ARRAY_VERTEX]
    var uv = arrays[Mesh.ARRAY_TEX_UV]
    var indices = arrays[Mesh.ARRAY_INDEX]
    var center = Vector2(h.center_xz[0], h.center_xz[1])
    var tile = Vector2(h.tile_m[0], h.tile_m[1])
    var guard = h.safe_radius / cos(PI / 64)
    assert(points.size() == 1 + 20 * 64)
    assert(uv[0] == center / tile)
    var base_y = Vector3(0, h.floor_y - 0.004, 0).y
    assert(points[0].y == base_y)
    for i in 64:
        var a = 1 + i
        var b = 1 + (i + 1) % 64
        var c = a + 64
        var inner = Vector2(points[a].x, points[a].z)
        var outer = Vector2(points[c].x, points[c].z)
        assert(absf(inner.distance_to(center) - guard) < 0.001)
        assert(absf(outer.distance_to(center) - guard - 2.0) < 0.001)
        for k in [a, c]:
            assert(uv[k] == Vector2(points[k].x, points[k].z) / tile)
            assert(points[k].y == base_y)
        # Compare the radial derivatives on both sides of the fan's rim in metres.
        var left = (uv[a] - uv[0]) * tile / inner.distance_to(center)
        var right = (uv[c] - uv[a]) * tile / outer.distance_to(inner)
        assert(left.distance_to(right) < 0.002)
        assert(indices[3*i] == 0 and indices[3*i+1] == a and indices[3*i+2] == b)
        # Sample midway and just inside each side's apothem. Compare against
        # unwarped UVs with the same interpolation order for a bit-exact check.
        var next = Vector2(points[b].x, points[b].z)
        for w in [0.25, 0.4995]:
            var sample = center + (inner - center) * w + (next - center) * w
            assert(sample.distance_to(center) <= h.safe_radius)
            var actual = uv[0] + (uv[a] - uv[0]) * w + (uv[b] - uv[0]) * w
            var origin = center / tile
            var unwarped = origin + (inner / tile - origin) * w + (next / tile - origin) * w
            assert(actual.distance_to(unwarped) == 0.0)
            # Dividing after interpolation can round differently in float32.
            if tile == Vector2.ONE:
                assert(actual == sample / tile)
            else:
                assert(((actual - sample / tile) * tile).length() <= 0.0000005 * (center.length() + guard))
            assert(points[0].y + (points[a].y - base_y) * w + (points[b].y - base_y) * w == base_y)

func check_uvs_and_tangents(arrays):
    var uv = arrays[Mesh.ARRAY_TEX_UV]
    assert(uv == arrays[Mesh.ARRAY_TEX_UV2])
    var indices = arrays[Mesh.ARRAY_INDEX]
    assert(indices.size() == 2496 * 3)
    for i in range(0, indices.size(), 3):
        var a = uv[indices[i]]
        var b = uv[indices[i + 1]]
        var c = uv[indices[i + 2]]
        assert((b - a).cross(c - a) > 0.0)
    var normals = arrays[Mesh.ARRAY_NORMAL]
    var tangents = arrays[Mesh.ARRAY_TANGENT]
    assert(tangents.size() == 4 * arrays[Mesh.ARRAY_VERTEX].size())
    for i in normals.size():
        var j = 4 * i
        var t = Vector3(tangents[j], tangents[j + 1], tangents[j + 2])
        var w = tangents[j + 3]
        assert(t.is_finite() and is_finite(w) and absf(t.length() - 1.0) < 0.001)
        assert(absf(t.dot(normals[i])) < 0.001 and absf(absf(w) - 1.0) < 0.001)
'''


def test_terrain_fades_to_nonmetallic_meadow():
    shader = (TEMPLATES / "horizon.gd").read_text()
    assert "float conductor = 0.0;" in shader
    assert "conductor = mix(0.0, metallic * sampled_metallic, tex_w);" in shader
    assert "conductor *= mix(1.0" not in shader
