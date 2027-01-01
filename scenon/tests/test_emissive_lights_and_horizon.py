"""Theme sun angles and native Godot checks for emissive lights and horizon shaders."""
from dataclasses import asdict
import shutil

import pytest

from scenon.core.json_io import write
from scenon.core.style_spec import load_style_spec
from scenon.core.styles import MOODS, runtime_profile
from scenon.create.looks import theme_lighting
from scenon.delivery.build import TEMPLATES, launch
from scenon.tests.test_genshin_delivery import godot
from scenon.tests.test_outdoor_horizon import HORIZON, _project
from scenon.tests.test_style_spec import _document


@pytest.mark.parametrize("sun,expected", [
    ([18, -52, 0], [-18., -52., 0.]),
    ([0, 40, 0], [-10., 40., 0.]),
    ([-85, 40, 0], [-85, 40, 0]),
    ([-33, 202, 0], [-33, 202, 0]),
    ([-6, 12, 3], [-6, 12, 3]),
    ([-5.99, 12, 3], [-10., 12., 3.]),
    ([90, 7, -8], [-75., 7., -8.]),
    ([-270, 0, 0], [-75., 0., 0.]),
    ([358, 10, 0], [-10., 10., 0.]),
    ([-180, 0, 0], [-75., 0., 0.]),
    ([180, 0, 0], [-75., 0., 0.]),
    ([-174, 12, 3], [-174, 12, 3]),
    ([-174.01, 12, 3], [-75., 12., 3.]),
])
def test_theme_sun_guard(tmp_path, sun, expected):
    theme = load_style_spec(_document(tmp_path, lighting={"sun": sun, "ambient": .32}))
    assert theme_lighting(theme) == {"sun": expected, "ambient": .32}
    assert theme.lighting["sun"] == tuple(sun)


def test_theme_without_sun(tmp_path):
    assert theme_lighting(load_style_spec(_document(tmp_path, lighting={"ambient": .32}))) == {"ambient": .32}


def _run(tmp_path, godot, style, script, **options):
    game = _project(tmp_path)
    profile = runtime_profile(style, mood_runtime=True)
    files = ["walk.gd", "ink.gd", "mood.gd", profile["surface_shader"][6:]]
    if profile["contour_shader"]:
        files.append(profile["contour_shader"][6:])
    if "outdoor_horizon" in options:
        files.append("horizon.gd")
    for name in files:
        shutil.copyfile(TEMPLATES / name, game / name)
    presets = {key: {k: v for k, v in asdict(mood).items() if v is not None}
               for key, mood in MOODS[style].items()}
    write(game / "world.json", dict(style=style, style_profile=profile, presets=presets, editable=[],
                                    views=[dict(eye=[0, 1.6, 2], at=[0, 1, 0])], **options))
    (game / "check.gd").write_text(_SETUP + script)
    assert launch(godot, game, "check", [], "CHECK PASS ") == style
    assert "WARNING:" not in (tmp_path / "check.log").read_text()


_SETUP = """extends SceneTree
var p
var stage

func _initialize():
    create_timer(5.).timeout.connect(func(): quit(1))
    check.call_deferred()

func setup():
    p = load("res://mood.gd").new()
    assert(p.headless)
    stage = Node3D.new()
    stage.name = "Atelier"
    p.add_child(stage)

func finish():
    print("CHECK PASS ", JSON.stringify(p.config.style))
    quit()
"""


@pytest.mark.parametrize("style", list(MOODS))
@pytest.mark.parametrize("count", [1, 10])
def test_emissive_fill_and_mood_cycle(tmp_path, godot, style, count):
    lights = [
        dict(at=[0, 2, 0], size=.2, energy=.8, color="ffd7aa", range=3.2, attenuation=1.3),
        dict(at=[-4, 2, 0], size=1.2, energy=.9, color="bbddff", range=4., attenuation=1.1),
    ]
    _run(tmp_path, godot, style, _LIGHTS, lights=lights, count=count)


_PROPS = """
func prop(uid, pos, span):
    var obj = Node3D.new()
    obj.name = uid
    obj.position = pos
    obj.set_meta("span", span)
    obj.set_meta("label", uid)
    stage.add_child(obj)
    return obj

func piece(obj, offset, side, color, family=7):
    var item = MeshInstance3D.new()
    item.mesh = BoxMesh.new()
    item.mesh.size = Vector3.ONE * side
    item.position = offset
    var mat = ShaderMaterial.new()
    mat.shader = load(p.profile.surface_shader)
    mat.set_shader_parameter("family", family)
    mat.set_shader_parameter("facet", color)
    item.set_surface_override_material(0, mat)
    obj.add_child(item)
    return mat

"""

_LIGHTS = _PROPS + """
func snapshot():
    var data = [p.sun.basis, p.sun.light_color, p.sun.light_energy, p.cam.environment.ambient_light_energy]
    for row in p.local_rig:
        var light = row[0]
        data.append([light, light.global_position, light.light_color, light.light_energy, light.omni_range,
                     light.omni_attenuation, light.light_size, light.shadow_enabled])
    return data

func check():
    setup()
    var pendant = prop("PendantLight", Vector3(0, 2, 0), Vector3.ONE)
    var bulb = piece(pendant, Vector3.ZERO, .8, Color(0, .5, .5))
    if not p.profile.textured:
        var item = pendant.get_child(0)
        var arrays = item.mesh.surface_get_arrays(0)
        var colors = PackedColorArray()
        colors.resize(arrays[Mesh.ARRAY_VERTEX].size())
        colors.fill(Color(0, .2, .2))
        arrays[Mesh.ARRAY_COLOR] = colors
        item.mesh = ArrayMesh.new()
        item.mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arrays)
        bulb.set_shader_parameter("facet", Color.WHITE)
        bulb.set_shader_parameter("has_color", true)
        item.set_surface_override_material(0, bulb)
    var window = prop("Window", Vector3(-4, 2, 0), Vector3.ONE)
    piece(window, Vector3.ZERO, .8, Color.RED)
    var count = int(p.config.count)
    for i in count:
        var obj = prop("NeonTotem%d" % i, Vector3(4 + i * 4, 1, 0), Vector3(1, 3, 1))
        var side = .25 + .04 * i
        piece(obj, Vector3(0, -.9, 0), .9, Color.GREEN, 0)
        for y in [.3, 1.1]:
            var mat = piece(obj, Vector3(.1, y, 0), side, Color.MAGENTA)
            if p.profile.textured:
                mat.set_shader_parameter("emission_factor", Vector3(4, 0, 1))
    if count == 1:
        # This small source is covered by the larger totem's fill only after synthesis.
        var lantern = prop("StoneLantern", Vector3(5.5, 1.7, 0), Vector3.ONE)
        piece(lantern, Vector3.ZERO, .1, Color.BLACK)
        # Center is 1.6 m from the authored light, but bounds are only 1.1 m away.
        var trim = prop("Trim", Vector3(1.6, 2, 0), Vector3.ONE)
        piece(trim, Vector3.ZERO, .1, Color.RED)
    root.add_child(p)
    assert(p.emitters.is_empty())
    var rig = p.local_rig
    assert(rig.size() == 2 + mini(6, count))
    assert(p.find_children("*", "OmniLight3D", false, false).size() == rig.size())
    for i in 2:
        assert(rig[i][0].position == p.vec(p.config.lights[i].at))
    assert(rig[0][2] == "practical" and rig[1][2] == "window")
    assert(rig[0][0].light_color.is_equal_approx(Color("ffd7aa").lerp(Color.CYAN, .5)))
    assert(rig[1][0].light_color == Color("bbddff"))
    for i in rig.size() - 2:
        var row = rig[i + 2]
        var light = row[0]
        var expected = Vector3(4.1 + (count - 1 - i) * 4, 1.7, 0)
        assert(light is OmniLight3D and light.global_position.is_equal_approx(expected))
        assert(row[2] == "practical" and is_equal_approx(row[1], .65))
        assert(row[3] == 4.5 and is_equal_approx(row[4], 1.15))
        assert(is_equal_approx(light.light_size, .35) and not light.shadow_enabled)
        var hue = Color(1, 0, .25).linear_to_srgb() if p.profile.textured else Color.MAGENTA
        if p.profile.key == "genshin":
            hue = Color(1, 0, 2.85 / 5.85).linear_to_srgb()
        assert(light.light_color.is_equal_approx(hue))
    var day = snapshot()
    for key in ["day", "golden", "night", "golden", "night", "day"]:
        p.apply_mood(key)
        var total = 0.
        for row in rig:
            var light = row[0]
            assert(light.light_energy > 0. and light.light_energy <= 1.40001)
            total += light.light_energy
            var night = key == "night" and row[2] == "practical"
            assert(is_equal_approx(light.omni_range, minf(row[3] * 1.25, maxf(row[3], 5.8)) if night else row[3]))
            assert(is_equal_approx(light.omni_attenuation, minf(row[4], 1.12) if night else row[4]))
            assert(light.light_color == row[5])
        assert(total <= 3.20001)
        if count == 1:
            assert(is_equal_approx(rig[2][0].light_energy, .65 * p.config.presets[key].practical))
        else:
            assert(is_equal_approx(total, 3.2))
        if key == "day": assert(snapshot() == day)
    finish()
"""


def test_exact_light_exclusion_radius_for_authored_and_synthesized_lights(tmp_path, godot):
    lights = [dict(at=[0, 2, 0], size=.2, energy=.8, color="ffffff", range=3.2, attenuation=1.3)]
    _run(tmp_path, godot, "toon", _PROPS + """
func check():
    setup()
    var primary = prop("Primary", Vector3(0, 2, 5), Vector3.ONE)
    piece(primary, Vector3.ZERO, .8, Color.WHITE)
    # Each unit box starts exactly 1.2 m from the corresponding light.
    for z in [0, 5]:
        var covered = prop("Covered%d" % z, Vector3(1.7, 2, z), Vector3.ONE)
        piece(covered, Vector3.ZERO, .2, Color.RED)
    var outside = prop("Outside", Vector3(-1.701, 2, 0), Vector3.ONE)
    piece(outside, Vector3.ZERO, .1, Color.BLUE)
    root.add_child(p)
    assert(p.luminous_sources.size() == 4)
    assert(p.local_rig.size() == 3)
    assert(p.local_rig[1][0].global_position == primary.global_position)
    assert(p.local_rig[2][0].global_position == outside.global_position)
    finish()
""", lights=lights)


def test_neutral_practical_preserves_soft_reach_and_peak_budget(tmp_path, godot):
    lights = [dict(at=[0, 2, 0], size=.2, energy=1.4, color="ffeedd", range=7., attenuation=.8)]
    _run(tmp_path, godot, "genshin", _PROPS + """
func check():
    setup()
    var obj = prop("Fire", Vector3(0, 2, 0), Vector3.ONE)
    piece(obj, Vector3.ZERO, 1., Color.WHITE)
    root.add_child(p)
    assert(p.luminous_sources[0].color.is_equal_approx(Color.WHITE))
    assert(p.local_rig.size() == 1 and p.local_rig[0][2] == "practical")
    for key in ["day", "golden", "night", "day"]:
        p.apply_mood(key)
        var light = p.local_rig[0][0]
        assert(is_equal_approx(light.light_energy, 1.4))
        assert(light.light_color == Color("ffeedd"))
        assert(light.omni_range == 7. and is_equal_approx(light.omni_attenuation, .8))
    finish()
""", lights=lights)


@pytest.mark.parametrize("style", ["genshin", "toon", "endfield"])
def test_horizon_shaders_across_moods(tmp_path, godot, style):
    _run(tmp_path, godot, style, _HORIZON, outdoor_horizon=HORIZON)


_HORIZON = """
func check():
    setup()
    root.add_child(p)
    var env = p.cam.environment
    var sky = env.sky.sky_material
    var terrain = p.get_node("OutdoorHorizonBasin").material_override
    var colors = []
    for key in ["day", "golden", "night", "day"]:
        p.apply_mood(key)
        # Force Godot's shader parser to run even with the dummy rendering driver.
        assert(sky.shader.get_mode() == Shader.MODE_SKY)
        assert(terrain.shader.get_mode() == Shader.MODE_SPATIAL)
        assert(sky.shader.get_shader_uniform_list().size() >= 6)
        assert(terrain.shader.get_shader_uniform_list().size() >= 10)
        assert("smoothstep(-0.045, 0.008, dir.y)" in sky.shader.code)
        assert("horizon_mist, 0.72" in terrain.shader.code)
        assert("horizon_mist * 0.42, rim_glow * 0.55" in terrain.shader.code)
        assert(terrain.get_shader_parameter("horizon_mist") == sky.sky_horizon_color)
        assert(env.fog_light_color == sky.sky_horizon_color)
        colors.append(env.fog_light_color)
    assert(colors[0] == colors[3] and colors[0] != colors[1] and colors[1] != colors[2])
    finish()
"""


@pytest.mark.parametrize("style", ["toon", "ink", "genshin", "endfield"])
def test_zero_radiance_never_generates_a_fill(tmp_path, godot, style):
    _run(tmp_path, godot, style, _PROPS + """
func check():
    setup()
    var obj = prop("DisabledLamp", Vector3.ZERO, Vector3.ONE)
    var mat = piece(obj, Vector3.ZERO, 1., Color.BLACK)
    if p.profile.textured:
        mat.set_shader_parameter("emission_factor", Vector3.ZERO)
    root.add_child(p)
    assert(p.luminous_sources.is_empty() and p.local_rig.is_empty())
    finish()
""")


def test_generated_light_follows_local_offset_and_layout_history(tmp_path, godot):
    _run(tmp_path, godot, "genshin", _PROPS + """
func check():
    setup()
    var obj = prop("Lamp", Vector3(1, 1, 1), Vector3(5, 1, 1))
    var offset = Vector3(2, 0, 0)
    piece(obj, offset, .2, Color.GREEN)
    p.config.editable = ["Lamp"]
    root.add_child(p)
    var light = p.local_rig[0][0]
    assert(light.get_meta("source_uid") == "Lamp")
    assert(light.get_meta("source_offset").is_equal_approx(offset))
    var start = light.global_position
    p.choose(obj)
    p.change(Vector3.BACK, PI / 2)
    var end = obj.to_global(offset)
    assert(light.global_position.is_equal_approx(end) and start != end)
    assert(p.store_layout("res://moved.json"))
    p.reverse(p.undo, p.redo)
    assert(light.global_position.is_equal_approx(start))
    p.reverse(p.redo, p.undo)
    assert(light.global_position.is_equal_approx(end))
    p.change(Vector3.UP)
    assert(p.open_layout("res://moved.json"))
    assert(light.global_position.is_equal_approx(end))
    finish()
""")
