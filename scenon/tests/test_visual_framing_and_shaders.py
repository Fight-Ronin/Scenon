"""Tests for Scenon 9.1: subject-bounded outdoor overview views, macro anti-tiling, and night window glow."""
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh as tm

from scenon.core.scene import Scene
from scenon.create.clearance import _select_free_orbit_views
from scenon.tests.test_emissive_lights_and_horizon import _run, godot  # noqa: F401

TEMPLATES = Path(__file__).resolve().parents[1] / "delivery/templates"


def _box_instance(uid, size, center):
    mesh = tm.creation.box(size).apply_translation(center)
    return SimpleNamespace(
        uid=uid,
        collision=True,
        parts={"body": SimpleNamespace(mesh=mesh, material={})},
        mesh_transform=np.eye(4),
        world_mesh=lambda m=mesh: m.copy(),
    )


def test_outdoor_free_orbit_frames_subject_cluster_not_extended_floor():
    """On a wide outdoor apron, overview cameras stay near the subject cluster instead of the 60m floor edge."""
    scene = Scene({
        "Floor": _box_instance("Floor", [60.0, 0.2, 60.0], [0.0, -0.1, 0.0]),
        "Sculpture": _box_instance("Sculpture", [2.0, 2.2, 2.0], [1.0, 1.1, 0.5]),
        "Bench": _box_instance("Bench", [1.6, 0.8, 0.6], [3.5, 0.4, 2.0]),
        "CampusWall": _box_instance("CampusWall", [4.0, 3.0, 0.4], [-3.0, 1.5, -2.5]),
    })
    obs = {"has_ceiling": False, "ceiling_y": 6.0, "key_views": [{"eye": [0.0, 1.7, 5.0]}]}
    views, opposing = _select_free_orbit_views(scene, obs)
    assert opposing and len(views) == 2
    for view in views:
        dist = math.hypot(view["eye"][0] - view["at"][0], view["eye"][2] - view["at"][2])
        assert 2.5 <= dist <= 18.0, f"Expected subject-bounded overview distance, got {dist:.2f}m"


@pytest.mark.parametrize("floor_span,center_xz,size,eye_y", [
    (60.0, (0.0, 0.0), (1.0, 4.0, 1.0), None),
    (14.0, (0.0, 0.0), (1.0, 4.0, 1.0), None),
    (14.0, (2.0, 2.0), (1.0, 4.0, 1.0), None),
    (14.0, (1.75, -0.25), (5.0, 4.0, 1.0), None),
    (8.0, (0.0, 0.0), (1.0, 4.0, 1.0), 4.0),
])
def test_outdoor_free_orbit_tall_monument_fits_inside_vertical_fov(floor_span, center_xz, size, eye_y):
    """Tall monuments (centered, off-center, wide, or eye-level) keep all 4 top corners inside the 60-deg frustum."""
    cx, cz = center_xz
    sx, sy, sz = size
    scene = Scene({
        "Floor": _box_instance("Floor", [floor_span, 0.2, floor_span], [0.0, -0.1, 0.0]),
        "Monument": _box_instance("Monument", list(size), [cx, sy * 0.5, cz]),
    })
    obs = {"has_ceiling": False, "ceiling_y": 6.0}
    if eye_y is not None:
        obs["key_views"] = [{"eye": [0.0, eye_y, 3.0]}]
    views, opposing = _select_free_orbit_views(scene, obs)
    assert opposing and len(views) == 2
    tan_half = math.tan(math.radians(30.0))
    top_corners = [(cx + dx, sy, cz + dz) for dx in (-sx * 0.5, sx * 0.5) for dz in (-sz * 0.5, sz * 0.5)]
    for view in views:
        eye = np.asarray(view["eye"], dtype=float)
        aim = np.asarray(view["at"], dtype=float)
        fwd = aim - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 1.0, 0.0])
        cam_up = np.cross(right / np.linalg.norm(right), fwd)
        for corner in top_corners:
            rel = np.asarray(corner, dtype=float) - eye
            depth = float(np.dot(rel, fwd))
            up_proj = float(np.dot(rel, cam_up))
            assert depth > 0.0 and up_proj < depth * tan_half, (
                f"Top corner {corner} projected to {math.degrees(math.atan2(up_proj, depth)):.2f} deg >= 30 deg"
            )


def test_indoor_free_orbit_unchanged_by_outdoor_framing():
    """Indoor rooms (has_ceiling=True or omitted) continue using full room floor bounds."""
    scene = Scene({
        "Floor": _box_instance("Floor", [12.0, 0.2, 12.0], [0.0, -0.1, 0.0]),
        "Table": _box_instance("Table", [1.2, 0.8, 1.2], [0.0, 0.4, 0.0]),
    })
    views_indoor, opposing = _select_free_orbit_views(scene, {"has_ceiling": True, "ceiling_y": 3.0})
    views_legacy, _ = _select_free_orbit_views(scene, {"ceiling_y": 3.0})
    assert opposing and len(views_indoor) == 2
    assert views_indoor == views_legacy
    dist = math.hypot(views_indoor[0]["eye"][0], views_indoor[0]["eye"][2])
    assert dist > 4.5


def test_outdoor_free_orbit_actually_exercises_full_floor_fallback():
    """When every tight-box corner lies inside an unsupported cutout, fallback finds clear views on the outer floor."""
    tiles = []
    for x in (-16.0, 16.0):
        tiles.append(tm.creation.box([8.0, 0.2, 40.0]).apply_translation([x, -0.1, 0.0]))
    for z in (-16.0, 16.0):
        tiles.append(tm.creation.box([24.0, 0.2, 8.0]).apply_translation([0.0, -0.1, z]))
    ring_floor = tm.util.concatenate(tiles)
    scene = Scene({
        "Floor": SimpleNamespace(
            uid="Floor", collision=True, parts={"body": SimpleNamespace(mesh=ring_floor, material={})},
            mesh_transform=np.eye(4), world_mesh=lambda m=ring_floor: m.copy(),
        ),
        "Sculpture": _box_instance("Sculpture", [1.0, 1.5, 1.0], [0.0, 0.75, 0.0]),
    })
    views, opposing = _select_free_orbit_views(scene, {"has_ceiling": False, "ceiling_y": 5.0})
    assert opposing and len(views) == 2
    for view in views:
        assert max(abs(view["eye"][0]), abs(view["eye"][2])) >= 12.0


def test_outdoor_offcenter_arch_enclosure_enforces_real_opposing_angle():
    """Recognized architectural UIDs (WallNorth/WallSouth) off-center must yield genuinely separated views (>= 45 deg)."""
    scene = Scene({
        "Floor": _box_instance("Floor", [30.0, 0.2, 30.0], [0.0, -0.1, 0.0]),
        "WallNorth": _box_instance("WallNorth", [3.0, 3.0, 0.3], [8.0, 1.5, 6.5]),
        "WallSouth": _box_instance("WallSouth", [3.0, 3.0, 0.3], [8.0, 1.5, 9.5]),
    })
    views, opposing = _select_free_orbit_views(scene, {"has_ceiling": False, "ceiling_y": 5.0})
    assert opposing and len(views) == 2
    a = math.atan2(views[0]["eye"][2] - views[0]["at"][2], views[0]["eye"][0] - views[0]["at"][0])
    b = math.atan2(views[1]["eye"][2] - views[1]["at"][2], views[1]["eye"][0] - views[1]["at"][0])
    assert abs(math.remainder(a - b, math.tau)) >= math.pi / 4 - 1e-6


@pytest.mark.parametrize("shader_name", ["genshin_stylized.gdshader", "endfield_pbr.gdshader"])
def test_textured_shaders_match_horizon_macro_and_normal_matrix(shader_name):
    source = (TEMPLATES / shader_name).read_text(encoding="utf-8")
    horizon = (TEMPLATES / "horizon.gd").read_text(encoding="utf-8")
    assert "uniform float macro_variation = 0.0;" in source
    assert "uniform float night_window_glow = 0.0;" in source
    assert "MODEL_NORMAL_MATRIX * NORMAL;" in source
    assert "vec3 wn = normalize(world_nrm);" in source
    assert "f * f * f * (f * (f * 6.0 - 15.0) + 10.0)" in source
    assert "mix(0.38, 0.68, patch_t)" in source and "mix(0.38, 0.68, floor_t)" in horizon
    assert "vec3(0.82, 0.91, 0.85), vec3(1.15, 1.09, 0.88)" in source
    assert "vec3(0.82, 0.91, 0.85), vec3(1.15, 1.09, 0.88)" in horizon
    assert "uniform float floor_macro_w = 0.0;" in horizon
    assert "vec3 pigment = mix(base_meadow * floor_tint, painted, macro_w);" in horizon


def test_mood_activates_macro_variation_and_baked_rotated_vertical_windows_only(tmp_path, godot):
    """Godot check: accepts baked-vertex rotated & node-rotated vertical locked panes; rejects cubes/cabinets/tilted/unlocked."""
    from dataclasses import asdict
    import shutil
    from scenon.core.json_io import write
    from scenon.core.styles import MOODS, runtime_profile
    from scenon.delivery.build import launch
    from scenon.tests.test_emissive_lights_and_horizon import _SETUP
    from scenon.tests.test_outdoor_horizon import HORIZON, _project

    script = """
func make_obj(uid, pos, sz, fam, shader, rot_deg=Vector3.ZERO, bake_yaw_deg=0.0):
    var obj = Node3D.new()
    obj.name = uid
    obj.position = pos
    obj.rotation_degrees = rot_deg
    obj.set_meta("span", sz)
    stage.add_child(obj)
    var src = BoxMesh.new()
    src.size = sz
    var mesh: Mesh = src
    if absf(bake_yaw_deg) > 1e-4:
        var arr = src.surface_get_arrays(0)
        var verts: PackedVector3Array = arr[Mesh.ARRAY_VERTEX]
        var b = Basis(Vector3.UP, deg_to_rad(bake_yaw_deg))
        for k in verts.size():
            verts[k] = b * verts[k]
        arr[Mesh.ARRAY_VERTEX] = verts
        var baked = ArrayMesh.new()
        baked.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
        mesh = baked
    var inst = MeshInstance3D.new()
    inst.mesh = mesh
    var mat = ShaderMaterial.new()
    mat.shader = shader
    mat.set_shader_parameter("family", fam)
    mat.set_shader_parameter("facet", Color.WHITE)
    mat.set_shader_parameter("emission_factor", Vector3.ZERO)
    inst.set_surface_override_material(0, mat)
    obj.add_child(inst)
    return mat

func check():
    setup()
    var shader = load("res://genshin_stylized.gdshader")
    assert(shader.get_mode() == Shader.MODE_SPATIAL)
    var lawn = make_obj("Floor", Vector3(0, -0.1, 0), Vector3(24.0, 0.2, 24.0), 5, shader)
    var plaster_wall = make_obj("Facade", Vector3(0, 2.0, -5.0), Vector3(8.0, 4.0, 0.3), 0, shader)
    var small_prop = make_obj("SmallCrate", Vector3(1.0, 0.3, 1.0), Vector3(0.6, 0.6, 0.6), 0, shader)
    var window_pane = make_obj("BuildingWindow", Vector3(0, 1.6, -4.8), Vector3(1.4, 1.8, 0.08), 6, shader)
    var baked_ribbon = make_obj("BakedRibbonWindow", Vector3(4, 1.8, -4.8), Vector3(3.2, 0.9, 0.08), 6, shader, Vector3.ZERO, 35.0)
    var glass_table = make_obj("GlassTable", Vector3(2.0, 0.45, 2.0), Vector3(1.2, 0.04, 0.7), 6, shader)
    var tilted_table = make_obj("TiltedTable", Vector3(3.0, 1.0, 2.0), Vector3(1.2, 0.04, 0.9), 6, shader, Vector3(30, 0, 0))
    var glass_cube = make_obj("GlassCube", Vector3(-3.0, 1.0, 2.0), Vector3(1.0, 1.0, 1.0), 6, shader)
    var glass_cabinet = make_obj("DisplayCabinet", Vector3(-4.5, 1.0, 2.0), Vector3(1.0, 1.8, 0.5), 6, shader)
    var unlocked_glass = make_obj("UnlockedPane", Vector3(-1.0, 1.6, 2.0), Vector3(1.2, 1.8, 0.06), 6, shader)
    var editable_glass = make_obj("EditablePartition", Vector3(-2.0, 1.2, 2.0), Vector3(1.2, 1.8, 0.06), 6, shader)
    root.add_child(p)
    assert(is_equal_approx(lawn.get_shader_parameter("macro_variation"), 1.0))
    assert(is_equal_approx(plaster_wall.get_shader_parameter("macro_variation"), 0.55))
    assert(small_prop.get_shader_parameter("macro_variation") == null)
    var basin = p.get_node("OutdoorHorizonBasin")
    assert(is_equal_approx(basin.material_override.get_shader_parameter("floor_macro_w"), 1.0))
    assert(p.window_panes.size() == 2 and window_pane in p.window_panes and baked_ribbon in p.window_panes)
    assert(is_equal_approx(window_pane.get_shader_parameter("night_window_glow"), 0.0))
    p.apply_mood("golden")
    assert(is_equal_approx(window_pane.get_shader_parameter("night_window_glow"), 0.28))
    p.apply_mood("night")
    assert(is_equal_approx(window_pane.get_shader_parameter("night_window_glow"), 0.85))
    assert(is_equal_approx(baked_ribbon.get_shader_parameter("night_window_glow"), 0.85))
    for rejected in [glass_table, tilted_table, glass_cube, glass_cabinet, unlocked_glass, editable_glass]:
        assert(rejected.get_shader_parameter("night_window_glow") == null)
    p.apply_mood("day")
    assert(is_equal_approx(window_pane.get_shader_parameter("night_window_glow"), 0.0))
    finish()
"""
    game = _project(tmp_path)
    profile = runtime_profile("genshin", mood_runtime=True)
    for name in ("walk.gd", "ink.gd", "mood.gd", "horizon.gd", "genshin_stylized.gdshader", "genshin_contour.gdshader"):
        shutil.copyfile(TEMPLATES / name, game / name)
    presets = {key: {k: v for k, v in asdict(mood).items() if v is not None}
               for key, mood in MOODS["genshin"].items()}
    write(game / "world.json", dict(
        style="genshin", style_profile=profile, presets=presets, outdoor_horizon=HORIZON,
        locked=["Floor", "Facade", "BuildingWindow", "BakedRibbonWindow",
                "GlassTable", "TiltedTable", "GlassCube", "DisplayCabinet"],
        editable=["EditablePartition"], views=[dict(eye=[0, 1.6, 2], at=[0, 1, 0])],
    ))
    (game / "check.gd").write_text(_SETUP + script)
    assert launch(godot, game, "check", [], "CHECK PASS ") == "genshin"
    assert "WARNING:" not in (tmp_path / "check.log").read_text()


@pytest.mark.parametrize("style,shader_file", [
    ("genshin", "genshin_stylized.gdshader"),
    ("endfield", "endfield_pbr.gdshader"),
    ("toon", "atelier.gdshader"),
])
def test_all_updated_shaders_parse_cleanly_in_godot(tmp_path, godot, style, shader_file):
    script = f"""
func check():
    setup()
    root.add_child(p)
    var shader = load("res://{shader_file}")
    assert(shader.get_mode() == Shader.MODE_SPATIAL)
    finish()
"""
    _run(tmp_path, godot, style, script)
