"""Regression tests for open-air scene binding and author prompts."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from scenon.create.author import (
    _anime_author_prompt,
    _compact_anchors,
    _grounded_context_lines,
    _sanitize_anime_lighting,
    _world_author_prompt,
)
from scenon.create.batch_author import OUTDOOR_FLOOR_MATERIAL_RULE, build_surgical_repair_prompt
from scenon.create.bind import STYLE_KEYS, _bind_prompt, lift_binding
from scenon.create.looks import lighting_defaults


def _observation(has_ceiling):
    return {
        "has_ceiling": has_ceiling,
        "ceiling_y": 2.75,
        "floor_bounds": [-3, 3, -2, 2],
        "wall_planes": {"west_x": {"coord": -2.1234}, "east_x": {"coord": float("inf")}},
        "key_views": [],
    }


def _binding(style):
    return {
        "style": style,
        "intent": "Recreate the scene",
        "objects": [],
        "walk_task": {"start_xz": [0, 0], "end_xz": [1, 0]},
    }


def _lighting(prompt):
    return json.JSONDecoder().raw_decode(prompt.split('"lighting": ', 1)[1])[0]


def _lift_binding(objects, relations=None, *, indoor=True, style="toon"):
    # A single unit-depth view with ten pixels per vertical metre.
    capture = SimpleNamespace(
        frames=[0], sizes=np.array([[4, 80]]), K=[np.diag([1., 10., 1.])], poses=[np.eye(4)],
        image=lambda i: np.zeros((80, 4, 3), np.uint8), depth=lambda i: np.ones((80, 4)),
        unproject=lambda i, uv, z: np.array([uv[0], uv[1] / 10, z]),
    )
    obs = dict(_observation(indoor), t_canon=np.eye(4), partition={}, camera_floor_path=[])
    return lift_binding(capture, obs, dict(objects=objects, relations=relations), forced_style=style)


def _lift_objects(objects, relations=None, *, indoor=True):
    binding = _lift_binding(objects, relations, indoor=indoor)
    return {obj["uid"]: obj for obj in binding["objects"]}


@pytest.mark.parametrize("uid,approx,low,top,height", [
    ("Shed", 2., 12, 25, 2.5), ("Table", .8, 5, 8, .8), ("Hedge", 1.5, 8, 18, 1.8),
    ("Stone", .1, 7, 8, .15), ("Tall", 5., 20, 70, 6.), ("WideSpan", .1, 1, 8, .7),
])
def test_floor_mount_restores_occluded_height_without_moving_observations(uid, approx, low, top, height):
    anchors = [dict(frame=0, u=1, v=v) for v in (low, top)]
    raw = dict(uid=uid, approx_size=[1, approx, 1], anchors=anchors)
    obj = _lift_objects([dict(raw, mount=" FLOOR ")])[uid]
    measured = _lift_objects([raw])[uid]
    assert obj["mount"] == "floor" and obj["base_y"] == 0.
    assert obj["span_xyz"] == [1., height, 1.]
    assert obj["anchor_xyz"] == measured["anchor_xyz"]
    assert obj["lifted_anchors"] == measured["lifted_anchors"]


@pytest.mark.parametrize("kind,fields,mount", [
    ("support", {"mount": "floor"}, "object"),
    ("attach", {"mount": "floor"}, "floor"),
    ("contact", {"mount": "floor"}, "floor"),
    ("attach", {}, "object"), ("contact", {}, "object"),
    ("attach", {"mount": "wall"}, "wall"),
])
def test_mount_precedence_uses_canonical_relation_endpoints(kind, fields, mount):
    objects = [dict(uid="Main body"), dict(uid="Side piece", anchors=[dict(frame=0, u=1, v=8)], **fields)]
    edge = dict(parent="Main body", child="Side piece", kind=kind, normal=[1, 0, 0])
    obj = _lift_objects(objects, [edge], indoor=False)["Side_piece"]
    assert obj["mount"] == mount
    assert obj["base_y"] == (0. if mount == "floor" else .8)


@pytest.mark.parametrize("indoor", [True, False])
@pytest.mark.parametrize("fields,expected", [
    ({}, None), ({"mount": ["floor"]}, None), ({"mount": "unknown"}, None),
    ({"mount": "wall"}, "wall"), ({"mount": "ceiling"}, "ceiling"), ({"mount": "object"}, "object"),
])
def test_independent_mounts_and_legacy_defaults(indoor, fields, expected):
    raw = dict(uid="Item", anchors=[dict(frame=0, u=1, v=9)], **fields)
    obj = _lift_objects([raw], indoor=indoor)["Item"]
    if expected is None and not indoor:
        expected = "floor"
    assert obj.get("mount") == expected
    assert ("mount" in obj) == (expected is not None)
    assert obj["base_y"] == (0. if expected == "floor" else .9)


def test_compact_anchors_only_include_declared_mounts():
    objects = [dict(uid="A", role="static", base_y=.7), dict(uid="B", role="editable", mount="floor", base_y=0.)]
    assert _compact_anchors(dict(objects=objects)) == objects
    assert '"mount": "floor|object|wall|ceiling"' in _bind_prompt(_observation(True), "", None)


def test_indoor_context_preserves_wall_and_ceiling_instructions():
    context = _grounded_context_lines(_observation(True), {})
    assert ('wall_planes: {"west_x": -2.123}. Align interior walls to these measured planes. '
            'Cut doorway or archway openings where cameras look through. Keep Floor spanning floor_bounds.') in context
    assert "has_ceiling: true (ceiling_y=2.75). Span Ceiling continuously" in context
    assert "close vertical soffits" in context
    assert "boundary_planes" not in context


def test_outdoor_context_uses_only_measured_exterior_boundaries():
    context = _grounded_context_lines(_observation(False), {})
    assert 'boundary_planes: {"west_x": -2.123}. Measured exterior vertical surfaces' in context
    assert "ONLY build exterior walls/facades clearly visible in keyframes" in context
    assert "leave open sides unobstructed" in context
    assert "has_ceiling: false (open-air outdoor space)" in context
    assert "Extend Floor >= 2.0 m past floor_bounds on open sides" in context
    assert "match the observed outdoor ground material" in context
    for phrase in ("wall_planes", "interior walls", "Span Ceiling", "soffits"):
        assert phrase not in context


def test_open_ground_without_planes_still_needs_ground_extension():
    context = _grounded_context_lines(dict(_observation(False), wall_planes={}), {})
    assert "boundary_planes" not in context
    assert "open-air outdoor space" in context
    assert "Extend Floor >= 2.0 m" in context


@pytest.mark.parametrize("flag", [None, 0, "false"])
def test_only_explicit_false_selects_outdoors(flag):
    obs = _observation(flag)
    assert "Align interior walls" in _grounded_context_lines(obs, {})
    assert "complete architectural enclosure" in _world_author_prompt(obs, _binding("lowpoly"))
    assert _lighting(_anime_author_prompt(obs, _binding("toon")))["lights"]
    del obs["has_ceiling"]
    assert "Align interior walls" in _grounded_context_lines(obs, {})


@pytest.mark.parametrize("author,style", [
    (_world_author_prompt, "lowpoly"), (_world_author_prompt, "voxel"),
    (_anime_author_prompt, "toon"), (_anime_author_prompt, "ink"),
    (_anime_author_prompt, "genshin"), (_anime_author_prompt, "endfield"),
])
def test_outdoor_architecture_is_open(author, style):
    prompt = author(_observation(False), _binding(style))
    requirement = prompt.split("Hard requirements:\n", 1)[1].split("\n2.", 1)[0]
    assert requirement.startswith("1. Open-air outdoor scene (NO indoor Ceiling, NO four-wall room box)")
    assert "continuous ground plane named Floor" in requirement
    assert "extended >= 2.0 m past floor_bounds on open sides" in requirement
    assert "visible in keyframes" in requirement
    if author is _world_author_prompt:
        assert "leave the sky open above" in requirement
        assert "WallNorth" not in requirement
    else:
        assert "use foliage, trees or open sky elsewhere" in requirement
    for phrase in ("complete architectural enclosure", "surrounding Walls", "interior walls", "Span Ceiling"):
        assert phrase not in prompt


@pytest.mark.parametrize("style", ["toon", "ink", "genshin", "endfield"])
def test_natural_floor_materials_only_for_explicit_outdoors(style):
    binding = _binding(style)
    prompt = _anime_author_prompt(_observation(False), binding)
    architecture = prompt.split("Hard requirements:\n", 1)[1].split("\n2.", 1)[0]
    assert "soil, dirt, gravel, grass, stone, paving" in architecture
    assert "use matte or foliage with pattern 0 on Floor" in architecture
    assert "NEVER use wood or pattern 1 on Floor unless a wooden deck or boardwalk is clearly visible in keyframes" in architecture
    assert "interior" not in prompt.lower() and "carpet" not in prompt.lower()
    for flag in (True, None, 0, "false"):
        indoor = _anime_author_prompt(_observation(flag), binding)
        assert "matte or foliage with pattern 0 on Floor" not in indoor
        assert "NEVER use wood or pattern 1 on Floor" not in indoor
        assert "boardwalk" not in indoor


@pytest.mark.parametrize("style", ["toon", "ink"])
def test_outdoor_daylight_has_no_ceiling_light(style):
    lighting = _lighting(_anime_author_prompt(_observation(False), _binding(style)))
    assert lighting == dict(lighting_defaults(style, prompt=True), sun_energy=1.15, ambient=.38,
                            background="bfe0ff", lights=[])
    sanitized = _sanitize_anime_lighting({"lighting": lighting}, style)
    assert sanitized["sun_energy"] == 1.15 and sanitized["ambient"] == .38
    for key in ("lights", "background", "sun", "sun_color", "ambient_color", "ink", "window_glow"):
        assert sanitized[key] == lighting[key]


@pytest.mark.parametrize("uid", ["Floor", "floorslab", "GROUND", "FloorLamp", "Walls"])
@pytest.mark.parametrize("flag", [False, True, None, 0, "false"])
def test_surgical_floor_guidance_matches_full_prompt_only_for_outdoor_ground(uid, flag):
    obs, binding = _observation(flag), _binding("toon")
    prompt = build_surgical_repair_prompt(obs, binding, {"groups": [{"uid": uid}]},
                                          f"Invalid part in {uid}", ["Tree", uid], compact_anchors_fn=_compact_anchors)
    assert OUTDOOR_FLOOR_MATERIAL_RULE in _anime_author_prompt(_observation(False), binding)
    assert prompt.count(OUTDOOR_FLOOR_MATERIAL_RULE) == int(flag is False and uid in ("Floor", "floorslab", "GROUND"))


@pytest.mark.parametrize("style", ["genshin", "endfield"])
def test_textured_lighting_keeps_style_defaults(style):
    obs = _observation(False)
    obs["wall_planes"] = {}
    prompt = _anime_author_prompt(obs, _binding(style))
    lighting = _lighting(prompt)
    assert lighting == dict(lighting_defaults(style, prompt=True), lights=[])
    assert "interior" not in prompt.lower() and "carpet" not in prompt.lower()
    assert "open-air" in prompt.lower() and "sky open above" in prompt.lower()


def test_indoor_enclosure_and_toon_light_are_unchanged():
    obs = _observation(True)
    toon = _anime_author_prompt(obs, _binding("toon"))
    world = _world_author_prompt(obs, _binding("lowpoly"))
    for prompt in (toon, world):
        assert "1. Build a complete architectural enclosure: Floor" in prompt
        assert "+ surrounding Walls (and Ceiling if has_ceiling=true" in prompt
        assert "Build extra openings, passages and trim" in prompt
        assert "Open-air" not in prompt
    assert "Floor, WallNorth, WallSouth, WallEast, WallWest" in world
    assert _lighting(toon) == dict(lighting_defaults("toon", prompt=True), lights=[
        dict(at=[0, 2.2, 0], color="fff1d6", energy=1.1, range=7., shadow=False, size=.4)
    ])


@pytest.mark.parametrize("style", [None, *STYLE_KEYS])
def test_indoor_binding_preserves_room_prompt(style):
    observation = _observation(True)
    prompt = _bind_prompt(observation, "Recreate the scene", style)
    lines = prompt.splitlines()
    assert "Room measurements (canonical metres, Y-up, floor y=0):" in lines
    assert "1. Identify EVERY object explicitly mentioned in the user intent PLUS 4 to 10 major real furniture/landmark objects visible across the keyframes (skip floor/walls/ceiling; those are architecture)." in lines
    del observation["has_ceiling"]
    assert _bind_prompt(observation, "Recreate the scene", style) == prompt


def test_outdoor_binding_includes_natural_landmarks():
    prompt = _bind_prompt(_observation(False), "Recreate the scene", None)
    lines = prompt.splitlines()
    assert "Scene measurements (canonical metres, Y-up, floor y=0):" in lines
    assert "Room measurements" not in prompt
    assert "1. Identify EVERY object explicitly mentioned in the user intent PLUS 4 to 10 major real furniture, architectural or natural landmark objects (trees, hedges, planters, rocks, flower clusters, tables, exterior facades) visible across the keyframes (skip ground/floor/interior walls/ceiling)." in lines
