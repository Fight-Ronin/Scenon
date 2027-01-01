"""Stage 3 patching, component packing and deterministic parallel authoring."""
from copy import deepcopy
import json
import math
from threading import Barrier, Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import trimesh

from scenon.core.collision import intersects
from scenon.core.glb import array, embedded_image, load_glb
from scenon.core.placement import _surface
from scenon.core.style_spec import load_style_spec
from scenon.create import author, batch_author
from scenon.create.batch_author import (
    author_anime_parallel,
    build_surgical_repair_prompt,
    extract_failing_uids,
    merge_batch_specs,
    merge_repaired_spec,
    partition_object_batches,
    partition_repair_components,
    sanitize_material_id,
    sanitize_spec_materials,
    seat_shallow_floor_dips,
)
from scenon.creation.restyle import translate_spec
from scenon.style.packs import PACKS, active_style_spec, get_pack


def _observation():
    return dict(floor_bounds=[-3, 3, -2, 2], ceiling_y=2.75, has_ceiling=False, key_views=[])


def _binding(count=10, style="toon"):
    return dict(style=style, intent="Keep the garden path clear", mood={"palette_hex": ["#cdfabc"]},
                walk_task=dict(start_xz=[-2, 0], end_xz=[2, 0]),
                objects=[dict(uid=f"Prop{i}", role="static", notes=f"detail-{i}",
                              anchor_xyz=[i / 4, .1, 1], span_xyz=[.2, .2, .2]) for i in range(count)])


def _group(uid, **kw):
    return dict(uid=uid, parts=[dict(op="box", size=[.2] * 3)], **kw)


def _uids(spec):
    return [g["uid"] for g in spec["groups"]]


def _payload(prompt, marker):
    return json.JSONDecoder().raw_decode(prompt.split(marker, 1)[1].lstrip())[0]


def _assigned_uids(prompt):
    marker = "Assigned anchors:" if "Assigned anchors:" in prompt else "anchor_xyz / base_y):"
    return [o["uid"] for o in _payload(prompt, marker)]


@pytest.mark.parametrize("style,family,uid,material_id", [
    ("genshin", "wood", "Table", "oak_planks"),
    ("endfield", "metal", "Rail", "brushed_titanium"),
    ("endfield", "fabric", "Sofa", "technical_polymer"),
])
def test_sanitize_material_id_preserves_pack_overrides(style, family, uid, material_id):
    assert sanitize_material_id(material_id, family, style, uid) == material_id


@pytest.mark.parametrize("style,family,material_id", [
    ("genshin", "wood", None),
    ("genshin", "foliage", "sunlit_meadow"),
    ("genshin", "wood", 123),
    ("genshin", "wood", ["oak_planks"]),
    ("endfield", "metal", {}),
    ("genshin", "matte", "oak_planks"),
    ("endfield", "fabric", "technical_polymer"),
    ("toon", "wood", "oak_planks"),
    ("ink", "wood", "oak_planks"),
])
def test_sanitize_material_id_drops_invalid_overrides(style, family, material_id):
    assert sanitize_material_id(material_id, family, style, "Prop") is None


def test_sanitize_spec_materials_preserves_shared_override_without_mutation():
    group = _group("Red Sofa")
    group["parts"][0].update(family="FABRIC", material_id="technical_polymer")
    spec = dict(groups=[group], lighting={"lights": []})
    original = deepcopy(spec)
    cleaned = sanitize_spec_materials(spec, "endfield")
    assert cleaned == spec == original
    cleaned["groups"][0]["parts"][0]["size"][0] = 1
    cleaned["lighting"]["lights"].append({})
    assert spec == original


@pytest.mark.parametrize("spec", [None, [], 42, "text", True])
def test_sanitize_spec_materials_passes_through_non_dicts(spec):
    assert sanitize_spec_materials(spec, "genshin") is spec


@pytest.mark.parametrize("style,uid,authored,baked,translated", [
    ("endfield", "Sofa" + "1" * 36 + " Curtain", dict(family="FABRIC", material_id="technical_polymer"),
     ("technical_polymer", "leather"),
     dict(family="fabric", material_id="linen_fabric", color="#cdfabc",
          _compile_family={"style": "endfield", "family": "fabric"})),
    ("endfield", "Prop" + "1" * 36 + " Sofa", dict(family="FABRIC", material_id="technical_polymer"),
     ("carbon_weave", "fabric"), dict(family="fabric", material_id="linen_fabric", color="#cdfabc")),
    ("genshin", "Prop" + "1" * 36 + " Floor", dict(family="wood", material_id="sunlit_meadow"),
     ("painted_wood", "wood"), dict(family="wood", material_id="anodized_slate")),
    ("genshin", "Prop" + "1" * 36 + " Floor", dict(family="wood"),
     ("painted_wood", "wood"), dict(family="wood", material_id="anodized_slate")),
    ("endfield", "Art" + "1" * 37 + " Fixture", dict(family="matte"),
     (None, "unlit"), dict(family="unlit", _compile_family={"style": "endfield", "family": "matte"})),
])
def test_saved_material_matches_bake_for_both_uids(tmp_path, monkeypatch, style, uid, authored, baked, translated):
    monkeypatch.setattr(batch_author, "author_images", lambda *_: [])
    binding = _binding(1, style)
    binding["objects"][0].update(uid=uid, material=authored["family"].lower())
    group = _group(uid)
    group["parts"][0].update(authored)
    spec = dict(groups=[group])
    original = author.compile_anime_spec(spec, tmp_path / "original", binding, style)
    runner = Mock(return_value=json.dumps(spec))
    folder, _ = author.author_and_compile(_observation(), binding, tmp_path, runner=runner, max_repairs=0)

    meta = json.loads((folder / "world.json").read_text())
    assert meta["parts"] == original["parts"]
    doc, binary = load_glb(folder / "world.glb")
    part, = meta["parts"].values()
    material, = doc["materials"]
    for record in (part, material["extras"]):
        assert (record["material_id"], record["family"]) == baked
    pack = PACKS[style]
    key, family = baked
    assert {im["name"]: embedded_image(doc, binary, i) for i, im in enumerate(doc.get("images", []))} == {
        f"{key}_{role}": data for role, data in (pack.bake(key) if key else {}).items()}

    saved = json.loads((tmp_path / "stage3_spec.json").read_text())
    saved_group, = saved["groups"]
    assert saved_group["uid"] == uid
    saved_part, = saved_group["parts"]
    saved_family = authored["family"] if authored["family"].lower() == family else family
    expected = dict(op="box", size=[.2] * 3, family=saved_family)
    if authored["family"].lower() != family:
        expected["_compile_family"] = {"style": style, "family": authored["family"].lower()}
    if key is not None:
        expected["material_id"] = key
    if key != authored.get("material_id") or (key is None and family != authored["family"].lower()):
        expected["_translated_material"] = dict(style=style, family=family, material_id=key,
                                                source_family=authored["family"].lower())
    assert saved_part == expected
    assert sanitize_spec_materials(saved, style) == saved
    for role in (author.sanitize_uid(uid), uid):
        assert pack.resolve(saved_part.get("material_id"), saved_part["family"].lower(), role) == key

    target = "genshin" if style == "endfield" else "endfield"

    def expected_spec(**fields):
        part = dict(op="box", size=[.2] * 3, **fields)
        return dict(groups=[dict(uid=uid, pattern=0, parts=[part])], lighting=author._sanitize_anime_lighting({}, style))

    if "_translated_material" in expected:
        translated = dict(translated, _translated_material=dict(
            style=target, family=translated["family"], material_id=translated.get("material_id"),
            source_family=authored["family"].lower()))
    if target == "genshin":
        translated["_translated_color"] = dict(style=target, color=translated.get("color"),
                                               source_color=saved_part.get("color"))
    assert translate_spec(saved, style, target, binding) == expected_spec(**translated)
    if key == "technical_polymer":
        # Without fabric evidence, TO_GENSHIN keeps scalar leather.
        unbound = translate_spec(saved, style, target, _binding(0))
        assert unbound == expected_spec(family="leather", color="#cdfabc",
                                        _translated_color=dict(style="genshin", color="#cdfabc", source_color=None),
                                        _explicit_scalar={"style": "genshin", "family": "leather"},
                                        _compile_family={"style": "endfield", "family": "fabric"})


def _compile_endfield_parts(source, folder, binding, uid, expected, bounds):
    meta = author.compile_anime_spec(source, folder, binding, "endfield")
    doc, binary = load_glb(folder / "world.glb")
    assigned = {}
    parent, = (node for node in doc["nodes"] if node["name"] == uid)
    for index in parent["children"]:
        node = doc["nodes"][index]
        mesh = doc["meshes"][node["mesh"]]
        primitive, = mesh["primitives"]
        material = doc["materials"][primitive["material"]]
        assert node["name"] == mesh["name"] == material["name"]
        assigned[node["name"]] = material["extras"]["material_id"]
        y = array(doc, binary, primitive["attributes"]["POSITION"])[:, 1] + parent["translation"][1]
        assert (y.min(), y.max()) == pytest.approx(bounds[node["name"]], abs=1e-6)
    assert assigned == expected
    assert list(meta["parts"]) == list(expected)
    assert {name: part["material_id"] for name, part in meta["parts"].items()} == expected
    return (folder / "world.glb").read_bytes(), (folder / "world.json").read_bytes()


def test_endfield_recompile_preserves_named_materials(tmp_path):
    raw_uid = "Floor" + "1" * 35 + " Fixture"
    uid = author.sanitize_uid(raw_uid)
    binding = _binding(0, "endfield")
    parts = [
        dict(op="box", at=[0, .1, 0], size=[.2] * 3, family="matte", material_id="modular_panel"),
        dict(op="box", at=[0, .3, 0], size=[.2] * 3, family="metal", material_id="brushed_titanium"),
        dict(op="box", at=[0, .5, 0], size=[.2] * 3, family="matte", material_id="ribbed_deck"),
    ]
    spec = dict(groups=[dict(uid=raw_uid, parts=parts)])
    expected = {f"{uid}_matte_0": "modular_panel", f"{uid}_metal_1": "ribbed_deck",
                f"{uid}_metal_2": "brushed_titanium"}
    bounds = {f"{uid}_matte_0": (0., .2), f"{uid}_metal_1": (.4, .6), f"{uid}_metal_2": (.2, .4)}

    original = _compile_endfield_parts(spec, tmp_path / "direct", binding, uid, expected, bounds)
    cleaned = sanitize_spec_materials(spec, "endfield")
    assert cleaned["groups"][0]["parts"] == [
        parts[0], parts[1], dict(parts[2], family="metal", _compile_family={"style": "endfield", "family": "matte"})]
    assert sanitize_spec_materials(cleaned, "endfield") == cleaned
    assert _compile_endfield_parts(cleaned, tmp_path / "cleaned", binding, uid, expected, bounds) == original

    translated = translate_spec(cleaned, "endfield", "genshin", binding)
    deck = translated["groups"][0]["parts"][2]
    assert (deck["family"], deck["material_id"]) == ("wood", "oak_planks")
    meta = author.compile_anime_spec(translated, tmp_path / "genshin", binding, "genshin")
    assert {name: part["material_id"] for name, part in meta["parts"].items()} == {
        f"{uid}_matte_0": "warm_plaster", f"{uid}_metal_1": "brushed_brass", f"{uid}_wood_2": "oak_planks"}


@pytest.mark.parametrize("raw_uid", ["Floor", "Floor" + "1" * 35 + " Fixture"])
@pytest.mark.parametrize("hint", ["matte", {"style": "genshin", "family": "matte"}])
def test_genshin_to_endfield_ignores_stale_compile_family(tmp_path, raw_uid, hint):
    uid = author.sanitize_uid(raw_uid)
    binding = _binding(0, "endfield")
    parts = [
        dict(op="box", at=[0, .1, 0], size=[.2] * 3, family="matte", material_id="warm_plaster"),
        dict(op="box", at=[0, .3, 0], size=[.2] * 3, family="metal", material_id="brushed_brass"),
        dict(op="box", at=[0, .5, 0], size=[.2] * 3, family="wood", material_id="oak_planks"),
    ]
    spec = dict(groups=[dict(uid=raw_uid, parts=parts)])
    clean = translate_spec(spec, "genshin", "endfield", binding)
    parts[2]["_compile_family"] = hint
    translated = translate_spec(spec, "genshin", "endfield", binding)
    assert translated["groups"][0]["parts"][2]["_compile_family"] == hint
    expected = {f"{uid}_matte_0": "modular_panel", f"{uid}_metal_1": "brushed_titanium",
                f"{uid}_metal_2": "ribbed_deck"}
    bounds = {f"{uid}_matte_0": (0., .2), f"{uid}_metal_1": (.2, .4), f"{uid}_metal_2": (.4, .6)}
    original = _compile_endfield_parts(clean, tmp_path / "clean", binding, uid, expected, bounds)
    assert _compile_endfield_parts(translated, tmp_path / "stale", binding, uid, expected, bounds) == original
    assert sanitize_spec_materials(translated, "endfield") == clean


@pytest.mark.parametrize("hint", ["matte", {"style": "endfield", "family": "matte"}])
def test_authored_wood_ignores_stale_compile_family(tmp_path, hint):
    raw_uid = "Floor" + "1" * 35 + " Fixture"
    uid = author.sanitize_uid(raw_uid)
    binding = _binding(0, "endfield")
    parts = [
        dict(op="box", at=[0, .1, 0], size=[.2] * 3, family="matte", material_id="modular_panel"),
        dict(op="box", at=[0, .3, 0], size=[.2] * 3, family="metal", material_id="brushed_titanium"),
        dict(op="box", at=[0, .5, 0], size=[.2] * 3, family="wood"),
    ]
    spec = dict(groups=[dict(uid=raw_uid, parts=parts)])
    expected = {f"{uid}_matte_0": "modular_panel", f"{uid}_metal_1": "brushed_titanium",
                f"{uid}_metal_2": "ribbed_deck"}
    bounds = {f"{uid}_matte_0": (0., .2), f"{uid}_metal_1": (.2, .4), f"{uid}_metal_2": (.4, .6)}
    original = _compile_endfield_parts(spec, tmp_path / "clean", binding, uid, expected, bounds)
    cleaned = sanitize_spec_materials(spec, "endfield")
    stale = deepcopy(spec)
    deck = stale["groups"][0]["parts"][2]
    deck["_compile_family"] = hint
    assert batch_author.resolve_part_material(deck, "endfield", raw_uid, uid) == ("wood", "metal", "ribbed_deck")
    assert _compile_endfield_parts(stale, tmp_path / "stale", binding, uid, expected, bounds) == original
    assert sanitize_spec_materials(stale, "endfield") == cleaned
    assert cleaned["groups"][0]["parts"][2] == dict(
        parts[2], family="metal", material_id="ribbed_deck", _compile_family={"style": "endfield", "family": "wood"},
        _translated_material=dict(style="endfield", family="metal", material_id="ribbed_deck", source_family="wood"))


def test_compile_family_rejected_when_both_uids_accept_material():
    raw_uid = "Floor" + "1" * 35 + " Prop"
    uid = author.sanitize_uid(raw_uid)
    assert raw_uid != uid
    for role in (raw_uid, uid):
        assert sanitize_material_id("ribbed_deck", "matte", "endfield", role) == "ribbed_deck"
    part = dict(family="metal", material_id="ribbed_deck", _compile_family={"style": "endfield", "family": "matte"})
    assert batch_author.resolve_part_material(part, "endfield", raw_uid, uid) == ("metal", "metal", "ribbed_deck")


def test_compile_family_rejected_without_uid_rewrite():
    # Even when matte and wood both select cast_concrete on Ceiling, the hint is stale.
    part = dict(family="wood", _compile_family={"style": "endfield", "family": "MATTE"})
    resolve = batch_author.resolve_part_material
    assert resolve(part, "endfield", "Ceiling", "Ceiling") == ("wood", "wood", None)
    assert resolve(part, "endfield", "CeilingArt", "CeilingArt") == ("wood", "wood", None)
    assert resolve(part, "toon", "Ceiling", "Ceiling") == ("wood", "wood", None)


@pytest.mark.parametrize("style", ["genshin", "toon"])
@pytest.mark.parametrize("repair", [False, True])
def test_deep_invalid_material_is_discarded_before_copying(tmp_path, monkeypatch, style, repair):
    monkeypatch.setattr(batch_author, "author_images", lambda *_: [])
    nested = "oak_planks"
    for _ in range(510):
        nested = [nested]
    floor = _box("Floor", -.2, 0, width=4.)
    prop = _box("Prop0", -.02, .8)
    spec = dict(groups=[floor, prop])
    part = prop["parts"][0]
    part["material_id"] = nested
    part["_compile_family"] = nested
    cleaned = sanitize_spec_materials(spec, style)
    assert "material_id" not in cleaned["groups"][1]["parts"][0]
    assert "_compile_family" not in cleaned["groups"][1]["parts"][0]
    assert part["material_id"] is nested

    if repair:
        broken = _group("Prop0")
        broken["parts"][0].update(op="invalid", material_id=nested)
        responses = [dict(groups=[floor, broken]), dict(groups=[prop])]
    else:
        responses = [spec]
    runner = Mock(side_effect=[json.dumps(response) for response in responses])
    _, result = author.author_and_compile(_observation(), _binding(1, style), tmp_path, runner=runner)
    saved = json.loads((tmp_path / "stage3_spec.json").read_text())
    assert saved == result
    assert saved["groups"][1]["at"][1] > prop["at"][1]
    assert saved["groups"][1]["parts"] == cleaned["groups"][1]["parts"]


def _deep_value():
    value = "leaf"
    for _ in range(260):
        value = {"next": [value]}
    return value


@pytest.mark.parametrize("identity", [{}, {"uid": 42}])
def test_deep_material_in_malformed_group_reaches_uid_validation(tmp_path, identity):
    part = dict(op="box", size=[.2] * 3, material_id=_deep_value())
    spec = dict(groups=[dict(parts=[part], **identity)])
    raw = json.dumps(spec)
    cleaned = sanitize_spec_materials(spec, "toon")
    assert json.dumps(cleaned) == raw
    cleaned["groups"][0]["parts"][0]["material_id"]["next"].clear()
    assert json.dumps(spec) == raw

    with pytest.raises(ValueError, match="Invalid group at index 0: missing or invalid uid"):
        author.author_and_compile(_observation(), _binding(0), tmp_path, runner=Mock(return_value=raw), max_repairs=0)


@pytest.mark.parametrize("low,repair", [(0., False), (-.02, False), (-.02, True)])
def test_deep_ignored_lighting_survives_sanitizing_and_saves_cleanly(tmp_path, low, repair):
    spec = dict(groups=[_box("Floor", -.2, 0, width=4.), _box("Prop0", low, .8)],
                lighting=dict(ambient=.22, extra=_deep_value()))
    raw = json.dumps(spec)
    cleaned = sanitize_spec_materials(spec, "toon")
    assert json.dumps(cleaned) == raw
    cleaned["lighting"]["extra"]["next"].clear()
    assert json.dumps(spec) == raw

    responses = [raw]
    if repair:
        broken = dict(groups=[spec["groups"][0], dict(uid="Prop0", parts=[])], lighting=spec["lighting"])
        responses = [json.dumps(broken), json.dumps(dict(groups=[spec["groups"][1]]))]
    folder, saved = author.author_and_compile(_observation(), _binding(1), tmp_path,
                                             runner=Mock(side_effect=responses), max_repairs=int(repair))
    assert saved == json.loads((tmp_path / "stage3_spec.json").read_text())
    assert saved["lighting"] == author._sanitize_anime_lighting(dict(lighting=dict(ambient=.22)), "toon")
    assert json.loads((folder / "world.json").read_text())["ambient"] == .22
    assert (saved["groups"][1]["at"][1] > spec["groups"][1]["at"][1]) == (low < 0)


def test_sanitize_spec_materials_clones_shared_and_cyclic_containers():
    items = []
    extra = {"pair": (items, items)}
    items.append(extra)
    cloned = sanitize_spec_materials({"extra": extra}, "toon")["extra"]
    assert isinstance(cloned["pair"], tuple)
    left, right = cloned["pair"]
    assert left is right and left is not items
    assert left[0] is cloned and cloned is not extra


def test_sanitize_spec_materials_preserves_sibling_aliases_and_root_cycle():
    shared = []
    spec = {"a": shared, "b": shared}
    spec["self"] = spec

    cleaned = sanitize_spec_materials(spec, "toon")
    assert cleaned is not spec
    assert cleaned["self"] is cleaned
    assert cleaned["a"] is cleaned["b"]
    assert cleaned["a"] is not shared


def test_sanitize_spec_materials_preserves_aliases_to_sanitized_parts():
    source = {"material_id": "invalid"}
    source["link"] = source
    group = dict(uid="Prop", parts=[source])
    group["self"] = group
    spec = {"alias": source, "groups": [group]}
    spec["groups_alias"] = spec["groups"]

    cleaned = sanitize_spec_materials(spec, "genshin")
    assert cleaned["groups_alias"] is cleaned["groups"]
    cleaned_group = cleaned["groups"][0]
    assert cleaned_group["self"] is cleaned_group
    part = cleaned_group["parts"][0]
    assert cleaned["alias"] is part
    assert part["link"] is part
    assert "material_id" not in part
    assert source["material_id"] == "invalid"


@pytest.mark.parametrize("group_index,part_index", [(0, 1), (1, 0)])
def test_sanitize_spec_materials_preserves_groups_as_parts(group_index, part_index):
    group = {"uid": "Prop"}
    part = {"material_id": "invalid"}
    groups = [group, part] if group_index == 0 else [part, group]
    group["parts"] = groups

    cleaned = sanitize_spec_materials({"groups": groups}, "genshin")
    cleaned_group = cleaned["groups"][group_index]
    assert cleaned_group["parts"] is cleaned["groups"]
    assert cleaned["groups"][part_index] == {}
    assert groups[group_index] is group and group["parts"] is groups
    assert groups[part_index] is part and part == {"material_id": "invalid"}


def test_sanitize_spec_materials_sanitizes_a_group_used_as_its_own_part():
    group = dict(uid="Prop", parts=[], material_id="invalid")
    group["parts"].append(group)

    cleaned = sanitize_spec_materials({"groups": [group]}, "genshin")["groups"][0]
    assert cleaned["parts"][0] is cleaned
    assert "material_id" not in cleaned


def test_sanitize_spec_materials_normalizes_family_only_for_validation():
    parts = [None, {}, dict(material_id=None), dict(family="unknown", material_id="warm_plaster"),
             dict(material_id="oak_planks")]
    groups = [None, dict(uid=42, parts=parts), dict(uid="B", parts=None), dict(uid="A", parts=deepcopy(parts))]
    cleaned = sanitize_spec_materials(dict(groups=groups), "genshin")
    assert cleaned["groups"][:-1] == groups[:-1]
    assert cleaned["groups"][-1]["parts"] == [None, {}, {}, parts[3], {}]
    assert sanitize_spec_materials({"groups": None}, "toon") == {"groups": None}


def _material_spec():
    return dict(groups=[dict(uid="Prop0", parts=[
        dict(op="box", at=[0, .1, 0], size=[.2] * 3, family="foliage", material_id="sunlit_meadow"),
        dict(op="box", at=[0, .3, 0], size=[.2] * 3, family="matte", material_id="oak_planks"),
        dict(op="box", at=[0, .5, 0], size=[.2] * 3, family="wood", material_id="oak_planks"),
    ])])


def test_compile_anime_spec_bakes_fallbacks_without_mutating_input(tmp_path):
    spec = _material_spec()
    original = deepcopy(spec)
    meta = author.compile_anime_spec(spec, tmp_path, _binding(1, "genshin"), "genshin")
    assert spec == original
    expected = {"foliage": "foliage_cluster", "matte": "warm_plaster", "wood": "oak_planks"}
    assert {p["family"]: p["material_id"] for p in meta["parts"].values()} == expected
    doc, binary = load_glb(tmp_path / "world.glb")
    assert {im["name"]: embedded_image(doc, binary, i) for i, im in enumerate(doc["images"])} == {
        f"{key}_{role}": data for key in expected.values() for role, data in PACKS["genshin"].bake(key).items()}


@pytest.mark.parametrize("style", ["genshin", "toon"])
def test_author_saves_materials_accepted_by_restyle(tmp_path, monkeypatch, style):
    monkeypatch.setattr(batch_author, "author_images", lambda *_: [])
    binding = _binding(1, style)
    runner = Mock(return_value=json.dumps(_material_spec()))
    _, result = author.author_and_compile(_observation(), binding, tmp_path, runner=runner, max_repairs=0)
    saved = json.loads((tmp_path / "stage3_spec.json").read_text())
    assert saved == result
    parts = saved["groups"][0]["parts"]
    overrides = {p["family"]: p["material_id"] for p in parts if "material_id" in p}
    assert overrides == ({"wood": "oak_planks"} if style == "genshin" else {})
    translated = translate_spec(saved, style, "endfield", binding)
    deck = (dict(family="metal", material_id="ribbed_deck") if style == "genshin"
            else dict(family="wood", material_id="anodized_slate"))
    lighting = author._sanitize_anime_lighting({}, style)
    expected = dict(lighting=lighting, groups=[dict(uid="Prop0", pattern=0, parts=[
        dict(op="box", at=[0, .1, 0], size=[.2] * 3, family="foliage", material_id="synthetic_moss"),
        dict(op="box", at=[0, .3, 0], size=[.2] * 3, family="matte", material_id="modular_panel"),
        dict(op="box", at=[0, .5, 0], size=[.2] * 3, **deck),
    ])])
    for source, target in zip(parts, expected["groups"][0]["parts"], strict=True):
        if "material_id" not in source:
            target["_translated_material"] = dict(style="endfield", family=target["family"],
                                                  material_id=target["material_id"], source_family=source["family"])
    assert translated == expected


@pytest.mark.parametrize("line,expected", [
    ("Group Red Pot has no parts", ["Red_Pot"]),
    ("Invalid part in table", ["table"]),
    ("Unsupported anime part op 'Pot' in Table", ["Table"]),
    ("invalid, nested or repeated group Red_Pot", ["Red_Pot"]),
    ("Missing required fixed bound object ID(s): ['Stem', 'Red Pot', 'A+B']. Emit each using its exact uid.",
     ["Red_Pot", "Stem", "A_B"]),
    ("Table -> Red Pot support gap=-0.002 m, stable=False. Center base under child on actual top and clear "
     "upper overhangs.", ["Red_Pot", "Table"]),
    ("Table -> Red Pot support no projected contact, stable=True. Center base under child on actual top and clear "
     "upper overhangs.", ["Red_Pot", "Table"]),
    ("Locked collision Table / Red Pot (solid), XYZ overlap bounds [0, 1, 2] m. Separate the objects before locking.",
     ["Red_Pot", "Table"]),
    ("table / Table overlap 5 L, XYZ bounds [0, 1, 2] m. Pull flush and seal corners.", ["Table", "table"]),
    ("Floor top_y=0.34 m. Use only a flat slab at y=0. Move raised parts into their owning groups and ground "
     "furniture bases.", ["Floor"]),
    ("Table tabletop rectangular occupancy 80% < 95%. Replace steps with one continuous rectangular top and cloth. "
     "Rotate the group with yaw.", ["Table"]),
    ("Rug must be a flat collider=true fitted carpet. Recess Floor to -0.01 m, use one woven slab [-0.01, 0] m "
     "inside walls and seat furniture at y=0.", ["Rug"]),
    ("Rug intersects Red Pot. Trim to wall faces and keep legs above the finished surface.", ["Red_Pot", "Rug"]),
])
def test_only_structured_fields_identify_groups(line, expected):
    names = ["Group", "Red", "Pot", "Red Pot", "Red_Pot", "Table", "table", "Floor", "Rug"]
    spec = dict(groups=[None, *map(_group, names)])
    binding = dict(objects=[None, {}, {"uid": "Red_Pot"}, {"uid": "Stem"}, {"uid": "A+B"}])
    assert extract_failing_uids(line, spec, binding) == expected
    assert extract_failing_uids(f"{line}\n\nInvalid part in Red Pot\n{line}", spec, binding) == list(
        dict.fromkeys(["Red_Pot", *expected]))


@pytest.mark.parametrize("line,expected", [
    ("Table / Pot overlap garbage, XYZ bounds [bad] m. Pull flush and seal corners.", []),
    ("Table / Pot overlap garbage L, XYZ bounds [0, 1, 2] m. Pull flush and seal corners.", []),
    ("Table / Pot overlap 51 L, XYZ bounds [0, 1] m. Pull flush and seal corners.", []),
    ("Locked collision Table / Pot (solid), XYZ overlap bounds [0, bad, 1] m. Separate the objects before locking.",
     []),
    ("Unsupported anime part op 'bad' in Table. Unexpected error in Pot", []),
    ("Unsupported anime part op bad in Table", []),
    ("Table / Pot overlap 51 L, XYZ bounds [0.051, 1.0, 1.0] m. Pull flush and seal corners.", ["Table", "Pot"]),
    ("Table / Pot overlap 0.51234 L, XYZ bounds [0.01, 0.02, 0.03] m. Pull flush and seal corners.", ["Table", "Pot"]),
    ("Table / Pot overlap 1.2e-05 L, XYZ bounds [1, .2, 3E-4] m. Pull flush and seal corners.", ["Table", "Pot"]),
    ("Locked collision Table / Pot (solid), XYZ overlap bounds [1.2e-05, 0, 1.0] m. "
     "Separate the objects before locking.", ["Table", "Pot"]),
    ("Unsupported anime part op 'bad' in Table", ["Table"]),
    ('Unsupported anime part op "bad" in Pot', ["Pot"]),
])
def test_collision_and_part_diagnostics_require_exact_format(line, expected):
    spec = dict(groups=[_group("Table"), _group("Pot")])
    assert extract_failing_uids(line, spec, {}) == expected


@pytest.mark.parametrize("line", [
    "Open alcove return near Prop1", "could not convert string to float: Prop1",
    "Missing contact endpoint Prop1", "KeyError: 'Prop1'", "Prop1", "unrelated error",
    "Group PROP1 has no parts", "Group Prop10 has no parts", "Prop1 -> Unknown support failed",
    "Missing required fixed bound object ID(s): [Prop1]. Emit each using its exact uid.",
    "Missing required fixed bound object ID(s): ['Prop1', 1]. Emit each using its exact uid.",
    "Missing required fixed bound object ID(s): ['Prop1', 'Unknown']. Emit each using its exact uid.",
    "Missing required fixed bound object ID(s): ['Prop1']. Emit each.",
    "Rug intersects Red.Pot. Trim to wall faces.", "Rug intersects Red.Unknown. Trim to wall faces.",
    "Rug intersects Red.Pot. Trim to wall faces and keep legs above the finished surface.",
    "Floor top_y=not a number; unrelated", "Prop1 -> Table support structure unknown",
    "Group !!! has no parts", "Group Prop1: has no parts",
])
def test_single_unattributed_line_forces_full_repair(line):
    spec = dict(groups=list(map(_group, ["Prop1", "Rug", "Red", "Red_Pot", "Floor", "Table", "Obj"])))
    assert extract_failing_uids(line, spec, _binding()) == []
    assert extract_failing_uids(f"Invalid part in Prop1\n{line}", spec, _binding()) == []


def test_truncated_uid_keeps_distinct_repair_scope():
    short = "A" * 39
    raw, canonical = short + " X", short + "_"
    binding = _binding(2)
    binding["objects"][0]["uid"] = short
    binding["objects"][1]["uid"] = raw
    spec = dict(groups=[_group(short), _group(raw)])
    error = f"Group {canonical} has no parts"
    failing = extract_failing_uids(error, spec, binding)
    assert failing == [canonical]
    assert extract_failing_uids(f"Invalid part in {raw}", spec, binding) == [canonical]
    assert extract_failing_uids(f"{error}\nInvalid part in {short}", spec, binding) == [short, canonical]
    prompt = build_surgical_repair_prompt(_observation(), binding, spec, error, failing,
                                          compact_anchors_fn=author._compact_anchors)
    assert _payload(prompt, "Binding anchors:") == [binding["objects"][1]]
    assert _payload(prompt, "Current groups to repair:") == [_group(raw)]
    patch = dict(groups=[_group(raw, yaw=10)])
    assert merge_repaired_spec(spec, patch, allowed_uids=failing)["groups"] == [_group(short), _group(raw, yaw=10)]
    with pytest.raises(ValueError, match="unauthorized"):
        merge_repaired_spec(spec, dict(groups=[_group(short, yaw=10)]), allowed_uids=failing)


def test_missing_truncated_uid_cannot_overwrite_short_sibling(tmp_path):
    short = "A" * 39
    raw, canonical = short + " X", short + "_"
    binding = _binding(2)
    binding["objects"][0]["uid"] = short
    binding["objects"][1]["uid"] = raw
    base = dict(groups=[_group(short)])
    with pytest.raises(ValueError, match=f"Repair patch modified unauthorized group '{short}'"):
        merge_repaired_spec(base, dict(groups=[_group(canonical, yaw=10)]), allowed_uids={canonical})
    assert base["groups"] == [_group(short)]

    error = f"Missing required fixed bound object ID(s): ['{canonical}']. Emit each using its exact uid."
    failing = extract_failing_uids(error, base, binding)
    assert failing == [canonical]
    prompt = build_surgical_repair_prompt(_observation(), binding, base, error, failing,
                                          compact_anchors_fn=author._compact_anchors)
    assert _payload(prompt, "Repair ONLY these exact group uids:") == [raw]
    merged = merge_repaired_spec(base, dict(groups=[_group(raw, yaw=10)]), allowed_uids={canonical})
    assert merged["groups"] == [_group(short), _group(raw, yaw=10)]
    author.compile_anime_spec(merged, tmp_path, binding, "toon")
    assert set(author.Scene.load(tmp_path).instances) == {short, canonical}


def test_surgical_prompt_uses_raw_spec_uid_when_unbound():
    short = "A" * 39
    raw, canonical = short + " X", short + "_"
    spec = dict(groups=[_group(raw), _group("Red Pot")])
    prompt = build_surgical_repair_prompt(_observation(), _binding(0), spec, "Invalid part in " + canonical,
                                          [canonical, "Red_Pot"], compact_anchors_fn=author._compact_anchors)
    assert _payload(prompt, "Repair ONLY these exact group uids:") == [raw, "Red_Pot"]


def test_surgical_prompt_limits_geometry_and_preserves_touching_relations():
    binding = _binding(5, "genshin")
    binding["objects"][1]["lifted_anchors"] = [dict(part="handle", xyz=[1, .23456, 3])]
    edges = [dict(parent="Prop0", child="Prop1", kind="support"),
             dict(parent="Prop1", child="Prop2", kind="attach"),
             dict(parent="Prop0", child="Prop3", kind="contact")]
    binding["relations"] = edges
    target = _group("Prop1", pattern=2)
    spec = dict(groups=[_group("Prop0", at=[1, 2, 3], yaw=33, extra="secret-geometry"), target],
                lighting={"other": "unrelated-rig"})
    error = "Bad part in Prop1\n" + "x" * 1500 + "tail"
    prompt = build_surgical_repair_prompt(_observation(), binding, spec, error, ["Prop1", "Prop4"],
                                          compact_anchors_fn=author._compact_anchors)
    assert error[:1500] in prompt and error[:1501] not in prompt
    assert "secret-geometry" not in prompt and "unrelated-rig" not in prompt
    assert _payload(prompt, "Binding anchors:") == author._compact_anchors({"objects": binding["objects"][1::3]})
    assert _payload(prompt, "contact relations:") == edges[:2]
    assert _payload(prompt, "Current groups to repair:") == [target]
    assert _payload(prompt, "do not emit):") == [dict(uid="Prop0", at=[1, 2, 3], yaw=33)]
    for key in ("genshin", "floor_bounds", "has_ceiling", "ceiling_y", "walk_task", "handle"):
        assert key in prompt
    assert 'Return ONLY strict JSON {"groups": [...]}' in prompt and "No markdown or comments" in prompt


@pytest.mark.parametrize("bad", [None, [], {}, {"groups": {}}, {"groups": []}, {"groups": [None]}])
def test_invalid_patch_rejected(bad):
    with pytest.raises(ValueError):
        merge_repaired_spec(dict(groups=[_group("Floor")]), bad)


@pytest.mark.parametrize("lighting", [None, [], {}, {"ambient": .25}])
def test_patch_order_new_groups_lighting_and_no_mutation(lighting):
    base = dict(groups=[_group("Floor"), _group("Red Pot"), _group("Box")], lighting=dict(ambient=.3), extra=7)
    patch = dict(groups=[_group("New"), _group("Red_Pot", yaw=20), _group("Last")], lighting=lighting)
    original = deepcopy((base, patch))
    out = merge_repaired_spec(base, patch)
    assert (base, patch) == original
    assert out["extra"] == 7
    assert _uids(out) == ["Floor", "Red_Pot", "Box", "New", "Last"]
    assert out["groups"][1]["yaw"] == 20
    assert out["lighting"] == (lighting if isinstance(lighting, dict) and lighting else base["lighting"])
    out["groups"][0]["parts"][0]["size"][0] = 9
    out["groups"][1]["parts"][0]["size"][0] = 8
    out["lighting"]["ambient"] = .9
    assert (base, patch) == original


@pytest.mark.parametrize("groups", [
    [{}], [dict(uid="Prop0")], [_group(None)], [_group(1)], [_group(" ")], [_group([])],
    [dict(uid="X", parts=None)], [dict(uid="X", parts=[])], [dict(uid="X", parts={"op": "box"})],
    [dict(uid="X", parts=[{}, "bad"])], [_group("Red Pot"), _group("Red_Pot")],
])
def test_patch_requires_unique_string_ids_and_nonempty_object_parts(groups):
    with pytest.raises(ValueError):
        merge_repaired_spec(dict(groups=[_group("Floor")]), dict(groups=groups))


def test_scoped_patch_collapses_all_target_duplicates_ignores_echo_and_keeps_lighting():
    base = dict(groups=[_group("A"), _group("Red Pot"), _group("B"), _group("Red_Pot"), _group("Red Pot")],
                lighting={"lights": [{"energy": .4}]})
    patch = dict(groups=[_group("B"), _group("Red_Pot", yaw=17), _group("New")], lighting={"ambient": .1})
    original = deepcopy((base, patch))
    merged = merge_repaired_spec(base, patch, allowed_uids=iter(["Red_Pot", "New"]))
    assert merged["groups"] == [_group("A"), _group("Red_Pot", yaw=17), _group("B"), _group("New")]
    assert merged["lighting"] == base["lighting"]
    merged["lighting"]["lights"][0]["energy"] = 99
    assert (base, patch) == original
    assert "lighting" not in merge_repaired_spec({"groups": []}, patch, allowed_uids=_uids(patch))
    assert merge_repaired_spec({"groups": []}, dict(patch, lighting={}))["lighting"] == {}


@pytest.mark.parametrize("extra", [_group("B", yaw=1), _group("C")])
def test_scope_rejects_unrequested_changes_and_additions(extra):
    base = dict(groups=[_group("A"), _group("B")])
    with pytest.raises(ValueError, match=f"Repair patch modified unauthorized group '{extra['uid']}'"):
        merge_repaired_spec(base, dict(groups=[_group("A"), extra]), allowed_uids=["A"])


def test_compile_duplicate_repaired_once_at_first_position(tmp_path):
    base = dict(groups=[_group("Prop0"), _group("Prop1"), _group("Prop0", yaw=42)], lighting={"ambient": .22})
    patch = dict(groups=[_group("Prop0", yaw=10), _group("Prop1")], lighting={"ambient": .34})
    runner = Mock(side_effect=list(map(json.dumps, (base, patch))))
    _, spec = author.author_and_compile(_observation(), _binding(2), tmp_path, runner=runner)
    assert "invalid, nested or repeated group Prop0" in runner.call_args.args[0]
    assert spec["groups"] == patch["groups"] and spec["lighting"]["ambient"] == .22


def test_unrelated_duplicate_prevents_surgical_repair(tmp_path):
    base = dict(groups=[dict(uid="Prop0", parts=[]), _group("Red Pot"), _group("Red_Pot")])
    good = dict(groups=[_group("Prop0")])
    with pytest.raises(ValueError, match="duplicate"):
        merge_repaired_spec(base, good, allowed_uids=["Prop0"])
    runner = Mock(side_effect=list(map(json.dumps, (base, good))))
    author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)
    assert "complete corrected JSON object" in runner.call_args.args[0]


def test_compile_retargets_each_patch_and_appends_missing_fixed(tmp_path):
    base = dict(groups=[_group("Floor"), dict(uid="Prop0", parts=[])], lighting=dict(ambient=.23))
    runner = Mock(side_effect=[json.dumps(base), json.dumps(dict(groups=[_group("Prop0")])),
                               json.dumps(dict(groups=[_group("Prop1")]))])
    _, spec = author.author_and_compile(_observation(), _binding(2), tmp_path, runner=runner, max_repairs=2)
    assert _uids(spec) == ["Floor", "Prop0", "Prop1"]
    assert spec["lighting"]["ambient"] == .23
    assert json.loads((tmp_path / "stage3_spec.json").read_text()) == spec
    first, second = [call.args[0] for call in runner.call_args_list[1:]]
    assert "Group Prop0 has no parts" in first and "detail-1" not in first
    assert "Missing required fixed" in second and "detail-0" not in second
    assert _payload(second, "Current groups to repair:") == []


@pytest.mark.parametrize("bad_patch", ["unparseable", '{"groups": []}',
                                       json.dumps(dict(groups=[_group("Prop0"), _group("Old", yaw=15)]))])
def test_bad_patch_falls_back_to_full_replacement(tmp_path, bad_patch):
    base = {"groups": [_group("Old"), dict(uid="Prop0", parts=[])]}
    runner = Mock(side_effect=[json.dumps(base), bad_patch, json.dumps(dict(groups=[_group("Prop0")]))])
    _, spec = author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner, max_repairs=2)
    assert _uids(spec) == ["Prop0"]
    assert "Repair ONLY" in runner.call_args_list[1].args[0]
    assert "complete corrected JSON object" in runner.call_args.args[0]
    assert _payload(runner.call_args.args[0], "Previous output:") == base


@pytest.mark.parametrize("first", ["invalid", '{"groups":[]}', '{"groups":[null]}'])
def test_unattributed_failure_requests_whole_spec(tmp_path, first):
    runner = Mock(side_effect=[first, json.dumps(dict(groups=[_group("Prop0")]))])
    author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)
    assert "complete corrected JSON object" in runner.call_args.args[0]


def _garden_errors():
    return [
        "TableVase -> DriedArrangement support gap=0.12 m, stable=False. "
        "Center base under child on actual top and clear upper overhangs.",
        "Locked collision GardenShed / IvyHedge (solid), XYZ overlap bounds [0.1, 1, 2] m. "
        "Separate the objects before locking.",
        "BlackPlanter / PlanterTree overlap 5 L, XYZ bounds [0.1, 1, 2] m. Pull flush and seal corners.",
        "Invalid part in TableVase: bad size",
    ]


def test_partition_repair_components_scopes_interleaved_garden_errors():
    names = ["TableVase", "DriedArrangement", "BlackPlanter", "PlanterTree", "GardenShed", "IvyHedge"]
    spec = dict(groups=list(map(_group, names)))
    vase, shed, planter, part = _garden_errors()
    error = "\n\n".join([vase, shed, planter, part, vase])
    assert partition_repair_components(error, spec, {}, names) == [
        (["BlackPlanter", "PlanterTree"], planter),
        (["DriedArrangement", "TableVase"], "\n".join([vase, part, vase])),
        (["GardenShed", "IvyHedge"], shed),
    ]


@pytest.mark.parametrize("kind", ["support", "attach", "contact"])
def test_repair_components_join_separate_errors_by_relation(kind):
    binding = dict(objects=[dict(uid="A"), dict(uid="B")], relations=[dict(kind=kind, parent="B", child="A")])
    error = "Group B has no parts\nInvalid part in A"
    assert partition_repair_components(error, {}, binding, {"B", "A"}) == [(["A", "B"], error)]


def test_repair_components_resolve_aliases_transitively_and_only_join_failing_ids():
    spec = dict(groups=list(map(_group, ["A", "Red Pot", "C", "D", "E", "Outside"])))
    binding = dict(relations=[dict(kind="attach", parent="Red Pot", child="C"),
                              dict(kind="near", parent="C", child="D"),
                              dict(kind="support", parent="D", child="Outside")])
    shared = "Missing required fixed bound object ID(s): ['A', 'Red Pot', 'Outside']. Emit each using its exact uid."
    error = f"Group C has no parts\nGroup D has no parts\n{shared}"
    assert partition_repair_components(error, spec, binding, ["E", "D", "C", "Red_Pot", "A"]) == [
        (["A", "C", "Red_Pot"], f"Group C has no parts\n{shared}"), (["D"], "Group D has no parts"), (["E"], ""),
    ]


@pytest.mark.parametrize("global_line", ["Scene validation failed", "Invalid part in C"])
def test_repair_components_keep_unattributed_errors_in_one_request(global_line):
    spec = dict(groups=list(map(_group, ["A", "B", "C"])))
    error = f"Group A has no parts\n{global_line}\nInvalid part in B"
    assert partition_repair_components(error, spec, {}, ["B", "A"]) == [(["A", "B"], error)]
    assert partition_repair_components(error, spec, {}, []) == []


def test_parallel_garden_repair_scopes_prompts_patches_theme_and_usage(tmp_path, monkeypatch):
    theme = load_style_spec("ghibli_meadow")
    names = ["TableVase", "DriedArrangement", "BlackPlanter", "PlanterTree", "GardenShed", "IvyHedge"]
    binding = _binding(len(names), theme.base_style)
    for obj, uid in zip(binding["objects"], names):
        obj["uid"] = uid
    vase, shed, planter, part = _garden_errors()
    errors = [planter, f"{vase}\n{part}", shed]
    components = [["BlackPlanter", "PlanterTree"], ["DriedArrangement", "TableVase"], ["GardenShed", "IvyHedge"]]
    frame = tmp_path / "frame.jpg"
    monkeypatch.setattr(batch_author, "author_images", lambda *_: [frame])
    validation = Mock(side_effect=[ValueError("\n".join(_garden_errors())), None])
    monkeypatch.setattr(author, "validate_strict_geometry", validation)
    merge = Mock(wraps=merge_repaired_spec)
    monkeypatch.setattr(batch_author, "merge_repaired_spec", merge)
    usage = [{"prior": True}]
    barrier = Barrier(3, timeout=5)
    released = [Event() for _ in components]
    released[-1].set()

    def run(prompt, images, model, log):
        assert get_pack(theme.base_style).spec is theme
        assert images == [frame] and model == "test-model"
        if "Repair ONLY" not in prompt:
            assigned = _assigned_uids(prompt)
            log.append(dict(batch=assigned[0]))
            return json.dumps(dict(groups=list(map(_group, assigned)), lighting=dict(ambient=.21)))
        uids = _payload(prompt, "Repair ONLY these exact group uids:")
        index = components.index(uids)
        assert prompt.split("Exact error:\n")[1].split("\nCanonical frame")[0] == errors[index]
        assert sorted(o["uid"] for o in _payload(prompt, "Binding anchors:")) == uids
        assert sorted(o["uid"] for o in _payload(prompt, "Current groups to repair:")) == uids
        assert {o["uid"] for o in _payload(prompt, "do not emit):")} == set(names) - set(uids)
        barrier.wait()
        assert released[index].wait(timeout=5)
        assert log == [] and not any("repair" in record for record in usage)
        log.append(dict(repair=index))
        if index:
            released[index - 1].set()
        groups = [_group(uid, yaw=10 + index) for uid in uids]
        for group in groups:
            group["parts"][0]["material_id"] = "invalid"
        return json.dumps(dict(groups=groups, lighting=dict(ambient=.12)))

    with active_style_spec(theme):
        _, result = author.author_and_compile(_observation(), binding, tmp_path, model="test-model",
                                              runner=run, usage=usage, parallel_batches=True)
    assert [call.kwargs["allowed_uids"] for call in merge.call_args_list] == list(map(frozenset, components))
    assert usage == [{"prior": True}, {"batch": names[0]}, {"batch": names[2]}, {"batch": names[5]},
                     {"repair": 0}, {"repair": 1}, {"repair": 2}]
    assert result["lighting"]["ambient"] == .21
    assert result["groups"] == [_group(uid, yaw=yaw) for uid, yaw in zip(names, [11, 11, 10, 10, 12, 12])]
    first, repair = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert first["mode"] == "parallel" and first["batch_sizes"] == [2, 3, 1]
    assert repair == dict(attempt=1, mode="surgical_parallel", repair_uids=sorted(names),
                          repair_components=components, status="ok")


def _floating_props():
    binding = _binding(2)
    for obj in binding["objects"]:
        obj["mount"] = "floor"
    base = dict(groups=[_group("Prop0", at=[0, 1, 0]), _group("Prop1", at=[1, 1, 0])])
    return binding, base


@pytest.mark.parametrize("failure", ["cross_edit", "bad_json", "request"])
def test_failed_parallel_repair_preserves_usage_and_original_scene(tmp_path, failure):
    binding, base = _floating_props()
    usage = []
    started = Barrier(2, timeout=5)

    def run(prompt, images, model, log):
        if "complete corrected JSON object" in prompt:
            assert "Invalid repair patch" in prompt and _payload(prompt, "Previous output:") == base
            return json.dumps(dict(groups=[_group("Prop0"), _group("Prop1")]))
        if "Repair ONLY" not in prompt:
            return json.dumps(base)
        uid, = _payload(prompt, "Repair ONLY these exact group uids:")
        started.wait()
        log.append(dict(uid=uid))
        if uid == "Prop0":
            return json.dumps(dict(groups=[_group(uid)]))
        if failure == "request":
            raise RuntimeError("repair worker failed")
        if failure == "bad_json":
            return "{"
        return json.dumps(dict(groups=[_group(uid), _group("Prop0", yaw=90)]))

    _, result = author.author_and_compile(_observation(), binding, tmp_path, runner=run, usage=usage,
                                          parallel_batches=True, max_repairs=2)
    assert result["groups"] == [_group("Prop0"), _group("Prop1")]
    assert usage == [{"uid": "Prop0"}, {"uid": "Prop1"}]
    first, repair, fallback = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert first["mode"] == "single"
    assert repair["mode"] == "surgical_parallel" and repair["status"] == "error"
    if failure == "cross_edit":
        assert "modified unauthorized group 'Prop0'" in repair["error"]
    if failure == "request":
        assert repair["error"] == "repair worker failed"
    assert fallback == dict(attempt=2, mode="full_fallback", status="ok")


@pytest.mark.parametrize("flag,injected,connected", [
    (None, True, False), (False, True, False), (False, False, False), (True, True, True),
])
def test_serial_or_connected_failures_keep_one_surgical_request(tmp_path, monkeypatch, flag, injected, connected):
    binding, base = _floating_props()
    if connected:
        binding["relations"] = [dict(kind="attach", parent="Prop0", child="Prop1")]
    fixed = dict(groups=[_group("Prop0"), _group("Prop1")])
    run = Mock(side_effect=[json.dumps(base), json.dumps(fixed)])
    if not injected:
        monkeypatch.setattr(author.agent, "request", run)
    author.author_and_compile(_observation(), binding, tmp_path, runner=run if injected else None,
                              parallel_batches=flag)
    assert run.call_count == 2
    assert _payload(run.call_args.args[0], "Repair ONLY these exact group uids:") == ["Prop0", "Prop1"]
    assert json.loads((tmp_path / "stage3_trace.json").read_text())[1] == dict(
        attempt=1, mode="surgical", repair_uids=["Prop0", "Prop1"], status="ok")


def test_default_parallel_repair_after_earlier_surgical_attempt(tmp_path, monkeypatch):
    binding, base = _floating_props()
    started = Barrier(2, timeout=5)

    def request(prompt, images, *, model, usage, runner):
        assert runner is usage is None
        if "Repair ONLY" not in prompt:
            return json.dumps(dict(groups=[dict(uid="Prop0", parts=[]), base["groups"][1]]))
        uid, = _payload(prompt, "Repair ONLY these exact group uids:")
        if "Group Prop0 has no parts" in prompt:
            return json.dumps(dict(groups=base["groups"][:1]))
        started.wait()
        return json.dumps(dict(groups=[_group(uid)]))

    monkeypatch.setattr(author.agent, "request", request)
    _, spec = author.author_and_compile(_observation(), binding, tmp_path, max_repairs=2)
    assert spec["groups"] == [_group("Prop0"), _group("Prop1")]
    trace = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert [e["mode"] for e in trace] == ["single", "surgical", "surgical_parallel"]


def test_cluster_order_transitivity_cycles_and_oversize():
    names = ["Table", "Planter", "Box", "Bouquet", "Tree", "Vase", "Tray", "Lamp"]
    binding = dict(objects=[{"uid": uid} for uid in names], relations=[
        dict(kind="support", parent="Vase", child="Bouquet"),
        dict(kind="attach", parent="Table", child="Vase"),
        dict(kind="contact", parent="Tray", child="Table"),
        dict(kind="attach", parent="Bouquet", child="Tray"),
        dict(kind="support", parent="Planter", child="Tree"),
        dict(kind="near", parent="Tree", child="Box"),
        dict(kind="support", parent="Floor", child="Lamp"),
    ])
    expected = [["Table", "Bouquet", "Vase", "Tray"], ["Planter", "Tree", "Box"], ["Lamp"]]
    assert partition_object_batches(binding, first_batch_size=2, batch_size=3) == expected
    binding["relations"].reverse()
    assert partition_object_batches(binding, first_batch_size=2, batch_size=3) == expected
    assert partition_object_batches(binding, max_batches=1) == [names]
    assert partition_object_batches(binding, first_batch_size=8) == [names]


@pytest.mark.parametrize("count,sizes", [
    (0, [0]), (2, [2]), (3, [2, 1]), (5, [2, 3]), (6, [2, 3, 1]), (10, [2, 3, 3, 2]),
    (11, [2, 3, 3, 3]), (23, [2] + [3] * 7), (24, [2] + [3] * 6 + [4]), (30, [2] + [3] * 6 + [10]),
])
def test_greedy_packing_and_cap(count, sizes):
    binding = _binding(count)
    batches = partition_object_batches(binding)
    assert batches == partition_object_batches(binding, first_batch_size=2, batch_size=3, max_batches=8)
    assert list(map(len, batches)) == sizes
    assert [uid for batch in batches for uid in batch] == [o["uid"] for o in binding["objects"]]


@pytest.mark.parametrize("key", ["first_batch_size", "batch_size", "max_batches"])
@pytest.mark.parametrize("value", [True, False, -1, 0, 1.0, "1", None])
def test_positive_integer_limits_only(key, value):
    with pytest.raises(ValueError):
        partition_object_batches(_binding(), **{key: value})


@pytest.mark.parametrize("uids", [[""], [" "], [[]], [12], [None], ["A", "A"], ["Red Pot", "Red_Pot"]])
def test_binding_uid_validation(uids):
    with pytest.raises(ValueError):
        partition_object_batches(dict(objects=[{"uid": uid} for uid in uids]))


@pytest.mark.parametrize("relations", [None, 3, {}, "bad", [None, 3, {}, dict(kind="attach", parent=[], child="Prop1"),
                                                        dict(kind="support", parent="Prop1", child=None)]])
def test_malformed_relations_ignored_in_batches_and_prompt(relations):
    binding = dict(_binding(), relations=relations)
    assert partition_object_batches(binding) == partition_object_batches(_binding())
    prompt = build_surgical_repair_prompt(_observation(), binding, {"groups": [_group("Prop1")]},
                                          "Invalid part in Prop1", ["Prop1"], compact_anchors_fn=author._compact_anchors)
    assert _payload(prompt, "contact relations:") == []


@pytest.mark.parametrize("architecture,predicate", [("WallNorth", None), ("Facade", {"Facade", "Roof"}.__contains__)])
def test_reserve_all_architectural_components_before_packing(architecture, predicate):
    names = ["FloorLamp", "Box", "Lamp", "Bracket", architecture, "Roof", "Tray"]
    binding = dict(objects=[dict(uid=uid) for uid in names], relations=[
        dict(kind="attach", parent=architecture, child="Bracket"),
        dict(kind="support", parent="Bracket", child="Lamp")])
    batches = partition_object_batches(binding, first_batch_size=2, batch_size=2, is_arch_uid_fn=predicate)
    assert batches == [["Lamp", "Bracket", architecture, "Roof"], ["FloorLamp", "Box"], ["Tray"]]


def test_merge_batch_precedence_shell_filter_and_unassigned_first_wins():
    batches = [["A"], ["Red_Pot", "WallEast"], ["B"]]
    specs = [
        dict(groups=[_group("Floor"), _group("Red Pot"), _group("A"), _group("Extra")], lighting={"ambient": .2}),
        dict(groups=[_group("Floor"), _group("Walls"), _group("WallEast"), _group("Red_Pot", yaw=10),
                     _group("Extra", yaw=90), _group("B")], lighting={"ambient": .5}),
        dict(groups=[_group("Ceiling"), _group("A", yaw=30), _group("B", yaw=50)]),
    ]
    merged = merge_batch_specs(specs, batches, author._is_arch_uid)
    assert merged["lighting"] == {"ambient": .2}
    assert _uids(merged) == ["Floor", "A", "Extra", "WallEast", "Red_Pot", "B"]
    assert [g.get("yaw") for g in merged["groups"]] == [None, None, None, None, 10, 50]


def _parallel(binding, runner, usage=None, *, batches=None):
    return author_anime_parallel(
        _observation(), binding, [], model="test-model", usage=usage, runner=runner, batches=batches,
        base_prompt_fn=author._anime_author_prompt, compact_anchors_fn=author._compact_anchors,
        grounded_context_fn=author._grounded_context_lines, is_arch_uid_fn=author._is_arch_uid)


@pytest.mark.parametrize("style", PACKS)
def test_worker_prompt_lists_exact_material_allowlist(style):
    prompt = batch_author._worker_batch_prompt(_observation(), _binding(1, style), author._compact_anchors,
                                               author._grounded_context_lines)
    recipes = PACKS[style].RECIPES
    allowed = _payload(prompt, "Optional material_id must come from ")
    assert allowed == {family: [key for key, row in recipes.items() if row[0] == family]
                       for family in {row[0] for row in recipes.values()}}
    assert "(matching family) or be omitted." in prompt
    assert "Example family to material_id pairs" not in prompt


@pytest.mark.parametrize("style", ["toon", "ink", "genshin", "endfield"])
def test_worker_prompt_filters_anchors_relations_and_outdoor_guidance(style):
    binding = _binding(style=style)
    binding["relations"] = [dict(kind="support", parent="Prop0", child="Prop1"),
                            dict(kind="contact", parent="Prop5", child="Prop9", normal=[0, 1, 0])]
    initial = deepcopy(binding)

    def run(prompt, images, model, usage):
        assert usage is None
        worker = "Assigned anchors:" in prompt
        start = 5 if worker else 0
        assigned = binding["objects"][start:start + 5]
        other = binding["objects"][:5] if worker else binding["objects"][5:]
        assert _payload(prompt, "relations:") == [binding["relations"][int(worker)]]
        assert _payload(prompt, "authored separately — keep clear and do NOT emit these uids:") == [
            {key: o[key] for key in ("uid", "anchor_xyz", "span_xyz")} for o in other]
        assert all(o["notes"] not in prompt for o in other)
        if worker:
            assert _payload(prompt, "Assigned anchors:") == author._compact_anchors(dict(objects=assigned))
            assert "Do NOT emit Floor, Walls, Ceiling, or lighting" in prompt
            assert "Style guidance:" in prompt and "#cdfabc" in prompt and "walk_task" in prompt
            assert "interior" not in prompt.lower() and "carpet" not in prompt.lower()
        else:
            assert "natural outdoor ground" in prompt and '"lighting":' in prompt
        return json.dumps(dict(groups=[_group(o["uid"]) for o in assigned]))

    batches = partition_object_batches(binding, first_batch_size=5, batch_size=5)
    assert len(_parallel(binding, run, batches=batches)["groups"]) == 10
    assert binding == initial


def test_shell_relations_only_reach_first_batch_and_workers_cannot_add_shell():
    binding = _binding()
    shell = dict(kind="attach", parent="Walls", child="Ceiling")
    other = dict(kind="support", parent="Floor", child="Prop9")
    binding["relations"] = [shell, None, dict(kind="contact", parent=None, child=[]), other]
    batches = partition_object_batches(binding, first_batch_size=5, batch_size=5)

    def run(prompt, *_):
        worker = "Assigned anchors:" in prompt
        assert _payload(prompt, "relations:") == ([other] if worker else [shell])
        groups = [_group(uid) for uid in batches[int(worker)]]
        return json.dumps(dict(groups=groups + ([_group("Roof")] if worker else [])))

    assert _uids(_parallel(binding, run, batches=batches)) == [f"Prop{i}" for i in range(10)]


def test_parallel_compile_shares_images_isolates_usage_and_repairs_merged_group(tmp_path):
    obs = dict(_observation(), key_views=[dict(image=str(tmp_path / "frame.jpg"))])
    binding = _binding(12)
    usage = [{"prior": True}]
    logs = {}
    batches = partition_object_batches(binding)
    barrier = Barrier(len(batches), timeout=5)
    released = [Event() for _ in batches]
    released[-1].set()

    def run(prompt, images, model, local):
        assert model == "test-model"
        if "Repair ONLY" in prompt:
            assert "Unsupported anime part op 'unknown' in Prop7" in prompt
            assert local is usage and usage == [{"prior": True}] + [{"batch": i} for i in range(5)]
            assert _payload(prompt, "Current groups to repair:") == [dict(uid="Prop7", parts=[dict(op="unknown")])]
            return json.dumps(dict(groups=[_group("Prop7")]))
        assert images == [(tmp_path / "frame.jpg").resolve()]
        assigned = _assigned_uids(prompt)
        index = batches.index(assigned)
        logs[index] = local
        barrier.wait()
        assert released[index].wait(timeout=5)
        assert local == [] and usage == [{"prior": True}]
        local.append({"batch": index})
        if index:
            released[index - 1].set()
        groups = [_group(uid) for uid in assigned]
        if index == 0:
            groups.insert(0, _group("Floor"))
        elif index == 2:
            groups[-1]["parts"] = [dict(op="unknown")]
            groups.append(_group("Ceiling"))
        return json.dumps(dict(groups=groups, lighting=dict(ambient=.21 + index * .05)))

    _, spec = author.author_and_compile(obs, binding, tmp_path, model="test-model", usage=usage,
                                        runner=run, parallel_batches=True)
    assert len({id(log) for log in logs.values()}) == 5
    assert _uids(spec) == ["Floor", *[f"Prop{i}" for i in range(12)]]
    assert spec["lighting"]["ambient"] == .21
    assert spec["groups"][8] == _group("Prop7")
    assert json.loads((tmp_path / "stage3_trace.json").read_text()) == [
        dict(attempt=0, mode="parallel", batch_sizes=[2, 3, 3, 3, 1], status="error",
             error="Unsupported anime part op 'unknown' in Prop7"),
        dict(attempt=1, mode="surgical", repair_uids=["Prop7"], status="ok"),
    ]


def test_single_connected_batch_uses_unchanged_prompt_and_one_call():
    binding = _binding()
    binding["relations"] = [dict(kind="contact", parent="Prop0", child=f"Prop{i}") for i in range(1, 10)]
    spec = dict(groups=[_group(o["uid"]) for o in binding["objects"]])
    runner = Mock(return_value=json.dumps(spec))
    assert _parallel(binding, runner) == spec
    runner.assert_called_once_with(author._anime_author_prompt(_observation(), binding), [], "test-model", None)


@pytest.mark.parametrize("style", ["toon", "ink"])
def test_connected_scene_preserves_failed_output_on_normal_path(tmp_path, monkeypatch, style):
    binding = _binding(style=style)
    binding["relations"] = [dict(kind="attach", parent="Prop0", child=f"Prop{i}") for i in range(1, 10)]
    obs = dict(_observation(), key_views=[dict(image=str(tmp_path / "view.jpg"))])
    fail_parallel = Mock(side_effect=AssertionError("unexpected parallel call"))
    monkeypatch.setattr(batch_author, "author_anime_parallel", fail_parallel)
    raw = '{"groups": [truncated scene'
    runner = Mock(side_effect=[raw, json.dumps(dict(groups=[_group(f"Prop{i}") for i in range(10)]))])
    author.author_and_compile(obs, binding, tmp_path, runner=runner, parallel_batches=True)
    fail_parallel.assert_not_called()
    first, repair = runner.call_args_list
    assert first.args[:2] == (author._anime_author_prompt(obs, binding), [(tmp_path / "view.jpg").resolve()])
    assert f"Previous output:\n{raw}" in repair.args[0] and repair.args[1] == []


@pytest.mark.parametrize("failure,reason", [
    ("parse", "Invalid response"), ("missing", "Missing assigned uids: ['Prop9']"),
    ("duplicate", "Duplicate group uids"), ("parts", "nonempty parts list"), ("uid", "nonempty string uid"),
])
def test_retry_only_invalid_worker_and_keep_each_usage_entry(failure, reason):
    usage = []
    batches = partition_object_batches(_binding(), first_batch_size=5, batch_size=5)

    def run(prompt, images, model, local):
        worker = "Assigned anchors:" in prompt
        local.append({"worker": worker})
        groups = [_group(uid) for uid in batches[int(worker)]]
        if worker and "Invalid response" not in prompt:
            if failure == "parse":
                return "broken"
            if failure == "missing":
                groups[-1] = _group("Ceiling")
            if failure == "duplicate":
                groups.append(_group("Prop5"))
            if failure == "parts":
                groups[0]["parts"] = []
            if failure == "uid":
                groups[0]["uid"] = 7
        elif worker:
            assert reason in prompt
        return json.dumps(dict(groups=groups))

    assert _uids(_parallel(_binding(), run, usage, batches=batches)) == [f"Prop{i}" for i in range(10)]
    assert usage == [{"worker": False}, {"worker": True}, {"worker": True}]


@pytest.mark.parametrize("index", [0, 1])
def test_missing_assignment_rejected_after_one_retry_even_when_other_batch_emits_it(index):
    batches = partition_object_batches(_binding(), first_batch_size=5, batch_size=5)
    missing = batches[index][-1]
    usage = []
    started = Barrier(2, timeout=5)

    def run(prompt, images, model, local):
        current = int("Assigned anchors:" in prompt)
        if not local:
            started.wait()
        local.append(current)
        names = batches[current][:-1] if current == index else batches[current] + [missing]
        return json.dumps(dict(groups=[_group(uid) for uid in names]))

    with pytest.raises(ValueError, match=f"Missing assigned uids: .*{missing}"):
        _parallel(_binding(), run, usage, batches=batches)
    assert usage.count(index) == 2 and usage.count(1 - index) == 1


def test_merged_spec_must_cover_all_bound_uids_including_editable():
    binding = _binding(2)
    binding["objects"][1]["role"] = "editable"
    runner = Mock(return_value=json.dumps(dict(groups=[_group("Prop0")])))
    with pytest.raises(ValueError, match="Prop1"):
        _parallel(binding, runner, batches=[["Prop0"]])


def test_assigned_and_merged_coverage_use_canonical_ids():
    binding = _binding(2)
    binding["objects"][1]["uid"] = "Red Pot"

    def run(prompt, *_):
        if "Assigned anchors:" in prompt:
            assert _payload(prompt, "Assigned anchors:")[0]["uid"] == "Red Pot"
            return json.dumps(dict(groups=[_group("Red_Pot")]))
        return json.dumps(dict(groups=[_group("Prop0")]))

    assert _uids(_parallel(binding, run, batches=[["Prop0"], ["Red Pot"]])) == ["Prop0", "Red_Pot"]


def test_parallel_truncated_uid_keeps_its_own_assignment_and_coverage():
    short = "A" * 39
    raw = short + " X"
    binding = _binding()
    binding["objects"][0]["uid"] = short
    binding["objects"][5]["uid"] = raw
    names = [o["uid"] for o in binding["objects"]]

    def run(prompt, *_):
        if "Assigned anchors:" in prompt:
            assert [o["uid"] for o in _payload(prompt, "Assigned anchors:")] == names[5:]
            return json.dumps(dict(groups=[_group(uid) for uid in names[5:]]))
        return json.dumps(dict(groups=[_group(uid) for uid in names[:5]] + [_group(raw, yaw=90)]))

    batches = partition_object_batches(binding, first_batch_size=5, batch_size=5)
    merged = _parallel(binding, run, batches=batches)
    assert merged["groups"] == [_group(uid) for uid in names]

    def missing(prompt, *_):
        if "Assigned anchors:" in prompt:
            return json.dumps(dict(groups=[_group(short)] + [_group(uid) for uid in names[6:]]))
        return run(prompt)

    with pytest.raises(ValueError, match=f"Missing assigned uids: .*{short}_"):
        _parallel(binding, missing, batches=batches)


@pytest.mark.parametrize("parallel", [False, True])
def test_compile_matches_raw_binding_roles_and_metadata(tmp_path, parallel):
    binding = _binding()
    binding["objects"][5].update(uid="Red Pot", origin="observed", evidence=["view1"])
    binding["objects"][6].update(uid="Blue-Vase", role="editable")
    names = [o["uid"] for o in binding["objects"]]
    names[5:7] = ["Red_Pot", "Blue_Vase"]

    def run(prompt, *_):
        assigned = names
        if parallel:
            assigned = ([author.sanitize_uid(o["uid"]) for o in _payload(prompt, "Assigned anchors:")]
                        if "Assigned anchors:" in prompt else names[:2])
        return json.dumps(dict(groups=[_group(uid, collider=False) for uid in assigned]))

    runner = Mock(side_effect=run)
    scene_dir, spec = author.author_and_compile(_observation(), binding, tmp_path, runner=runner, parallel_batches=parallel)
    assert runner.call_count == (4 if parallel else 1)
    assert _uids(spec) == names
    scene = author.Scene.load(scene_dir)
    assert author.fixed_uids(["Red Pot", "Blue-Vase"], binding) == {"Red Pot"}
    assert author.fixed_uids(scene.instances, binding) == set(names) - {"Blue_Vase"}
    pot = scene.instances["Red_Pot"].options
    assert pot["origin"] == "observed" and pot["evidence"] == ["view1"]
    assert scene.instances["Blue_Vase"].options["collision"] is True


@pytest.mark.parametrize("style", ["toon", "ink"])
@pytest.mark.parametrize("failure", ["parse", "exception"])
def test_batch_failure_runs_full_repair_and_keeps_usage_and_images(tmp_path, failure, style):
    usage = []
    started = Barrier(4, timeout=5)
    obs = dict(_observation(), key_views=[dict(image=str(tmp_path / "view.jpg"))])

    def run(prompt, images, model, local):
        assert images == [(tmp_path / "view.jpg").resolve()]
        if "complete corrected JSON object" in prompt:
            assert local is usage
            return json.dumps(dict(groups=[_group(f"Prop{i}") for i in range(10)]))
        if not local:
            started.wait()
        if "Assigned anchors:" in prompt:
            local.append({"worker": True})
            if failure == "exception":
                raise RuntimeError("worker failed")
            return "bad"
        local.append({"worker": False})
        return json.dumps(dict(groups=[_group(f"Prop{i}") for i in range(2)]))

    _, spec = author.author_and_compile(obs, _binding(style=style), tmp_path, runner=run,
                                        usage=usage, parallel_batches=True)
    assert len(spec["groups"]) == 10
    assert usage == [{"worker": False}] + [{"worker": True}] * (6 if failure == "parse" else 3)
    first, last = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert first["mode"] == "parallel" and first["status"] == "error" and first["error"]
    assert last == dict(attempt=1, mode="full_fallback", status="ok")


@pytest.mark.parametrize("style", ["toon", "ink"])
@pytest.mark.parametrize("role", ["editable", "static"])
def test_batch_failure_rejects_partial_full_repair(tmp_path, style, role):
    binding = _binding(style=style)
    binding["objects"][-1]["role"] = role

    def run(prompt, *_):
        if "complete corrected JSON object" in prompt:
            return json.dumps(dict(groups=[_group(f"Prop{i}") for i in range(9)]))
        if "Assigned anchors:" in prompt:
            raise RuntimeError("worker failed")
        return json.dumps(dict(groups=[_group(f"Prop{i}") for i in range(2)]))

    with pytest.raises(ValueError, match="Missing required fixed bound object .*Prop9"):
        author.author_and_compile(_observation(), binding, tmp_path, runner=run, parallel_batches=True)
    assert not (tmp_path / "stage3_spec.json").exists()


@pytest.mark.parametrize("count,style,flag,injected,expected", [
    (5, "toon", None, False, 1), (6, "toon", True, True, 3), (10, "ink", None, True, 1), (10, "ink", False, False, 1),
    (10, "toon", None, False, 4), (10, "toon", True, True, 4),
    (10, "voxel", True, True, 1), (10, "lowpoly", None, False, 1),
])
def test_batch_selection(monkeypatch, tmp_path, count, style, flag, injected, expected):
    binding = _binding(count, style)
    partition = Mock(wraps=partition_object_batches)
    monkeypatch.setattr(batch_author, "partition_object_batches", partition)
    groups = [_group(o["uid"]) for o in binding["objects"]]
    request = Mock(return_value=json.dumps(dict(groups=groups)))
    monkeypatch.setattr(author.agent, "request", request)
    compile_spec = Mock(side_effect=RuntimeError("stop before compiling"))
    monkeypatch.setattr(author, "compile_spec", compile_spec)
    with pytest.raises(RuntimeError, match="stop before compiling"):
        author.author_and_compile(_observation(), binding, tmp_path, runner=Mock() if injected else None,
                                  max_repairs=0, parallel_batches=flag)
    assert request.call_count == expected
    assert compile_spec.call_count == 1
    if expected > 1:
        partition.assert_called_once_with(binding, is_arch_uid_fn=author._is_arch_uid)
    else:
        partition.assert_not_called()


@pytest.mark.parametrize("count,sizes", [(6, [2, 3, 1]), (7, [2, 3, 2]), (8, [2, 3, 3]), (9, [2, 3, 3, 1])])
def test_medium_scenes_parallelize_by_default(monkeypatch, tmp_path, count, sizes):
    binding = _binding(count)
    started = Barrier(len(sizes), timeout=5)

    def request(prompt, images, *, model, usage, runner):
        assert runner is None
        started.wait()
        return json.dumps(dict(groups=list(map(_group, _assigned_uids(prompt)))))

    monkeypatch.setattr(author.agent, "request", request)
    _, spec = author.author_and_compile(_observation(), binding, tmp_path, parallel_batches=None, runner=None)
    assert _uids(spec) == [o["uid"] for o in binding["objects"]]
    assert json.loads((tmp_path / "stage3_trace.json").read_text()) == [
        dict(attempt=0, mode="parallel", batch_sizes=sizes, status="ok")]


def test_world_failure_never_uses_surgical_repair(monkeypatch, tmp_path):
    runner = Mock(return_value=json.dumps(dict(groups=[_group("Prop0")])))
    monkeypatch.setattr(author, "compile_spec", Mock(side_effect=ValueError("Prop0 failed")))
    with pytest.raises(ValueError, match="Prop0 failed"):
        author.author_and_compile(_observation(), _binding(1, "voxel"), tmp_path, runner=runner)
    assert "complete corrected JSON object" in runner.call_args.args[0]


def test_parallel_worker_retry_requests_raw_uid_at_truncation_boundary():
    import ast
    short = "A" * 39
    raw = short + " X"
    binding = _binding(10)
    binding["objects"][0]["uid"] = short
    binding["objects"][5]["uid"] = raw

    def run(prompt, *_):
        if "Assigned anchors:" not in prompt:
            return json.dumps(dict(groups=[_group(short)] + [_group(f"Prop{i}") for i in range(1, 5)]))
        if "Invalid response." not in prompt:
            return '{"groups":[]}'
        requested = ast.literal_eval(prompt.split("complete groups for ")[-1][:-1])
        assert raw in requested and short + "_" not in requested
        return json.dumps(dict(groups=[_group(uid) for uid in requested]))

    merged = _parallel(binding, run, batches=partition_object_batches(binding, first_batch_size=5, batch_size=5))
    assert {author.sanitize_uid(g["uid"]) for g in merged["groups"]} == {
        short, short + "_", *{f"Prop{i}" for i in range(1, 10) if i != 5}
    }


@pytest.mark.parametrize("reverse", [False, True])
def test_fixed_uids_resolves_canonical_roles_independent_of_order(tmp_path, reverse):
    short = "A" * 39
    first, second = short + " X", short + "_"
    binding = _binding(2)
    binding["objects"][0].update(uid=first, role="locked")
    binding["objects"][1].update(uid=second, role="editable")
    if reverse:
        binding["objects"].reverse()
    spec = dict(groups=[_group(first, at=[1, 0, 0]), _group(second, at=[-1, 0, 0])])
    runner = Mock(return_value=json.dumps(spec))
    scene_dir, _ = author.author_and_compile(_observation(), binding, tmp_path, runner=runner, max_repairs=0)
    scene = author.Scene.load(scene_dir)
    assert author.fixed_uids(scene.instances, binding) == {short + "_"}
    # World styles resolve raw IDs with the same order independence.
    world_binding = dict(binding, style="lowpoly")
    assert author.fixed_uids([first, second], world_binding) == {first}


def test_extract_failing_uids_strips_overlap_component_suffixes():
    spec = dict(groups=[_group("Walls"), _group("WindowReveal"), _group("Floor")])
    err = "Walls:12 / WindowReveal:3 overlap 0.88826 L, XYZ bounds [0.087, 0.046, 0.2225] m. Pull flush and seal corners."
    assert extract_failing_uids(err, spec, _binding(0)) == ["Walls", "WindowReveal"]
    bad = "Walls:bad / WindowReveal:3 overlap 0.88826 L, XYZ bounds [0.087, 0.046, 0.2225] m. Pull flush and seal corners."
    assert extract_failing_uids(bad, spec, _binding(0)) == []


def test_surgical_prompt_includes_measured_support_stability_hints():
    import numpy as np
    import trimesh
    from scenon.core.scene import Scene

    scene = Scene()
    scene.add_world("Vase", "Vase", trimesh.transformations.translation_matrix([0.2, 0.5, 0.3]),
                    trimesh.creation.box([0.2, 0.2, 0.2]), {})
    stem = trimesh.creation.box([0.04, 0.1, 0.04]).apply_translation([0.2, 0.65, 0.34])
    bloom = trimesh.creation.box([0.2, 0.1, 0.4]).apply_translation([0.2, 0.75, 0.20])
    scene.add_world("Bouquet", "Bouquet", np.eye(4), trimesh.util.concatenate([stem, bloom]), {})
    spec = dict(groups=[_group("Vase"), _group("Bouquet")])
    err = "Vase -> Bouquet support gap=0.0000 m, stable=False. Center base under child on actual top and clear upper overhangs."
    prompt = build_surgical_repair_prompt(_observation(), _binding(0), spec, err, ["Vase", "Bouquet"],
                                          compact_anchors_fn=author._compact_anchors, scene=scene)
    assert "Measured support stability hints:" in prompt
    assert "Vase -> Bouquet: child_com_xz=" in prompt
    assert "contact_center_xz=[0.2, 0.34]" in prompt
    assert "shift_upper_by_xz=[0.0, 0.137] m" in prompt

    # Hovering 7 mm second foot must NOT bias the hint away from the true grounded foot at x=0.
    s2 = Scene()
    s2.add_world("Deck", "Deck", np.eye(4), trimesh.creation.box([.5, .1, .5]).apply_translation([0, -.05, 0]), {})
    two_foot = trimesh.util.concatenate([
        trimesh.creation.box([.02, .16, .02]).apply_translation([0, .08, 0]),
        trimesh.creation.box([.16, .08, .12]).apply_translation([.06, .20, 0]),
        trimesh.creation.box([.02, .153, .02]).apply_translation([.12, .0835, 0]),
    ])
    s2.add_world("Bench", "Bench", np.eye(4), two_foot, {})
    err2 = "Deck -> Bench support gap=0.0000 m, stable=False. Center base under child on actual top and clear upper overhangs."
    p2 = build_surgical_repair_prompt(_observation(), _binding(0), dict(groups=[_group("Deck"), _group("Bench")]),
                                      err2, ["Deck", "Bench"], compact_anchors_fn=author._compact_anchors, scene=s2)
    assert "Deck -> Bench: child_com_xz=[0.06, 0.0], contact_center_xz=[0.0, 0.0], shift_upper_by_xz=[-0.06, 0.0] m" in p2

    # Malformed scene instances (including raising properties) skip hints cleanly instead of crashing.
    class _BrokenProp:
        @property
        def world_mesh(self):
            raise ValueError("mesh unavailable")

    bad_scene = type("S", (), {"instances": {"Deck": _BrokenProp(),
                                             "Bench": type("I", (), {"world_mesh": lambda self: 1 / 0})()}})()
    p3 = build_surgical_repair_prompt(_observation(), _binding(0), dict(groups=[_group("Deck"), _group("Bench")]),
                                      err2, ["Deck", "Bench"], compact_anchors_fn=author._compact_anchors, scene=bad_scene)
    assert "Measured support stability hints:" not in p3


def _solid(low, high=1., *, x=0., z=0., radius=.2, collision=True):
    bounds = [[x - radius, low, z - radius], [x + radius, high, z + radius]]
    mesh = trimesh.creation.box(bounds=bounds) if math.isfinite(low + high) else SimpleNamespace(bounds=bounds)
    return SimpleNamespace(collision=collision, world_mesh=lambda: mesh)


def _seating_scene(**instances):
    instances.setdefault("Floor", _solid(-.2, 0., radius=2.))
    return SimpleNamespace(instances=instances), dict(groups=[_group(u) for u in instances])


def test_seating_shallow_dips_only_preserves_input_and_horizontal_precision():
    scene, spec = _seating_scene(
        A=_solid(-.0027), B=_solid(-.08), C=_solid(-.12), Deep=_solid(-.25),
        Flush=_solid(-.01, 0.), Low=_solid(-.01, .04, x=-1.), Noise=_solid(-.0001),
        WallNorth=_solid(-.05), Floating=_solid(.01), Ghost=_solid(-.08, collision=False),
        Outside=_solid(-.05, x=2.2), Beyond=_solid(-.05, z=-2.3), Partial=_solid(-.005, x=2.1),
        Broken=_solid(float("nan"), collision=False))
    spec["groups"][0]["at"] = [.123456789, -.0027, -.987654321]
    original = deepcopy(spec)
    seated, lifts = seat_shallow_floor_dips(spec, scene, _observation(), {})
    assert lifts == pytest.approx(dict(A=.0032, B=.0805, C=.1205, Partial=.0055))
    assert seated["groups"][0]["at"] == [.123456789, -.0027 + lifts["A"], -.987654321]
    assert seated["groups"][1]["at"] == [0., .0805, 0.]
    for old, new in zip(spec["groups"], seated["groups"]):
        if old["uid"] not in lifts:
            assert new == old
    seated["groups"][0]["parts"][0]["size"][0] = 99
    assert spec == original


def test_seating_recessed_floor_uses_only_overlapping_fitted_slab():
    scene, spec = _seating_scene(Floor=_solid(-.21, -.01, radius=2.), Surface=_solid(-.01, 0., radius=.5),
                                 A=_solid(-.009), B=_solid(-.009, x=1.), C=_solid(-.015, x=1.),
                                 Decal=_solid(-.01, 0., x=1., collision=False))
    spec["groups"][2]["at"] = [0., -.009, 0.]
    seated, lifts = seat_shallow_floor_dips(spec, scene, _observation(), {})
    assert lifts == pytest.approx(dict(A=.0095, C=.0055))
    assert seated["groups"][2]["at"] == [0., -.009 + lifts["A"], 0.]
    assert seated["groups"][1] == spec["groups"][1]


def test_rigid_root_uses_largest_dip_and_lifts_supported_and_attached_descendants():
    scene, spec = _seating_scene(A=_solid(-.075), B=_solid(-.08), C=_solid(0.),
                                 Red_Pot=_solid(1., 1.1), Stem=_solid(1.1, 1.5, collision=False))
    spec["groups"][3]["uid"] = "Red Pot"
    for i, group in enumerate(spec["groups"]):
        group.update(at=[i, i / 4, -i], yaw=i * 10)
    binding = dict(relations=[
        dict(kind="support", parent="Floor", child="A"),
        dict(kind="attach", parent="B", child="C"),
        dict(kind="attach", parent="C", child="A"),
        dict(kind="support", parent="A", child="B"),
        dict(kind="support", parent="C", child="Red Pot"),
        dict(kind="attach", parent="Stem", child="Red_Pot"),
    ])
    seated, lifts = seat_shallow_floor_dips(spec, scene, _observation(), binding)
    assert lifts == pytest.approx(dict.fromkeys(["A", "B", "C", "Red_Pot", "Stem"], .0805))
    for i, group in enumerate(seated["groups"][:-1]):
        assert group == dict(spec["groups"][i], at=[i, i / 4 + .0805, -i])
    assert seated["groups"][-1] == spec["groups"][-1]


def _box(uid, low, high, x=0., width=.2, **kw):
    return dict(uid=uid, at=[x, (low + high) / 2, 0],
                parts=[dict(op="box", size=[width, high - low, .4])], **kw)


def _compile_seating(tmp_path, groups, relations, *, floor_top=0.):
    binding = dict(_binding(0), relations=relations)
    spec = dict(groups=[_box("Floor", -.2, floor_top, width=4.), *groups])
    scene = author.Scene.load(author.compile_spec(spec, tmp_path, binding, "toon"))
    seated, lifts = seat_shallow_floor_dips(spec, scene, {}, binding)
    rebuilt = author.Scene.load(author.compile_spec(seated, tmp_path, binding, "toon"))
    assert seat_shallow_floor_dips(seated, rebuilt, {}, binding) == (seated, {})
    return rebuilt, lifts


@pytest.mark.parametrize("support", ["Floor", "Carpet"])
def test_overhanging_lip_cannot_stand_in_for_projected_support(tmp_path, support):
    box = _box("Box", 0., .3, x=2., width=.6)
    box["parts"].append(dict(op="box", at=[.2, -.165, 0], size=[.1, .03, .2]))
    groups = [box] if support == "Floor" else [_box("Carpet", -.01, 0., width=4.), box]
    edge = dict(kind="support", parent=support, child="Box")
    scene, lifts = _compile_seating(tmp_path, groups, [edge], floor_top=0. if support == "Floor" else -.01)
    assert lifts == {}
    shifted = scene.instances["Box"].world_mesh().apply_translation([0., .0305, 0.])
    assert shifted.bounds[0, 1] == pytest.approx(.0005, abs=1e-6)
    gap, *_ = _surface(scene.instances[support].world_mesh(), shifted, [0, 1, 0])
    assert gap == pytest.approx(.0305, abs=1e-6)


def test_declared_carpet_support_requires_projected_contact(tmp_path):
    groups = [_box("Mat", -.01, 0.), _box("A", -.009, 1., x=1.)]
    edge = dict(kind="support", parent="Mat", child="A")
    assert _compile_seating(tmp_path, groups, [edge], floor_top=-.01)[1] == {}


@pytest.mark.parametrize("bottom,blocked", [(1.01, True), (1.04, False)])
def test_shelf_with_offset_post_uses_mesh_clearance(tmp_path, bottom, blocked):
    shelf = dict(uid="Shelf", parts=[
        dict(op="box", at=[0., bottom + .05, 0.], size=[1.4, .1, .5]),
        dict(op="box", at=[.5, bottom / 2, 0.], size=[.1, bottom, .4]),
    ])
    scene, lifts = _compile_seating(tmp_path, [_box("A", -.025, 1.), shelf], [])
    assert lifts == pytest.approx({} if blocked else {"A": .0255}, abs=1e-6)
    a, shelf = (scene.instances[u].world_mesh() for u in ("A", "Shelf"))
    assert not intersects(a, shelf)
    if blocked:
        assert intersects(a.apply_translation([0., .0255, 0.]), shelf)


@pytest.mark.parametrize("anchor", ["Ceiling", "Wall North"])
@pytest.mark.parametrize("reverse", [False, True])
def test_missing_architectural_attachment_pins_whole_assembly(tmp_path, anchor, reverse):
    groups = [_box("A", -.025, 1.), _box("B", 1., 1.2)]
    parent, child = ("B", anchor) if reverse else (anchor, "B")
    edges = [dict(kind="support", parent="A", child="B"), dict(kind="attach", parent=parent, child=child)]
    assert _compile_seating(tmp_path, groups, edges)[1] == {}


@pytest.mark.parametrize("uid,low,high,floor_top,base", [
    ("Pad", -.03, -.02, -.01, -.02),
    ("Rug", -.01, .01, 0., .01),
    ("Carpet", -.01, .002, -.01, -.009),
])
def test_ground_slab_stays_put_and_only_fitted_carpet_allows_seating(tmp_path, uid, low, high, floor_top, base):
    groups = [_box(uid, low, high, width=1.), _box("Table", base, 1.)]
    edge = dict(kind="support", parent=uid, child="Table")
    scene, lifts = _compile_seating(tmp_path, groups, [edge], floor_top=floor_top)
    expected = {"Table": high + .0005 - base} if uid == "Carpet" else {}
    assert lifts == pytest.approx(expected, abs=1e-6)
    assert scene.instances[uid].world_mesh().bounds[:, 1] == pytest.approx([low, high], abs=1e-6)
    table_base = scene.instances["Table"].world_mesh().bounds[0, 1]
    assert table_base == pytest.approx(base + expected.get("Table", 0), abs=1e-6)


def test_shared_child_retains_both_supports_after_recompile(tmp_path):
    groups = [_box("C", -.01, 1., -.2), _box("D", -.03, 1., .2), _box("Tray", 1., 1.2, width=.8)]
    edges = [dict(kind="support", parent=u, child="Tray") for u in ("C", "D")]
    scene, lifts = _compile_seating(tmp_path, groups, edges)
    assert lifts == pytest.approx(dict.fromkeys(["C", "D", "Tray"], .0305), abs=1e-6)
    tray_bottom = scene.instances["Tray"].world_mesh().bounds[0, 1]
    for parent in ("C", "D"):
        assert scene.instances[parent].world_mesh().bounds[1, 1] == pytest.approx(tray_bottom, abs=1e-6)
    edges.append(dict(kind="support", parent="Floor", child="C"))
    assert _compile_seating(tmp_path, groups, edges)[1] == {}


def test_seating_uses_compiled_ids_without_resanitizing_truncated_uid():
    short = "A" * 39
    raw, canonical = short + " X", short + "_"
    scene, spec = _seating_scene(**{short: _solid(0.), canonical: _solid(-.02), "B": _solid(1., 1.2)})
    spec["groups"][1]["uid"] = raw
    for parent in (raw, canonical):
        binding = dict(relations=[dict(kind="support", parent=parent, child="B")])
        _, lifts = seat_shallow_floor_dips(spec, scene, _observation(), binding)
        assert lifts == pytest.approx({canonical: .0205, "B": .0205})


@pytest.mark.parametrize("ceiling,observed,blocked", [
    (2.5, 3., True), (None, 2.5, True), (3., 2.5, False), (None, 3., False),
])
def test_ceiling_checks_entire_closure_and_prefers_mesh(ceiling, observed, blocked):
    scene, spec = _seating_scene(A=_solid(-.02), B=_solid(1., 2.476, collision=False), C=_solid(-.01))
    if ceiling is not None:
        scene.instances["Ceiling"] = _solid(ceiling, ceiling + .1)
    obs = dict(has_ceiling=True, ceiling_y=observed)
    binding = dict(relations=[dict(kind="support", parent="A", child="B")])
    _, lifts = seat_shallow_floor_dips(spec, scene, obs, binding)
    expected = dict(C=.0105) if blocked else dict(A=.0205, B=.0205, C=.0105)
    assert lifts == pytest.approx(expected)


@pytest.mark.parametrize("observed", [None, True, float("inf"), 10**400])
def test_seating_skips_when_ceiling_clearance_cannot_be_verified(observed):
    scene, spec = _seating_scene(A=_solid(-.02))
    obs = dict(has_ceiling=True, ceiling_y=observed)
    assert seat_shallow_floor_dips(spec, scene, obs, {}) == (spec, {})


@pytest.mark.parametrize("at", [None, "123", {}, [0, 0], [0, True, 0], [0, "0", 0], [0, 0, float("inf")],
                                [0, 10**400, 0], (0, 0, 0)])
def test_malformed_dependent_pose_skips_whole_component(at):
    scene, spec = _seating_scene(A=_solid(-.01), B=_solid(1., 1.1), C=_solid(-.02, x=1.))
    spec["groups"][1]["at"] = at
    binding = dict(relations=[dict(kind="support", parent="A", child="B")])
    seated, lifts = seat_shallow_floor_dips(spec, scene, {}, binding)
    assert lifts == pytest.approx(dict(C=.0205))
    assert seated["groups"][:2] == spec["groups"][:2]


def test_seating_guards_missing_floor_duplicate_uid_and_invalid_inputs():
    scene, spec = _seating_scene(Red_Pot=_solid(-.01))
    for invalid in (None, {}, {"groups": None}, {"groups": [None]}, dict(groups=[*spec["groups"], _group("Red Pot")])):
        assert seat_shallow_floor_dips(invalid, scene, {}, {}) == (invalid, {})
    for invalid in (None, SimpleNamespace(instances=[]), SimpleNamespace(instances={})):
        assert seat_shallow_floor_dips(spec, invalid, {}, {}) == (spec, {})
    for floor in (_solid(-.2, .05), _solid(-.2, float("nan")), _solid(-.2, 0., collision=False),
                  SimpleNamespace(collision=True, world_mesh=None)):
        scene.instances["Floor"] = floor
        assert seat_shallow_floor_dips(spec, scene, {}, {}) == (spec, {})
    del scene.instances["Floor"]
    assert seat_shallow_floor_dips(spec, scene, {}, {}) == (spec, {})
    scene.instances["FloorSlab"] = _solid(-.2, 0.)
    assert seat_shallow_floor_dips(spec, scene, {}, {})[1] == pytest.approx(dict(Red_Pot=.0105))


@pytest.mark.parametrize("fields,prefix", [
    (dict(yaw="Prop1"), "Invalid group Prop0: yaw must be a number"),
    (dict(at=[0, "Prop1", 0]), "Invalid group Prop0:"),
    (dict(pattern="Prop1"), "Invalid group Prop0:"),
    (dict(parts=[dict(op="box")]), "Invalid part in Prop0: 'size'"),
    (dict(parts=[dict(op="box", size=[1, "Prop1", 1])]), "Invalid part in Prop0:"),
    (dict(parts=[dict(op="rod", a=[0], b=[0], rot=[1, 0, 0])]), "Invalid part in Prop0:"),
    (dict(parts=[dict(op="Prop1")]), "Unsupported anime part op 'prop1' in Prop0"),
    (dict(parts=[None]), "Invalid part in Prop0"),
])
def test_group_and_part_errors_only_repair_the_owning_group(tmp_path, fields, prefix):
    binding = _binding(2)
    spec = dict(groups=[dict(_group("Prop0"), **fields), _group("Prop1", yaw=35)])
    with pytest.raises(ValueError) as error:
        author.compile_anime_spec(spec, tmp_path, binding, "toon")
    message = str(error.value)
    assert message.startswith(prefix)
    assert extract_failing_uids(message, spec, binding) == ["Prop0"]
    assert extract_failing_uids("could not convert string to float: 'Prop1'", spec, binding) == []

    patch = dict(groups=[_group("Prop0")])
    runner = Mock(side_effect=[json.dumps(spec), json.dumps(patch)])
    _, merged = author.author_and_compile(_observation(), binding, tmp_path, runner=runner)
    assert _payload(runner.call_args.args[0], "Repair ONLY these exact group uids:") == ["Prop0"]
    assert merged["groups"] == [_group("Prop0"), spec["groups"][1]]
    assert json.loads((tmp_path / "stage3_trace.json").read_text()) == [
        dict(attempt=0, mode="single", status="error", error=message),
        dict(attempt=1, mode="surgical", repair_uids=["Prop0"], status="ok"),
    ]


def test_stage3_recompiles_before_strict_validation_and_records_lift(tmp_path, monkeypatch):
    monkeypatch.setattr(batch_author, "author_images", lambda *_: [])
    compile_spec = Mock(wraps=author.compile_spec)
    monkeypatch.setattr(author, "compile_spec", compile_spec)
    validate = Mock(wraps=author.validate_strict_geometry)
    monkeypatch.setattr(author, "validate_strict_geometry", validate)
    floor = dict(uid="Floor", parts=[dict(op="box", size=[4, .2, 4], at=[0, -.1, 0])])
    spec = dict(groups=[floor, _group("Prop0", at=[.1, .08, .2])])
    runner = Mock(return_value=json.dumps(spec))
    folder, result = author.author_and_compile(_observation(), _binding(1, "genshin"), tmp_path,
                                               runner=runner, max_repairs=0)
    assert runner.call_count == 1 and compile_spec.call_count == 2 and validate.call_count == 1
    for scene in (validate.call_args.args[0], author.Scene.load(folder)):
        assert scene.instances["Prop0"].world_mesh().bounds[0, 1] == pytest.approx(.0005, abs=1e-6)
    assert result["groups"][1]["at"] == pytest.approx([.1, .1005, .2], abs=1e-6)
    assert json.loads((tmp_path / "stage3_spec.json").read_text()) == result
    entry, = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert entry.pop("grounded_lifts") == pytest.approx(dict(Prop0=.0205), abs=1e-6)
    assert entry == dict(attempt=0, mode="single", status="ok")


def test_trace_records_terminal_request_error_and_tolerates_write_failure(tmp_path, monkeypatch):
    message = "request failed " + "x" * 600
    runner = Mock(side_effect=RuntimeError(message))
    with pytest.raises(RuntimeError, match="request failed"):
        author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)
    assert json.loads((tmp_path / "stage3_trace.json").read_text()) == [
        dict(attempt=0, mode="single", status="error", error=message[:500])]
    monkeypatch.setattr(batch_author, "write", Mock(side_effect=OSError("read only")))
    with pytest.raises(RuntimeError, match="request failed"):
        author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)


@pytest.mark.parametrize("anchor", ["Floor", "Walls", "Ceiling", "Roof", "WallNorth", "Mat"])
@pytest.mark.parametrize("reverse", [True, False])
def test_attachment_to_stationary_surface_pins_entire_component(anchor, reverse):
    instances = dict(Floor=_solid(-.21, -.01, radius=2.), Mat=_solid(-.01, .002),
                     A=_solid(-.03), B=_solid(1., 1.2))
    instances.setdefault(anchor, _solid(3., 3.2, collision=False))
    scene, spec = _seating_scene(**instances)
    a, b = (anchor, "B") if reverse else ("B", anchor)
    edges = [dict(kind="attach", parent=a, child=b), dict(kind="support", parent="A", child="B")]
    assert seat_shallow_floor_dips(spec, scene, {}, dict(relations=edges)) == (spec, {})


@pytest.mark.parametrize("base,allowed", [(0., False), (-.022, False), (-.023, True)])
def test_declared_floor_support_limits_gap_on_attached_member(base, allowed):
    scene, spec = _seating_scene(A=_solid(-.03), B=_solid(base))
    edges = [dict(kind="attach", parent="A", child="B"), dict(kind="support", parent="Floor", child="B")]
    _, lifts = seat_shallow_floor_dips(spec, scene, {}, dict(relations=edges))
    assert lifts == pytest.approx(dict(A=.0305, B=.0305) if allowed else {})


@pytest.mark.parametrize("obs", [{}, dict(has_ceiling=False)])
@pytest.mark.parametrize("bottom", [1.024, float("nan")])
def test_ceiling_mesh_always_guards_clearance(obs, bottom):
    scene, spec = _seating_scene(A=_solid(-.02), Ceiling=_solid(bottom, 1.5, collision=False))
    assert seat_shallow_floor_dips(spec, scene, obs, {}) == (spec, {})


@pytest.mark.parametrize("low,stationary", [(-.03, True), (-.045, False)])
def test_short_foot_and_tall_cabinet_seat_in_one_pass(tmp_path, low, stationary):
    groups = [_box("Foot", low, .039), _box("Cabinet", .039, 1.)]
    edges = [dict(kind="attach", parent="Foot", child="Cabinet")]
    scene, lifts = _compile_seating(tmp_path, groups, edges)
    expected = {} if stationary else dict.fromkeys(["Foot", "Cabinet"], .0005 - low)
    assert lifts == pytest.approx(expected, abs=1e-6)
    assert scene.instances["Foot"].world_mesh().bounds[0, 1] == pytest.approx(low if stationary else .0005, abs=1e-6)


@pytest.mark.parametrize("top", [-.002, .0025])
def test_measured_fitted_surface_and_declared_raw_support(top):
    scene, spec = _seating_scene(Floor=_solid(-.21, -.01, radius=2.), Wool_Mat=_solid(-.01, top, radius=1.3),
                                 A=_solid(-.009), B=_solid(-.009, x=1.))
    binding = dict(objects=[dict(uid="Wool Mat")], relations=[
        dict(kind="support", parent="Wool Mat", child="B")])
    _, lifts = seat_shallow_floor_dips(spec, scene, {}, binding)
    assert lifts == pytest.approx(dict(A=top + .0095, B=top + .0095))
    binding["relations"].append(dict(kind="attach", parent="A", child="B"))
    scene.instances["A"] = _solid(-.03)
    assert seat_shallow_floor_dips(spec, scene, {}, binding) == (spec, {})


def test_explicit_floor_support_takes_priority_over_incidental_carpet():
    scene, spec = _seating_scene(Floor=_solid(-.21, -.01, radius=2.), Mat=_solid(-.01, .002), A=_solid(-.009))
    binding = dict(relations=[dict(kind="support", parent="Floor", child="A")])
    assert seat_shallow_floor_dips(spec, scene, {}, binding) == (spec, {})


@pytest.mark.parametrize("other,blocked", [
    (_solid(1.01, 1.1), True), (_solid(.99, 1.1), False), (_solid(0., .01), True),
    (_solid(.5, 1.3, x=.39), False), (_solid(1.01, 1.1, collision=False), False),
    (_solid(float("nan")), True),
])
def test_stationary_collider_rejects_new_or_low_surface_overlap(other, blocked):
    scene, spec = _seating_scene(A=_solid(-.03), Other=other)
    _, lifts = seat_shallow_floor_dips(spec, scene, {}, {})
    assert lifts == pytest.approx({} if blocked else dict(A=.0305))


@pytest.mark.parametrize("normal,allowed", [
    (None, False), ([0, 1, 0], False), ([0, -.2, 1], False), ([0, 0], False), ([0, 0, 0], False),
    ([1, float("nan"), 0], False), ([True, 0, 0], False), ([1, 0, 0], True),
])
def test_external_contact_normal_must_be_valid_and_horizontal(normal, allowed):
    scene, spec = _seating_scene(A=_solid(-.03), Lid=_solid(1., 1.1, collision=False))
    edge = dict(kind="contact", parent="Lid", child="A")
    if normal is not None:
        edge["normal"] = normal
    _, lifts = seat_shallow_floor_dips(spec, scene, {}, dict(relations=[edge]))
    assert lifts == pytest.approx(dict(A=.0305) if allowed else {})
    attach = dict(kind="attach", parent="A", child="Lid")
    _, lifts = seat_shallow_floor_dips(spec, scene, {}, dict(relations=[edge, attach]))
    assert lifts == pytest.approx(dict(A=.0305, Lid=.0305))


@pytest.mark.parametrize("problem", [IndexError, KeyError, OSError, ZeroDivisionError, RuntimeError, ValueError,
                                     TypeError, [[0, 1, 2]], [[0, 0, 0], [1, float("inf"), 1]]])
def test_unverifiable_noncolliding_member_prevents_lift(problem):
    mesh = Mock(side_effect=problem) if isinstance(problem, type) else Mock(return_value=SimpleNamespace(bounds=problem))
    scene, spec = _seating_scene(A=_solid(-.02), Trim=SimpleNamespace(collision=False, world_mesh=mesh))
    binding = dict(relations=[dict(kind="attach", parent="A", child="Trim")])
    assert seat_shallow_floor_dips(spec, scene, {}, binding) == (spec, {})


def test_missing_dependent_group_or_deep_dip_prevents_lift():
    scene, spec = _seating_scene(A=_solid(-.02), Trim=_solid(-.121))
    binding = dict(relations=[dict(kind="attach", parent="A", child="Trim")])
    assert seat_shallow_floor_dips(spec, scene, {}, binding) == (spec, {})
    scene.instances["Trim"] = _solid(.1)
    spec["groups"].pop(1)
    assert seat_shallow_floor_dips(spec, scene, {}, binding) == (spec, {})


@pytest.mark.parametrize("group", [{}, *[dict(uid=v) for v in (None, 0, True, [], {}, "", "  ", "!!!", "___")]])
def test_invalid_group_identifier_never_compiles_as_fallback(tmp_path, group):
    spec = dict(groups=[_group("Obj"), dict(group, parts=_group("A")["parts"])])
    with pytest.raises(ValueError, match="^Invalid group at index 1: missing or invalid uid$") as exc:
        author.compile_anime_spec(spec, tmp_path, _binding(0), "toon")
    assert extract_failing_uids(str(exc.value), spec, {}) == []


@pytest.mark.parametrize("field", ["at", "yaw", "pattern"])
@pytest.mark.parametrize("bad", [True, float("inf"), float("nan"), 10**400, "bad", "0"])
def test_invalid_group_numbers_are_attributed_before_world_group(tmp_path, field, bad):
    group = _group("Red Pot", **{field: [0, bad, 0] if field == "at" else bad})
    spec = dict(groups=[group])
    with pytest.raises(ValueError, match="^Invalid group Red_Pot:") as exc:
        author.compile_anime_spec(spec, tmp_path, _binding(0), "toon")
    assert extract_failing_uids(str(exc.value), spec, {}) == ["Red_Pot"]


@pytest.mark.parametrize("pattern", [0.0, 1.5])
def test_pattern_requires_an_integer(tmp_path, pattern):
    with pytest.raises(ValueError, match="^Invalid group Table: pattern must be an integer$"):
        author.compile_anime_spec(dict(groups=[_group("Table", pattern=pattern)]), tmp_path, _binding(0), "toon")


@pytest.mark.parametrize("part", [
    dict(op="box", size=[1, "2", 3]), dict(op="box", size=[1, 2, 3], r="0.25"),
    dict(op="rod", a=[0, 0, 0], b=[0, 1, 0], r="0.25"),
    dict(op="box", size=[1, 1, 1], rot=[1, 2]), dict(op="box", size=[1, 1, 1], at="123"),
    dict(op="box", size={"1": 1, "2": 2, "3": 3}), dict(op="box", size=[True, 1, 1]),
    dict(op="loft", size=[1, 1, 1], profile=[[0, 1, 1], [1, 1, float("inf")]]),
    dict(op="ball", radii=[1, 1, 10**400]), dict(op="ball", radii=[1, 1]), dict(op="ball", radius=False),
    dict(op="rod", a=[0, 0, 0], b=[0, 1, 0], r=float("nan")), dict(op="rod", a="123", b=[0, 1, 0]),
    dict(op="rod", a=[0, 0, 0], b=[0, 1, True]), dict(op="pipe", path=["123", [0, 1, 0]]),
    dict(op="pipe", path=[[0, 0, 0], [0, 1, 0]], r=10**400), dict(op="ball", rot=[0, float("inf"), 1]),
])
def test_malformed_part_geometry_is_attributed_to_its_group(tmp_path, part):
    spec = dict(groups=[dict(uid="Red Pot", parts=[part])])
    with pytest.raises(ValueError, match="^Invalid part in Red_Pot:") as exc:
        author.compile_anime_spec(spec, tmp_path, _binding(0), "toon")
    assert extract_failing_uids(str(exc.value), spec, {}) == ["Red_Pot"]


@pytest.mark.parametrize("line", ["Invalid group Table_: bad yaw", "Invalid part in Table_: bad size",
                                  "Unsupported anime part op 'bad' in Table_", "Invalid part in Table: top",
                                  "Invalid group Table: top", "Invalid group Table: top: bad yaw",
                                  "Invalid part in Table: top: bad size"])
def test_structured_compiler_errors_reject_raw_aliases_and_ambiguity(line):
    spec = dict(groups=[_group("Table_"), _group("Table: top")])
    assert extract_failing_uids(line, spec, {}) == []
    assert extract_failing_uids("Group Table has no parts\n" + line, spec, {}) == []
    assert extract_failing_uids("Invalid part in Table: bad size", spec, {}) == ["Table"]
    assert extract_failing_uids("Invalid group Table: topping", spec, {}) == ["Table"]


@pytest.mark.parametrize("duplicate,count", [(False, 1), (True, 2), (True, 10)])
def test_setup_failure_traced_before_any_request(tmp_path, duplicate, count):
    obs, binding, runner = _observation(), _binding(count), Mock()
    if duplicate:
        binding["objects"][1]["uid"] = "Prop0"
    else:
        del obs["floor_bounds"]
    work = tmp_path / "new" / "work"
    with pytest.raises(ValueError if duplicate else KeyError) as exc:
        author.author_and_compile(obs, binding, work, runner=runner, parallel_batches=True)
    runner.assert_not_called()
    assert json.loads((work / "stage3_trace.json").read_text()) == [
        dict(attempt=-1, mode="setup", status="error", error=str(exc.value))]


@pytest.mark.parametrize("setup", [False, True])
def test_unprintable_error_is_traced_and_reraised_unchanged(tmp_path, monkeypatch, setup):
    error = RuntimeError(10**5000)
    runner = Mock(side_effect=error)
    if setup:
        monkeypatch.setattr(batch_author, "author_images", Mock(side_effect=error))
    with pytest.raises(RuntimeError) as exc:
        author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)
    assert exc.value is error
    assert runner.call_count == (0 if setup else 1)
    assert json.loads((tmp_path / "stage3_trace.json").read_text()) == [
        dict(attempt=-1 if setup else 0, mode="setup" if setup else "single",
             status="error", error="RuntimeError: <unprintable error>")]


def test_unprintable_compile_error_can_still_request_repair(tmp_path, monkeypatch):
    spec = dict(groups=[_group("Prop0")])
    runner = Mock(return_value=json.dumps(spec))
    compile_spec = author.compile_spec

    def fail_once(*args, **kwargs):
        if runner.call_count == 1:
            raise RuntimeError(10**5000)
        return compile_spec(*args, **kwargs)

    monkeypatch.setattr(author, "compile_spec", fail_once)
    _, saved = author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)
    assert saved["groups"] == spec["groups"]
    assert runner.call_count == 2
    assert "RuntimeError: <unprintable error>" in runner.call_args.args[0]
    failed, repaired = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert failed["error"] == "RuntimeError: <unprintable error>"
    assert repaired["status"] == "ok"


def test_trace_replaces_surrogates_and_cannot_hide_request_failure(tmp_path, monkeypatch):
    trace = [{"bad\ud800": ["bad\ud800"]}]
    batch_author.write_stage3_trace(tmp_path, trace)
    assert json.loads((tmp_path / "stage3_trace.json").read_text()) == [{"bad?": ["bad?"]}]
    runner = Mock(side_effect=RuntimeError("bad\ud800"))
    with pytest.raises(RuntimeError):
        author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)
    assert json.loads((tmp_path / "stage3_trace.json").read_text())[0]["error"] == "bad?"
    monkeypatch.setattr(batch_author, "write", Mock(side_effect=ValueError("cannot serialize")))
    with pytest.raises(RuntimeError) as exc:
        author.author_and_compile(_observation(), _binding(1), tmp_path, runner=runner)
    assert exc.value is runner.side_effect


def test_truncated_endpoint_beats_raw_sibling_in_partition_and_subset():
    short = "A" * 39
    canonical, raw = short + "_", short + " X"
    edge = dict(kind="support", parent=canonical, child="Tray")
    binding = dict(objects=[dict(uid=u) for u in (canonical, raw, "Tray")], relations=[edge])
    assert partition_object_batches(binding, first_batch_size=1) == [[canonical], [raw, "Tray"]]
    assert batch_author._subset(binding, {short})["relations"] == []
    assert batch_author._subset(binding, {canonical})["relations"] == [edge]


def test_float32_dip_thresholds_and_recompiled_limit(tmp_path):
    scene, spec = _seating_scene(Noise=_solid(-.000109), Dip=_solid(-.000111),
                                 Edge=_solid(-.120009), Deep=_solid(-.120011))
    _, lifts = seat_shallow_floor_dips(spec, scene, {}, {})
    assert lifts == pytest.approx(dict(Dip=.000611, Edge=.120509))
    _, lifts = _compile_seating(tmp_path, [_box("Edge", -.12, .7)], [])
    assert lifts == pytest.approx(dict(Edge=.1205), abs=1e-6)


def test_seating_preserves_exact_normalized_lighting(tmp_path):
    lighting = dict(lights=[dict(at=[0, 2, 0], energy=e) for e in (1.1, 1.4, 1.7, 3.1)])
    expected = author._sanitize_anime_lighting(dict(lighting=lighting), "toon")
    for low in (0., -.02):
        spec = dict(groups=[_box("Floor", -.2, 0, width=4.), _box("Prop0", low, .8)], lighting=lighting)
        folder, saved = author.author_and_compile(_observation(), _binding(1), tmp_path,
                                                 runner=Mock(return_value=json.dumps(spec)), max_repairs=0)
        assert saved["lighting"] == expected
        assert json.loads((folder / "world.json").read_text())["lights"] == expected["lights"]
        trace, = json.loads((tmp_path / "stage3_trace.json").read_text())
        assert ("grounded_lifts" in trace) == (low < 0.)


@pytest.mark.parametrize("reverse", [True, False])
def test_seating_accounts_for_clearance_created_by_another_lift(tmp_path, reverse):
    groups = [_box("A", -.02, 1.), _box("Post", -.04, 1.01, x=.5), _box("Shelf", 1.01, 1.1, width=1.4)]
    edge = dict(kind="attach", parent="Post", child="Shelf")
    _, lifts = _compile_seating(tmp_path, groups[::-1] if reverse else groups, [edge])
    assert lifts == pytest.approx(dict(A=.0205, Post=.0405, Shelf=.0405), abs=1e-6)


@pytest.mark.parametrize("post_x", [.15, .149])
def test_flush_post_contact_does_not_allow_lifting_into_shelf(tmp_path, post_x):
    shelf = dict(uid="Shelf", parts=[
        dict(op="box", at=[0., 1.06, 0.], size=[1.4, .1, .5]),
        dict(op="box", at=[post_x, .505, 0.], size=[.1, 1.01, .4]),
    ])
    _, lifts = _compile_seating(tmp_path, [_box("A", -.025, 1.), shelf], [])
    assert lifts == {}


@pytest.mark.parametrize("bad_uid", ["!!!", "___"])
def test_punctuation_only_uids_never_impersonate_obj_in_repair_or_binding(tmp_path, bad_uid):
    binding = _binding(1)
    binding["objects"][0].update(uid=bad_uid, role="locked", origin="observed", evidence=[1])
    assert author.fixed_uids(["Obj"], binding) == set()
    spec = dict(groups=[_box("Obj", 0., 1.)])
    author.compile_anime_spec(spec, tmp_path, binding, "toon")
    assert json.loads((tmp_path / "world.json").read_text())["objects"]["Obj"]["origin"] == "inferred"
    with pytest.raises(ValueError, match="Invalid binding uid"):
        author.author_and_compile(_observation(), binding, tmp_path,
                                  runner=Mock(return_value=json.dumps(spec)), max_repairs=0)
    for style in ("lowpoly", "voxel"):
        with pytest.raises(ValueError, match="Invalid binding uid"):
            author.author_and_compile(_observation(), dict(binding, style=style), tmp_path,
                                      runner=Mock(return_value="{}"), max_repairs=0)

    bad = dict(groups=[dict(_group("Obj"), yaw="bad"), _group(bad_uid)])
    prompt, state = batch_author.repair_request(
        "full", _observation(), _binding(0), bad, "", "Invalid group Obj: yaw must be a number",
        surgical_state=None, is_world=False, textured=False, compact_anchors_fn=author._compact_anchors)
    assert state is None and "complete corrected JSON object" in prompt


def test_unprintable_compiler_exceptions_are_preserved(monkeypatch, tmp_path):
    monkeypatch.setattr(author.CreationWorld, "box", Mock(side_effect=KeyError(10 ** 5000)))
    spec = dict(groups=[_group("Prop0")])
    with pytest.raises(ValueError, match="Invalid part in Prop0: KeyError: <unprintable error>"):
        author.author_and_compile(_observation(), _binding(0), tmp_path,
                                  runner=Mock(return_value=json.dumps(spec)), max_repairs=0)
    trace, = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert trace["status"] == "error" and "Invalid part in Prop0:" in trace["error"]


def test_parallel_surgical_repair_accepts_unchanged_echo_regardless_of_order():
    binding = _binding(2)
    orig_a, orig_b = _box("Prop0", .15, .45, x=-1.), _box("Prop1", .15, .45, x=1.)
    fixed_a, fixed_b = _box("Prop0", 0., .3, x=-1.), _box("Prop1", 0., .3, x=1.)
    spec = dict(groups=[orig_a, orig_b])
    components = [(["Prop0"], "Floating floor-mounted object Prop0"),
                  (["Prop1"], "Floating floor-mounted object Prop1")]

    def runner(prompt, images, model, usage):
        # Worker 1 echoes unchanged original Prop0 AFTER Worker 0 already repaired Prop0.
        if '"Prop0"' in prompt and "Floating floor-mounted object Prop0" in prompt:
            return json.dumps(dict(groups=[fixed_a, orig_b]))
        return json.dumps(dict(groups=[orig_a, fixed_b]))

    merged = batch_author.run_parallel_surgical_repair(
        _observation(), binding, spec, components, [], style="toon", model=None, usage=None,
        runner=runner, compact_anchors_fn=author._compact_anchors)
    assert merged["groups"] == [fixed_a, fixed_b]


def test_full_fallback_after_failed_parallel_repair_still_enforces_required_uids(monkeypatch, tmp_path):
    binding = _binding(2)
    for obj in binding["objects"]:
        obj.update(role="static", mount="floor")
    bad = dict(groups=[_box("Prop0", .15, .45, x=-1.), _box("Prop1", .15, .45, x=1.)])
    partial = dict(groups=[_box("Prop0", 0., .3, x=-1.)])
    calls = []

    def runner(prompt, images, model, usage):
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps(bad)
        if len(calls) <= 3:
            return "{malformed"
        return json.dumps(partial)

    monkeypatch.setattr(batch_author, "author_images", lambda *_: [])
    with pytest.raises(ValueError, match="Missing required fixed bound object ID\\(s\\): \\['Prop1'\\]"):
        author.author_and_compile(_observation(), binding, tmp_path, runner=runner,
                                  max_repairs=2, parallel_batches=True)
