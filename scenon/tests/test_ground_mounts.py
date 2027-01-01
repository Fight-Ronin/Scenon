"""Ground mounting, support exemptions and Stage 3 validation and repair."""
from hashlib import sha256
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from scenon.create import author, batch_author
from scenon.create.author import validate_ground_mounts
from scenon.create.batch_author import extract_failing_uids
from scenon.create.bind import _is_arch_uid, _is_floor_uid, lift_binding
from scenon.tests.test_batch_author import _binding, _box, _group, _observation, _payload, _seating_scene, _solid
from scenon.tests.test_outdoor_authoring import _lift_binding

SHORT = "A" * 39
TRUNCATED = SHORT + "_"
STYLES = ("toon", "ink", "genshin", "endfield")
STRICT_STYLES = ("genshin", "endfield")
FLOATING_LAMP = "Floating floor-mounted object Lamp has min_y=0.800 m (> 0.05 m). Seat its base flush on y=0."
MOUNT_LINKS = [("support", False), ("attach", False), ("attach", True), ("contact", False), ("contact", True)]


@pytest.mark.parametrize("child", ["Upper piece", "Upper_piece"])
def test_ground_mounts_allow_finished_surfaces_and_exempt_other_mounts(child):
    scene, _ = _seating_scene(Flush=_solid(0.), Paved=_solid(.04), Upper_piece=_solid(.8),
                              A=_solid(.5), B=_solid(.5), C=_solid(.5), Legacy=_solid(.5))
    objects = [dict(uid=uid, mount="floor") for uid in ("Flush", "Paved", "Upper piece", "Missing")]
    objects.extend([dict(uid="A", mount="wall"), dict(uid="B", mount="ceiling"),
                    dict(uid="C", mount="object"), dict(uid="Legacy")])
    validate_ground_mounts(scene, dict(objects=objects, relations=[dict(kind="support", parent="Flush", child=child)]))


@pytest.mark.parametrize("floor,top,solid,limit", [
    ("Floor", .03, True, .08), ("FloorSlab", .03, False, .05),
    ("FloorSlab_2", .03, True, .08), ("ground_2", .03, True, .08),
    ("FloorSlab", .1, True, .05), ("Floor", -.02, True, .03), ("Floor", -.06, True, .05),
])
def test_ground_mounts_use_only_solid_near_zero_floor_tops(floor, top, solid, limit):
    instances = {floor: _solid(-.2, top, collision=solid), "Near": _solid(.07), "Far": _solid(.2)}
    binding = dict(objects=[dict(uid=u, mount="floor") for u in instances],
                   relations=[dict(kind="support", parent=floor, child="Far")])
    with pytest.raises(ValueError) as error:
        validate_ground_mounts(SimpleNamespace(instances=instances), binding)
    assert f"(> {limit:.2f} m)" in str(error.value)
    assert extract_failing_uids(str(error.value), {}, binding) == (["Far"] if limit == .08 else ["Near", "Far"])


@pytest.mark.parametrize("offset", [dict(x=5.), dict(z=-5.)])
def test_floor_height_is_local_to_each_mount(offset):
    scene, _ = _seating_scene(Floor_2=_solid(-.1, .04, **offset), Floating=_solid(.07),
                              Flush=_solid(.04, **offset), Near=_solid(.07, **offset),
                              High=_solid(.1, **offset))
    binding = dict(objects=[dict(uid=u, mount="floor") for u in scene.instances])
    with pytest.raises(ValueError) as error:
        validate_ground_mounts(scene, binding)
    assert str(error.value).splitlines() == [
        "Floating floor-mounted object Floating has min_y=0.070 m (> 0.05 m). Seat its base flush on y=0.",
        "Floating floor-mounted object High has min_y=0.100 m (> 0.09 m). Seat its base flush on y=0.04.",
    ]


def test_floor_overlap_tolerates_only_coordinate_roundoff():
    scene, _ = _seating_scene(Floor_2=_solid(-.1, .04), Edge=_solid(.07, x=.4 + author.TOL / 2),
                              Beyond=_solid(.07, x=.4 + author.TOL * 2))
    binding = dict(objects=[dict(uid=u, mount="floor") for u in scene.instances])
    with pytest.raises(ValueError) as error:
        validate_ground_mounts(scene, binding)
    assert extract_failing_uids(str(error.value), {}, binding) == ["Beyond"]


@pytest.mark.parametrize("parent", ["Pot Stand", "Pot_Stand"])
def test_unique_alias_can_identify_unbound_support_but_not_bound_child(parent):
    scene, _ = _seating_scene(Pot_Stand=_solid(0., .5), Red_Pot=_solid(.5))
    binding = dict(objects=[dict(uid="Red_Pot", mount="floor")],
                   relations=[dict(kind="support", parent=parent, child="Red_Pot")])
    validate_ground_mounts(scene, binding)
    binding["relations"][0]["child"] = "Red Pot"
    with pytest.raises(ValueError, match="Floating floor-mounted object Red_Pot"):
        validate_ground_mounts(scene, binding)


def test_only_unique_aliases_can_identify_handcrafted_supports():
    scene, _ = _seating_scene(Lamp=_solid(.5), **{"Pot Stand": _solid(0., .5)})
    binding = dict(objects=[dict(uid="Lamp", mount="floor")], relations=[_lamp_link("Pot_Stand")])
    validate_ground_mounts(scene, binding)
    scene.instances["Pot-Stand"] = _solid(0., .5)
    with pytest.raises(ValueError, match="Floating floor-mounted object Lamp"):
        validate_ground_mounts(scene, binding)


@pytest.mark.parametrize("parent", ["Missing", "", " ", "!!!", "Red Pot", "Red_Pot", "Floor", "FloorSlab"])
def test_ground_mounts_require_distinct_existing_nonfloor_support(parent):
    scene, _ = _seating_scene(Red_Pot=_solid(.5), Obj=_solid(0.), FloorSlab=_solid(-.1, 0.))
    binding = dict(objects=[dict(uid="Red_Pot", mount="floor")],
                   relations=[dict(kind="support", parent=parent, child="Red_Pot")])
    with pytest.raises(ValueError, match="Floating floor-mounted object Red_Pot"):
        validate_ground_mounts(scene, binding)


@pytest.mark.parametrize("suffix", [" ", "", "_"])
def test_ground_mounts_preserve_truncated_uid_and_reject_ambiguous_alias(suffix):
    scene, _ = _seating_scene(Stand=_solid(0.), **{SHORT: _solid(.5), TRUNCATED: _solid(.6)})
    spec = dict(groups=[_group(SHORT), _group(SHORT + " X")])
    child = SHORT + suffix
    binding = dict(objects=[dict(uid=g["uid"], mount="floor") for g in spec["groups"]],
                   relations=[dict(kind="support", parent="Stand", child=child)])
    with pytest.raises(ValueError) as error:
        validate_ground_mounts(scene, binding)
    assert extract_failing_uids(str(error.value), spec, binding) == [u for u in (SHORT, TRUNCATED) if u != child]


def test_ground_mounts_guard_malformed_inputs_and_normalize_mount():
    scene, _ = _seating_scene(Prop=_solid(.5))
    for binding in (None, [], dict(objects=None), dict(objects=42), dict(objects=[None, {}, dict(uid="Prop", mount=[])])):
        validate_ground_mounts(scene, binding)
    binding = dict(objects=[dict(uid="Prop", mount=" Floor ")])
    for malformed in (None, SimpleNamespace(instances=[])):
        validate_ground_mounts(malformed, binding)
    with pytest.raises(ValueError, match="Floating floor-mounted object Prop"):
        validate_ground_mounts(scene, binding)


def _unmeasurable_instances():
    def instance(bounds, faces=((0, 1, 2),)):
        mesh = SimpleNamespace(bounds=bounds, vertices=[[0., 0., 0.]] * 3, faces=faces)
        return SimpleNamespace(world_mesh=lambda: mesh)

    return dict(Empty=instance([[0., .5, 0.], [1., 1., 1.]], faces=[]),
                Bad=instance([[0., .5, 0.]]), Nonfinite=instance([[0., .5, 0.], [1., math.inf, 1.]]),
                Ragged=instance([[0., .5], [1., 1., 1.]]), Missing=SimpleNamespace(),
                Nonnumeric=instance([[0., "bad", 0.], [1., 1., 1.]]), Floor=SimpleNamespace(collision=True))


def test_ground_mounts_skip_unmeasurable_meshes():
    instances = _unmeasurable_instances()
    binding = dict(objects=[dict(uid=u, mount="floor") for u in instances])
    validate_ground_mounts(SimpleNamespace(instances=instances), binding)


@pytest.mark.parametrize("floor,prop", [(_box("FloorSlab", -.1, .04), _box("Prop0", .07, .27)),
                                        (_box("Floor", -.125, 0.), _box("Prop0", .05, .13))])
def test_ground_mounts_tolerate_glb_rounding(tmp_path, floor, prop):
    binding = _binding(1)
    binding["objects"][0]["mount"] = "floor"
    scene = author.Scene.load(author.compile_spec(dict(groups=[floor, prop]), tmp_path, binding, "toon"))
    top = scene.instances[floor["uid"]].world_mesh().bounds[1, 1]
    base = scene.instances["Prop0"].world_mesh().bounds[0, 1]
    if floor["uid"] == "FloorSlab":
        assert top > .04 and base == pytest.approx(.07)
    else:
        assert top == 0. and base > .05
    validate_ground_mounts(scene, binding)


def _run_author(tmp_path, binding, *attempts):
    runner = Mock(side_effect=[json.dumps(dict(groups=groups)) for groups in attempts])
    with patch.object(batch_author, "author_images", return_value=[]):
        folder, result = author.author_and_compile(_observation(), binding, tmp_path, runner=runner,
                                                  max_repairs=len(attempts) - 1)
    return folder, result, runner.call_args.args[0]


@pytest.mark.parametrize("style", ["toon", "genshin"])
def test_floating_floor_mount_triggers_surgical_repair(tmp_path, style):
    binding = _binding(2, style)
    binding["objects"][0].update(uid="Prop zero", mount="floor", base_y=0.)
    other, repair = _box("Prop1", 0., .2, x=1.), _box("Prop_zero", 0., .2)
    spec = dict(groups=[_box("Prop zero", .12, .32), other])
    _, result, _, _ = _repair_once(tmp_path, binding, spec["groups"], [repair])
    message = "Floating floor-mounted object Prop_zero has min_y=0.120 m (> 0.05 m). Seat its base flush on y=0."
    assert extract_failing_uids(message, spec, binding) == ["Prop_zero"]
    assert extract_failing_uids(message + " extra", spec, binding) == []
    first = json.loads((tmp_path / "stage3_trace.json").read_text())[0]
    assert first == dict(attempt=0, mode="single", status="error", error=message)
    assert result["groups"] == [repair, other]


def _repair_once(tmp_path, binding, initial, patch):
    folder, result, prompt = _run_author(tmp_path, binding, initial, patch)
    first, second = json.loads((tmp_path / "stage3_trace.json").read_text())
    assert first["attempt"] == 0 and first["status"] == "error"
    expected = sorted(group["uid"] for group in patch)
    assert second == dict(attempt=1, mode="surgical", repair_uids=expected, status="ok")
    assert sorted(_payload(prompt, "Repair ONLY these exact group uids:")) == expected
    return folder, result, prompt, first["error"]


@pytest.mark.parametrize("style,missing", [("toon", True), ("genshin", True), ("genshin", False)])
def test_surgical_repair_collects_mixed_failures(tmp_path, style, missing):
    binding = _binding(2 if missing else 1, style)
    binding["objects"][0]["mount"] = "floor"
    initial, patch = [_box("Prop0", .2, .4)], [_box("Prop0", 0., .2)]
    if missing:
        patch.append(_box("Prop1", 0., .2, x=1.))
        diagnostic = "Missing required fixed bound object ID(s): ['Prop1']"
    else:
        initial.append(_box("Floor", -.1, .08, width=4.))
        patch.append(_box("Floor", -.1, 0., width=4.))
        diagnostic = "Floor top_y=0.0800 m"
    _, result, prompt, error = _repair_once(tmp_path, binding, initial, patch)
    assert diagnostic in error and "Floating floor-mounted object Prop0" in error
    assert len(error.splitlines()) == 2 and error in prompt
    assert result["groups"] == patch


def test_surgical_repair_seats_on_finished_slab_without_locked_collision(tmp_path):
    binding = _binding(1, "genshin")
    binding["objects"][0]["mount"] = "floor"
    slab = _box("Floor", -.1, .04, width=4.)
    initial, patch = [slab, _box("Prop0", .12, .32)], [_box("Prop0", .04, .24)]
    folder, result, prompt, error = _repair_once(tmp_path, binding, initial, patch)
    assert error.endswith("(> 0.09 m). Seat its base flush on y=0.04.") and error in prompt
    assert extract_failing_uids(error + " extra", result, binding) == []
    assert result["groups"] == [slab, *patch]
    scene = author.Scene.load(folder)
    top = scene.instances["Floor"].world_mesh().bounds[1, 1]
    assert top > .04
    assert scene.instances["Prop0"].world_mesh().bounds[0, 1] == pytest.approx(top, abs=1e-6)
    assert author.fixed_uids(scene.instances, binding) == {"Floor", "Prop0"}


@pytest.mark.parametrize("slab", ["Floor_2_2", "FloorSlab_2"])
def test_unbound_slab_blocks_locked_penetration(slab):
    assert _is_floor_uid(slab) and _is_arch_uid(slab)
    scene = SimpleNamespace(instances={slab: _solid(-.2, 0., radius=2.), "Prop0": _solid(-.1)})
    with pytest.raises(ValueError, match=f"Locked collision {slab} / Prop0"):
        author.validate_strict_geometry(scene, _binding(1, "genshin"))


def test_safe_error_text_preserves_utf8_safe_tail_only_when_unlimited():
    prefix = "é" * 1500
    exc = ValueError(prefix + "\ud800tail")
    assert batch_author.safe_error_text(exc) == prefix[:500]
    assert batch_author.safe_error_text(exc, None) == prefix + "?tail"


def test_long_diagnostic_authorizes_all_floating_uids_before_truncation(tmp_path):
    binding, initial, patch = _binding(16), [], []
    for index, obj in enumerate(binding["objects"]):
        uid = f"GardenPlanter{index:02}"
        obj.update(uid=uid, mount="floor")
        initial.append(_box(uid, .12, .32, x=index / 4))
        patch.append(_box(uid, 0., .2, x=index / 4))
    _, result, prompt, error = _repair_once(tmp_path, binding, initial, patch)
    shown = prompt.split("Exact error:\n")[1].split("\nCanonical frame")[0]
    assert len(shown) == 1500 and "GardenPlanter15" not in shown and error == shown[:500]
    assert result["groups"] == patch


@pytest.mark.parametrize("style", STRICT_STYLES)
def test_geometry_collision_floating_and_missing_are_repaired_together(tmp_path, style):
    binding = _binding(4, style)
    binding["objects"][2]["mount"] = "floor"
    initial = [_box("Floor", -.1, .08, x=-1.), _box("Prop0", 0., .2),
               _box("Prop1", 0., .2, x=.1), _box("Prop2", .5, .7, x=1.)]
    patch = [_box("Floor", -.1, 0., width=4.), _box("Prop0", 0., .2), _box("Prop1", 0., .2, x=.5),
             _box("Prop2", 0., .2, x=1.), _box("Prop3", 0., .2, x=1.5)]
    _, result, prompt, error = _repair_once(tmp_path, binding, initial, patch)
    assert result["groups"] == patch
    floor, collision, floating, missing = error.splitlines()
    assert floor.startswith("Floor top_y=0.0800 m")
    assert collision.startswith("Locked collision Prop0 / Prop1")
    assert floating.startswith("Floating floor-mounted object Prop2")
    assert missing.startswith("Missing required fixed bound object ID(s): ['Prop3']")
    assert error in prompt


def _contact(parent, child):
    return dict(kind="contact", parent=parent, child=child, normal=[1, 0, 0])


@pytest.mark.parametrize("style", STRICT_STYLES)
def test_missing_contact_uid_only_defers_for_stage3_repair(tmp_path, style):
    binding = dict(_binding(2, style), relations=[_contact("Prop0", "Prop1")])
    initial = [_box("Floor", -.1, 0., width=4.), _box("Prop0", -.02, .18)]
    for compile_fn in (author.compile_spec, author.compile_anime_spec):
        with pytest.raises(ValueError, match="^Missing contact endpoint$"):
            compile_fn(dict(groups=initial), tmp_path, binding, style)
    patch = [_box("Prop1", 0., .2, x=.2)]
    _, result, prompt, error = _repair_once(tmp_path, binding, initial, patch)
    assert error == "Missing required fixed bound object ID(s): ['Prop1']. Emit each using its exact uid."
    assert "Missing contact endpoint" not in prompt
    assert result["groups"][1]["at"][1] == pytest.approx(.1005)
    assert result["groups"][-1] == patch[0]


@pytest.mark.parametrize("parent,child", [("Prop0", "Unknown"), ("Prop0", "Prop0"), ("Prop0", "Editable"),
                                          ("Prop1", "Editable"), ("Prop1", "Prop1")])
def test_missing_fixed_uid_does_not_mask_other_contact_errors(tmp_path, parent, child):
    binding = dict(_binding(2, "genshin"), relations=[_contact("Prop0", "Prop1"), _contact(parent, child)])
    binding["objects"].append(dict(uid="Editable", role="editable"))
    with pytest.raises(ValueError) as error:
        _run_author(tmp_path, binding, [_box("Prop0", 0., .2)])
    assert "Missing required fixed bound object ID(s): ['Prop1']" in str(error.value)
    assert str(error.value).endswith("\nMissing contact endpoint")


@pytest.mark.parametrize("style", STRICT_STYLES)
@pytest.mark.parametrize("missing_edge", ["first", "last", "absent"])
@pytest.mark.parametrize("conflicting", [True, False], ids=["conflicting", "non-unit"])
def test_invalid_normal_is_reported_alongside_missing_uid(tmp_path, style, missing_edge, conflicting):
    contact = _contact("Prop0", "Prop1")
    relations = [contact, dict(contact, normal=[0, 1, 0])] if conflicting else [dict(contact, normal=[2, 0, 0])]
    if missing_edge != "absent":
        relations.insert(0 if missing_edge == "first" else len(relations), _contact("Prop0", "Prop2"))
    binding = dict(_binding(3, style), relations=relations)
    with pytest.raises(ValueError) as error:
        _run_author(tmp_path, binding, [_box("Prop0", 0., .2), _box("Prop1", 0., .2, x=.2)])
    assert "Missing required fixed bound object ID(s): ['Prop2']" in str(error.value)
    assert str(error.value).endswith("\nConflicting or non-unit contact normal")


@pytest.mark.parametrize("style", STYLES)
def test_final_surgical_patch_must_include_missing_fixed_uid(tmp_path, style):
    binding = _binding(2, style)
    binding["objects"][0]["mount"] = "floor"
    with pytest.raises(ValueError) as error:
        _run_author(tmp_path, binding, [_box("Prop0", .5, .7)], [_box("Prop0", 0., .2)])
    assert str(error.value) == "Missing required fixed bound object ID(s): ['Prop1']. Emit each using its exact uid."
    final = json.loads((tmp_path / "stage3_trace.json").read_text())[-1]
    assert final["mode"] == "surgical" and final["repair_uids"] == ["Prop0", "Prop1"]
    assert not (tmp_path / "stage3_spec.json").exists()


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("supported_suffix", ["_", " X"])
def test_compiled_mount_and_support_follow_raw_binding_uid(tmp_path, style, supported_suffix):
    binding = dict(_binding(2, style), relations=[dict(kind="support", parent="Stand", child=SHORT + supported_suffix)])
    binding["objects"][0].update(uid=TRUNCATED, mount="floor")
    binding["objects"][1].update(uid=SHORT + " X", mount="floor")
    groups = [_box("Stand", 0., .5, width=4.), _box(TRUNCATED, .5, .7), _box(SHORT + " X", .5, .7, x=1.)]
    with pytest.raises(ValueError) as error:
        _run_author(tmp_path, binding, groups)
    floating = SHORT if supported_suffix == " X" else TRUNCATED
    assert str(error.value).startswith(f"Floating floor-mounted object {floating} has min_y=0.500 m")
    assert extract_failing_uids(str(error.value), dict(groups=groups), binding) == [floating]


@pytest.mark.parametrize("style", STYLES)
def test_undeclared_support_child_cannot_exempt_truncated_cabinet(tmp_path, style):
    uid = "DisplayCabinetWithDecorativeWhiteDoors1"
    binding = dict(_binding(1, style), relations=[dict(kind="support", parent="Stand", child=uid)])
    binding["objects"][0].update(uid=uid + "_2", mount="floor")
    with pytest.raises(ValueError, match=rf"Floating floor-mounted object {uid}_ has min_y=0\.800 m"):
        _run_author(tmp_path, binding, [_box("Stand", 0., .8), _box(uid + "_2", .8, 1.)])


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("omitted_suffix,sibling_suffix,parent_suffix",
                         [("_", " X", "_"), ("_", " X", " "), (" X", "", "_")], ids=["raw", "alias", "canonical"])
def test_omitted_parent_cannot_claim_compiled_sibling(tmp_path, style, omitted_suffix, sibling_suffix, parent_suffix):
    omitted, sibling = SHORT + omitted_suffix, SHORT + sibling_suffix
    binding = dict(_binding(3, style), relations=[_lamp_link(SHORT + parent_suffix)])
    binding["objects"][0].update(uid=omitted, role="editable", mount="floor")
    binding["objects"][1].update(uid=sibling, mount="wall")
    binding["objects"][2].update(uid="Lamp", mount="object")
    spec = dict(groups=[_box(sibling, .5, .7), _box("Lamp", .8, 1., x=1.)])
    scene = author.Scene.load(author.compile_spec(spec, tmp_path, binding, style))
    assert set(scene.instances) == {TRUNCATED if sibling_suffix else SHORT, "Lamp"}
    for compiled in (False, True):
        _assert_floating_lamp(scene, binding, compiled=compiled)
        check = _assert_floating_lamp if parent_suffix == " " else validate_ground_mounts
        check(scene, binding, compiled=compiled, pending_required=[SHORT if sibling_suffix else TRUNCATED])


@pytest.mark.parametrize("style", STYLES)
def test_omitted_floor_mount_cannot_claim_unbound_compiled_group(tmp_path, style):
    binding = _binding(1, style)
    binding["objects"][0].update(uid=TRUNCATED, role="editable", mount="floor")
    folder, _, _ = _run_author(tmp_path, binding, [_box(SHORT + " Y", .8, 1.)])
    instances = author.Scene.load(folder).instances
    assert set(instances) == {TRUNCATED} and instances[TRUNCATED].world_mesh().bounds[0, 1] == pytest.approx(.8)


def test_handcrafted_raw_instance_and_unbound_long_endpoint():
    scene, _ = _seating_scene(**{TRUNCATED: _solid(.5)})
    binding = dict(objects=[dict(uid=TRUNCATED, mount="floor")])
    with pytest.raises(ValueError, match=f"object {TRUNCATED} has min_y"):
        validate_ground_mounts(scene, binding)
    scene.instances[SHORT] = _solid(.7)
    binding = dict(objects=[dict(uid=SHORT, mount="floor")],
                   relations=[dict(kind="support", parent=SHORT + " X", child=SHORT)])
    validate_ground_mounts(scene, binding)


def _lamp_link(partner, kind="support", reverse=False):
    parent, child = ("Lamp", partner) if reverse else (partner, "Lamp")
    return _contact(parent, child) if kind == "contact" else dict(kind=kind, parent=parent, child=child)


def _assert_floating_lamp(scene, binding, **kwargs):
    with pytest.raises(ValueError) as error:
        validate_ground_mounts(scene, binding, **kwargs)
    assert str(error.value) == FLOATING_LAMP


def _lamp_binding(style, parent, kind="support"):
    lamp = dict(uid="Lamp", anchors=[dict(frame=0, u=1, v=8)])
    if kind == "support":
        lamp.update(role="static", mount="floor")
    return _lift_binding([dict(uid=parent, role="editable"), lamp], [_lamp_link(parent, kind)], indoor=False, style=style)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("mount", ["object", "floor"])
@pytest.mark.parametrize("parent,token", [("Table", "Table"), ("Side Table", "Side Table"), ("Pot_Stand", "Pot Stand")])
def test_missing_support_defers_lamp_only_for_declared_ids(tmp_path, style, mount, parent, token):
    binding = dict(_lamp_binding(style, parent), relations=[_lamp_link(token)])
    binding["objects"][0].update(uid=parent, role="locked")
    binding["objects"][1]["mount"] = mount
    uid = author.sanitize_uid(parent)
    lamp, table = _box("Lamp", .8, 1.), _box(uid, 0., .8)
    patch = [table] if token == parent else [_box("Lamp", 0., .2, x=1.), table]
    _, result, _, error = _repair_once(tmp_path, binding, [lamp], patch)
    missing = f"Missing required fixed bound object ID(s): ['{uid}']. Emit each using its exact uid."
    assert error == (missing if token == parent else f"{FLOATING_LAMP}\n{missing}")
    assert result["groups"] == ([lamp, table] if token == parent else patch)


@pytest.mark.parametrize("style", STRICT_STYLES)
def test_missing_truncated_contact_parent_repairs_only_cabinet(tmp_path, style):
    uid = "DisplayCabinetWithDecorativeWhiteDoors1"
    binding = _lamp_binding(style, uid + "_2", "contact")
    binding["objects"][0]["role"] = "locked"
    assert binding["relations"] == [_contact(uid + "_", "Lamp")] and binding["objects"][1]["mount"] == "object"
    lamp, cabinet = _box("Lamp", .8, 1.), _box(uid, 0., .8)
    _, result, prompt, error = _repair_once(tmp_path, binding, [lamp], [cabinet])
    assert error == f"Missing required fixed bound object ID(s): ['{uid}']. Emit each using its exact uid."
    assert "Missing contact endpoint" not in prompt and result["groups"] == [lamp, cabinet]
    assert author.compile_spec(result, tmp_path / "recompile", binding, style).is_dir()


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("parent,kind", [("Floor", "support"), ("FloorSlab", "support"), ("Ground", "support"),
                                         ("Table", "support"), ("Table", "attach"), ("Table", "contact")])
def test_floor_or_omitted_editable_partner_cannot_exempt_lamp(tmp_path, style, parent, kind):
    binding = _lamp_binding(style, parent, kind)
    lamp, groups = binding["objects"][1], [_box("Lamp", .8, 1.)]
    if parent == "Table":
        assert lamp["mount"] == "object" and lamp["base_y"] == .8
        scene, _ = _seating_scene(Lamp=_solid(.8), Table=_solid(0., .8))
        validate_ground_mounts(scene, binding)
        for instance in _unmeasurable_instances().values():
            scene.instances[parent] = instance
            _assert_floating_lamp(scene, binding)
        del scene.instances[parent]
        validate_ground_mounts(scene, binding, pending_required=[parent])
    else:
        assert lamp["mount"] == "floor" and lamp["base_y"] == 0.
        groups.append(_box(parent, -.1, 0., width=4.))
    with pytest.raises(ValueError, match="Floating floor-mounted object Lamp has min_y=0.800 m"):
        _run_author(tmp_path, binding, groups)


@pytest.mark.parametrize("floor", ["Floor", "FloorSlab", "Ground"])
@pytest.mark.parametrize("kind", ["attach", "contact"])
def test_floor_coupling_cannot_replace_omitted_support(floor, kind):
    objects = [dict(uid=floor), dict(uid="Lamp", anchors=[dict(frame=0, u=1, v=8)])]
    coupling = dict(kind=kind, parent=floor, child="Lamp", normal=[0, 1, 0])
    lamp = _lift_binding(objects, [coupling], indoor=False)["objects"][1]
    assert lamp["mount"] == "floor" and lamp["base_y"] == 0.

    objects.append(dict(uid="Table", role="editable"))
    objects[1]["mount"] = "floor"
    binding = _lift_binding(objects, [_lamp_link("Table"), coupling], indoor=False)
    assert binding["objects"][1]["mount"] == "object"
    scene, _ = _seating_scene(Lamp=_solid(.8), **{floor: _solid(-.1, 0.)})
    _assert_floating_lamp(scene, binding)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("raw_uids,partner,floor", [
    (["floor", "Floor"], "Floor", "Floor_2"), (["Floor", "floor"], "Floor", "Floor"),
    (["floor", "Floor", "Floor_2"], "Floor_2", "Floor_2_2"),
    (["floorslab", "FloorSlab", "FloorSlab_2"], "FloorSlab_2", "FloorSlab_2_2"),
    (["ground", "Ground", "Ground_2"], "Ground_2", "Ground_2_2"),
])
@pytest.mark.parametrize("kind,reverse", MOUNT_LINKS)
def test_disambiguated_floor_cannot_exempt_lamp(tmp_path, style, raw_uids, partner, floor, kind, reverse):
    objects = [dict(uid=uid) for uid in raw_uids] + [dict(uid="Lamp", mount="object")]
    binding = _lift_binding(objects, [_lamp_link(partner, kind, reverse)], style=style)
    floors = [raw_uids[0]] + [uid + "_2" for uid in raw_uids[1:]]
    assert [obj["uid"] for obj in binding["objects"]] == [*floors, "Lamp"]
    assert binding["relations"] == [_lamp_link(floor, kind, reverse)]
    assert binding["objects"][-1]["mount"] == "floor"
    spec = dict(groups=[_box(uid, -.1, 0., x=i) for i, uid in enumerate(floors)] + [_box("Lamp", .8, 1.)])
    scene = author.Scene.load(author.compile_spec(spec, tmp_path, binding, style))
    _assert_floating_lamp(scene, binding, compiled=True)
    binding["objects"][-1]["mount"] = "object"
    _assert_floating_lamp(scene, binding, compiled=True)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("floor", ["Floor", "FloorSlab", "Ground", "Floor2", "Ground2"])
@pytest.mark.parametrize("kind,reverse", MOUNT_LINKS)
def test_object_mount_with_only_floor_link_is_ground_checked(tmp_path, style, floor, kind, reverse):
    assert _is_floor_uid(floor) and _is_arch_uid(floor)
    link = _lamp_link(floor, kind, reverse)
    binding = dict(objects=[dict(uid="Lamp", mount="object")], relations=[link])
    spec = dict(groups=[_box(floor, -.1, 0., width=4.), _box("Stand", 0., .8), _box("Lamp", .8, 1.)])
    scene = author.Scene.load(author.compile_spec(spec, tmp_path, binding, style))
    _assert_floating_lamp(scene, binding, compiled=True)
    for alternate in ("support", "attach", "contact"):
        binding["relations"] = [link, dict(kind=alternate, parent="Stand", child="Lamp")]
        validate_ground_mounts(scene, binding, compiled=True)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("floor", ["Floor", "FloorSlab", "Ground"])
@pytest.mark.parametrize("kind,reverse", MOUNT_LINKS)
@pytest.mark.parametrize("floor_status", ["listed", "implicit", "truncated"])
def test_lift_object_with_floor_link(style, floor, kind, reverse, floor_status):
    objects = [dict(uid="Lamp", anchors=[dict(frame=0, u=1, v=8)])]
    if floor_status == "truncated":
        objects.extend(dict(uid=f"Prop{i}") for i in range(23))
    else:
        objects[0]["mount"] = "object"
    if floor_status != "implicit":
        objects.append(dict(uid=floor))
    link = _lamp_link(floor, kind, reverse)
    if floor_status != "listed" and kind == "contact" and style in STRICT_STYLES:
        with pytest.raises(ValueError, match="^Invalid contact endpoints$"):
            _lift_binding(objects, [link], style=style)
        return
    binding = _lift_binding(objects, [link], style=style)
    assert binding["relations"] == ([link] if floor_status == "listed" else [])
    obj = binding["objects"][0]
    assert obj["mount"] == "floor" and obj["base_y"] == 0. and obj["span_xyz"][1] == .8


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("kind,reverse", MOUNT_LINKS)
@pytest.mark.parametrize("truncated_uid", [None, "Stand", "table_2"], ids=["unlisted", "truncated", "collision"])
def test_lift_object_with_unresolved_partner(style, kind, reverse, truncated_uid):
    objects = [dict(uid="Lamp", mount="object", anchors=[dict(frame=0, u=1, v=8)]), dict(uid="Desk")]
    if truncated_uid:
        objects.extend([dict(uid="Table"), dict(uid="table")])  # Generates the canonical UID table_2.
        objects.extend(dict(uid=f"Prop{i}") for i in range(20))
        objects.append(dict(uid=truncated_uid))  # Object 25 falls outside the binding limit.

    missing = _lamp_link(truncated_uid or "Stand", kind, reverse)
    if kind == "contact" and style in STRICT_STYLES:
        with pytest.raises(ValueError, match="^Invalid contact endpoints$"):
            _lift_binding(objects, [missing], style=style)
        return

    binding = _lift_binding(objects, [missing], style=style)
    assert binding["relations"] == []
    obj = binding["objects"][0]
    assert obj["mount"] == "floor" and obj["base_y"] == 0. and obj["span_xyz"][1] == .8
    scene, _ = _seating_scene(Lamp=_solid(.8), Desk=_solid(0., .8))
    _assert_floating_lamp(scene, binding)

    retained = _lamp_link("Desk", kind, reverse)
    binding = _lift_binding(objects, [missing, retained], style=style)
    assert binding["relations"] == [retained]
    obj = binding["objects"][0]
    assert obj["mount"] == "object" and obj["base_y"] == .8
    validate_ground_mounts(scene, binding)


@pytest.mark.parametrize("prefix,token,expected_probe,retained", [
    ([dict(role="locked"), dict(uid="Chair", role="editable")], "Obj1", "Chair", False),
    ([dict(uid="Table"), dict(uid="table", role="locked"), dict(uid="Stand")], "table_2", "Table", False),
    ([dict(uid="Table"), dict(uid="table", role="locked"), dict(uid="table_2")], "table_2", "table_2_2", True),
    ([dict(role="locked"), dict(label="Obj1")], "Obj1", "Obj1_2", True),
    ([dict(uid="Obj2", role="editable"), dict(role="locked")], "Obj2", "Obj2", True),
])
def test_lift_probe_and_relation_respect_truncated_raw_uid(prefix, token, expected_probe, retained):
    objects = [*prefix, dict(uid="Lamp", mount="object")]
    objects.extend(dict(uid=f"Prop{i}") for i in range(len(objects), 24))
    objects.append(dict(uid=token, role="editable"))
    link = _lamp_link(token)
    capture = SimpleNamespace(frames=[], sizes=np.array([[4, 80]]))
    obs = dict(_observation(), t_canon=np.eye(4), partition={}, camera_floor_path=[], has_ceiling=True)
    binding = lift_binding(capture, obs, dict(objects=objects, relations=[link], probe=dict(uid=token)))
    uids = [obj["uid"] for obj in binding["objects"]]
    assert token in uids and binding["probe"]["uid"] == expected_probe and expected_probe in uids
    assert binding["relations"] == ([dict(link, parent=expected_probe)] if retained else [])
    assert binding["objects"][len(prefix)]["mount"] == ("object" if retained else "floor")


@pytest.mark.parametrize("kind", ["attach", "contact"])
@pytest.mark.parametrize("partner", ["Stand", "FloorLamp", "GroundCover"])
def test_measurable_child_justifies_explicit_object_mount(kind, partner):
    objects = [dict(uid="Lamp", mount="object", anchors=[dict(frame=0, u=1, v=8)]), dict(uid=partner)]
    assert not _is_floor_uid(partner) and not _is_arch_uid(partner)
    edge = _lamp_link(partner, kind, True)
    for links in ([], [_lamp_link("Ground")]):
        binding = _lift_binding(objects, [edge, *links])
        lamp = binding["objects"][0]
        assert lamp["mount"] == "object" and lamp["base_y"] == .8
        scene, _ = _seating_scene(Lamp=_solid(.8), **{partner: _solid(0., .8)})
        validate_ground_mounts(scene, binding)
        del scene.instances[partner]
        _assert_floating_lamp(scene, binding)
        validate_ground_mounts(scene, binding, pending_required=[partner])


def test_reversed_support_and_missing_wall_do_not_require_grounding():
    objects = [dict(uid="Lamp", mount="object"), dict(uid="Floor"),
               dict(uid="WallClock", mount="wall"), dict(uid="Walls")]
    links = [_lamp_link("Floor", reverse=True), dict(kind="attach", parent="Walls", child="WallClock")]
    binding = _lift_binding(objects, links, indoor=False)
    assert binding["objects"][0]["mount"] == "object" and binding["objects"][2]["mount"] == "wall"
    scene, _ = _seating_scene(Lamp=_solid(.8), Floor=_solid(-.1, 0.), WallClock=_solid(1.))
    validate_ground_mounts(scene, binding)


@pytest.mark.parametrize("floor", ["Ground", "Ground!"])
def test_reversed_floor_link_uses_raw_or_resolved_floor_uid(floor):
    binding = dict(objects=[dict(uid="Lamp", mount="object")], relations=[_lamp_link(floor, "attach", True)])
    scene, _ = _seating_scene(Lamp=_solid(.8))
    if floor != "Ground":
        scene.instances["Ground"] = _solid(-.1, 0.)
    _assert_floating_lamp(scene, binding)


@pytest.mark.parametrize("kind", ["attach", "contact", "support"])
def test_only_measurable_alternate_parents_exempt_unsupported_object(kind):
    binding = _lamp_binding("toon", "Table")
    binding["relations"].append(dict(kind=kind, parent="Stand", child="Lamp"))
    scene, _ = _seating_scene(Lamp=_solid(.8), Stand=_solid(0., .8))
    validate_ground_mounts(scene, binding)
    scene.instances["Stand"] = SimpleNamespace()
    _assert_floating_lamp(scene, binding)


@pytest.mark.parametrize("kind", ["attach", "contact"])
def test_coupling_does_not_exempt_explicit_floor_mount(kind):
    scene, _ = _seating_scene(Lamp=_solid(.8), Stand=_solid(0., .8))
    binding = dict(objects=[dict(uid="Lamp", mount="floor")], relations=[dict(kind=kind, parent="Stand", child="Lamp")])
    _assert_floating_lamp(scene, binding)


def _worker_prompt(observation, binding):
    return batch_author._worker_batch_prompt(observation, binding, author._compact_anchors, author._grounded_context_lines)


@pytest.mark.parametrize("style", STYLES)
def test_worker_grounding_is_enabled_by_any_mount_key(style):
    binding = _binding(2, style)
    binding["objects"][1]["mount"] = "wall"
    prompt = _worker_prompt(_observation(), binding)
    assert 'seat mount="floor" objects flush on y=0 at [anchor_x, 0, anchor_z]' in prompt
    assert _payload(prompt, "Assigned anchors:") == author._compact_anchors(binding)


# UTF-8 prompt snapshots updated for 8.9A/B organic & part-budget guidance and 9.0.1 genshin rug guidance.
@pytest.mark.parametrize("style,single,worker", [
    ("toon", "060b481d67baf43437d64fb908b04b7b781aa7d7040fdd3bd3b7f2ba438dae7f",
     "ec451741465cd1443f6372014a455f1cb28720e45cfbe7e897bde20a3685d4ec"),
    ("ink", "8be3da86c89adcd43e0f33e06e04db2a8d2b83dc158353de11469a47e3df4c8f",
     "06a70007e7bf8b3ff970b4bc62cb8be7675e9190f88225aacd8beeab50c6f264"),
    ("genshin", "f506818eff92635ae818c69cb92ca1c2e7607947e7deec7d9347575dd8a8676a",
     "fc31bcf50ddc70a010199292d0b45300ca83238ff6c2c17924ed2990fa26d754"),
    ("endfield", "7cbdbdbe37d9fa6bc44a54b062ff58819d1bb1d2afa834b5a2ae43a1908839f7",
     "51b44a788bd7d770c3f2ae2b49d8bb825abb1946df6054c5d5bad46b7a049627"),
    ("lowpoly", "9c9ed7b81fd75fc47c6e0197e7852e573e4e08f63a6f335b00b35b40dd673a3d", None),
    ("voxel", "ade89575d987090c091646bf59e9e9c96add0b236fad75a5f61715d516ac90dd", None),
])
def test_legacy_indoor_prompt_bytes(style, single, worker):
    observation, binding = dict(_observation(), has_ceiling=True), _binding(2, style)
    render = author._anime_author_prompt if worker else author._world_author_prompt
    assert sha256(render(observation, binding).encode()).hexdigest() == single
    if worker:
        prompt = _worker_prompt(observation, binding)
        assert ("Use each exact uid once, at [anchor_x, base_y, anchor_z], front -Z before yaw. "
                "Keep the walk lane clear by 0.45 m.") in prompt.splitlines()
        assert sha256(prompt.encode()).hexdigest() == worker
