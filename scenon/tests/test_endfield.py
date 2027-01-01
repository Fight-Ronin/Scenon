"""Endfield material, chart, hero and creation contracts. No renderer required."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import trimesh as tm

from scenon.core.glb import array, embedded_image, load_glb
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.create.assets import BUNDLED, LOCAL, _ranked, procedural_plan, resolve_asset_plan
from scenon.create.author import ENDFIELD_LIGHTING, _anime_author_prompt, _sanitize_anime_lighting, compile_spec
from scenon.create.bind import effective_style, infer_style_hint
from scenon.create.pipeline import create_world
from scenon.create.refine import engineering_acceptance, r0_fingerprint, refine_scene
from scenon.creation.construct import FAMILIES, World
from scenon.creation.hero import AssetPlan, fit_asset
from scenon.delivery import STYLES, textured_style
from scenon.delivery.config import prepare
from scenon.delivery.textures import texture_manifest
from scenon.style import endfield as pack, handpainted
from scenon.style.color import hex_to_linear_rgb, linear_albedo_mean, linear_rgb_to_oklab
from scenon.tests.test_create import _make_synthetic_capture, _stub_runner
from scenon.tests.test_hero_assets import CHAIR, INDEX, room


# Expected Endfield procedural tile keys (cross-platform deterministic per host).
TILES = (
    "cast_concrete",
    "modular_panel",
    "ribbed_deck",
    "carbon_weave",
    "brushed_titanium",
    "anodized_slate",
    "technical_polymer",
    "ceramic_panel",
    "synthetic_moss",
)


@pytest.mark.parametrize("key", TILES)
def test_tile_contract(key):
    assert set(pack.RECIPES) == set(TILES)
    assert (pack.VERSION, pack.SEED, pack.SIZE) == (2, 8511, 512)
    tiles = pack.bake(key)
    assert tiles is pack.bake(key)
    with pytest.raises(TypeError):
        tiles["orm"] = b""
    assert tuple(tiles) == ("albedo", "normal", "orm")
    assert all(data.startswith(b"\x89PNG\r\n\x1a\n") for data in tiles.values())
    pack._bake.cache_clear()
    assert pack.bake(key) == tiles
    other = pack.bake(key, seed=122)
    for role, encoded in tiles.items():
        assert other[role] != encoded
        with Image.open(BytesIO(encoded)) as image:
            assert (image.format, image.mode, image.size) == ("PNG", "RGB", (512, 512))
            a = np.asarray(image, float)
        for axis in (0, 1):
            wrap = abs(a.take(-1, axis)-a.take(0, axis))
            assert wrap.mean() < 2*abs(np.diff(a, axis=axis)).mean() + .1
        if role == "normal":
            n = a/127.5 - 1
            assert n[:, :, 2].min() > 0
            np.testing.assert_allclose(np.linalg.norm(n, axis=2), 1., atol=.008)
        elif role == "orm":
            assert a[:, :, 0].min() >= 122 and a[:, :, 0].max() == 255
            for i, (lo, hi) in enumerate(pack.RECIPES[key][2:], 1):
                assert lo*255 <= a[:, :, i].min() <= a[:, :, i].max() <= hi*255
        else:
            assert np.ptp(a) > 5
            assert np.ptp(a, axis=2).max() == 0


def test_genshin_png_bytes_after_endfield_export(tmp_path):
    w = World("endfield")
    with w.group("Platform"):
        w.box([0]*3, [1]*3, "ffffff", "fabric")
    w.save(tmp_path/"industrial")
    w = World("endfield")
    for key, (family, *_) in handpainted.RECIPES.items():
        with w.group("Asset_"+key):
            w.box([0]*3, [1]*3, "ffffff", family, material_id=key)
    meta = w.save(tmp_path, style="genshin")
    doc, binary = load_glb(tmp_path/"world.glb")
    encoded = [embedded_image(doc, binary, i) for i in range(len(doc["images"]))]
    assert len(encoded) == 27
    assert sha256(b"".join(encoded)).hexdigest() == "b90282b994c9f46ee976834557558ba44940bd9ac365fff307cd5da917a40328"
    assert meta["texture_manifest"]["version"] == 3


@pytest.mark.parametrize("uid,family,key", [
    ("Partition", "wood", "modular_panel"), ("BackgroundArt", "matte", None),
    ("FloorDeck", "wood", "ribbed_deck"), ("DiningChair", "fabric", "technical_polymer"),
    ("Dining_Chair upholstery", "matte", "technical_polymer"), ("Wallpaper", "wood", "anodized_slate"),
    ("Floor", "fabric", "ribbed_deck"), ("Ground01", "matte", "ribbed_deck"),
    ("Platform", "wood", "ribbed_deck"), ("FloorCarpet", "fabric", "carbon_weave"),
    ("Rug", "matte", "carbon_weave"), ("Cabinet", "wood", "modular_panel"),
    ("Walls", "matte", "modular_panel"), ("Ceiling", "matte", "cast_concrete"),
    ("Fireplace", "matte", "cast_concrete"), ("Masonry", "matte", "cast_concrete"),
    ("Frame", "wood", "anodized_slate"), ("Chair", "fabric", "technical_polymer"),
    ("Cushion", "leather", "technical_polymer"), ("Fixture", "matte", "brushed_titanium"),
    ("Cabinet_Handle", "wood", "brushed_titanium"), ("Vase", "ceramic", "ceramic_panel"),
    ("Plant", "foliage", "synthetic_moss"), ("FloorLamp", "metal", "brushed_titanium"),
    ("Plant", "matte", "synthetic_moss"), ("Basin", "matte", "ceramic_panel"),
    ("Screen", "unlit", None), ("Lamp", "emissive", None), ("Window", "glass", None),
])
def test_assignment(uid, family, key):
    assert pack.resolve(None, family, uid) == key


def test_explicit_precedence_and_invalid_ids():
    assert pack.resolve("ribbed_deck", "fabric", "Floor") == "ribbed_deck"
    assert pack.resolve("carbon_weave", "fabric", "Floor") == "carbon_weave"
    with pytest.raises(ValueError, match="family"):
        pack.resolve("carbon_weave", "wood", "Table")
    with pytest.raises(ValueError, match="Unknown"):
        pack.resolve("oak_planks", "wood", "Floor")


def test_family_primitives_and_imported_uvs(tmp_path):
    w = World("toon")
    with w.group("Floor"):
        w.box([0, -.1, 0], [4, .2, 4], "ffffff", "fabric")
    with w.group("Unit", yaw=.42):
        for i, family in enumerate(sorted(FAMILIES)):
            w.box([i, .4, 0], [.3, .8, .3], "abc123", family)
        w.loft([0, 1, 0], [.4]*3, [(0, 1, 1), (1, .5, .5)], "ffffff", "ceramic")
        w.rod([1, 1, 0], [1.2, 2, 0], .04, "ffffff")
        w.ball([2, 1, 0], [.2]*3, "ffffff", "foliage")
        w.pipe([[3, 1, 0], [3, 2, 0], [4, 2, 0]], .03, "ffffff")
    chart = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    face = tm.Trimesh([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [[0, 1, 2], [0, 2, 3]], process=False)
    face.visual = tm.visual.TextureVisuals(uv=chart)
    with w.group("Chart"):
        w.put(face, "ffffff", "metal", uv1=1-chart, uv_sets=dict(normal=1, albedo=0, orm=1))
    meta = w.save(tmp_path, style="endfield")
    assert {p["family"] for p in meta["parts"].values()} == FAMILIES
    assert meta["parts"]["Floor_metal_0"]["material_id"] == "ribbed_deck"
    assert {p["projection"] for p in meta["parts"].values()} >= {"imported", "local", "world", "rings", "sphere"}
    path = tmp_path/"world.glb"
    doc, binary = load_glb(path)
    manifest = texture_manifest(path, meta)
    maps = manifest["Chart_metal_0"]["maps"]
    assert [maps[k]["uv"] for k in ("albedo", "normal", "ao", "roughness", "metallic")] == [0, 1, 1, 1, 1]
    assert [maps[k]["channel"] for k in ("ao", "roughness", "metallic")] == [0, 1, 2]
    for mesh in doc["meshes"]:
        prim, = mesh["primitives"]
        attrs = prim["attributes"]
        assert {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0"} <= attrs.keys()
        assert doc["accessors"][prim["indices"]]["componentType"] == 5125
        assert all(doc["accessors"][i]["componentType"] == 5126 for i in attrs.values())
        assert set(abs(array(doc, binary, attrs["TANGENT"])[:, 3])) == {1}
        if mesh["name"] == "Chart_metal_0":
            np.testing.assert_array_equal(array(doc, binary, attrs["TEXCOORD_1"]), 1-array(doc, binary, attrs["TEXCOORD_0"]))
    for mat in doc["materials"]:
        pbr = mat["pbrMetallicRoughness"]
        factor = pbr["baseColorFactor"][:3]
        if key := mat["extras"]["material_id"]:
            with Image.open(BytesIO(pack.bake(key)["albedo"])) as image:
                np.testing.assert_allclose(factor*linear_albedo_mean(image), hex_to_linear_rgb(pack.PALETTE[key]))
        elif mat["extras"]["family"] == "glass":
            np.testing.assert_allclose(factor, hex_to_linear_rgb("57717E"))
            assert (pbr["roughnessFactor"], pbr["metallicFactor"]) == (.16, .05)
        elif mat["extras"]["family"] == "unlit":
            np.testing.assert_allclose(factor, hex_to_linear_rgb("abc123"))
    Scene.load(tmp_path).save(tmp_path/"again")
    assert texture_manifest(tmp_path/"again/world.glb", read(tmp_path/"again/world.json")) == manifest


def test_bundled_geometry_and_industrial_maps(tmp_path):
    assert len(INDEX) == 12
    assert sha256((BUNDLED/"index.json").read_bytes()).hexdigest() == (
        "8301e37252d13e34b24b478604750eea0f83c8f6c0ce8d0e593f139c8047f3c5")
    rows, sources = {}, {}
    w = World("endfield")
    for i, entry in enumerate(INDEX):
        uid = entry["id"]
        raw = (BUNDLED/entry["file"]).read_bytes()
        assert sha256(raw).hexdigest() == entry["sha256"]
        assert entry["styles"] == ["genshin"]
        sources[uid] = raw
        rows[uid] = dict(source_sha256=entry["sha256"], industrial_override=True, warm_upholstery=False,
                         normalization=fit_asset(raw, entry["span_xyz"], entry=entry))
        with w.group(uid, at=(3*i, 0, 0)):
            w.box([0]*3, [1]*3, "ffffff")
    plan = AssetPlan.freeze(dict(assets=rows, palette_hex=["#ff0000"]), sources)
    meta = w.save(tmp_path, asset_plan=plan)
    doc, binary = load_glb(tmp_path/"world.glb")
    texture_manifest(tmp_path/"world.glb", meta)
    assert len(doc["images"]) == 3*len(meta["texture_manifest"]["images"])
    for image in doc["images"]:
        key, role = image["name"].rsplit("_", 1)
        assert key in pack.RECIPES
        assert meta["texture_manifest"]["images"][key][role] == sha256(pack.bake(key)[role]).hexdigest()
    for parent in doc["scenes"][0]["nodes"]:
        node = doc["nodes"][parent]
        original, raw = load_glb(sources[node["name"]])
        for child, old in zip(node["children"], original["meshes"], strict=True):
            prim = doc["meshes"][doc["nodes"][child]["mesh"]]["primitives"][0]
            before = old["primitives"][0]
            a, b = prim["attributes"], before["attributes"]
            np.testing.assert_allclose(array(doc, binary, a["POSITION"]), array(original, raw, b["POSITION"]), atol=1e-6)
            np.testing.assert_array_equal(array(doc, binary, a["TANGENT"])[:, 3], array(original, raw, b["TANGENT"])[:, 3])
            mat = doc["materials"][prim["material"]]
            prev = original["materials"][before["material"]]["extras"]
            if not prev["material_id"]:
                continue
            key = mat["extras"]["material_id"]
            assert key == pack.HERO_MAPS[prev["family"]]
            ratio = np.divide(prev["tile_m"], mat["extras"]["tile_m"])
            np.testing.assert_allclose(array(doc, binary, a["TEXCOORD_0"]),
                                       array(original, raw, b["TEXCOORD_0"])*ratio, atol=1e-6)
            if prev["family"] == "wood":
                with Image.open(BytesIO(pack.bake(key)["albedo"])) as tile:
                    rgb = linear_albedo_mean(tile)*mat["pbrMetallicRoughness"]["baseColorFactor"][:3]
                lab = linear_rgb_to_oklab(rgb)
                assert min(np.linalg.norm(lab-linear_rgb_to_oklab(hex_to_linear_rgb(c)))
                           for c in ("40505C", "60717B")) < .055
                assert rgb[2] > rgb[0]
    for entry in INDEX:
        assert (BUNDLED/entry["file"]).read_bytes() == sources[entry["id"]]


def test_resolver_native_default_and_external_compatibility(room, tmp_path):
    spec, binding, obs = room
    binding["style"] = "endfield"
    provider = Mock()
    ref = compile_spec(spec, tmp_path/"ref", binding, "endfield", asset_plan=procedural_plan(binding))
    plan = resolve_asset_plan(spec, ref, obs, binding, tmp_path, hero_provider=provider)
    assert not provider.mock_calls
    row = plan.data["assets"]["DiningChair"]
    assert row["route"] == LOCAL and row["asset_id"] == "ef_dining_chair_01"
    assert "industrial_override" not in row
    assert plan.data["material_version"] == plan.data["harmonization_version"] == 2
    assert plan.data["style"] == "endfield" and "hero_targets" in plan.data
    external = tmp_path/"index.json"
    write(external, dict(version=1, assets=[CHAIR]))
    assert not _ranked(external, "chair", np.array(CHAIR["span_xyz"]), "endfield")
    write(external, dict(version=1, assets=[dict(CHAIR, styles=["endfield"])]))
    (tmp_path/CHAIR["file"]).write_bytes((BUNDLED/CHAIR["file"]).read_bytes())
    third = resolve_asset_plan(spec, ref, obs, binding, tmp_path, hero_library=external, resume=True)
    assert third.data["assets"]["DiningChair"]["route"] == LOCAL
    assert "industrial_override" not in third.data["assets"]["DiningChair"]
    target = compile_spec(spec, tmp_path/"third", binding, "endfield", asset_plan=third)
    doc, blob = load_glb(target/"world.glb")
    orig, data = load_glb(BUNDLED/CHAIR["file"])
    assert {embedded_image(orig, data, i) for i in range(len(orig["images"]))} <= {
        embedded_image(doc, blob, i) for i in range(len(doc["images"]))}


@pytest.mark.parametrize("intent", ["Anime Endfield", "Arknights: Endfield", "end-field", "明日方舟：终末地",
                                    "終末地", "工业科幻", "工業科幻", "科幻工业风", "industrial sci-fi facility",
                                    "sci fi industrial", "Industrial Anime", "Endfield风格",
                                    "科幻工業風", "请用Endfield", "industrial sci‑fi", "Industrial sci–fi",
                                    "not toon, use Endfield"])
def test_auto_hints(intent):
    assert infer_style_hint(intent) == effective_style("auto", intent) == "endfield"
    assert effective_style("toon", intent) == "toon"


@pytest.mark.parametrize("intent", ["industrial", "anime", "metal", "PBR", "Arknights", "sci-fi", "Genshin room"])
def test_weak_hints(intent):
    assert infer_style_hint(intent) == ("toon" if intent in ("anime", "Genshin room") else None)
    assert effective_style("auto", intent) == "auto"


@pytest.mark.parametrize("intent", ["not endfield", "不要终末地", "不要終末地", "no industrial sci-fi",
                                    "no industrial sci‑fi", "不要Endfield风格", "without Endfield",
                                    "not an industrial anime", "weekendfield", "endfields"])
def test_negated_or_partial_hints(intent):
    assert infer_style_hint(intent) != "endfield"
    assert effective_style("auto", intent) == "auto"
    assert effective_style("endfield", intent) == "endfield"


def test_prompt_lighting_and_policy():
    obs = dict(floor_bounds=[-2, 2, -2, 2], ceiling_y=3, has_ceiling=True, key_views=[])
    binding = dict(style="endfield", intent="Research facility", objects=[],
                   walk_task=dict(start_xz=[0, 0], end_xz=[0, 1]))
    prompt = _anime_author_prompt(obs, binding)
    assert "painted_wood" not in prompt and "brushed_brass" not in prompt
    assert all(key in prompt for key in TILES)
    assert prompt.count('"material_id"') == 7
    lighting = _sanitize_anime_lighting({}, "endfield")
    for key, value in ENDFIELD_LIGHTING.items():
        assert lighting[key] == value
    assert "window_glow" not in lighting
    assert {s for s in STYLES if textured_style(s)} == {"genshin", "endfield"}
    for style in STYLES:
        expected = {"endfield": 5, "genshin": 4}.get(style, 3)
        assert r0_fingerprint(None, binding, style)["policy_version"] == expected


def test_effective_style_before_preflight(tmp_path):
    dest = tmp_path/"out"
    with pytest.raises(ValueError, match="overlap"):
        create_world(tmp_path/"missing", dest, "Anime Endfield", hero_cache=dest)


def test_auto_resume_and_reuse_provenance(tmp_path):
    cap = _make_synthetic_capture(tmp_path/"capture")
    work = tmp_path/"work"
    runner = _stub_runner("toon")
    opts = dict(work_dir=work, runner=runner, skip_deliver=True, refine_rounds=0)
    intent = "Industrial sci-fi facility"
    dest = tmp_path/"out"
    result = create_world(cap, dest, intent, **opts)
    assert result["style"] == "endfield" and result["asset_plan_sha256"]
    assert read(Path(result["scene_dir"])/"world.json")["texture_manifest"]["seed"] == 8511
    meta = work/"rounds/r0/meta.json"
    assert read(meta)["policy_version"] == 5
    assert read(meta)["material_version"] == read(meta)["harmonization_version"] == 2
    calls = runner.state["calls"]
    create_world(cap, dest, intent, resume=True, **opts)
    assert runner.state["calls"] == calls
    source = work/"stage2_binding.json"
    old = read(source)
    copy = tmp_path/"copy"
    create_world(cap, dest, "Room", reuse_binding=source, style="genshin", **dict(opts, work_dir=copy))
    assert read(copy/"rounds/r0/meta.json")["policy_version"] == 4
    create_world(cap, dest, intent, reuse_binding=copy/"stage2_binding.json", resume=True, **opts)
    assert read(meta)["policy_version"] == 5
    assert read(source)["binding_sha256"] == old["binding_sha256"]
    assert read(source)["objects"] == old["objects"]
    binding = read(source)
    binding["binding_sha256"] = "invalid"
    write(source, binding)
    with pytest.raises(ValueError, match="anchors changed"):
        create_world(cap, dest, intent, resume=True, **opts)


def test_explicit_selection_wins_and_invalidates_draft(tmp_path):
    cap = _make_synthetic_capture(tmp_path/"capture")
    runner = _stub_runner("toon")
    work = tmp_path/"work"
    options = dict(work_dir=work, skip_deliver=True, refine_rounds=0, runner=runner)
    dest = tmp_path/"out"
    intent = "Anime Endfield"
    first = create_world(cap, dest, intent, style="toon", **options)
    assert first["style"] == "toon" and "asset_plan" not in first
    second = create_world(cap, dest, intent, style="endfield", resume=True, **options)
    assert second["style"] == "endfield" and runner.state["bind_calls"] == 2
    assert read(work/"rounds/r0/meta.json")["policy_version"] == 5
    third = create_world(cap, dest, intent, style="genshin", resume=True, **options)
    assert third["style"] == "genshin" and runner.state["bind_calls"] == 3
    assert read(work/"rounds/r0/meta.json")["policy_version"] == 4
    assert third["asset_plan_sha256"] != second["asset_plan_sha256"]


def test_warm_seat_selection_survives_pack_upgrade():
    binding = dict(style="endfield", objects=[dict(uid="Chair")])
    for color, expected in (("#AD9270", True), ("#B69A75", True), ("#697E89", False)):
        spec = dict(groups=[dict(uid="Chair", parts=[dict(family="leather", color=color)])])
        plan = procedural_plan(binding, spec).data
        assert plan["assets"]["Chair"]["warm_upholstery"] is expected
        assert tuple(plan["hero_targets"]["warm"]) == ("#B69A75", .85)


def test_scalar_accents_and_budget():
    for uid, expected in [("Status", "52D9E8"), ("Safety", "FFB45B"), ("Light", "DCEAF0")]:
        assert pack.scalar_color("emissive", "ffffff", uid) == expected
    assert pack.scalar_color("emissive", "52D9E8", "Window") == "DCEAF0"
    lighting = _sanitize_anime_lighting(
        {"lighting": {"lights": [dict(at=[1, 2, 3], energy=e) for e in (9, 12, 29)]}}, "endfield")
    assert sum(light["energy"] for light in lighting["lights"]) <= 3.2
    assert max(light["energy"] for light in lighting["lights"]) <= 1.4


@pytest.mark.parametrize("origin,requested", [("genshin", "endfield"), ("endfield", "genshin")])
@pytest.mark.parametrize("family", ["wood", "unlit"])
def test_raw_export_rejects_cross_pack_delivery(tmp_path, origin, requested, family):
    world = World(origin)
    with world.group("Seat"):
        world.box([0]*3, [1]*3, "ffffff", family)
    source = tmp_path/"source"
    meta = world.save(source)
    assert meta["style"] == meta["texture_manifest"]["style"] == origin
    with pytest.raises(ValueError, match="style mismatch"):
        prepare(source, tmp_path/"target", requested)
    assert not (tmp_path/"target").exists()
    del meta["style"], meta["texture_manifest"]["style"]
    write(source/"world.json", meta)
    with pytest.raises(ValueError, match="style mismatch"):
        prepare(source, tmp_path/"target", requested)


@pytest.mark.parametrize("style", ["genshin", "endfield"])
@pytest.mark.parametrize("budget", [0, 1])
def test_unresolved_strict_draft_stays_private(tmp_path, monkeypatch, style, budget):
    cap = _make_synthetic_capture(tmp_path/"capture")
    work, dest = tmp_path/"work", tmp_path/"out"
    stub = _stub_runner("toon")

    def runner(prompt, images, model, usage):
        data = json.loads(stub(prompt, images, model, usage))
        if "objects" in data:
            data["objects"].extend([dict(data["objects"][0], uid=uid) for uid in ("BoxA", "BoxB")])
        if "edits" in data:
            group = dict(at=[.25, 0, 1.5], parts=[dict(op="box", at=[0, .1, 0], size=[.2]*3)])
            data["edits"] = [dict(op="upsert", uid="BoxA", group=group)]
        return json.dumps(data)

    deliver = Mock()
    monkeypatch.setattr("scenon.create.pipeline.deliver", deliver)
    with pytest.raises(RuntimeError, match="residual hard failure"):
        create_world(cap, dest, "Room", work_dir=work, style=style, runner=runner,
                     refine_rounds=budget, godot="unused")
    deliver.assert_not_called()
    report = read(work/"create_report.json")
    summary = read(work/"rounds/refine_summary.json")
    assert summary == report["refinement"]
    assert summary["rounds_executed"] == budget
    assert summary["stop_reason"] == ("completed_rounds" if budget else "budget_zero")
    assert summary["final_hard_failures"] == 2-budget
    assert summary["final_diagnosis"]["passed_hard"] is False
    assert (work/"stage3_spec.json").is_file() and Path(report["scene_dir"]).is_dir()
    assert not dest.exists() and not (work/"delivery_settings.json").exists()


@pytest.mark.parametrize("diagnosis", [{}, {"passed_hard": False, "hard_failures": 0},
                                        {"passed_hard": True, "hard_failures": 1}])
def test_zero_summary_count_cannot_override_final_diagnosis(diagnosis):
    summary = dict(final_hard_failures=0, final_diagnosis=diagnosis)
    assert not engineering_acceptance(summary)["engineering_passed"]


@pytest.mark.parametrize("stage", ["author", "acceptance"])
def test_revalidate_open_alcove_on_resume_and_final_build(tmp_path, monkeypatch, stage):
    cap = _make_synthetic_capture(tmp_path/"capture")
    work, dest = tmp_path/"work", tmp_path/"out"
    stub = _stub_runner("toon")

    def runner(prompt, images, model, usage):
        data = json.loads(stub(prompt, images, model, usage))
        if "objects" in data:
            data["objects"][0]["label"] = "Recessed red box"
        return json.dumps(data)

    opts = dict(style="endfield", runner=runner, work_dir=work, refine_rounds=0)
    create_world(cap, dest, "Room", skip_deliver=True, **opts)
    path = work/"rounds/r0/spec.json"
    spec = read(path)
    spec["groups"].append(dict(uid="WallEast", parts=[
        dict(op="box", at=[1.47, 1, -.6], size=[.14, 2, 1]),
        dict(op="box", at=[1.61, 1, -1.64], size=[.14, 2, .8]),
    ]))
    if stage == "author":
        write(path, spec)
        # Simulate an authenticated older draft that predates the slit check.
        manifest = work / "checkpoint_manifest.json"
        write(manifest, dict(read(manifest), r0_spec_sha256=sha256(path.read_bytes()).hexdigest()))
        monkeypatch.setattr("scenon.create.pipeline.resolve_asset_plan", Mock(side_effect=AssertionError))
    else:
        # Simulate a bad resolved build after a clean procedural draft. The
        # ordinary walk, collision and probe diagnostics cannot see this slit.
        def refine_with_slit(draft, scene_dir, observation, binding, style, work_dir, **kwargs):
            resolved = compile_spec(spec, work_dir, binding, style, asset_plan=kwargs["asset_plan"])
            return refine_scene(spec, resolved, observation, binding, style, work_dir, **dict(kwargs, resume=False))

        monkeypatch.setattr("scenon.create.pipeline.refine_scene", refine_with_slit)
    monkeypatch.setattr("scenon.create.pipeline.deliver", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="0.1400 m vertical slit"):
        create_world(cap, dest, "Room", resume=True, godot="unused", **opts)
    report = read(work/"create_report.json")
    assert report["failed_stage"] == stage
    if stage == "acceptance":
        assert report["refinement"]["final_diagnosis"]["passed_hard"]
        assert not report["engineering_passed"]
    assert not dest.exists()


@pytest.mark.parametrize("uid,family,colors", [
    ("ThreadTray", "fabric", "A44D42 E29C72 DBB75B D95F86 C34D68 AA779A 715578 769B65 85B9A0 5B9CA9 526D9E 8B8CA9 D2BCA4 ECE5CF"),
    ("TableBooks", "matte", "354964 CDC0A2 809294 715044 DBCBAA 90704C D4AB5A E8D4A2"),
    ("Bookcase", "matte", "354964 CDC0A2 809294 715044 DBCBAA 90704C D4AB5A E8D4A2"),
    ("WallClock", "matte", "E9D7B6 4B342A A44D42 526D9E"),
    ("WallPicture", "matte", "F0DFC5 C8B8AE 8B4B58 DABD51 697D76"),
    ("BirdArtwork", "matte", "463125 E6CFAA 39261F 8B4B58 526D9E"),
    ("PatternedRug", "fabric", "6F2836 91665A D9BE9D D4B696 526D9E"),
    ("Prop", "fabric", "000000 FFFFFF FF0000 00FF00 0000FF"),
])
def test_constrained_prop_pigments(tmp_path, uid, family, colors):
    colors = colors.split()
    world = World("endfield")
    with world.group(uid):
        for i, color in enumerate(colors):
            world.box([.03*i, 0, 0], [.02]*3, color, family)
    meta = world.save(tmp_path)
    doc, _ = load_glb(tmp_path/"world.glb")
    key, = meta["texture_manifest"]["images"]
    with Image.open(BytesIO(pack.bake(key)["albedo"])) as image:
        mean = linear_albedo_mean(image)
    lab = linear_rgb_to_oklab([mean*mat["pbrMetallicRoughness"]["baseColorFactor"][:3] for mat in doc["materials"]])
    target = linear_rgb_to_oklab(hex_to_linear_rgb(pack.PALETTE[key]))
    expected = .65*linear_rgb_to_oklab([hex_to_linear_rgb(c) for c in colors]) + .35*target
    expected[:, 0] = expected[:, 0].clip(.42, .79)
    expected[:, 1:] *= .13 / np.maximum(.13, np.linalg.norm(expected[:, 1:], axis=1, keepdims=True))
    np.testing.assert_allclose(lab, expected, atol=2e-6)
    assert len(np.unique(lab.round(3), axis=0)) == len(colors)
    assert np.ptp(lab[:, 0]) > .15 and np.linalg.norm(np.ptp(lab[:, 1:], axis=0)) > .06


def test_role_targets_and_graphics(tmp_path):
    world = World("endfield")
    roles = {"Floor": "687780", "Tablecloth": "596968", "WorkSurface": "596968", "Curtains": "435361"}
    for uid in roles:
        with world.group(uid):
            world.box([0]*3, [1]*3, "ff0000", "fabric", material_id="carbon_weave")
    with world.group("BackgroundArt"):
        world.box([0]*3, [1]*3, "cc9988", "matte")
    with world.group("WallPanel"):
        world.box([0]*3, [1]*3, "ff0000", "matte")
    meta = world.save(tmp_path)
    assert meta["parts"]["BackgroundArt_unlit_0"]["material_id"] is None
    doc, _ = load_glb(tmp_path/"world.glb")
    roles.update(BackgroundArt="cc9988", WallPanel="D0D5D5")
    for mat in doc["materials"]:
        uid = mat["name"].split("_")[0]
        rgb = np.array(mat["pbrMetallicRoughness"]["baseColorFactor"][:3])
        if key := mat["extras"]["material_id"]:
            with Image.open(BytesIO(pack.bake(key)["albedo"])) as image:
                rgb *= linear_albedo_mean(image)
        np.testing.assert_allclose(rgb, hex_to_linear_rgb(roles[uid]), atol=1e-6)
