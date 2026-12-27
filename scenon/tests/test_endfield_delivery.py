"""Clean-project proofs and host-only Forward+ measurements for Anime · Endfield."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from scenon.core.glb import srgb_to_linear
from scenon.core.json_io import read, write
from scenon.core.styles import runtime_profile
from scenon.core.scene import Scene
from scenon.create.assets import BUNDLED, procedural_plan
from scenon.create.author import ENDFIELD_LIGHTING, compile_spec
from scenon.create.bind import binding_fingerprint
from scenon.create.compare85 import _shared_orbits
from scenon.create.compile import build_delivery_settings
from scenon.create.geometry import validate_genshin_geometry
from scenon.create.refine_gates import diagnose
from scenon.creation.construct import World
from scenon.creation.hero import AssetPlan, fit_asset
from scenon.delivery.build import capture, deliver, verify
from scenon.delivery.textures import check_manifest
from scenon.style.endfield import RECIPES
from scenon.tests.test_genshin_delivery import (
    ASSIGNMENTS, BASE_FACTOR, CARD_RGB, NORMAL_RGB, _cards, _extract, _optical_pass,
    forward_plus, forward_plus_device, godot, settings,
)


@pytest.fixture(scope="module", autouse=True)
def private_user_data(tmp_path_factory):
    # Keep new project names and saved arrangements outside the user's Godot profile.
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HOME", str(tmp_path_factory.mktemp("godot-home")))
        yield


@pytest.fixture(scope="module")
def industrial(godot, tmp_path_factory):
    root = tmp_path_factory.mktemp("industrial")
    w = World("endfield")
    with w.group("Floor"):
        w.box([0, -.1, 0], [7, .2, 6], "ffffff", "fabric")
    with w.group("Walls"):
        w.box([0, 1.4, -2], [7, 2.8, .2], "ffffff")
    with w.group("Ceiling"):
        w.box([0, 2.9, 0], [7, .2, 6], "ffffff")
    for x, uid in [(-1.25, "Seat"), (1.25, "Twin")]:
        with w.group(uid, at=(x, 0, 0)):
            w.box([0, .24, 0], [.8, .48, .8], "ffffff", "wood")
            w.box([0, .56, 0], [.8, .16, .8], "ffffff", "leather", r=.2)
            w.box([0, .3, .41], [.5, .015, .02], "52d9e8", "emissive")
            w.ball([0, 1.3, 0], [.45]*3, "ffffff", "metal", subdivisions=3)
    with w.group("Shelf", at=(2.5, 0, -1)):
        for i, family in enumerate(("glass", "foliage", "ceramic", "fabric", "unlit")):
            w.box([0, .15+i*.3, 0], [.7, .3, .65], "aabbcc", family)
    views = [dict(eye=[x, 1.3, 1.8], at=[1.25, 1.3, 0], fov=36) for x in (.65, 1.85)]
    meta = w.save(root/"source", **dict(settings(), size=[512, 512], views=views))
    assert set(meta["texture_manifest"]["images"]) == RECIPES.keys()
    out = root/"out"
    return out, deliver(root/"source", out, "endfield", godot)


def test_clean_game_and_edit_roundtrip(industrial, godot, tmp_path):
    out, report = industrial
    assert report["style"] == "endfield"
    with ZipFile(out/"Game.zip") as archive:
        profile = runtime_profile("endfield")
        assert json.loads(archive.read("Game/world.json"))["style_profile"] == profile
        assert "style_profile" not in read(out / "Source/delivery.json")
        review = (out / "Review.html").read_text()
        assert profile["label"] in review and f'--accent: {profile["accent_color"]};' in review
        assert archive.testzip() is None
        assert {"Game/Atelier.scn", "Game/endfield_pbr.gdshader", "Game/genshin_contour.gdshader"} <= set(archive.namelist())
        assert not any(p.endswith((".glb", ".uid", ".log", "override.cfg")) for p in archive.namelist())
        shader = archive.read("Game/endfield_pbr.gdshader").decode()
        assert "diffuse_burley, specular_schlick_ggx" in shader and "void light(" not in shader
        assert "AO_LIGHT_AFFECT = 0.12" in shader and "pow(edge, 4." in shader
    assert report["save"]["pid"] != report["reopen"]["pid"]
    assert report["reopen"]["save_roundtrip"]
    assert [r["id"] for r in report["save"]["routes"] if r["passed"]] == ["spawn", "return"]
    for phase in ("save", "reopen"):
        row = report[phase]
        assert row["passed"] and row["undo"] and row["redo"] and row["isolated"]
        assert row["colliders"] == 4 and row["moved"] == ["Seat"]
        check_manifest(report["bake"]["textures"], row["textures"])
    game = _extract(out, tmp_path)
    # Check the runtime fallback in the absence of an authored rig.
    walk = game/"walk.gd"
    walk.write_text(walk.read_text().replace("ink.attach(cam,profile)", """ink.attach(cam,profile)
	assert(is_equal_approx(ink.line,.30) and ink.outline_color==Color("1E2B36"))
	assert(ink.material.shader.resource_path=="res://genshin_contour.gdshader")
	assert(env.reflected_light_source==Environment.REFLECTION_SOURCE_SKY)
	assert(is_equal_approx(env.tonemap_exposure,1.07) and is_equal_approx(env.tonemap_white,5.8))
	assert(is_equal_approx(env.glow_hdr_scale,.55) and is_equal_approx(env.glow_hdr_luminance_cap,4.))
	assert(is_equal_approx(sun.light_energy,1.60) and is_equal_approx(env.glow_intensity,.065))"""))
    verify(godot, game, read(game/"world.json"), report["bake"])


def test_legacy_world_uses_project_profile(industrial, godot, tmp_path):
    out, report = industrial
    game = _extract(out, tmp_path)
    config = read(game / "world.json")
    del config["style_profile"]
    write(game / "world.json", config)
    verify(godot, game, config, report["bake"])


@pytest.mark.parametrize("mode", ["wrong_shader", "shared_material"])
def test_reject_corrupt_overrides(industrial, tmp_path, godot, mode):
    out, report = industrial
    game = _extract(out, tmp_path)
    walk = game/"walk.gd"
    code = 'var mat=stage.get_node("Seat").get_child(0).get_surface_override_material(0)'
    if mode == "wrong_shader":
        code += '\n\tmat.shader=load("res://genshin_stylized.gdshader")'
        error = "Unexpected material"
    else:
        code += '\n\tstage.get_node("Twin").get_child(0).set_surface_override_material(0,mat)'
        error = "leakage"
    walk.write_text(walk.read_text().replace("stage=$Atelier", "stage=$Atelier\n\t"+code))
    with pytest.raises(RuntimeError, match=error):
        verify(godot, game, read(game/"world.json"), report["bake"])


@pytest.fixture(scope="module")
def cards(godot, tmp_path_factory):
    # Same asymmetric glTF calibration charts and selectors as the Genshin control.
    root = tmp_path_factory.mktemp("endfield-cards")
    _cards(root/"source", optical=True, style="endfield")
    deliver(root/"source", root/"out", "endfield", godot)
    return root/"out"


def test_two_chart_bindings(cards):
    report = read(cards/"verified.json")
    for phase in ("save", "reopen"):
        rows = report[phase]["textures"]
        for uid, (a, n, mr) in zip(("Seat", "Twin", "Left", "Right"), ASSIGNMENTS):
            row = rows[uid+"_ceramic_0"]
            maps = row["maps"]
            assert [maps[k]["uv"] for k in ("albedo", "normal", "ao", "roughness", "metallic", "emission")] == [
                a, n, mr, mr, mr, 1-a]
            assert [maps[k]["channel"] for k in ("ao", "roughness", "metallic")] == [0, 1, 2]
            assert {k for k, v in maps.items() if v["srgb"]} == {"albedo", "emission"}
            assert row["factors"]["cutoff"] == (-1 if uid in ("Seat", "Twin") else .5)
        assert rows["Seat_ceramic_0"]["tangents"] != rows["Twin_ceramic_0"]["tangents"]


def _optics(cards, tmp_path):
    game = _extract(cards, tmp_path)
    walk = game/"walk.gd"
    walk.write_text(walk.read_text().replace("ink.attach(cam,profile)",
                                            "env.tonemap_exposure=1.\n\tink.attach(cam,profile)"))
    return game, game/"endfield_pbr.gdshader"


@forward_plus
def test_forward_plus_color_and_tint_isolation(godot, cards, tmp_path):
    game, shader = _optics(cards, tmp_path)
    code = shader.read_text().replace("render_mode ", "render_mode unshaded, ")
    shader.write_text(code.split("    if (family == 9")[0] + "    EMISSION = vec3(0.);\n}\n")
    frames = _optical_pass(godot, game, tmp_path/"color", 4, """	show_view(0)
	await capture(folder+"/00.png",14)
	show_view(1)
	await capture(folder+"/01.png",14)
	paint(stage.get_node("Seat"),"tint",palette[2])
	await capture(folder+"/02.png",14)
	show_view(0)
	await capture(folder+"/03.png",14)
""")
    base = srgb_to_linear(np.asarray(CARD_RGB))*BASE_FACTOR[:3]
    tint = srgb_to_linear(np.array([0x97, 0xe3, 0xd7]))
    expected = np.stack([base, base[:, ::-1], base[:, ::-1], base*tint])
    np.testing.assert_allclose(srgb_to_linear(frames*255), expected, atol=.018)


@forward_plus
def test_forward_plus_linear_orm(godot, cards, tmp_path):
    game, shader = _optics(cards, tmp_path)
    code = shader.read_text().replace("render_mode ", "render_mode unshaded, ")
    shader.write_text(code.split("    if (family == 9")[0] + """
    ALBEDO = vec3(AO, ROUGHNESS, METALLIC);
    EMISSION = vec3(0.);
}
""")
    frames = _optical_pass(godot, game, tmp_path/"orm", 2, """	for i in 2:
		show_view(i)
		await capture(folder+"/%02d.png"%i,14)
""")
    target = np.array([[[42, 239, 133], [98, 172, 218]], [[152, 96, 45], [237, 18, 69]]])/255.
    target = target*[.58, .83, .64] + [.42, 0., 0.]
    target[..., 1] = target[..., 1].clip(.16, .96)
    np.testing.assert_allclose(srgb_to_linear(frames*255), [target[:, ::-1], target], atol=.025)


@forward_plus
def test_forward_plus_tangent_normal(godot, cards, tmp_path):
    game, shader = _optics(cards, tmp_path)
    # Instrument only the light response, keeping the production normal decode.
    shader.write_text(shader.read_text().split("    float occlusion")[0]+"""
    ALBEDO = vec3(1.);
    SPECULAR = 0.;
}
void light() {
    DIFFUSE_LIGHT += vec3(.1 + .75 * max(dot(NORMAL,LIGHT), 0.));
}
""")
    frames = _optical_pass(godot, game, tmp_path/"normal", 2, """	sun.shadow_enabled=false
	sun.rotation_degrees=Vector3(0,46,0)
	for i in 2:
		show_view(i)
		await capture(folder+"/%02d.png"%i,14)
""")
    normal = np.asarray(NORMAL_RGB)/127.5 - 1
    normal[..., :2] *= 2.1
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    a = np.deg2rad(46)
    for i, n in enumerate((normal[:, ::-1]*[-1, 1, 1], normal)):
        target = .1+.75*(n[..., 0]*np.sin(a)+n[..., 2]*np.cos(a)).clip(0, 1)
        np.testing.assert_allclose(srgb_to_linear(frames[i, ..., 0]*255), target, atol=.04)


@forward_plus
def test_forward_plus_cutout(godot, cards, tmp_path):
    game, _ = _optics(cards, tmp_path)
    frames = _optical_pass(godot, game, tmp_path/"mask", 3, """	show_view(2)
	var card=stage.get_node("Left").get_child(0)
	var receiver=MeshInstance3D.new()
	receiver.mesh=QuadMesh.new()
	var green=StandardMaterial3D.new()
	green.albedo_color=Color("20e83b")
	green.metallic_specular=0.
	receiver.material_override=green
	receiver.position=Vector3(1.,1.,-.18)
	add_child(receiver)
	await capture(folder+"/00.png",14)
	card.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
	await capture(folder+"/01.png",14)
	card.visible=false
	await capture(folder+"/02.png",14)
""")
    visible, shadow, lit = frames
    for frame in (visible, shadow):
        np.testing.assert_allclose(frame[0], lit[0], atol=.04)
    assert np.all(np.max(abs(visible[1]-shadow[1]), axis=1) > .12)
    assert np.all(lit[1, :, 1]-shadow[1, :, 1] > .25)


@forward_plus
def test_forward_plus_titanium_specular_motion(godot, industrial, tmp_path):
    game = _extract(industrial[0], tmp_path)
    walk = game/"walk.gd"
    walk.write_text(walk.read_text().replace("ink.attach(cam,profile)", """env.glow_enabled=false
	env.reflected_light_source=Environment.REFLECTION_SOURCE_DISABLED
	env.ambient_light_energy=.12
	sun.rotation_degrees=Vector3.ZERO
	sun.shadow_enabled=false"""))
    capture(godot, game, read(game/"world.json"), tmp_path/"metal")
    y, x = np.indices((512, 512))
    mask = (x-256)**2+(y-256)**2 < 155**2
    peaks = []
    for i in range(2):
        gray = np.asarray(Image.open(tmp_path/f"metal/{i:02d}.png").convert("L"), float)
        assert np.percentile(gray[mask], 99.5) > np.median(gray[mask])+30
        peaks.append(x[mask & (gray >= np.percentile(gray[mask], 99.5))].mean())
    assert peaks[0] > 266 and peaks[1] < 246


# Conversion is deliberately confined to the calibrated migration fixture.
MIGRATE = {
    "oak_planks": "anodized_slate", "painted_wood": "anodized_slate",
    "woven_rug": "carbon_weave", "linen_fabric": "carbon_weave",
    "brushed_brass": "brushed_titanium", "glazed_ceramic": "ceramic_panel",
    "foliage_cluster": "synthetic_moss", "warm_plaster": "modular_panel",
    "hearth_stone": "cast_concrete",
}


def _industrial_spec(spec):
    result = deepcopy(spec)
    for group in result["groups"]:
        for part in group["parts"]:
            if key := part.get("material_id"):
                new = MIGRATE[key]
                if group["uid"] == "Ceiling" and key == "warm_plaster":
                    new = "cast_concrete"
                if key == "linen_fabric" and "Chair" in group["uid"]:
                    new = "technical_polymer"
                part.update(material_id=new, family=RECIPES[new][0])
    pendant, window, bird, horse, _ = result["lighting"]["lights"]
    lights = [
        dict(window, color="DCEAF2", energy=1.02, range=6.2, size=1.35),
        dict(pendant, color="FFD7AA", energy=.72, range=4.2, size=.38),
        *(dict(light, color="FFD19A", energy=.48, range=3.2, size=.30) for light in (bird, horse)),
        dict(at=[.865, .264, -1.394], color="FFB56C", energy=.16, range=1.6, size=.12, shadow=False),
        dict(at=[.683, .897, .685], color="FFB56C", energy=.24, range=1.6, size=.12, shadow=False),
    ]
    assert sum(light["energy"] for light in lights) == pytest.approx(3.10)
    result["lighting"] = dict(ENDFIELD_LIGHTING, sun=spec["lighting"]["sun"], lights=lights)
    return result


def _chairs(work, binding, spec):
    """Refit the same ten indexed chairs to the archived procedural envelopes."""
    plan = procedural_plan(binding, spec).data
    pin = next(row for row in read(BUNDLED/"index.json")["assets"] if row["id"] == "dining_chair_01")
    raw = (BUNDLED/pin["file"]).read_bytes()
    assert sha256(raw).hexdigest() == pin["sha256"]
    sources = {}
    for uid, prior in read(work/"asset_plan.json")["assets"].items():
        if prior["asset_id"] is None:
            continue
        assert prior["asset_id"] == pin["id"]
        normalization = fit_asset(raw, prior["target_span_xyz"], entry=pin, offset=prior["normalization"]["offset"])
        sources[uid] = raw
        plan["assets"][uid].update(normalization=normalization, source_sha256=pin["sha256"],
                                   asset_id=pin["id"], route="local_library",
                                   industrial_override=binding["style"] == "endfield")
    assert len(sources) == 10
    return AssetPlan.freeze(plan, sources)


def _assert_same_geometry(a, b):
    assert a.instances.keys() == b.instances.keys()
    for uid, left in a.instances.items():
        right = b.instances[uid]
        np.testing.assert_allclose(left.transform, right.transform, atol=1e-6)
        lhs, rhs = left.world_mesh(), right.world_mesh()
        np.testing.assert_allclose(lhs.bounds, rhs.bounds, atol=1e-6)
        # Material batches may permute triangles. Preserve winding within each face.
        def faces(mesh):
            return sorted(map(tuple, mesh.triangles.reshape(-1, 9)))
        np.testing.assert_allclose(faces(lhs), faces(rhs), atol=1e-6)


@pytest.fixture(scope="module")
def dining(tmp_path_factory):
    work = Path(__file__).resolve().parents[2]/"outputs/creation85a_v3/dining/work_genshin"
    if not work.is_dir():
        pytest.skip("Calibrated v3 Dining archive unavailable")
    obs = read(work/"stage1_observation.json")
    binding = read(work/"stage2_binding.json")
    assert binding_fingerprint(binding, obs) == binding["binding_sha256"]
    assert len(binding["objects"]) == 24
    spec = read(work/"stage3_spec.json")
    wall = next(g for g in spec["groups"] if g["uid"] == "Walls")["parts"][3]
    assert wall["at"] == [5.222, 1.396, 2.594] and wall["size"] == [.14, 2.792, 7.86]
    wall.update(at=[5.222, 1.396, 2.524], size=[.14, 2.792, 8.])
    paths, scenes, configs = {}, {}, {}
    for style in ("toon", "genshin", "endfield"):
        root = tmp_path_factory.mktemp("dining-"+style)
        active = dict(binding, style=style)
        recipe = _industrial_spec(spec) if style == "endfield" else deepcopy(spec)
        if style == "toon":
            recipe["lighting"] = dict(sun=spec["lighting"]["sun"], lights=spec["lighting"]["lights"])
        plan = None if style == "toon" else _chairs(work, active, recipe)
        path = paths[style] = compile_spec(recipe, root, active, style, asset_plan=plan)
        scene = scenes[style] = Scene.load(path)
        if plan:
            validate_genshin_geometry(scene, active)
            diag = diagnose(path, obs, active, style)
            assert diag["hard_failures"] == 0, (diag["collisions"], diag["relation_failures"])
            assert diag["probe_ok"] and diag["route_reachable"]
        configs[style] = read(build_delivery_settings(path, obs, active, style, root))
        assert configs[style]["probe"] == {"uid": "DiningChair", "shift": [0, 0, .12]}
    _assert_same_geometry(scenes["genshin"], scenes["endfield"])
    views = [{k: row[k] for k in ("eye", "at", "up", "fov")} for row in obs["key_views"]]
    assert [row["frame"] for row in obs["key_views"]] == [0, 1, 2, 5, 8, 9]
    assert {(row["width"], row["height"]) for row in obs["key_views"]} == {(760, 569)}
    audit = {}
    views += _shared_orbits(scenes, obs, audit)
    assert audit["opposing"]
    for style, config in configs.items():
        config.update(views=views, size=[760, 569])
        write(paths[style].parent/"settings.json", config)
    return paths, views


def test_dining_headless(godot, dining, tmp_path):
    paths, _ = dining
    source = paths["endfield"]
    report = deliver(source, tmp_path/"out", "endfield", godot, settings=source.parent/"settings.json")
    assert report["reopen"]["save_roundtrip"] and report["save"]["isolated"]
    assert report["save"]["uid"] == "DiningChair"


# Centers of the two rows of spools in the calibrated 760 x 569 view 03.
_THREAD_CENTERS = [(553, 274), (570, 277), (586, 280), (603, 283), (621, 287), (639, 291), (656, 294),
                   (539, 282), (555, 285), (572, 288), (590, 291), (608, 295), (626, 299), (644, 302)]
_LUMA = np.array([.299, .587, .114])


def _view_metrics(image, index):
    rgb = np.asarray(image.convert("RGB"), float)
    luma = np.asarray(image.convert("L"))  # BT.601 rounded to 8 bits, as in the review.
    lower = luma[len(luma)//2:]
    row = dict(white_percent=float(100*(rgb.min(axis=2) >= 253).mean()),
               mean_luma=float(luma.mean()), lower_mean_luma=float(lower.mean()),
               lower_below_50_percent=float(100*(lower < 50).mean()))
    if index == 3:
        # Average 5 x 5 patches first to reject weave noise and edge highlights.
        samples = np.array([rgb[y-2:y+3, x-2:x+3].mean((0, 1)) for x, y in _THREAD_CENTERS])
        values = samples @ _LUMA
        row.update(thread_centers=_THREAD_CENTERS, thread_rgb=samples.tolist(),
                   thread_luma_variance=float(values.var()),
                   thread_chroma_variance=float((samples-values[:, None]).var(axis=0).mean()))
    return row


def _visual_acceptance(rows):
    # Clipping is per frame. Shadow readability is measured over the eight equal-size views.
    return dict(max_white_percent=max(row["white_percent"] for row in rows),
                lower_mean_luma=float(np.mean([row["lower_mean_luma"] for row in rows])),
                lower_below_50_percent=float(np.mean([row["lower_below_50_percent"] for row in rows])),
                thread_luma_variance=rows[3]["thread_luma_variance"],
                thread_chroma_variance=rows[3]["thread_chroma_variance"])


def test_visual_metrics_detect_clipping_and_uniform_swatches():
    image = Image.new("RGB", (760, 569), (80, 80, 80))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 759, 1), fill=(253, 254, 255))
    draw.rectangle((0, 284, 759, 568), fill=(49, 49, 49))
    row = _view_metrics(image, 3)
    assert row["white_percent"] == pytest.approx(200/569)
    assert row["lower_mean_luma"] == pytest.approx(49) and row["lower_below_50_percent"] == 100
    assert row["thread_chroma_variance"] == pytest.approx(0)
    for i, (x, y) in enumerate(_THREAD_CENTERS):
        draw.rectangle((x-2, y-2, x+2, y+2), fill=(160, 120, 85) if i % 2 else (45, 70, 83))
    varied = _view_metrics(image, 3)
    assert varied["thread_chroma_variance"] > 16 and varied["thread_luma_variance"] > 36


@forward_plus
def test_forward_plus_dining_three_way(godot, dining, tmp_path):
    paths, views = dining
    out = Path(os.environ.get("SCENON_85B_PREVIEWS", tmp_path/"comparison"))
    out.mkdir(parents=True, exist_ok=False)
    manifest = dict(views=views, frames=[0, 1, 2, 5, 8, 9, None, None], size=[760, 569], hashes={}, engines={},
                    metrics={style: [] for style in paths})
    for style, source in paths.items():
        report = deliver(source, out/style, style, godot, settings=source.parent/"settings.json", render=True)
        manifest["engines"][style] = [report["godot_version"], report["rendering_device"]]
        assert read(out/style/"Source/delivery.json")["views"] == views
    for i in range(8):
        panel = Image.new("RGB", (3*760, 569+36), "#17202a")
        draw = ImageDraw.Draw(panel)
        for j, style in enumerate(paths):
            path = out/style/f"Views/{i:02d}.png"
            manifest["hashes"][str(path.relative_to(out))] = sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as image:
                assert image.size == (760, 569)
                manifest["metrics"][style].append(_view_metrics(image, i))
                panel.paste(image, (j*760, 36))
            draw.text((j*760+380, 18), style.title(), anchor="mm", font=ImageFont.load_default(size=19))
        path = out/f"panel_{i:02d}.png"
        panel.save(path)
        manifest["hashes"][path.name] = sha256(path.read_bytes()).hexdigest()
    metrics = manifest["endfield_acceptance"] = _visual_acceptance(manifest["metrics"]["endfield"])
    write(out/"manifest.json", manifest)
    assert metrics["max_white_percent"] < .25
    assert metrics["lower_mean_luma"] >= 72
    assert metrics["lower_below_50_percent"] < 35
    assert metrics["thread_luma_variance"] > 36
    assert metrics["thread_chroma_variance"] > 16
