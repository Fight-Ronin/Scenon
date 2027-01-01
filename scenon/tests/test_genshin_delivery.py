"""M1 archive proofs, calibrated route checks and real Forward+ fixtures."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
from PIL import Image
import pytest
import trimesh as tm

from scenon.core.glb import append_bytes, array, load_glb, save_glb, srgb_to_linear
from scenon.core.json_io import read, write
from scenon.core.styles import runtime_profile
from scenon.core.scene import Scene, load_geometry
from scenon.create.bind import _bind_prompt, bind_intent, binding_fingerprint, infer_style_hint, validate_contacts
from scenon.create.frame import observe_capture
from scenon.create.pipeline import _check_provenance, _load_binding, create_world
from scenon.creation.construct import World
from scenon.delivery.build import _archive, capture, deliver, launch, texture_manifest, verify
from scenon.delivery.config import prepare
from scenon.delivery.textures import check_manifest
from scenon.tests.test_create import _make_synthetic_capture, _stub_runner


ASSIGNMENTS = [(0, 1, 1), (1, 0, 0), (0, 1, 0), (1, 0, 1)]


def _require_godot():
    configured = os.environ.get("GODOT")
    candidates = ("godot", "godot4") if configured is None else (configured,)
    for name in candidates:
        exe = shutil.which(name)
        if not exe:
            continue
        try:
            version = subprocess.check_output([exe, "--version"], text=True, timeout=10).split(".")
            if version[0] == "4" and int(version[1]) >= 7:
                return exe
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            continue
    pytest.skip("Set GODOT or install Godot 4.7+ on PATH for glTF integration tests")


@pytest.fixture(scope="module")
def godot():
    return _require_godot()


def _has_display():
    return sys.platform in ("win32", "darwin") or bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))


@pytest.fixture(scope="module")
def forward_plus_device(godot, tmp_path_factory):
    if not _has_display():
        pytest.skip("Forward+ needs a display")
    # A desktop session or virtual display can still lack a rendering device.
    # Probe an empty project so production shader and rendering failures stay fatal.
    root = tmp_path_factory.mktemp("display")
    (root/"project.godot").write_text("config_version=5\n")
    (root/"probe.gd").write_text("""extends SceneTree
func _initialize():
    if RenderingServer.get_current_rendering_method() == "forward_plus" and RenderingServer.get_rendering_device():
        print("FORWARD_PLUS_READY")
    quit()
""")
    result = subprocess.run([godot, "--path", root, "--audio-driver", "Dummy", "--rendering-method",
                             "forward_plus", "--log-file", root/"probe.log", "--script", "res://probe.gd"],
                            capture_output=True, text=True, timeout=30)
    if "FORWARD_PLUS_READY" not in result.stdout.splitlines():
        pytest.skip(f"No Forward+ display device available. {result.stderr[-500:]}")


forward_plus = pytest.mark.usefixtures("forward_plus_device")


def test_engine_gates(monkeypatch, tmp_path):
    monkeypatch.delenv("GODOT", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(pytest.skip.Exception, match="Godot"):
        _require_godot()
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert not _has_display()
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert _has_display()


def settings():
    return dict(views=[dict(eye=[0, 1.6, 1.5], at=[0, 1, 0])], editable=["Seat", "Twin"],
                player=dict(feet=[0, .035, 1.5], at=[0, 1.5, -1], height=1.65, radius=.18, walk_m=2),
                locked=["Floor"], probe=dict(uid="Seat", shift=[.1, 0, 0]))


def _save_cards(path, doc, binary, meta):
    # Fixtures reuse pixels in new roles. Author named image references for each
    # role and regenerate the portable encoded hashes from the replacement PNGs.
    key, = meta["texture_manifest"]["images"]
    textures, images, hashes = {}, [], {}
    for mat in doc["materials"][1:]:
        pbr = mat["pbrMetallicRoughness"]
        for role in meta["parts"][mat["name"]]["uv_sets"]:
            for slot in {"orm": ("ao", "mr")}.get(role, (role,)):
                info = {"albedo": pbr.get("baseColorTexture"), "normal": mat.get("normalTexture"),
                        "ao": mat.get("occlusionTexture"), "mr": pbr.get("metallicRoughnessTexture"),
                        "emission": mat.get("emissiveTexture")}[slot]
                if role not in textures:
                    image = doc["images"][doc["textures"][info["index"]]["source"]]
                    view = doc["bufferViews"][image["bufferView"]]
                    start = view["byteOffset"]
                    hashes[role] = sha256(binary[start:start+view["byteLength"]]).hexdigest()
                    textures[role] = len(images)
                    images.append(dict(image, name=key+"_"+role))
                info["index"] = textures[role]
    doc["images"] = images
    doc["textures"] = [dict(source=i) for i in range(len(images))]
    meta["texture_manifest"].update(size=32, images={key: hashes},
                                    dimensions={key: {role: [32, 32] for role in hashes}})
    save_glb(path, doc, binary)
    write(path.with_suffix(".json"), meta)


NORMAL_RGB = [[[55, 93, 225], [103, 186, 239]], [[166, 50, 221], [211, 139, 223]]]
CARD_RGB = [[[227, 57, 34], [38, 223, 63]], [[51, 92, 219], [217, 186, 51]]]
BASE_FACTOR = [.38, .56, .23, 1.]


def _cards(folder, *, optical=False, style="genshin"):
    w = World(style)
    with w.group("Floor"):
        w.box((0, -.1, 0), (7, .2, 6), "ffffff", "unlit")
    corners = [[-.45, -.45, 0], [.45, -.45, 0], [.45, .45, 0], [-.45, .45, 0]]
    card = tm.Trimesh(corners, [[0, 1, 2], [0, 2, 3]], process=False)
    chart = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    card.visual = tm.visual.TextureVisuals(uv=chart)
    uv1 = chart*[-1, 1]+[1, 0] if optical else 1-chart
    views = []
    for uid, x, (albedo, normal, orm) in zip(["Seat", "Twin", "Left", "Right"], [-2, -1, 1, 2], ASSIGNMENTS):
        with w.group(uid, (x, 1, 0)):
            w.put(card, "ffffff", "ceramic", uv1=uv1, uv_sets=dict(albedo=albedo, normal=normal, orm=orm))
        views.append(dict(eye=[x, 1, 1], at=[x, 1, 0], fov=51))
    meta = w.save(folder, **dict(settings(), views=views, size=[256, 256]))
    path = folder/"world.glb"
    doc, binary = load_glb(path)
    for i, im in enumerate(doc["images"]):
        # Each slot has four distinct asymmetric quadrants.
        corners = CARD_RGB
        if optical and i == 0:
            corners = np.dstack((CARD_RGB, [[0, 64], [128, 255]]))
        if i == 1:
            corners = NORMAL_RGB
        elif i == 2:
            corners = [[[42, 239, 133], [98, 172, 218]], [[152, 96, 45], [237, 18, 69]]]
        buf = BytesIO()
        Image.fromarray(np.array(corners, "u1")).resize((32, 32), Image.Resampling.NEAREST).save(buf, "PNG")
        im["bufferView"] = append_bytes(doc, binary, buf.getvalue())
    for mat in doc["materials"][1:]:
        uv = meta["parts"][mat["name"]]["uv_sets"]
        uv["emission"] = 1-uv["albedo"]
        mat.update(doubleSided=True, alphaMode="MASK", alphaCutoff=.36,
                   emissiveFactor=[.05, .03, .02], emissiveTexture=dict(index=0, texCoord=uv["emission"]))
        mat["normalTexture"]["scale"] = .69
        mat["occlusionTexture"]["strength"] = .58
        mat["pbrMetallicRoughness"].update(roughnessFactor=.83, metallicFactor=.64)
        if optical:
            del mat["emissiveFactor"]  # glTF defaults to black even with a bound map
            mat["alphaCutoff"] = .5
            if mat["name"].startswith(("Seat_", "Twin_")):
                mat["alphaMode"] = "OPAQUE"
                mat["normalTexture"]["scale"] = 2.1
                mat["pbrMetallicRoughness"]["baseColorFactor"] = BASE_FACTOR
    _save_cards(path, doc, binary, meta)


@pytest.fixture(scope="module")
def card_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("cards")/"source"
    _cards(source)
    return source


@pytest.fixture(scope="module")
def cards(godot, card_source):
    root = card_source.parent
    result = deliver(card_source, root/"out", "genshin", godot)
    return root/"out", result


@pytest.fixture(scope="module")
def edited_cards(card_source, tmp_path_factory):
    scene = Scene.load(card_source)
    seat = scene.instances["Seat"]
    seat.transform[0, 3] -= .25
    seat.shadow = False
    target = tmp_path_factory.mktemp("edited")
    scene.save(target)
    return target


def test_textured_scene_round_trip(card_source, edited_cards):
    def manifest(folder):
        return texture_manifest(folder/"world.glb", read(folder/"world.json"))

    assert manifest(edited_cards) == manifest(card_source)
    seat = Scene.load(edited_cards).instances["Seat"]
    assert not seat.shadow
    np.testing.assert_allclose(seat.world_mesh().bounds.mean(0), [-2.25, 1, 0])


def test_edited_scene_delivery(godot, edited_cards, tmp_path):
    report = deliver(edited_cards, tmp_path/"out", "genshin", godot)
    assert report["reopen"]["save_roundtrip"]


def test_geometry_checks_do_not_pack_textures(tmp_path, monkeypatch):
    w = World("genshin")
    with w.group("Pair", (2, 1, 0)):
        w.box((0, 0, 0), (1, 1, 1), "ffffff", "wood")
        w.box((1, 0, 0), (1, 1, 1), "ffffff", "metal")
    w.save(tmp_path)
    pair = Scene.load(tmp_path).instances["Pair"]
    # Trimesh can swallow errors from visual concatenation, so check calls explicitly.
    pack = Mock(side_effect=AssertionError("packed a texture atlas"))
    monkeypatch.setattr(tm.visual.objects, "pack", pack)
    mesh, owners, _, _ = load_geometry(tmp_path/"world.glb")
    np.testing.assert_allclose(pair.world_mesh().bounds, mesh.bounds)
    pack.assert_not_called()
    assert len(owners) == len(mesh.faces) == 24
    assert all(part.mesh.visual.kind == "texture" for part in pair.parts.values())


@pytest.fixture(scope="module")
def optical_cards(godot, tmp_path_factory):
    root = tmp_path_factory.mktemp("optical")
    _cards(root/"source", optical=True)
    result = deliver(root/"source", root/"out", "genshin", godot)
    for phase in ("save", "reopen"):
        surfaces = result[phase]["textures"]
        for name, mode in [("Seat", "OPAQUE"), ("Twin", "OPAQUE"), ("Left", "MASK")]:
            row = surfaces[name+"_ceramic_0"]
            assert row["family"] == 4 and row["alpha_mode"] == mode
            assert row["factors"]["emission"] == [0, 0, 0]
    return root/"out"


def test_mask_and_opaque_bindings(optical_cards):
    report = read(optical_cards/"verified.json")
    rows = report["bake"]["textures"]
    assert rows["Seat_ceramic_0"]["factors"]["cutoff"] == -1
    assert rows["Left_ceramic_0"]["factors"]["cutoff"] == .5
    assert rows["Seat_ceramic_0"]["tangents"] != rows["Twin_ceramic_0"]["tangents"]


def test_clean_extract_and_rebuild(godot, cards, tmp_path):
    out, report = cards
    with ZipFile(out/"Game.zip") as archive:
        profile = runtime_profile("genshin")
        assert json.loads(archive.read("Game/world.json"))["style_profile"] == profile
        assert "style_profile" not in read(out / "Source/delivery.json")
        review = (out / "Review.html").read_text()
        assert profile["label"] in review and f'--accent: {profile["accent_color"]};' in review
        files = archive.namelist()
        assert {"Game/Atelier.scn", "Game/genshin_contour.gdshader", "Game/genshin_stylized.gdshader"} <= set(files)
        assert not any(s.endswith((".log", ".uid", "override.cfg", ".glb")) or ".godot/" in s for s in files)
    assert report["save"]["pid"] != report["reopen"]["pid"]
    assert report["reopen"]["save_roundtrip"]
    for phase in ["save", "reopen"]:
        assert report[phase]["isolated"]
        for name, (a, n, mr) in zip(["Seat", "Twin", "Left", "Right"], ASSIGNMENTS):
            surf = report[phase]["textures"][name+"_ceramic_0"]
            maps = surf["maps"]
            assert [maps[k]["uv"] for k in ("albedo", "normal", "ao", "roughness", "metallic", "emission")] == [
                a, n, mr, mr, mr, 1-a]
            assert [maps[k]["channel"] for k in ("ao", "roughness", "metallic")] == [0, 1, 2]
            assert all(m["size"] == [32, 32] for m in maps.values())
            assert surf["factors"]["cutoff"] == pytest.approx(.36)
            assert surf["factors"]["cull"] == 2
    rebuilt = deliver(out/"Source", tmp_path/"rebuilt", "genshin", godot)
    assert rebuilt["bake"] == report["bake"]


def test_detect_archive_corruption_and_tint_leak(godot, cards, tmp_path):
    out, report = cards
    with ZipFile(out/"Game.zip") as archive:
        archive.extractall(tmp_path)
    game = tmp_path/"Game"
    config = read(game/"world.json")
    # Exercise real shared-resource leakage and a mutation of just one bound pixel.
    walk = game/"walk.gd"
    original = walk.read_text()
    for code, reason in [
        ("""stage.get_node("Seat").get_child(0).get_surface_override_material(0).set_shader_parameter("family",1)""",
         "family"),
        ("""var a = stage.get_node("Seat").get_child(0)
	var b = stage.get_node("Twin").get_child(0)
	b.set_surface_override_material(0,a.get_surface_override_material(0))""", "leakage"),
        ("""var mat = stage.get_node("Seat").get_child(0).get_surface_override_material(0)
	var image = mat.get_shader_parameter("albedo_texture").get_image().duplicate()
	image.set_pixel(0,0,Color.BLACK)
	mat.set_shader_parameter("albedo_texture",ImageTexture.create_from_image(image))""", "sha256"),
    ]:
        walk.write_text(original.replace("stage=$Atelier", "stage=$Atelier\n\t"+code))
        with pytest.raises((ValueError, RuntimeError), match=reason):
            verify(godot, game, config, report["bake"])
    for key, value in [("uv", 1), ("channel", 2), ("size", [8, 8])]:
        altered = deepcopy(report["bake"]["textures"])
        altered["Seat_ceramic_0"]["maps"]["albedo"][key] = value
        with pytest.raises(ValueError):
            check_manifest(report["bake"]["textures"], altered)


def test_nested_resource_archive(godot, cards, tmp_path):
    out, _ = cards
    with ZipFile(out/"Game.zip") as z:
        z.extractall(tmp_path/"work")
    game = tmp_path/"work/Game"
    nested = game/"materials"
    nested.mkdir()
    (nested/"surface.gdshader").write_text("shader_type spatial;")
    (nested/"surface.gdshader.uid").touch()
    (nested/"private.txt").touch()
    (nested/"script.gd").touch()
    (game/"other").mkdir()
    (game/"other"/"surface.gdshader").touch()
    (game/"override.cfg").touch()
    (game/"walk.gd").write_text((game/"walk.gd").read_text().replace(
        "stage=$Atelier", 'stage=$Atelier\n\tassert(load("res://materials/surface.gdshader"))'))
    _archive(game, tmp_path/"out.zip")
    with ZipFile(tmp_path/"out.zip") as z:
        assert "Game/materials/surface.gdshader" in z.namelist()
        assert not any(s.endswith(("private.txt", "script.gd", "other/surface.gdshader")) for s in z.namelist())
        assert not any(s.endswith(("override.cfg", ".uid")) for s in z.namelist())
        z.extractall(tmp_path/"test")
    extracted = tmp_path/"test/Game"
    args = ["save", tmp_path/"edit.json"]
    launch(godot, extracted, "verify", args, "VERIFY PASS ")
    (extracted/"materials/surface.gdshader").unlink()
    with pytest.raises(RuntimeError, match="Godot verify failed"):
        launch(godot, extracted, "verify", args, "VERIFY PASS ")


@pytest.mark.parametrize("style", ["ink", "toon", "lowpoly", "voxel"])
@pytest.mark.parametrize("slot", ["normalTexture", "emissiveTexture", "baseColorTexture"])
def test_legacy_rejects_each_map(godot, tmp_path, style, slot):
    _cards(tmp_path)
    path = tmp_path/"world.glb"
    doc, binary = load_glb(path)
    for i, mat in enumerate(doc["materials"][1:], 1):
        mat.clear()
        mat["name"] = "Surface"+str(i)
        target = mat.setdefault("pbrMetallicRoughness", {}) if slot == "baseColorTexture" else mat
        target[slot] = dict(index=1 if slot == "normalTexture" else 0)
    save_glb(path, doc, binary)
    from scenon.delivery.build import bake
    # Use an untagged legacy export so each map reaches the engine's own guard.
    meta = read(tmp_path / "world.json")
    del meta["style"], meta["texture_manifest"]["style"]
    write(tmp_path / "world.json", meta)
    _, config, models = prepare(tmp_path, tmp_path/"Source", "toon")
    config["style"] = style
    with pytest.raises(RuntimeError, match="Unsupported textured input"):
        bake(config, models, godot, tmp_path, tmp_path/"failed.zip")


def test_malformed_glb(tmp_path):
    _cards(tmp_path)
    path = tmp_path/"world.glb"
    config = read(tmp_path/"world.json")
    original, blob = load_glb(path)
    for change in ("missing", "custom", "flipped", "sign", "selector", "image", "index", "nested", "moved",
                   "implicit_uv"):
        doc, binary = deepcopy(original), bytearray(blob)
        prim = doc["meshes"][1]["primitives"][0]
        attrs = prim["attributes"]
        if change == "missing":
            del attrs["TEXCOORD_1"]
        if change == "implicit_uv":
            del doc["accessors"][attrs["TEXCOORD_0"]]["bufferView"]
        if change == "custom":
            attrs["_TANGENT"] = attrs.pop("TANGENT")
        if change in ("sign", "flipped"):
            attr = "TANGENT" if change == "sign" else "TEXCOORD_1"
            acc = doc["accessors"][attrs[attr]]
            start = doc["bufferViews"][acc["bufferView"]]["byteOffset"]
            values = np.frombuffer(binary, "<f4", acc["count"]*int(acc["type"][-1]), start)
            values = values.reshape(acc["count"], -1)
            values[:, -1] = (0 if change == "sign" else 1) - values[:, -1]
        if change == "selector":
            doc["materials"][1]["normalTexture"]["texCoord"] = 0
        if change == "image":
            binary[doc["bufferViews"][doc["images"][0]["bufferView"]]["byteOffset"]] = 0
        if change == "index":
            doc["textures"][0]["source"] = -1
        if change in ("nested", "moved"):
            child = doc["nodes"][3]
            if change == "nested":
                child["children"] = [len(doc["nodes"])]
                doc["nodes"].append(dict(name=child["name"], mesh=child.pop("mesh")))
                child["name"] = "wrapper"
            else:
                child["translation"] = [.1, 0, 0]
        save_glb(path, doc, binary)
        with pytest.raises((ValueError, OSError)):
            if change in ("nested", "moved"):
                Scene.load(tmp_path)
            else:
                texture_manifest(path, config)


def test_genshin_create_and_reuse(tmp_path):
    capture_dir = _make_synthetic_capture(tmp_path/"capture")
    work = tmp_path/"work"
    intent = "A Genshin room"
    assert infer_style_hint(intent) == "toon"
    runner = _stub_runner("toon", fail_first_compile=True)
    opts = dict(style="genshin", skip_deliver=True, work_dir=work, refine_rounds=1, runner=runner)
    report = create_world(capture_dir, tmp_path/"out", intent, **opts)
    assert read(Path(report["scene_dir"])/"world.json")["texture_manifest"]["images"]
    obs = read(work/"stage1_observation.json")
    prompt = _bind_prompt(obs, intent, "genshin")
    assert '"style": "genshin"' in prompt
    views = json.loads(prompt.split("- key_views: ")[1].splitlines()[0])
    for view, expected in zip(views, obs["key_views"], strict=True):
        for key in ("frame", "eye", "at", "up"):
            assert view[key] == expected[key]
    assert report["style"] == "genshin"
    before = runner.state["calls"]
    create_world(capture_dir, tmp_path/"out", intent, resume=True, **opts)
    assert before == runner.state["calls"]
    source = work/"stage2_binding.json"
    opts.update(reuse_binding=source, work_dir=tmp_path/"copy", refine_rounds=0)
    create_world(capture_dir, tmp_path/"out", "Restyle", **opts)
    for k, v in read(source).items():
        if k not in ("style", "intent", "style_reason"):
            assert read(tmp_path/"copy/stage2_binding.json")[k] == v
    opts.update(work_dir=tmp_path/"invalid")
    for bad in ("missing", "pose", "frame", "calibration"):
        sidecar = work/"stage1_observation.json"
        altered = deepcopy(obs)
        if bad == "missing":
            sidecar.unlink()
        else:
            if bad == "pose":
                altered["t_canon"][0][3] += .4
            elif bad == "frame":
                altered["key_views"].reverse()
            else:
                altered["calibration_sha256"] = "changed"
            write(sidecar, altered)
        with pytest.raises(ValueError):
            create_world(capture_dir, tmp_path/"out", intent, **opts)
        assert not (tmp_path/"invalid/stage2_binding.json").exists()


def _legacy_meta(cap, binding):
    return dict(capture_dir=str(cap.resolve()), intent=binding["intent"], style=binding["style"],
                binding_sha256=sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest())


@pytest.fixture
def legacy_binding(tmp_path):
    cap = _make_synthetic_capture(tmp_path/"capture")
    work = tmp_path/"work_toon"
    (work/"rounds/r0").mkdir(parents=True)
    active = observe_capture(cap, work)
    old = deepcopy(active)
    for key in ("usable_depth_frames", "wall_plane_frames", "wall_planes"):
        del old[key]
    write(work/"stage1_observation.json", old)
    # Simulate a legacy Stage 2 writer that did not fingerprint the binding.
    del old["calibration_sha256"]
    binding = bind_intent(cap, old, "Original room", work, style="toon", runner=_stub_runner("toon"))
    write(work/"rounds/r0/meta.json", _legacy_meta(cap, binding))
    return cap, work/"stage2_binding.json", active


@pytest.mark.parametrize("change", ["missing_digest", "swap_key", "swap_nonkey"])
def test_legacy_requires_historical_frame_identity(legacy_binding, tmp_path, change):
    cap, path, active = legacy_binding
    if change == "missing_digest":
        sidecar = path.with_name("stage1_observation.json")
        old = read(sidecar)
        del old["calibration_sha256"]
        write(sidecar, old)
    else:
        transforms = read(cap/"transforms.json")
        keys = {v["frame"] for v in active["key_views"]}
        a, b = [f for i, f in enumerate(transforms["frames"]) if (i in keys) == (change == "swap_key")][:2]
        a["file_path"], b["file_path"] = b["file_path"], a["file_path"]
        write(cap/"transforms.json", transforms)
    # Refresh the active observation from the very same directory as the legacy run.
    current = observe_capture(cap, tmp_path/"current")
    with pytest.raises(ValueError, match="legacy capture calibration"):
        _check_provenance(path, current, _load_binding(path, "Restyle", "genshin"))


def test_genshin_reuses_legacy_binding(legacy_binding, tmp_path):
    cap, path, _ = legacy_binding
    frozen = {p: p.read_bytes() for p in path.parent.rglob("*.json")}
    work = tmp_path/"work_genshin"
    runner = _stub_runner("toon")
    opts = dict(style="genshin", work_dir=work, skip_deliver=True, runner=runner, refine_rounds=0)
    create_world(cap, tmp_path/"out", "Restyle", reuse_binding=path, **opts)
    obs = read(work/"stage1_observation.json")
    copy = read(work/"stage2_binding.json")
    assert copy["style"] == "genshin" and copy["intent"] == "Restyle"
    assert copy["objects"] == read(path)["objects"]
    assert copy["calibration_sha256"] == obs["calibration_sha256"]
    assert copy["binding_sha256"] == binding_fingerprint(copy, obs)
    create_world(cap, tmp_path/"out", "Restyle", resume=True, **opts)
    assert runner.state["bind_calls"] == 0
    assert all(p.read_bytes() == data for p, data in frozen.items())


@pytest.mark.parametrize("change", [
    "missing_obs", "missing_meta", "truncated_meta", "digest", "original_intent", "loaded_anchor",
    "invalid_anchor", "calibration_sha256", "binding_sha256", "nonkey_size", "camera_count",
])
def test_genshin_rejects_tampered_legacy(legacy_binding, change):
    cap, path, active = legacy_binding
    sidecar = path.with_name("stage1_observation.json")
    meta = path.parent/"rounds/r0/meta.json"
    original = read(path)
    if change == "missing_obs":
        sidecar.unlink()
    elif change == "missing_meta":
        meta.unlink()
    elif change == "truncated_meta":
        write(meta, {"binding_sha256": read(meta)["binding_sha256"]})
    elif change == "digest":
        write(meta, dict(read(meta), binding_sha256="0"*64))
    elif change == "original_intent":
        write(path, dict(original, intent="Restyle"))
    elif change in ("calibration_sha256", "binding_sha256", "invalid_anchor"):
        if change == "invalid_anchor":
            original["objects"][0]["lifted_anchors"][0]["frame"] = active["frame_count"]
        else:
            original[change] = None
        write(path, original)
        write(meta, _legacy_meta(cap, original))
    elif change == "camera_count":
        data = read(cap/"transforms.json")
        data["frames"].pop()
        write(cap/"transforms.json", data)
    elif change == "nonkey_size":
        keys = {v["frame"] for v in active["key_views"]}
        i = next(i for i in range(active["frame_count"]) if i not in keys)
        frame = read(cap/"transforms.json")["frames"][i]
        # The calibration digest still matches. Only the raster changed.
        Image.new("I;16", (frame["w"] + 1, frame["h"])).save(cap/frame["depth_file_path"])
    binding = _load_binding(path, "Restyle", "genshin")
    if change == "loaded_anchor":
        binding["objects"][0]["lifted_anchors"][0]["frame"] = 1
    before = deepcopy(binding)
    with pytest.raises(ValueError):
        _check_provenance(path, active, binding)
    assert binding == before


@pytest.mark.parametrize("field", ["t_canon", "frame_count", "order", "frame", "eye", "at", "up",
                                   "fov", "width", "height"])
def test_genshin_rejects_changed_legacy_observation(legacy_binding, field):
    _, path, active = legacy_binding
    sidecar = path.with_name("stage1_observation.json")
    old = read(sidecar)
    if field == "t_canon":
        old["t_canon"][1][3] += .1
    elif field == "frame_count":
        old["frame_count"] += 1
    elif field == "order":
        old["key_views"].reverse()
    elif field in ("eye", "at", "up"):
        old["key_views"][0][field][0] += .00001
    else:
        old["key_views"][0][field] += 1
    write(sidecar, old)
    with pytest.raises(ValueError):
        _check_provenance(path, active, _load_binding(path, "Restyle", "genshin"))


@pytest.mark.parametrize("normal", [None, [0, 0, 0], [1, 2], [1, False, 0], [0, float("nan"), 0]])
def test_invalid_contact(normal):
    edge = dict(kind="contact", parent="A", child="B", normal=normal)
    with pytest.raises(ValueError):
        validate_contacts(dict(relations=[edge]), {"A", "B"})


def _showcase(folder, style):
    """A reading alcove. Sun enters through the open casement behind the chairs."""
    w = World(style)
    oak, walnut, blue, cream, brass = "ffce8c", "955139", "508995", "ffefcb", "ffbe58"
    with w.group("Floor"):
        w.box((0, -.1, 0), (7, .2, 7), "efbd86", "wood")
    with w.group("Shell"):
        w.box((0, .37, -2.55), (7, .74, .2), cream)
        w.box((0, 3., -2.55), (7, .6, .2), cream)
        for x, width in [(-2.8, 1.4), (1.8, 3.4)]:
            w.box((x, 1.72, -2.55), (width, 1.96, .2), cream)
        for x in (-3.42, 3.42):
            w.box((x, 1.65, 0), (.16, 3.3, 5.3), "f6dec0")
            w.box((x*.97, .11, 0), (.11, .22, 5.35), walnut, "wood")
        w.box((0, 3.34, 0), (7, .08, 5.4), "ffe6bd")
        for x in (-3., -.15, 2.9):
            w.box((x, 3.16, 0), (.17, .25, 5.4), walnut, "wood", material_id="oak_planks")
        for y in (.12, 2.96):
            w.box((0, y, -2.38), (6.65, .19, .17), walnut, "wood")
        for x in (-2.13, .13):
            w.box((x, 1.72, -2.42), (.12, 2.1, .21), walnut, "wood")
        for x in (-1.38, -.62):
            w.box((x, 1.72, -2.47), (.048, 2., .07), oak, "wood")
        for y in (.74, 2.7, 2.18):
            w.box((-1, y, -2.39), (2.46, .085, .37 if y == .74 else .09), oak, "wood")
    with w.group("Hearth"):
        w.box((1.69, 1.58, -2.19), (1.6, 3.16, .47), "d3b7aa", material_id="hearth_stone")
        w.box((1.69, .56, -1.94), (1.12, 1.12, .1), "49384d")
        for x in (1., 2.38):
            w.box((x, .65, -1.85), (.34, 1.3, .52), "ebc69e", material_id="hearth_stone")
        w.box((1.69, 1.21, -1.84), (1.65, .28, .53), "ebc69e", material_id="hearth_stone")
        w.box((1.69, 1.4, -1.87), (1.96, .14, .73), walnut, "wood", r=.065)
        w.box((1.69, .09, -1.79), (1.91, .18, .78), "b59d99", material_id="hearth_stone")
        for i in range(5):
            x = 1.69+(i-2)*.147
            w.rod((x-.09, .22, -1.52), (x+.12, .26, -1.84), .071, "67352c", "wood")
            w.loft((x, .43, -1.71), (.21, .32+.26*(i % 2), .14),
                   [(0,.5,.6), (.26,1,1), (1,.05,.04)], "ffae4a", "emissive", shift=(.055,0))
        w.rod((1.69, 2.21, -1.92), (1.69, 2.21, -1.84), .45, brass, "metal", n=32)
        w.rod((1.69, 2.21, -1.84), (1.69, 2.21, -1.83), .39, blue, "wood", n=32)
        for sign in (-1, 1):
            w.rod((1.69, 2.21, -1.81), (1.69+.18*sign, 2.21+.15*sign+.09, -1.81), .016, brass)
    with w.group("Rug", collider=False):
        for size, y, c in [((3.92,.015,2.47),.009,"973c42"), ((3.77,.01,2.32),.021,"ffe0a3"),
                           ((3.65,.01,2.2),.032,"db6a53")]:
            w.box((-.15,y,.15), size, c, "fabric")
    for uid, x, yaw, cloth in [("Seat", -1.48, .57, blue), ("Twin", 1.27, -.57, "db8054")]:
        with w.group(uid, (x, .04, .11), yaw):
            for side in (-1, 1):
                for z in (-.32, .32):
                    w.rod((side*.36, 0, z), (side*.31, .41, z*.87), .045, walnut, "wood")
                    w.rod((side*.36, 0, z), (side*.355, .068, z*.98), .049, brass)
                w.box((side*.392, .62, -.02), (.12,.14,.84), oak, "wood", r=.3)
                w.rod((side*.385,.35,.26), (side*.385,.61,.26), .036, walnut, "wood")
            w.box((0,.36,0), (.83,.13,.79), walnut, "wood", r=.22)
            w.box((0,.484,0), (.76,.17,.75), cloth, "fabric", r=.3)
            with w.local((0,.8,-.36), (-.16,0,0)):
                w.box((0,0,0), (.88,.84,.15), oak, "wood", r=.26)
                w.box((0,0,.09), (.777,.72,.14), cloth, "fabric", r=.3)
                for a in (-.23, 0, .23):
                    w.ball((a,.1,.16), (.026,.026,.018), brass, "metal")
                w.box((0,-.086,.22), (.52,.314,.17), "fff0bd", "fabric", r=.44)
    with w.group("TeaTable", (-.09, .04, -.09)):
        w.loft((0,.29,0), (.63,.56,.63), [(0,1,1),(.1,.94,.94),(.2,.44,.44),
               (.44,.22,.22),(.72,.31,.31),(1,.7,.7)], walnut, "wood")
        w.rod((0,.53,0), (0,.63,0), .58, oak, "wood", n=32)
        w.rod((0,.55,0), (0,.57,0), .584, brass, n=32)
        for x in (-.22, .19):
            w.loft((x,.71,.15), (.165,.16,.165), [(0,.7,.7),(.64,.9,.9),(1,1,1),(1,.84,.84),
                   (.45,.75,.75)], cream, "ceramic")
            w.rod((x,.747,.15), (x,.75,.15), .066, "a84320", "glass")
            w.pipe([(x+.065,.667,.15),(x+.121,.69,.15),(x+.116,.75,.15),(x+.066,.763,.15)],
                   .011, brass, corners=.024)
        w.loft((-.12,.89,-.21), (.3,.51,.3), [(0,.58,.58),(.3,1,1),(.55,.86,.86),
               (.77,.3,.3),(.93,.34,.34),(1,.49,.49)], "69c5bb", "ceramic")
    with w.group("Botanicals", collider=False):
        for x, y, z, scale in [(-.21,1.16,-.3,.4),(-2.56,.54,-1.39,1.45),(2.18,1.74,-1.82,.55)]:
            if scale > .4:
                w.loft((x,y*.5 if scale > 1 else 1.6,z), (.38*scale,.45*scale,.38*scale),
                       [(0,.65,.65),(.84,.94,.94),(.89,1,1),(1,1,1)], "d77352", "ceramic")
            for j in range(11):
                a = j*2.399
                end = np.array([x,y,z])+scale*np.array([.28*np.cos(a),.22+.065*j,.26*np.sin(a)])
                w.rod((x,y,z), end, .008*scale, "71964d", "foliage", n=6)
                with w.local(end, (.16,a,.54 if j%2 else -.72)):
                    w.ball((0,0,0), np.array([.12,.23,.078])*scale,
                           ["789743","a5bf61","4b9970"][j%3], "foliage")
    opts = settings()
    opts.update(views=[dict(eye=[-2.37,1.58,3.06], at=[.05,1.13,-.69], fov=51),
                       dict(eye=[.72,1.16,1.53], at=[-.46,.79,-.06], fov=41)],
                size=[1280, 800], sun=[-31, 205, 0], sun_energy=1.48, ambient=.53, sun_color="fff0cb",
                lights=[dict(at=[1.67,.52,-1.37],color="ff8738",energy=.83,range=2.6),
                        dict(at=[-1.,2.12,-1.81],color="fff0c9",energy=.72,range=5.2,size=.44)],
                player=dict(feet=[-1.2,.035,1.89], at=[1.,1.54,1.89], height=1.65,radius=.18,walk_m=2.3))
    if style == "genshin":
        opts.update(sun=[-33, 202, 0], sun_energy=1.70, ambient=.26, ambient_color="c4cef9",
                    sun_color="ffdfac", shadow_tint="888ac8", outline_color="302443", ink=1.,
                    sky_top="4d99ed", sky_horizon="ffdfb1", ground_horizon="e1e8f3",
                    sky_ground="769fc6", bloom_intensity=.12,
                    lights=[dict(at=[1.67,.52,-1.37],color="ff772d",energy=1.05,range=2.15,size=.18),
                            dict(at=[-1.,2.12,-1.81],color="ffe2af",energy=.32,range=4.4,size=.40)])
    return w.save(folder, **opts)


@pytest.fixture(scope="module")
def rooms(godot, tmp_path_factory):
    root = tmp_path_factory.mktemp("alcove")
    for style in ("genshin", "toon"):
        _showcase(root/style, style)
        deliver(root/style, root/(style+"Out"), style, godot)
    return root


def test_showcase_archive(rooms):
    textured = read(rooms/"genshinOut/verified.json")
    control = read(rooms/"toonOut/verified.json")
    assert textured["bake"]["triangles"] == control["bake"]["triangles"]
    assert len(read(rooms/"genshin/world.json")["texture_manifest"]["images"]) == 9
    assert textured["save"]["pid"] != textured["reopen"]["pid"]
    print("Showcase PIDs", textured["save"]["pid"], textured["reopen"]["pid"])


def _extract(out, target):
    with ZipFile(out/"Game.zip") as z:
        z.extractall(target)
    return target/"Game"


@forward_plus
def test_forward_plus_room(godot, rooms, tmp_path):
    for style in ("genshin", "toon"):
        game = _extract(rooms/(style+"Out"), tmp_path/style)
        folder = tmp_path/(style+"Views")
        capture(godot, game, read(game/"world.json"), folder)
        if not os.environ.get("SCENON_M1_PREVIEWS"):
            continue
        previews = Path(os.environ["SCENON_M1_PREVIEWS"])
        previews.mkdir(exist_ok=True, parents=True)
        if style == "genshin":
            shutil.copyfile(folder/"00.png", previews/"m1_genshin_preview.png")
            shutil.copyfile(folder/"01.png", previews/"m1_genshin_closeup.png")
        else:
            shutil.copyfile(folder/"00.png", previews/"m1_legacy_toon_control.png")


@forward_plus
def test_forward_plus_texels(godot, cards, tmp_path):
    """Expose each production sampler result in an unlit pass in a disposable extraction."""
    game = _extract(cards[0], tmp_path)
    shader = game/"genshin_stylized.gdshader"
    source = shader.read_text()
    config = read(game/"world.json")
    walk = game/"walk.gd"
    # Disable grading and contours only for this numerical measurement.
    walk.write_text(walk.read_text().replace("ink.attach(cam,profile)", """env.glow_enabled=false
	env.adjustment_enabled=false
	env.tonemap_mode=Environment.TONE_MAPPER_LINEAR
	env.tonemap_exposure=1.
	assert(RenderingServer.get_current_rendering_method()=="forward_plus")
	assert(RenderingServer.get_rendering_device()!=null)"""))
    for slot, values in [
        ("pigment.rgb", [[227, 38], [51, 217]]),
        ("normal_texel", [[55, 103], [166, 211]]),
        ("vec3(AO)", [[42, 98], [152, 237]]),
        ("vec3(ROUGHNESS)", [[239, 172], [96, 18]]),
        ("vec3(metalness)", [[133, 218], [45, 69]]),
        ("EMISSION / emission_factor", [[227, 38], [51, 217]]),
    ]:
        # Keep actual UV selection, channel lookup and material bindings. Remove
        # lighting and the declared scalar factors for a direct pixel comparison.
        code = source.replace("render_mode ", "render_mode unshaded, ")
        code = code.split("    if (family == 9")[0]
        code += f"    ALBEDO = {slot};\n    EMISSION = vec3(0.);\n}}\n"
        shader.write_text(code)
        folder = tmp_path/("pass"+str(values[0][0])+str(len(slot)))
        capture(godot, game, config, folder)
        for i, (a, n, mr) in enumerate(ASSIGNMENTS):
            image = np.asarray(Image.open(folder/f"{i:02}.png"))
            observed = image[64::128, 64::128, 0].astype(float)/255
            expected = np.array(values)/255
            uv = mr
            if slot.startswith(("pigment", "EMISSION")):
                uv = a if slot.startswith("pigment") else 1-a
            else:
                if slot == "normal_texel":
                    uv = n
                elif slot == "vec3(AO)":
                    expected = .42+.58*expected
                else:
                    expected *= .83 if slot == "vec3(ROUGHNESS)" else .64
                expected = 1.055*expected**(1/2.4)-.055
            if uv:
                expected = expected[::-1, ::-1]
            np.testing.assert_allclose(observed, expected, atol=.04)


@forward_plus
def test_forward_plus_shadows_and_surface_response(godot, rooms, tmp_path):
    game = _extract(rooms/"genshinOut", tmp_path)
    walk = game/"walk.gd"
    # First measure the shipped materials, then move a shadow-only caster
    # between two positions in the same light, independent of object pixels.
    walk.write_text(walk.read_text().split("func record(folder):")[0]+"""func record(folder):
	assert(RenderingServer.get_current_rendering_method()=="forward_plus")
	assert(RenderingServer.get_rendering_device()!=null)
	show_view(1)
	await capture(folder+"/00.png",14)
	await capture(folder+"/01.png",14)
	for item in stage.find_children("*","MeshInstance3D",true,false):
		var mat=item.get_surface_override_material(0)
		mat.set_shader_parameter("normal_scale",0.)
	await capture(folder+"/02.png",14)
	for item in stage.find_children("*","MeshInstance3D",true,false):
		var mat=item.get_surface_override_material(0)
		mat.set_shader_parameter("roughness",0.)
	await capture(folder+"/03.png",14)
	for item in stage.get_children():
		item.visible=item.name=="Floor"
	var caster=MeshInstance3D.new()
	caster.mesh=BoxMesh.new()
	caster.mesh.size=Vector3(.6,.6,.6)
	caster.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY
	add_child(caster)
	cam.position=Vector3(0,4,0)
	cam.look_at(Vector3.ZERO,Vector3.FORWARD)
	cam.fov=43.
	sun.rotation_degrees=Vector3(-72,0,0)
	caster.position=Vector3(-.9,.72,0)
	await capture(folder+"/04.png",14)
	caster.position.x=.9
	await capture(folder+"/05.png",14)
	print("CAPTURE PASS proof 6")
	get_tree().quit()
""")
    capture(godot, game, {"size": [1280, 800], "views": [{}]*6}, tmp_path/"frames")
    frames = [np.asarray(Image.open(tmp_path/f"frames/{i:02}.png").convert("L"), dtype=float) for i in range(6)]
    noise = np.abs(frames[1]-frames[0])
    for i in (2, 3):
        diff = np.abs(frames[i]-frames[i-1])
        assert (diff > 3).sum() > (noise > 3).sum()+50
    motion = frames[5]-frames[4]
    assert (motion[:, :640] > 20).sum() > 1000
    assert (motion[:, 640:] < -20).sum() > 1000


def test_horizontal_contact(tmp_path):
    from scenon.core.layout import check
    from scenon.create.refine import _locked_and_relations
    w = World("genshin")
    for uid, x in [("Base", 0), ("Side", 1)]:
        with w.group(uid, (x, .5, 0)):
            w.box((0, 0, 0), (1, 1, 1), "d3ffde")
    w.save(tmp_path)
    edge = dict(kind="contact", parent="Base", child="Side", normal=[1., 0., 0.])
    binding = dict(style="genshin", relations=[edge], objects=[])
    validate_contacts(binding, w.objects)
    scene = Scene.load(tmp_path)
    _, _, edges = _locked_and_relations(scene, binding)
    assert edges == [edge] and check(scene, edges)["passed"]
    scene.instances["Side"].transform[0, 3] += .12
    assert not check(scene, edges)["passed"]
    with pytest.raises(ValueError):
        validate_contacts(dict(relations=[edge, dict(edge, normal=[-1., 0., 0.])]), w.objects)


def test_separate_ao_and_optional_slots(godot, tmp_path):
    _cards(tmp_path)
    path = tmp_path/"world.glb"
    doc, binary = load_glb(path)
    metadata = read(path.with_suffix(".json"))
    for i, mat in enumerate(doc["materials"][1:]):
        part = metadata["parts"][mat["name"]]
        pbr = mat["pbrMetallicRoughness"]
        del pbr["baseColorTexture"]
        if i == 0:
            # AO on a different chart and source image to metallic-roughness.
            mat["occlusionTexture"].update(index=0, texCoord=0)
            part["uv_sets"] = dict(ao=0, mr=1, normal=1, emission=1)
            continue
        del pbr["metallicRoughnessTexture"], mat["occlusionTexture"]
        part["uv_sets"] = {}
        if i == 1:
            part["uv_sets"]["normal"] = mat["normalTexture"]["texCoord"]
        else:
            del mat["normalTexture"]
        if i == 2:
            part["uv_sets"]["emission"] = mat["emissiveTexture"]["texCoord"]
        else:
            del mat["emissiveTexture"]
    _save_cards(path, doc, binary, metadata)
    r = deliver(tmp_path, tmp_path/"out", "genshin", godot)
    for phase in ("save", "reopen"):
        rows = r[phase]["textures"]
        maps = rows["Seat_ceramic_0"]["maps"]
        assert maps["ao"]["sha256"] != maps["metallic"]["sha256"]
        assert set(rows["Twin_ceramic_0"]["maps"]) == {"normal"}
        assert set(rows["Left_ceramic_0"]["maps"]) == {"emission"}
        assert not rows["Right_ceramic_0"]["maps"]


@pytest.mark.parametrize("bad", [dict(sky_top="zzfffe"), dict(sky_horizon=42), dict(sky_ground="#fff"),
                                 dict(bloom_intensity=True), dict(bloom_intensity=1.1),
                                 dict(shadow_tint=[]), dict(outline_color="#abcdef80")])
def test_reject_invalid_atmosphere(bad):
    from scenon.delivery.config import validate
    with pytest.raises(ValueError, match=next(iter(bad))):
        validate(dict(settings(), **bad), {"Seat", "Twin", "Floor"})


@pytest.mark.parametrize("kind", ["file", "directory", "escape"])
def test_unsafe_resources(tmp_path, kind):
    game = tmp_path/"Game"
    folder = game/"materials"
    folder.mkdir(parents=True)
    outside = tmp_path/"outside.gdshader"
    outside.touch()
    if kind == "file":
        (folder/"linked.gdshader").symlink_to(outside)
    elif kind == "directory":
        (folder/"linked").symlink_to(tmp_path, target_is_directory=True)
    else:
        (folder/r"..\escape.gdshader").touch()
    with pytest.raises(ValueError, match="Unsafe resource"):
        _archive(game, tmp_path/"bad.zip")


@pytest.mark.parametrize("change", ["id", "family", "tile", "uv", "hash", "redirect", "role", "BLEND", "unknown"])
def test_reject_inconsistent_source(card_source, tmp_path, change):
    source = card_source
    meta = read(source/"world.json")
    doc, blob = load_glb(source/"world.glb")
    part = meta["parts"]["Seat_ceramic_0"]
    if change == "id":
        part["material_id"] = "painted_wood"
    elif change == "family":
        part["family"] = "wood"
    elif change == "tile":
        part["tile_m"] = [.1, .1]
    elif change == "uv":
        del part["uv_sets"]
    elif change == "hash":
        meta["texture_manifest"]["images"]["glazed_ceramic"]["normal"] = "wrong"
    elif change == "redirect":
        doc["textures"][0]["source"] = 1
    elif change == "role":
        doc["images"][0]["name"] = "glazed_ceramic_normal"
    else:
        doc["materials"][1]["alphaMode"] = change
    save_glb(tmp_path/"bad.glb", doc, blob)
    with pytest.raises(ValueError):
        texture_manifest(tmp_path/"bad.glb", meta)


def test_glb_ranges_and_external_image(card_source, tmp_path, monkeypatch):
    source = card_source
    doc, blob = load_glb(source/"world.glb")
    for field, changes in [("accessors", [{"byteOffset": -4}, {"byteOffset": 2}, {"count": 10**9}]),
                           ("bufferViews", [{"byteOffset": 1}, {"byteStride": 13}, {"byteLength": 8},
                                            {"byteStride": 16}, {"byteStride": 256}])]:
        for change in changes:
            bad = deepcopy(doc)
            bad[field][0].update(change)
            with pytest.raises(ValueError):
                array(bad, blob, 0)
    doc["images"][0]["uri"] = "../external.png"
    save_glb(tmp_path/"world.glb", doc, blob)
    shutil.copyfile(source/"world.json", tmp_path/"world.json")
    monkeypatch.setattr(tm, "load_scene", lambda *a, **kw: pytest.fail("Reached Trimesh"))
    with pytest.raises(ValueError, match="external"):
        prepare(tmp_path, tmp_path/"Source", "genshin")


def test_genshin_prompt_and_lighting():
    from scenon.create.author import GENSHIN_LIGHTING, _anime_author_prompt, _sanitize_anime_lighting
    obs = dict(floor_bounds=[-1, 1, -1, 1], ceiling_y=3, has_ceiling=True, key_views=[])
    binding = dict(style="genshin", intent="Tea room", objects=[],
                   walk_task=dict(start_xz=[0, 0], end_xz=[0, 1]))
    prompt = _anime_author_prompt(obs, binding)
    assert '"material_id": "brushed_brass"' in prompt and "window_glow" not in prompt
    defaults = _sanitize_anime_lighting({}, "genshin")
    assert defaults["ambient"] == .37 and defaults["sun_energy"] == 2.08
    assert "window plane" in prompt and "mood.palette_hex" in prompt and "staircase" in prompt
    for style in ("toon", "ink"):
        control = _anime_author_prompt(obs, dict(binding, style=style))
        assert "Build extra openings" in control and "Floor MUST" not in control and "staircase" not in control
    for key, value in GENSHIN_LIGHTING.items():
        assert f'"{key}"' in prompt and defaults[key] == value
    assert "window_glow" not in defaults
    assert _sanitize_anime_lighting({"lighting": {"sun_energy": 3}}, "genshin")["sun_energy"] == 2.2


@pytest.mark.parametrize("change", ["focal", "nonkey", "direction", "fov", "legacy", "binding", "anchor",
                                   "depth_scale", "path", "jpeg", "partition", "rgb"])
def test_resume_rejects_stale_calibration(tmp_path, change):
    cap = _make_synthetic_capture(tmp_path/"cap")
    work = tmp_path/"work"
    runner = _stub_runner("toon")
    opts = dict(style="genshin", work_dir=work, skip_deliver=True, runner=runner, refine_rounds=0)
    create_world(cap, tmp_path/"out", "Room", **opts)
    obs = read(work/"stage1_observation.json")
    binding = read(work/"stage2_binding.json")
    assert binding["calibration_sha256"] == obs["calibration_sha256"]
    transform = read(cap/"transforms.json")
    frames = transform["frames"]
    keys = {view["frame"] for view in obs["key_views"]}
    a, b = sorted(set(range(len(frames))) - keys)[:2]
    if change == "depth_scale":
        transform["depth_scale"] *= 2
    elif change == "path":
        obs["key_views"][0]["image"] = str(tmp_path/"private.jpg")
    elif change == "jpeg":
        Path(obs["key_views"][0]["image"]).write_bytes(b"changed")
    elif change == "partition":
        obs["partition"]["test"].reverse()
        assert binding_fingerprint(binding, obs) != binding["binding_sha256"]
    elif change == "rgb":
        (cap/frames[a]["file_path"]).write_bytes((cap/frames[b]["file_path"]).read_bytes())
    elif change == "focal":
        frames[a]["fl_x"] += 7
        frames[a]["fl_y"] += 5
    elif change == "nonkey":
        frames[a], frames[b] = frames[b], frames[a]
    elif change == "direction":
        obs["key_views"][0]["at"][0] += .25
    elif change == "fov":
        obs["key_views"][0]["fov"] += 5
    elif change == "legacy":
        del obs["calibration_sha256"]
        frames[a]["fl_x"] += 2
    elif change == "binding":
        del binding["calibration_sha256"]
    else:
        anchor = binding["objects"][0]["lifted_anchors"][0]
        anchor["frame"] = b if anchor["frame"] == a else a
    write(cap/"transforms.json", transform)
    write(work/"stage1_observation.json", obs)
    write(work/"stage2_binding.json", binding)
    calls = runner.state["calls"]
    for intent in (["Room"] if change in ("binding", "anchor") else ["Room", "New intent"]):
        with pytest.raises(ValueError, match="calibration|frame|digest mismatch"):
            create_world(cap, tmp_path/"out", intent, resume=True, **opts)
        assert runner.state["calls"] == calls
        assert read(work/"stage2_binding.json") == binding


def _optical_pass(godot, game, folder, count, body):
    """Measure shader output without grading, contours, TAA or ambient reflections."""
    walk = game/"walk.gd"
    code = walk.read_text().split("func record(folder):")[0]
    code = code.replace("ink.attach(cam,profile)", """env.glow_enabled=false
	env.adjustment_enabled=false
	env.ssao_enabled=false
	env.ambient_light_energy=0.
	env.reflected_light_source=Environment.REFLECTION_SOURCE_DISABLED
	env.tonemap_mode=Environment.TONE_MAPPER_LINEAR
	sun.light_color=Color.WHITE
	sun.light_angular_distance=0.
	sun.rotation_degrees=Vector3.ZERO""")
    walk.write_text(code + "func record(folder):\n" + body + f"""
	print("CAPTURE PASS proof {count}")
	get_tree().quit()
""")
    capture(godot, game, {"size": [256, 256], "views": [{}]*count}, folder)
    return np.stack([np.asarray(Image.open(folder/f"{i:02d}.png").convert("RGB"))[64::128, 64::128]
                     for i in range(count)]).astype(float)/255


@forward_plus
def test_forward_plus_two_sided_normals(godot, optical_cards, tmp_path):
    game = _extract(optical_cards, tmp_path)
    shader = game/"genshin_stylized.gdshader"
    # Keep the full production normal decode, culling and TBN transform. A cosine
    # light makes the expected value independent of the art-directed cel ramp.
    source = shader.read_text().split("    AO =")[0]
    shader.write_text(source + """    ALBEDO = vec3(1.);
    SPECULAR = 0.;
}
void light() {
    DIFFUSE_LIGHT += vec3(.1 + .75 * max(dot(NORMAL,LIGHT), 0.));
}
""")
    frames = _optical_pass(godot, game, tmp_path/"lit", 6, """	sun.shadow_enabled=false
	for i in 2:
		show_view(i)
		sun.rotation_degrees=Vector3.ZERO
		await capture(folder+"/%02d.png"%(3*i),14)
		sun.rotation_degrees=Vector3(0,46,0)
		await capture(folder+"/%02d.png"%(3*i+1),14)
		cam.position.z=-1.
		cam.look_at(vec(config.views[i].at))
		sun.rotation_degrees=Vector3(0,180,0)
		await capture(folder+"/%02d.png"%(3*i+2),14)
""")
    normals = np.asarray(NORMAL_RGB)/127.5 - 1
    normals[..., :2] *= 2.1
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    angle = np.deg2rad(46)
    for i in range(2):
        # Seat uses mirrored U on UV1. Twin uses the original UV0 chart.
        n = normals[:, ::-1] * [-1, 1, 1] if i == 0 else normals
        cosine = n[..., 0]*np.sin(angle) + n[..., 2]*np.cos(angle)
        expected = np.stack([n[..., 2], cosine.clip(0, 1), n[:, ::-1, 2]])
        observed = srgb_to_linear(frames[3*i:3*i+3, ..., 0]*255)
        np.testing.assert_allclose(observed, .1+.75*expected, atol=.04)


@forward_plus
def test_forward_plus_linear_factor_and_tint(godot, optical_cards, tmp_path):
    game = _extract(optical_cards, tmp_path)
    shader = game/"genshin_stylized.gdshader"
    source = shader.read_text().replace("render_mode ", "render_mode unshaded, ")
    shader.write_text(source.split("    if (family == 9")[0] + "    EMISSION = vec3(0.);\n}\n")
    frames = _optical_pass(godot, game, tmp_path/"tint", 2, """	show_view(0)
	await capture(folder+"/00.png",14)
	paint(stage.get_node("Seat"),"tint",palette[2])
	await capture(folder+"/01.png",14)
""")
    # All four alpha levels must render in OPAQUE mode.
    for frame, tint in zip(frames, [[255]*3, [0x97, 0xe3, 0xd7]]):
        rgb = srgb_to_linear(np.asarray(CARD_RGB))*BASE_FACTOR[:3]*srgb_to_linear(np.asarray(tint))
        y = rgb @ [.2126, .7152, .0722]
        graded = np.maximum(0, y[..., None] + 1.075*(rgb-y[..., None]))
        np.testing.assert_allclose(srgb_to_linear(frame*255), graded, atol=.018)


@forward_plus
def test_forward_plus_visible_and_shadow_cutouts(godot, optical_cards, tmp_path):
    game = _extract(optical_cards, tmp_path)
    frames = _optical_pass(godot, game, tmp_path/"cutout", 3, """	show_view(2)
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
    visible, shadows, lit = frames
    assert np.all(lit[..., 1] > .6)
    # Alpha 0 and 64 pass the receiver through, 128 and 255 cast silhouettes.
    for image in (visible, shadows):
        np.testing.assert_allclose(image[0], lit[0], atol=.04)
    assert np.all(np.max(abs(visible[1]-shadows[1]), axis=1) > .12)
    assert np.all(lit[1, :, 1]-shadows[1, :, 1] > .3)


def test_importer_capability_is_genshin_only(godot, rooms, tmp_path, monkeypatch):
    from scenon.delivery import build

    templates = tmp_path/"templates"
    shutil.copytree(build.TEMPLATES, templates)
    script = templates/"bake.gd"
    text = script.read_text()
    assert "GLTFDocument.TEXTURE_MAP_MODE_DO_NOT_REMAP" not in text
    script.write_text(text.replace('"TEXTURE_MAP_MODE_DO_NOT_REMAP"', '"MISSING_CAPABILITY"'))
    monkeypatch.setattr(build, "TEMPLATES", templates)
    for style in ("toon", "genshin"):
        scratch = tmp_path/style
        scratch.mkdir()
        _, config, models = prepare(rooms/style, scratch/"Source", style)
        if style == "toon":
            assert build.bake(config, models, godot, scratch, scratch/"game.zip")["groups"] == 8
        else:
            with pytest.raises(RuntimeError, match="Genshin requires Godot"):
                build.bake(config, models, godot, scratch, scratch/"game.zip")


def test_frozen_archive_manifest_requires_every_digest(legacy_binding, tmp_path, monkeypatch):
    from scenon.create import pipeline
    from scenon.create.frame import legacy_calibration_sha256, raster_sha256
    from scenon.creation.observe import Capture

    cap, path, obs = legacy_binding
    old = path.with_name("stage1_observation.json")
    source = read(old)
    del source["calibration_sha256"]
    write(old, source)
    capture = Capture(cap, load_sparse=False)
    binding = _load_binding(path, "Restyle", "genshin")
    manifest = dict(stage1=sha256(old.read_bytes()).hexdigest(), stage2=sha256(path.read_bytes()).hexdigest(),
                    transforms=sha256((cap/"transforms.json").read_bytes()).hexdigest(),
                    calibration_v1=legacy_calibration_sha256(capture), rasters=raster_sha256(capture))
    monkeypatch.setattr(pipeline, "_ORTHO804_45663149", manifest)
    _check_provenance(path, obs, binding)
    for field in manifest:
        monkeypatch.setattr(pipeline, "_ORTHO804_45663149", {**manifest, field: "0"*64})
        with pytest.raises(ValueError, match="legacy capture calibration"):
            _check_provenance(path, obs, binding)
    assert "binding_sha256" not in read(path) and read(old) == source


@pytest.mark.parametrize("location", ["inside", "outside", "same"])
def test_cache_must_be_separate_from_delivery(tmp_path, location):
    dest = tmp_path/"delivery"
    cache = dict(inside=dest/"cache", outside=tmp_path, same=dest)[location]
    with pytest.raises(ValueError, match="overlap"):
        create_world(tmp_path/"cap", dest, "Restyle", style="genshin", hero_cache=cache)
    assert not dest.exists()
